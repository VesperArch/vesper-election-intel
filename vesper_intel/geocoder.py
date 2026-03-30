"""
vesper_election_intel/geocoder.py
====================================
LAYER 3.5 — Geospatial Resolution: Converts polling place addresses
to (latitude, longitude) using Nominatim (OSM), with caching and
fallback to municipality centroid on failure.
"""

from __future__ import annotations

import time
import json
import hashlib
from pathlib import Path

import pandas as pd
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable
from tqdm import tqdm
from loguru import logger

from .config import TARGET_CONFIG, OUTPUTS_DIR


_CACHE_FILE = OUTPUTS_DIR / ".geocode_cache.json"
_NOMINATIM_USER_AGENT = "vesper_election_intel_v1"
_REQUEST_DELAY_SECONDS = 1.1  # OSM Nominatim: max 1 req/sec


def _load_cache() -> dict[str, tuple[float, float]]:
    """Load persisted geocoding cache from disk."""
    if _CACHE_FILE.exists():
        try:
            with _CACHE_FILE.open("r", encoding="utf-8") as f:
                raw = json.load(f)
                return {k: tuple(v) for k, v in raw.items()}
        except (json.JSONDecodeError, ValueError):
            logger.warning("Geocoding cache is corrupted — starting fresh.")
    return {}


def _save_cache(cache: dict[str, tuple[float, float]]) -> None:
    """Persist geocoding cache to disk."""
    with _CACHE_FILE.open("w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _address_key(address: str) -> str:
    """Deterministic cache key from normalized address string."""
    return hashlib.md5(address.strip().lower().encode()).hexdigest()


def geocode_dataframe(
    df: pd.DataFrame,
    address_col: str = "full_address",
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    max_addresses: int | None = None,
) -> pd.DataFrame:
    """
    Geocode unique addresses in a DataFrame, attaching lat/lon columns.

    Uses a disk-based cache to avoid re-querying known addresses.
    Falls back to Maricá city centroid when geocoding fails.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing an address column.
    address_col : str
        Column name with full address strings. Default: 'full_address'.
    lat_col : str
        Output column name for latitude. Default: 'latitude'.
    lon_col : str
        Output column name for longitude. Default: 'longitude'.
    max_addresses : int, optional
        Limit geocoding to N unique addresses (for dev/testing). None = all.

    Returns
    -------
    pd.DataFrame
        DataFrame with lat_col and lon_col populated.
        Sections that failed geocoding receive municipality fallback coords.

    Raises
    ------
    KeyError
        If address_col is not present in the DataFrame.
    """
    if address_col not in df.columns:
        raise KeyError(
            f"Address column '{address_col}' not found in DataFrame. "
            f"Available columns: {df.columns.tolist()}"
        )

    df = df.copy()
    cache = _load_cache()
    geolocator = Nominatim(user_agent=_NOMINATIM_USER_AGENT)

    # If coordinates already come from source data, preserve them and only
    # geocode rows where lat/lon are missing.
    has_source_coords = lat_col in df.columns and lon_col in df.columns
    if has_source_coords:
        missing_mask = df[lat_col].isna() | df[lon_col].isna()
    else:
        missing_mask = pd.Series(True, index=df.index)

    missing_addresses = df.loc[missing_mask, address_col].dropna().unique()
    if max_addresses:
        missing_addresses = missing_addresses[:max_addresses]

    logger.info(
        f"Geocoding {len(missing_addresses)} unique addresses "
        f"(cache has {len(cache)} entries)"
    )

    coord_map: dict[str, tuple[float, float]] = {}
    n_cached = n_fetched = n_failed = 0

    for address in tqdm(missing_addresses, desc="Geocoding polling places", unit="addr"):
        key = _address_key(address)

        if key in cache:
            coord_map[address] = cache[key]
            n_cached += 1
            continue

        try:
            time.sleep(_REQUEST_DELAY_SECONDS)
            location = geolocator.geocode(address, timeout=10)

            if location:
                coords = (location.latitude, location.longitude)
            else:
                # Try simplified query (just school name + city)
                simplified = f"Maricá, RJ, Brasil"
                location = geolocator.geocode(simplified, timeout=10)
                coords = (
                    (location.latitude, location.longitude)
                    if location
                    else (TARGET_CONFIG.fallback_lat, TARGET_CONFIG.fallback_lon)
                )
                if not location:
                    n_failed += 1

            coord_map[address] = coords
            cache[key] = coords
            n_fetched += 1

        except (GeocoderTimedOut, GeocoderUnavailable) as exc:
            logger.warning(f"Geocoder error for '{address[:60]}...': {exc}")
            coord_map[address] = (TARGET_CONFIG.fallback_lat, TARGET_CONFIG.fallback_lon)
            n_failed += 1

    _save_cache(cache)

    logger.success(
        f"Geocoding done | "
        f"Cached hits: {n_cached} | "
        f"Fresh fetches: {n_fetched} | "
        f"Fallback (failed): {n_failed}"
    )

    if lat_col not in df.columns:
        df[lat_col] = pd.NA
    if lon_col not in df.columns:
        df[lon_col] = pd.NA

    # Fill only rows with missing source coordinates.
    fill_mask = df[lat_col].isna() | df[lon_col].isna()
    df.loc[fill_mask, lat_col] = df.loc[fill_mask, address_col].map(
        lambda a: coord_map.get(a, (TARGET_CONFIG.fallback_lat, TARGET_CONFIG.fallback_lon))[0]
    )
    df.loc[fill_mask, lon_col] = df.loc[fill_mask, address_col].map(
        lambda a: coord_map.get(a, (TARGET_CONFIG.fallback_lat, TARGET_CONFIG.fallback_lon))[1]
    )

    return df
