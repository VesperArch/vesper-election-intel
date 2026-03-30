"""
vesper_election_intel/processor.py
=====================================
LAYER 2 — Data Processing: Pandas cleaning, type optimization, and
feature engineering. Transforms raw BigQuery output into an
analytics-ready DataFrame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger
from typing import Dict


# --- Column dtype contracts ---
_CATEGORICAL_COLS: list[str] = [
    "sigla_uf",
    "tipo_eleicao",
    "sigla_partido",
    "resultado",
    "nome_local_votacao",
    "bairro_local_votacao",
]

_INT_COLS: Dict[str, str] = {
    "ano": "int16",
    "turno": "int8",
    "numero_zona": "int16",
    "numero_secao": "int32",
    "numero_candidato": "int32",
    "votos": "int32",
    "numero_eleitores_aptos": "int32",
}

_STRING_COLS: list[str] = [
    "id_municipio",
    "id_municipio_tse",
    "nome_candidato",
    "endereco_local_votacao",
    "cep_local_votacao",
]


def clean_and_optimize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw election data and aggressively optimize memory layout.

    Steps:
    1. Strip whitespace from string columns.
    2. Cast integer columns to smallest viable dtype.
    3. Convert high-cardinality strings to `category` dtype.
    4. Fill nulls with domain-appropriate defaults.
    5. Log memory savings.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from BigQuery extractor.

    Returns
    -------
    pd.DataFrame
        Memory-optimized, clean DataFrame.

    Raises
    ------
    ValueError
        If mandatory columns are missing from the input DataFrame.
    """
    mandatory = ["votos", "nome_candidato", "numero_zona", "numero_secao"]
    missing = [c for c in mandatory if c not in df.columns]
    if missing:
        raise ValueError(
            f"Raw DataFrame is missing mandatory columns: {missing}. "
            "Verify BigQuery schema against query — table structure may have changed."
        )

    mem_before = df.memory_usage(deep=True).sum() / 1_048_576
    logger.info(f"Starting data cleaning | Initial memory: {mem_before:.2f} MB")

    df = df.copy()

    # --- 1. Strip whitespace from object columns ---
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # --- 2. Integer downcasting ---
    for col, dtype in _INT_COLS.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(dtype)

    # --- 3. Categorical encoding ---
    for col in _CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("UNKNOWN").astype("category")

    # --- 4. String null fills ---
    for col in _STRING_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("N/A")

    # --- 5. Derived features ---
    df = _engineer_features(df)

    mem_after = df.memory_usage(deep=True).sum() / 1_048_576
    savings = ((mem_before - mem_after) / mem_before) * 100
    logger.success(
        f"Cleaning complete | "
        f"Memory: {mem_before:.2f} MB → {mem_after:.2f} MB "
        f"({savings:.1f}% reduction)"
    )

    return df


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived analytical columns for downstream clustering and viz.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame.

    Returns
    -------
    pd.DataFrame
        DataFrame enriched with feature columns.
    """
    # Composite polling station ID
    df["secao_id"] = (
        df["numero_zona"].astype(str).str.zfill(4)
        + "-"
        + df["numero_secao"].astype(str).str.zfill(4)
    )

    # Vote share per section (votos / total votes in that section)
    section_totals = (
        df.groupby(["ano", "turno", "secao_id"])["votos"]
        .transform("sum")
        .replace(0, np.nan)
    )
    df["vote_share_pct"] = (df["votos"] / section_totals * 100).round(4)

    # Full geocodable address string
    df["full_address"] = (
        df["endereco_local_votacao"].fillna("")
        + ", "
        + df["bairro_local_votacao"].astype(str).fillna("")
        + ", Maricá, RJ, Brasil"
    )

    logger.debug("Feature engineering complete: secao_id, vote_share_pct, full_address")
    return df


def pivot_for_clustering(
    df: pd.DataFrame,
    ano: int = 2024,
    turno: int = 1,
    top_n_candidates: int = 10,
) -> pd.DataFrame:
    """
    Pivot the DataFrame into a candidate-vs-section matrix for clustering.

    Each row = one polling section.
    Each column = vote share (%) for a specific candidate.
    This is the feature matrix fed into K-Means.

    Parameters
    ----------
    df : pd.DataFrame
        Processed election DataFrame.
    ano : int
        Year to filter for. Default: 2024.
    turno : int
        Election round (1 or 2). Default: 1.
    top_n_candidates : int
        Number of top vote-getters to use as features. Default: 10.

    Returns
    -------
    pd.DataFrame
        Wide-format section matrix with candidate vote shares.
        Index = secao_id. Columns = candidate names.

    Raises
    ------
    ValueError
        If the filtered subset yields no data.
    """
    subset = df[
        (df["ano"] == ano) & (df["turno"] == turno)
    ].copy()

    if subset.empty:
        raise ValueError(
            f"No data found for ano={ano}, turno={turno}. "
            f"Available years: {df['ano'].unique().tolist()}"
        )

    # Identify top N candidates by total votes
    top_candidates = (
        subset.groupby("nome_candidato")["votos"]
        .sum()
        .nlargest(top_n_candidates)
        .index.tolist()
    )
    logger.info(f"Top {top_n_candidates} candidates selected: {top_candidates}")

    subset = subset[subset["nome_candidato"].isin(top_candidates)]

    pivot = subset.pivot_table(
        index="secao_id",
        columns="nome_candidato",
        values="vote_share_pct",
        aggfunc="mean",
        fill_value=0.0,
    )

    # Flatten column names
    pivot.columns.name = None
    pivot = pivot.reset_index()

    # Re-attach polling place metadata (first occurrence per section)
    meta_cols = ["secao_id", "nome_local_votacao", "bairro_local_votacao", "full_address"]
    meta = subset[meta_cols].drop_duplicates("secao_id")
    pivot = pivot.merge(meta, on="secao_id", how="left")

    logger.success(
        f"Pivot matrix ready | "
        f"Sections: {len(pivot)} | "
        f"Candidate features: {top_n_candidates}"
    )
    return pivot


def build_candidate_focus_metrics(
    df: pd.DataFrame,
    ano: int,
    turno: int,
) -> dict[str, pd.DataFrame]:
    """
    Build multi-level candidate performance metrics for focused map rendering.

    The output is designed for visualization layers that need:
    - section-level candidate ranking and share,
    - macro summaries by neighborhood and electoral zone,
    - municipality baseline to classify regions as green (above municipal avg)
      or red (below municipal avg).

    Parameters
    ----------
    df : pd.DataFrame
        Processed election DataFrame.
    ano : int
        Election year filter.
    turno : int
        Election round filter.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys:
        - section_candidate: one row per section/candidate with ranking metrics.
        - district_candidate: one row per district/candidate with macro metrics.
        - zone_candidate: one row per zone/candidate with macro metrics.
        - municipality_candidate: one row per candidate with city baseline metrics.
    """
    required = [
        "ano",
        "turno",
        "secao_id",
        "nome_candidato",
        "votos",
        "vote_share_pct",
        "nome_local_votacao",
        "bairro_local_votacao",
        "latitude",
        "longitude",
    ]
    _missing = [c for c in required if c not in df.columns]
    if _missing:
        raise ValueError(
            f"Missing required columns for candidate metrics: {_missing}"
        )

    subset = df[(df["ano"] == ano) & (df["turno"] == turno)].copy()
    if subset.empty:
        raise ValueError(f"No data found for ano={ano}, turno={turno}.")

    if "numero_zona" not in subset.columns:
        subset["numero_zona"] = -1

    subset["numero_zona"] = pd.to_numeric(subset["numero_zona"], errors="coerce").fillna(-1).astype(int)
    subset["votos"] = pd.to_numeric(subset["votos"], errors="coerce").fillna(0).astype(int)
    subset["vote_share_pct"] = pd.to_numeric(subset["vote_share_pct"], errors="coerce").fillna(0.0)

    # Section x candidate matrix with ranks and win flags.
    section_candidate = (
        subset.groupby(
            [
                "secao_id",
                "nome_local_votacao",
                "bairro_local_votacao",
                "numero_zona",
                "latitude",
                "longitude",
                "nome_candidato",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            votos=("votos", "sum"),
            vote_share_pct=("vote_share_pct", "mean"),
        )
    )

    section_candidate["candidate_rank"] = (
        section_candidate.groupby("secao_id")["votos"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    section_candidate["is_winner_section"] = section_candidate["candidate_rank"] == 1

    section_count_by_group = (
        section_candidate.groupby(["bairro_local_votacao", "numero_zona"], observed=True)["secao_id"]
        .nunique()
        .rename("region_sections")
        .reset_index()
    )

    municipal_candidate = (
        section_candidate.groupby("nome_candidato", as_index=False, observed=True)
        .agg(
            avg_vote_share_pct=("vote_share_pct", "mean"),
            total_votes=("votos", "sum"),
            sections_won=("is_winner_section", "sum"),
            total_sections=("secao_id", "nunique"),
            avg_votes_per_section=("votos", "mean"),
        )
    )
    municipal_candidate["win_sections_pct"] = (
        municipal_candidate["sections_won"] / municipal_candidate["total_sections"].replace(0, np.nan) * 100
    ).fillna(0.0)

    district_candidate = (
        section_candidate.groupby(["bairro_local_votacao", "nome_candidato"], as_index=False, observed=True)
        .agg(
            avg_vote_share_pct=("vote_share_pct", "mean"),
            total_votes=("votos", "sum"),
            sections_won=("is_winner_section", "sum"),
            total_sections=("secao_id", "nunique"),
            avg_votes_per_section=("votos", "mean"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
        )
    )
    district_candidate["win_sections_pct"] = (
        district_candidate["sections_won"] / district_candidate["total_sections"].replace(0, np.nan) * 100
    ).fillna(0.0)

    zone_candidate = (
        section_candidate.groupby(["numero_zona", "nome_candidato"], as_index=False, observed=True)
        .agg(
            avg_vote_share_pct=("vote_share_pct", "mean"),
            total_votes=("votos", "sum"),
            sections_won=("is_winner_section", "sum"),
            total_sections=("secao_id", "nunique"),
            avg_votes_per_section=("votos", "mean"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
        )
    )
    zone_candidate["win_sections_pct"] = (
        zone_candidate["sections_won"] / zone_candidate["total_sections"].replace(0, np.nan) * 100
    ).fillna(0.0)

    municipal_baseline = municipal_candidate[["nome_candidato", "avg_vote_share_pct"]].rename(
        columns={"avg_vote_share_pct": "municipal_avg_vote_share_pct"}
    )

    district_candidate = district_candidate.merge(
        municipal_baseline,
        on="nome_candidato",
        how="left",
    )
    district_candidate["delta_vs_municipal"] = (
        district_candidate["avg_vote_share_pct"] - district_candidate["municipal_avg_vote_share_pct"]
    )
    district_candidate["is_green"] = district_candidate["delta_vs_municipal"] >= 0

    zone_candidate = zone_candidate.merge(
        municipal_baseline,
        on="nome_candidato",
        how="left",
    )
    zone_candidate["delta_vs_municipal"] = (
        zone_candidate["avg_vote_share_pct"] - zone_candidate["municipal_avg_vote_share_pct"]
    )
    zone_candidate["is_green"] = zone_candidate["delta_vs_municipal"] >= 0

    section_candidate = section_candidate.merge(
        municipal_baseline,
        on="nome_candidato",
        how="left",
    )
    section_candidate["delta_vs_municipal"] = (
        section_candidate["vote_share_pct"] - section_candidate["municipal_avg_vote_share_pct"]
    )
    section_candidate["is_green"] = section_candidate["delta_vs_municipal"] >= 0

    section_candidate = section_candidate.merge(
        section_count_by_group,
        on=["bairro_local_votacao", "numero_zona"],
        how="left",
    )

    logger.info(
        "Candidate focus metrics ready | "
        f"Sections: {section_candidate['secao_id'].nunique()} | "
        f"Candidates: {section_candidate['nome_candidato'].nunique()} | "
        f"Districts: {district_candidate['bairro_local_votacao'].nunique()} | "
        f"Zones: {(zone_candidate['numero_zona'] >= 0).sum()} rows"
    )

    return {
        "section_candidate": section_candidate,
        "district_candidate": district_candidate,
        "zone_candidate": zone_candidate,
        "municipality_candidate": municipal_candidate,
    }
