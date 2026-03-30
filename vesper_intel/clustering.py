"""
vesper_election_intel/clustering.py
======================================
LAYER 3 — AI Intelligence: K-Means clustering pipeline.
Groups polling sections by voting behavior pattern, labels each cluster,
and produces a human-readable profile of each electoral behavior group.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score
from loguru import logger
from typing import Tuple

from .config import CLUSTER_CONFIG


def _get_feature_columns(pivot_df: pd.DataFrame) -> list[str]:
    """
    Identify candidate vote-share columns (numerical features for clustering).
    Excludes metadata columns injected during pivoting.

    Parameters
    ----------
    pivot_df : pd.DataFrame
        Wide-format section matrix from processor.pivot_for_clustering().

    Returns
    -------
    list[str]
        Column names to use as clustering features.
    """
    exclude = {
        "secao_id",
        "nome_local_votacao",
        "bairro_local_votacao",
        "full_address",
        "cluster",
        "cluster_label",
    }
    return [c for c in pivot_df.columns if c not in exclude]


def run_kmeans(
    pivot_df: pd.DataFrame,
    n_clusters: int | None = None,
) -> Tuple[pd.DataFrame, Pipeline, float]:
    """
    Fit a StandardScaler → K-Means pipeline on polling section voting patterns
    and attach cluster labels to the input DataFrame.

    Parameters
    ----------
    pivot_df : pd.DataFrame
        Output of processor.pivot_for_clustering() — wide section matrix.
    n_clusters : int, optional
        Override the default from ClusterConfig. Useful for CLI experiments.

    Returns
    -------
    Tuple[pd.DataFrame, Pipeline, float]
        - Labeled DataFrame (original + 'cluster' int + 'cluster_label' str)
        - Fitted sklearn Pipeline (for serialization / inference)
        - Silhouette score (cluster quality metric, -1 to 1, higher = better)

    Raises
    ------
    ValueError
        If the feature matrix contains fewer rows than requested clusters.
    """
    k = n_clusters or CLUSTER_CONFIG.n_clusters
    feature_cols = _get_feature_columns(pivot_df)

    if len(feature_cols) == 0:
        raise ValueError(
            "No numerical feature columns found in pivot DataFrame. "
            "Ensure pivot_for_clustering() ran successfully before clustering."
        )

    X = pivot_df[feature_cols].values

    if X.shape[0] < k:
        raise ValueError(
            f"Requested {k} clusters but only {X.shape[0]} polling sections are available. "
            f"Reduce n_clusters or expand the dataset scope."
        )

    logger.info(
        f"Fitting K-Means | "
        f"Sections: {X.shape[0]} | "
        f"Features (candidates): {X.shape[1]} | "
        f"k={k}"
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "kmeans",
            KMeans(
                n_clusters=k,
                random_state=CLUSTER_CONFIG.random_state,
                max_iter=CLUSTER_CONFIG.max_iter,
                n_init=CLUSTER_CONFIG.n_init,
            ),
        ),
    ])

    try:
        pipeline.fit(X)
    except Exception as exc:
        raise RuntimeError(
            f"K-Means fitting failed. Feature matrix shape: {X.shape}. "
            f"Underlying error: {exc}"
        ) from exc

    cluster_labels_int: np.ndarray = pipeline.predict(X)

    # Silhouette score: measures cluster cohesion & separation
    sil_score: float = float(
        silhouette_score(X, cluster_labels_int, random_state=CLUSTER_CONFIG.random_state)
        if len(np.unique(cluster_labels_int)) > 1
        else 0.0
    )

    logger.info(f"Silhouette score: {sil_score:.4f} (range: -1 to 1, higher = better)")

    labeled_df = pivot_df.copy()
    labeled_df["cluster"] = cluster_labels_int.astype("int8")

    # --- Human-readable cluster profiles ---
    labeled_df = _attach_cluster_profiles(labeled_df, feature_cols)

    logger.success(
        f"Clustering complete | "
        f"Cluster distribution:\n"
        f"{labeled_df['cluster_label'].value_counts().to_string()}"
    )

    return labeled_df, pipeline, sil_score


def _attach_cluster_profiles(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    Generate descriptive labels for each cluster based on the dominant
    candidate(s) within it.

    Label format: "Cluster N — [Candidate A] + [Candidate B] dominant"

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'cluster' column already assigned.
    feature_cols : list[str]
        Candidate feature column names.

    Returns
    -------
    pd.DataFrame
        DataFrame with new 'cluster_label' string column.
    """
    cluster_means = df.groupby("cluster")[feature_cols].mean()
    cluster_label_map: dict[int, str] = {}

    for cluster_id, row in cluster_means.iterrows():
        # Top 2 dominant candidates in this cluster
        top2 = row.nlargest(2).index.tolist()
        dominant = " + ".join(t[:25] for t in top2)  # truncate for readability
        cluster_label_map[cluster_id] = f"C{cluster_id} — {dominant} dominant"

    df["cluster_label"] = df["cluster"].map(cluster_label_map)
    return df


def find_optimal_k(
    pivot_df: pd.DataFrame,
    k_range: range = range(2, 10),
) -> dict[int, float]:
    """
    Run K-Means across a range of k values and return silhouette scores.
    Use this to select the optimal number of clusters empirically.

    Parameters
    ----------
    pivot_df : pd.DataFrame
        Output of processor.pivot_for_clustering().
    k_range : range
        Range of k values to evaluate. Default: 2–9.

    Returns
    -------
    dict[int, float]
        Mapping of k → silhouette_score. Higher score = better separation.
    """
    feature_cols = _get_feature_columns(pivot_df)
    X = pivot_df[feature_cols].values
    scores: dict[int, float] = {}

    logger.info(f"Running optimal-k sweep | range: {list(k_range)}")

    for k in k_range:
        if k >= X.shape[0]:
            logger.warning(f"Skipping k={k} — exceeds number of sections ({X.shape[0]})")
            continue
        try:
            km = KMeans(
                n_clusters=k,
                random_state=CLUSTER_CONFIG.random_state,
                n_init=10,
                max_iter=300,
            )
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            labels = km.fit_predict(X_scaled)
            score = silhouette_score(X_scaled, labels)
            scores[k] = round(float(score), 5)
            logger.debug(f"  k={k} → silhouette={score:.4f}")
        except Exception as exc:
            logger.warning(f"  k={k} failed: {exc}")

    best_k = max(scores, key=scores.get) if scores else None
    logger.success(f"Optimal k sweep done | Best k={best_k} (score={scores.get(best_k, 'N/A')})")
    return scores
