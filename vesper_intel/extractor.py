"""
vesper_election_intel/extractor.py
====================================
LAYER 1 — Data Engineering: BigQuery extraction via basedosdados.
Responsible for: query construction, execution, and raw DataFrame delivery.
All I/O is isolated here — no business logic beyond fetching.
"""

from __future__ import annotations

import basedosdados as bd
import pandas as pd
from loguru import logger
from typing import Optional

from .config import (
    BQ_CONFIG,
    TARGET_CONFIG,
    SQL_QUERY_TEMPLATE,
)


def _build_query() -> str:
    """
    Render the parametrized SQL template with current TargetConfig values.

    Returns
    -------
    str
        A fully-formed BigQuery SQL string ready for execution.
    """
    anos_str = ", ".join(str(a) for a in TARGET_CONFIG.anos_eleicao)

    return SQL_QUERY_TEMPLATE.format(
        dataset_results=BQ_CONFIG.dataset_results,
        dataset_details=BQ_CONFIG.dataset_details,
        dataset_candidates=BQ_CONFIG.dataset_candidates,
        sigla_uf=TARGET_CONFIG.sigla_uf,
        municipio_tse_code=TARGET_CONFIG.municipio_tse_code,
        anos_eleicao=anos_str,
    )


def fetch_election_data(
    billing_project_id: Optional[str] = None,
) -> pd.DataFrame:
    """
    Execute the BigQuery JOIN query via basedosdados and return raw results.

    Parameters
    ----------
    billing_project_id : str, optional
        GCP project ID for BigQuery billing. Falls back to config/env if None.

    Returns
    -------
    pd.DataFrame
        Raw election results with polling place details for Maricá/RJ.

    Raises
    ------
    EnvironmentError
        If no GCP billing project ID is available.
    RuntimeError
        If the BigQuery query fails or returns an empty result.
    """
    project_id = billing_project_id or BQ_CONFIG.billing_project_id

    if not project_id:
        raise EnvironmentError(
            "GCP_PROJECT_ID is not set. "
            "Export it as an environment variable or pass it explicitly: "
            "fetch_election_data(billing_project_id='your-gcp-project')"
        )

    query = _build_query()

    logger.info(
        "Initiating BigQuery extraction | "
        f"Municipality: {TARGET_CONFIG.municipio_nome} | "
        f"Years: {TARGET_CONFIG.anos_eleicao} | "
        f"Billing project: {project_id}"
    )
    logger.debug(f"Executing SQL:\n{query}")

    try:
        df: pd.DataFrame = bd.read_sql(
            query=query,
            billing_project_id=project_id,
        )
    except Exception as exc:
        raise RuntimeError(
            f"BigQuery extraction failed. "
            f"Check your GCP credentials and table schema. "
            f"Underlying error: {exc}"
        ) from exc

    if df.empty:
        raise RuntimeError(
            "Query executed successfully but returned zero rows. "
            "Verify the TSE municipality code and election year filters. "
            f"Target: id_municipio_tse='{TARGET_CONFIG.municipio_tse_code}', "
            f"anos={TARGET_CONFIG.anos_eleicao}"
        )

    logger.success(
        f"Extraction complete | "
        f"Rows: {len(df):,} | "
        f"Columns: {len(df.columns)} | "
        f"Memory: {df.memory_usage(deep=True).sum() / 1_048_576:.2f} MB"
    )

    return df
