"""
vesper_election_intel/config.py
================================
Central configuration, constants, and environment management.
All project-wide settings live here — never hardcoded in business logic.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Project Root ---
PROJECT_ROOT = Path(__file__).parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


@dataclass(frozen=True)
class BigQueryConfig:
    """Immutable BigQuery/basedosdados connection parameters."""
    billing_project_id: str = field(
        default_factory=lambda: os.getenv("GCP_PROJECT_ID", "")
    )
    dataset_results: str = "basedosdados.br_tse_eleicoes.resultados_candidato_secao"
    dataset_details: str = "basedosdados.br_tse_eleicoes.perfil_eleitorado_local_votacao"
    dataset_candidates: str = "basedosdados.br_tse_eleicoes.candidatos"


@dataclass(frozen=True)
class TargetConfig:
    """Target municipality and election parameters."""
    sigla_uf: str = "RJ"
    municipio_tse_code: str = "58530"       # TSE code for Maricá/RJ (BD current schema)
    municipio_nome: str = "Maricá"
    anos_eleicao: tuple = (2022, 2024)
    tipos_eleicao: tuple = (
        "Eleição Geral Federal",
        "Eleição Municipal",
    )
    # Fallback coordinates for Maricá city center (used when geocoding fails)
    fallback_lat: float = -22.9194
    fallback_lon: float = -42.8194


@dataclass(frozen=True)
class ClusterConfig:
    """K-Means clustering hyperparameters."""
    n_clusters: int = 5
    random_state: int = 42
    max_iter: int = 500
    n_init: int = 20


@dataclass(frozen=True)
class MapConfig:
    """Folium map rendering parameters."""
    default_zoom: int = 12
    heatmap_radius: int = 25
    heatmap_blur: int = 15
    tile_style: str = "CartoDB dark_matter"


# --- Singleton instances ---
BQ_CONFIG = BigQueryConfig()
TARGET_CONFIG = TargetConfig()
CLUSTER_CONFIG = ClusterConfig()
MAP_CONFIG = MapConfig()

# --- SQL Template (parametrized, loaded at runtime) ---
SQL_QUERY_TEMPLATE = """
SELECT
    r.ano,
    r.turno,
    r.tipo_eleicao,
    r.sigla_uf,
    r.id_municipio,
    r.id_municipio_tse,
    r.zona AS numero_zona,
    r.secao AS numero_secao,
    r.numero_candidato,
    COALESCE(c.nome_urna, CAST(r.numero_candidato AS STRING)) AS nome_candidato,
    r.sigla_partido,
    r.votos,
    d.nome AS nome_local_votacao,
    d.endereco AS endereco_local_votacao,
    d.bairro AS bairro_local_votacao,
    d.cep AS cep_local_votacao,
    d.eleitores_secao AS numero_eleitores_aptos,
    d.latitude AS latitude,
    d.longitude AS longitude
FROM
    `{dataset_results}` AS r
LEFT JOIN
    `{dataset_details}` AS d
ON
    r.ano              = d.ano
    AND r.turno        = d.turno
    AND r.sigla_uf     = d.sigla_uf
    AND r.id_municipio_tse = d.id_municipio_tse
    AND r.zona             = d.zona
    AND r.secao            = d.secao
LEFT JOIN
    `{dataset_candidates}` AS c
ON
    r.ano                  = c.ano
    AND r.id_eleicao       = c.id_eleicao
    AND r.sigla_uf         = c.sigla_uf
    AND r.sequencial_candidato = c.sequencial
WHERE
    r.sigla_uf             = '{sigla_uf}'
    AND r.id_municipio_tse = '{municipio_tse_code}'
    AND r.ano              IN ({anos_eleicao})
ORDER BY
    r.ano DESC,
    numero_zona ASC,
    numero_secao ASC,
    r.votos DESC
"""