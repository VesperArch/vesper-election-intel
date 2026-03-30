"""
vesper_election_intel/pipeline.py
====================================
ORCHESTRATOR — Full pipeline execution with Typer CLI.
Wires together: extract → clean → pivot → cluster → geocode → visualize.

Usage:
    python -m vesper_election_intel.pipeline run \\
        --project your-gcp-project \\
        --candidate "NOME DO CANDIDATO" \\
        --ano 2024 \\
        --turno 1 \\
        --k 5
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from .extractor import fetch_election_data
from .processor import clean_and_optimize, pivot_for_clustering
from .clustering import run_kmeans, find_optimal_k
from .geocoder import geocode_dataframe
from .visualizer import generate_heatmap, generate_cluster_map, generate_vote_explorer_map, generate_intel_report
from .config import OUTPUTS_DIR

app = typer.Typer(
    name="vesper-election-intel",
    help="🗳️ Vesper Election Intel — Political intelligence engine for Maricá/RJ.",
    rich_markup_mode="markdown",
)
console = Console()


@app.command("run")
def run_pipeline(
    project: str = typer.Option(
        ...,
        "--project", "-p",
        help="GCP billing project ID (required for BigQuery access).",
        envvar="GCP_PROJECT_ID",
    ),
    candidate: str = typer.Option(
        ...,
        "--candidate", "-c",
        help="Candidate name (or partial) for heatmap generation.",
    ),
    ano: int = typer.Option(
        2024,
        "--ano", "-a",
        help="Election year to analyze (2022 or 2024).",
    ),
    turno: int = typer.Option(
        1,
        "--turno", "-t",
        help="Election round (1 or 2).",
    ),
    k: int = typer.Option(
        5,
        "--k",
        help="Number of K-Means clusters.",
    ),
    sweep_k: bool = typer.Option(
        False,
        "--sweep-k",
        help="Run silhouette sweep to find optimal k before clustering.",
    ),
    max_geocode: Optional[int] = typer.Option(
        None,
        "--max-geocode",
        help="Limit geocoding to N addresses (for dev/testing).",
    ),
) -> None:
    """
    Execute the full Vesper Election Intel pipeline end-to-end.

    Steps: Extract → Clean → Pivot → [Sweep K] → Cluster → Geocode → Visualize
    """
    console.print(
        Panel(
            "[bold cyan]🧠 VESPER ELECTION INTEL[/bold cyan]\n"
            f"[dim]Municipality:[/dim] Maricá / RJ\n"
            f"[dim]Year:[/dim] {ano} | [dim]Round:[/dim] {turno}\n"
            f"[dim]Candidate:[/dim] {candidate} | [dim]Clusters k:[/dim] {k}",
            border_style="cyan",
        )
    )

    # ─── STEP 1: EXTRACT ───────────────────────────────────────────────────
    console.rule("[bold]Step 1 — BigQuery Extraction[/bold]")
    try:
        raw_df = fetch_election_data(billing_project_id=project)
    except (EnvironmentError, RuntimeError) as exc:
        logger.error(f"Extraction failed: {exc}")
        raise typer.Exit(code=1)

    # ─── STEP 2: CLEAN ─────────────────────────────────────────────────────
    console.rule("[bold]Step 2 — Data Cleaning & Optimization[/bold]")
    try:
        clean_df = clean_and_optimize(raw_df)
    except ValueError as exc:
        logger.error(f"Data cleaning failed: {exc}")
        raise typer.Exit(code=1)

    # ─── STEP 3: PIVOT ─────────────────────────────────────────────────────
    console.rule("[bold]Step 3 — Feature Matrix (Pivot)[/bold]")
    try:
        pivot_df = pivot_for_clustering(clean_df, ano=ano, turno=turno)
    except ValueError as exc:
        logger.error(f"Pivot failed: {exc}")
        raise typer.Exit(code=1)

    # ─── STEP 3.5: OPTIONAL K SWEEP ────────────────────────────────────────
    if sweep_k:
        console.rule("[bold]Step 3.5 — Optimal K Sweep[/bold]")
        scores = find_optimal_k(pivot_df, k_range=range(2, min(10, len(pivot_df))))
        _print_k_sweep_table(scores)

    # ─── STEP 4: CLUSTER ───────────────────────────────────────────────────
    console.rule("[bold]Step 4 — K-Means Clustering[/bold]")
    try:
        labeled_df, pipeline, sil_score = run_kmeans(pivot_df, n_clusters=k)
        console.print(f"[green]✓ Silhouette score: {sil_score:.4f}[/green]")
    except (ValueError, RuntimeError) as exc:
        logger.error(f"Clustering failed: {exc}")
        raise typer.Exit(code=1)

    # ─── STEP 5: GEOCODE ───────────────────────────────────────────────────
    console.rule("[bold]Step 5 — Geocoding Polling Places[/bold]")
    try:
        geo_df = geocode_dataframe(labeled_df, max_addresses=max_geocode)
    except KeyError as exc:
        logger.error(f"Geocoding setup failed: {exc}")
        raise typer.Exit(code=1)

    # Also geocode the full clean_df for the heatmap (needs original votos col)
    clean_geo_df = geocode_dataframe(
        clean_df[clean_df["ano"] == ano].copy(),
        max_addresses=max_geocode,
    )

    # ─── STEP 6: VISUALIZE ─────────────────────────────────────────────────
    console.rule("[bold]Step 6 — Unified Intel Report[/bold]")
    outputs: list[Path] = []

    try:
        report_path = generate_intel_report(
            clean_geo_df,
            labeled_df=labeled_df,
            candidate_name=candidate,
            ano=ano,
            turno=turno,
        )
        outputs.append(report_path)
    except (ValueError, RuntimeError) as exc:
        logger.error(f"Intel Report failed: {exc}")
        raise typer.Exit(code=1)

    # ─── DONE ──────────────────────────────────────────────────────────────
    console.rule("[bold green]Pipeline Complete[/bold green]")
    for path in outputs:
        console.print(f"  [cyan]→[/cyan] {path}")


def _print_k_sweep_table(scores: dict[int, float]) -> None:
    """Render silhouette sweep results as a rich table."""
    table = Table(title="Silhouette Scores by K", show_header=True)
    table.add_column("k", style="cyan", justify="center")
    table.add_column("Silhouette Score", style="green", justify="right")
    table.add_column("Quality", justify="center")

    for k_val, score in sorted(scores.items()):
        quality = "★★★" if score > 0.5 else "★★" if score > 0.25 else "★"
        table.add_row(str(k_val), f"{score:.5f}", quality)

    console.print(table)


if __name__ == "__main__":
    app()
