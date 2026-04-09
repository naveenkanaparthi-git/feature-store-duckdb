"""Command-line interface for the Feature Store.

Uses Typer + Rich for a polished developer experience.

Commands:
  featurestore register   — Register a feature group from a JSON file
  featurestore ingest     — Ingest features from a CSV file
  featurestore get        — Get features for a specific entity
  featurestore history    — Show feature value history
  featurestore drift      — Run drift detection on a feature group
  featurestore stats      — Show store and registry statistics
  featurestore serve      — Start the FastAPI serving API
  featurestore version    — Show version information
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich import print as rprint
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from featurestore import __version__

app = typer.Typer(
    name="featurestore",
    help="Production feature store with DuckDB backend and ML drift detection.",
    add_completion=False,
    rich_markup_mode="rich",
)
console = Console()


def _get_store_and_registry(db_path: str):
    """Create shared store and registry instances.

    Args:
        db_path: Path to the DuckDB database file.

    Returns:
        Tuple of (FeatureStore, FeatureRegistry).
    """
    from featurestore.core.registry import FeatureRegistry
    from featurestore.core.store import FeatureStore

    store = FeatureStore(db_path=db_path)
    registry = FeatureRegistry(store)
    return store, registry


@app.command()
def version() -> None:
    """Show version information."""
    rprint(
        Panel(
            f"[bold green]Feature Store DuckDB[/bold green]\n"
            f"Version: [cyan]{__version__}[/cyan]\n"
            f"Python: [cyan]{sys.version.split()[0]}[/cyan]",
            title="[bold]Version Info[/bold]",
        )
    )


@app.command()
def register(
    group_json: Path = typer.Argument(
        ..., help="Path to feature group JSON definition file"
    ),
    db_path: str = typer.Option(":memory:", "--db", help="DuckDB database path"),
) -> None:
    """Register a feature group from a JSON definition file.

    The JSON file must contain 'name', 'description', 'features' (list of feature defs).

    Example JSON:
        {
          "name": "user_profile",
          "description": "User demographic features",
          "features": [
            {"name": "age", "group": "user_profile", "dtype": "float"},
            {"name": "country", "group": "user_profile", "dtype": "string"}
          ]
        }
    """
    from featurestore.models.feature import (
        FeatureDefinition,
        FeatureGroup,
    )

    if not group_json.exists():
        console.print(f"[red]File not found:[/red] {group_json}")
        raise typer.Exit(1)

    with open(group_json) as f:
        data = json.load(f)

    store, registry = _get_store_and_registry(db_path)

    feature_defs = []
    for fd in data.get("features", []):
        feature_defs.append(FeatureDefinition(**fd))

    group = FeatureGroup(
        name=data["name"],
        description=data.get("description", ""),
        entity_key=data.get("entity_key", "entity_id"),
        owner=data.get("owner", ""),
        tags=data.get("tags", []),
        features=feature_defs,
    )

    registry.register_group(group)
    store.close()

    table = Table(title=f"Registered: [cyan]{group.name}[/cyan]")
    table.add_column("Feature", style="green")
    table.add_column("Dtype", style="blue")
    table.add_column("Description")
    for feat in group.features:
        table.add_row(feat.name, feat.dtype.value, feat.description)
    console.print(table)
    console.print(
        f"[bold green]✓[/bold green] Registered {len(group.features)} features"
    )


@app.command()
def ingest(
    csv_file: Path = typer.Argument(..., help="Path to CSV file with feature data"),
    group: str = typer.Option(..., "--group", "-g", help="Feature group name"),
    features: str = typer.Option(
        ..., "--features", "-f", help="Comma-separated feature column names"
    ),
    entity_col: str = typer.Option(
        "entity_id", "--entity-col", help="Entity ID column name"
    ),
    timestamp_col: str = typer.Option(
        "event_timestamp", "--timestamp-col", help="Timestamp column"
    ),
    db_path: str = typer.Option(":memory:", "--db", help="DuckDB database path"),
) -> None:
    """Ingest features from a CSV file into the feature store."""
    from featurestore.services.ingestion import IngestionPipeline

    if not csv_file.exists():
        console.print(f"[red]File not found:[/red] {csv_file}")
        raise typer.Exit(1)

    feature_list = [f.strip() for f in features.split(",")]
    store, registry = _get_store_and_registry(db_path)
    pipeline = IngestionPipeline(store, registry)

    console.print(f"Ingesting [cyan]{csv_file}[/cyan] → group=[bold]{group}[/bold]...")
    with console.status("Running ingestion pipeline..."):
        result = pipeline.ingest_csv(
            file_path=csv_file,
            feature_group=group,
            feature_names=feature_list,
            entity_id_col=entity_col,
            timestamp_col=timestamp_col,
        )

    store.close()
    console.print(
        Panel(
            f"[green]Rows written:[/green] {result.rows_written}\n"
            f"[yellow]Rows skipped:[/yellow] {result.rows_skipped}\n"
            f"[blue]Duration:[/blue] {result.duration_ms:.1f} ms\n"
            f"[blue]Throughput:[/blue] {result.throughput_rps:.0f} rows/s",
            title="[bold]Ingestion Complete[/bold]",
        )
    )


@app.command()
def get(
    entity_id: str = typer.Argument(..., help="Entity ID to look up"),
    feature_names: str = typer.Argument(
        ..., help="Comma-separated fully-qualified feature names"
    ),
    as_of: Optional[str] = typer.Option(
        None, "--as-of", help="Point-in-time (ISO 8601)"
    ),
    db_path: str = typer.Option(":memory:", "--db", help="DuckDB database path"),
) -> None:
    """Get current feature values for an entity.

    Feature names must be fully qualified as 'group.feature_name'.

    Example:
        featurestore get user_42 user_profile.age,user_profile.country
    """
    store, _ = _get_store_and_registry(db_path)

    feat_list = [f.strip() for f in feature_names.split(",")]
    as_of_dt: Optional[datetime] = None
    if as_of:
        as_of_dt = datetime.fromisoformat(as_of)

    features = store.get_features(
        entity_id=entity_id,
        feature_names=feat_list,
        as_of=as_of_dt,
    )
    store.close()

    if not features:
        console.print(f"[yellow]No features found for entity:[/yellow] {entity_id}")
        raise typer.Exit(0)

    table = Table(title=f"Features for [cyan]{entity_id}[/cyan]")
    table.add_column("Feature", style="green")
    table.add_column("Value", style="white")
    for name, value in sorted(features.items()):
        table.add_row(name, str(value))
    console.print(table)


@app.command()
def history(
    entity_id: str = typer.Argument(..., help="Entity ID"),
    group: str = typer.Option(..., "--group", "-g", help="Feature group"),
    feature: str = typer.Option(..., "--feature", "-f", help="Feature name"),
    limit: int = typer.Option(20, "--limit", "-n", help="Max records to show"),
    db_path: str = typer.Option(":memory:", "--db", help="DuckDB database path"),
) -> None:
    """Show historical values for a feature/entity pair."""
    store, _ = _get_store_and_registry(db_path)
    records = store.get_feature_history(
        entity_id=entity_id,
        feature_name=feature,
        feature_group=group,
        limit=limit,
    )
    store.close()

    if not records:
        console.print(
            f"[yellow]No history found for[/yellow] {group}.{feature} / {entity_id}"
        )
        raise typer.Exit(0)

    table = Table(
        title=f"History: [cyan]{group}.{feature}[/cyan] / [bold]{entity_id}[/bold]"
    )
    table.add_column("Timestamp", style="blue")
    table.add_column("Value", style="white")
    for rec in records:
        ts = rec.get("event_timestamp", "")
        val = rec.get("value", "")
        table.add_row(str(ts), str(val))
    console.print(table)


@app.command()
def drift(
    group: str = typer.Option(..., "--group", "-g", help="Feature group to analyze"),
    feature_names: str = typer.Option(
        ..., "--features", "-f", help="Comma-separated feature names"
    ),
    reference_days: int = typer.Option(
        30, "--ref-days", help="Reference window in days"
    ),
    current_days: int = typer.Option(7, "--cur-days", help="Current window in days"),
    db_path: str = typer.Option(":memory:", "--db", help="DuckDB database path"),
) -> None:
    """Run drift detection on a feature group and display a report."""
    from featurestore.models.drift import DriftSeverity
    from featurestore.services.drift_detector import DriftDetector

    store, _ = _get_store_and_registry(db_path)
    feat_list = [f.strip() for f in feature_names.split(",")]
    detector = DriftDetector(store)

    console.print(f"Running drift detection for [cyan]{group}[/cyan]...")
    with console.status("Analyzing distributions..."):
        report = detector.detect_group_drift(
            feature_group=group,
            feature_names=feat_list,
            reference_days=reference_days,
            current_days=current_days,
        )
    store.close()

    severity_colors = {
        DriftSeverity.NONE: "green",
        DriftSeverity.LOW: "yellow",
        DriftSeverity.MEDIUM: "orange3",
        DriftSeverity.HIGH: "red",
    }

    table = Table(title=f"Drift Report: [cyan]{group}[/cyan]")
    table.add_column("Feature", style="bold")
    table.add_column("Severity")
    table.add_column("PSI")
    table.add_column("KS p-value")
    table.add_column("JS Div")

    from featurestore.models.drift import DriftMethod

    for result in report.results:
        color = severity_colors.get(result.overall_severity, "white")
        psi_score = result.get_score(DriftMethod.PSI)
        ks_score = result.get_score(DriftMethod.KS_TEST)
        js_score = result.get_score(DriftMethod.JS_DIVERGENCE)
        table.add_row(
            result.feature_name,
            f"[{color}]{result.overall_severity.value}[/{color}]",
            f"{psi_score.score:.4f}" if psi_score else "N/A",
            f"{ks_score.p_value:.4f}" if ks_score else "N/A",
            f"{js_score.score:.4f}" if js_score else "N/A",
        )

    console.print(table)
    console.print(
        f"\nDrift rate: [bold]{report.drift_rate:.1%}[/bold] | "
        f"Health: [bold]{report.overall_health}[/bold] | "
        f"{report.drifted_features}/{report.total_features_checked} features drifted"
    )


@app.command()
def stats(
    db_path: str = typer.Option(":memory:", "--db", help="DuckDB database path"),
) -> None:
    """Show store and registry statistics."""
    store, registry = _get_store_and_registry(db_path)
    reg_stats = registry.get_registry_stats()
    total_rows = store.count_features()
    store.close()

    console.print(
        Panel(
            f"[bold]Registry[/bold]\n"
            f"  Total groups:    {reg_stats['total_groups']}\n"
            f"  Total features:  {reg_stats['total_features']}\n"
            f"  Active features: {reg_stats['active_features']}\n"
            f"  Dtype breakdown: {reg_stats['dtype_distribution']}\n\n"
            f"[bold]Store[/bold]\n"
            f"  Total rows: {total_rows:,}",
            title="[bold]Feature Store Statistics[/bold]",
        )
    )


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    db_path: str = typer.Option(":memory:", "--db", help="DuckDB database path"),
    reload: bool = typer.Option(
        False, "--reload", help="Enable auto-reload (development)"
    ),
) -> None:
    """Start the FastAPI feature serving API."""
    import os

    import uvicorn

    os.environ["FEATURE_STORE_DB_PATH"] = db_path
    console.print(
        Panel(
            f"[bold green]Starting Feature Store API[/bold green]\n"
            f"Host:    [cyan]{host}:{port}[/cyan]\n"
            f"DB:      [cyan]{db_path}[/cyan]\n"
            f"Docs:    [link=http://{host}:{port}/docs]http://{host}:{port}/docs[/link]",
            title="[bold]Feature Store[/bold]",
        )
    )
    uvicorn.run(
        "featurestore.api.routes:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
    )


if __name__ == "__main__":
    app()
