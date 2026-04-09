# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] — 2026-04-09

### Added
- DuckDB-backed feature store with append-only writes and schema tables
- Time-travel retrieval: point-in-time correct queries via `as_of` parameter
- Feature registry: CRUD for feature groups and definitions
- Drift detection: PSI, Kolmogorov-Smirnov, Jensen-Shannon divergence, Chi-squared
- FastAPI REST API with /features, /registry, /drift, and /health endpoints
- Typer CLI: register, ingest, get, history, drift, stats, serve commands
- IngestionPipeline: batch and CSV ingestion with type coercion
- FeatureServingService: online single-entity and batch serving
- PointInTimeRetriever: training dataset generation and batch snapshots
- ServingStats: request counters, hit rate, and latency tracking
- 80+ pytest tests covering unit and integration scenarios
- GitHub Actions CI with format, lint, typecheck, and test steps
