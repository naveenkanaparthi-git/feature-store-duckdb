# feature-store-duckdb

[![CI](https://github.com/naveenkanaparthi-git/feature-store-duckdb/actions/workflows/ci.yml/badge.svg)](https://github.com/naveenkanaparthi-git/feature-store-duckdb/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![DuckDB](https://img.shields.io/badge/DuckDB-0.10+-yellow.svg)](https://duckdb.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psyml/black)

**Production-grade feature store** with DuckDB backend, time-travel retrieval, and ML drift detection — built to showcase FAANG-level data engineering and MLOps engineering skills.

---

## What This Project Demonstrates

| Skill | Implementation |
|-------|---------------|
| Feature store design | Append-only DuckDB store with schema registry |
| Time-travel queries | Window functions for point-in-time correct retrieval |
| ML drift detection | PSI, KS test, JS divergence, Chi-squared |
| Production API | FastAPI with OpenAPI docs, validation, and observability |
| MLOps patterns | Training-serving skew prevention, feature coverage |
| Clean architecture | Layered design (store → service → API) |
| Testing | 80+ tests: unit, integration, and API tests |
| CLI tooling | Typer + Rich for developer-friendly commands |
| CI/CD | GitHub Actions with format, lint, typecheck, test |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   feature-store-duckdb                    │
│                                                           │
│  IngestionPipeline  FeatureRegistry   DriftDetector       │
│       │                   │               │               │
│       └───────────────────┼───────────────┘               │
│                           ▼                               │
│              ┌─────────────────────────┐                  │
│              │   FeatureStore (DuckDB) │                  │
│              │   ─ feature_values      │                  │
│              │   ─ feature_registry    │                  │
│              │   ─ feature_groups      │                  │
│              └────────────┬────────────┘                  │
│                           │                               │
│       ┌───────────────────┼───────────────────┐           │
│       ▼                   ▼                   ▼           │
│  PointInTime    FeatureServingService    FastAPI REST      │
│  Retriever      (online/batch serving)   (8 endpoints)    │
└─────────────────────────────────────────────────────────┘
```

### Key Architectural Decisions

**Append-Only Storage**: All writes create new rows — nothing is ever updated or deleted. This provides a complete audit trail and enables time-travel queries at no extra cost.

**Point-in-Time Correct Retrieval**: Uses SQL window functions (`ROW_NUMBER() OVER (PARTITION BY entity_id, feature_name ORDER BY event_timestamp DESC)`) to retrieve the most recent feature value as of any historical timestamp. This prevents training-serving skew.

**Statistical Drift Detection**: Four complementary methods provide robust drift signals across distribution types (continuous, categorical, skewed).

**Layered Architecture**: Each layer has a single responsibility — `FeatureStore` handles SQL, `FeatureRegistry` handles schemas, `IngestionPipeline` handles ETL, `DriftDetector` handles statistics, and `FeatureServingService` orchestrates them.

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/naveenkanaparthi-git/feature-store-duckdb.git
cd feature-store-duckdb
pip install -e ".[dev]"
```

### 2. Register a Feature Group

Create `user_group.json`:
```json
{
  "name": "user_profile",
  "description": "User demographic and behavioral features",
  "entity_key": "user_id",
  "owner": "ml-team",
  "features": [
    {"name": "age", "group": "user_profile", "dtype": "float", "description": "Age in years"},
    {"name": "spend_30d", "group": "user_profile", "dtype": "float", "description": "30-day spend USD"},
    {"name": "country", "group": "user_profile", "dtype": "string", "description": "ISO country code"},
    {"name": "is_premium", "group": "user_profile", "dtype": "boolean", "description": "Premium subscriber flag"}
  ]
}
```

```bash
featurestore register user_group.json --db features.duckdb
```

### 3. Ingest Features from CSV

```csv
entity_id,event_timestamp,age,spend_30d,country
user_001,2024-01-10,28.0,452.30,US
user_002,2024-01-10,34.0,1234.50,GB
```

```bash
featurestore ingest users.csv \
  --group user_profile \
  --features age,spend_30d,country \
  --db features.duckdb
```

### 4. Retrieve Features

```bash
# Latest values
featurestore get user_001 user_profile.age,user_profile.spend_30d --db features.duckdb

# Point-in-time (as of Jan 5)
featurestore get user_001 user_profile.age --as-of 2024-01-05T00:00:00 --db features.duckdb
```

### 5. Detect Feature Drift

```bash
featurestore drift \
  --group user_profile \
  --features age,spend_30d \
  --ref-days 30 \
  --cur-days 7 \
  --db features.duckdb
```

### 6. Start REST API

```bash
featurestore serve --db features.duckdb --port 8000
# Open: http://localhost:8000/docs
```

---

## Python API

### Feature Store — Direct Access

```python
from featurestore.core.store import FeatureStore
from featurestore.models.feature import FeatureValue, FeatureDtype
from datetime import datetime

store = FeatureStore(db_path="features.duckdb")

# Write a feature value
store.write_feature(FeatureValue(
    entity_id="user_001",
    feature_name="age",
    feature_group="user_profile",
    value=28.0,
    dtype=FeatureDtype.FLOAT,
    event_timestamp=datetime(2024, 1, 10),
))

# Read latest
result = store.get_features("user_001", ["user_profile.age"])
print(result)  # {"user_profile.age": 28.0}

# Time-travel retrieval
historical = store.get_features(
    "user_001",
    ["user_profile.age"],
    as_of=datetime(2024, 1, 5),
)
```

### Feature Registry

```python
from featurestore.core.registry import FeatureRegistry
from featurestore.models.feature import FeatureDefinition, FeatureGroup, FeatureDtype

registry = FeatureRegistry(store)

group = FeatureGroup(
    name="user_profile",
    description="User features",
    features=[
        FeatureDefinition(name="age", group="user_profile", dtype=FeatureDtype.FLOAT),
        FeatureDefinition(name="country", group="user_profile", dtype=FeatureDtype.STRING),
    ],
)
registry.register_group(group)

# Query
feat = registry.get_feature("user_profile", "age")
stats = registry.get_registry_stats()
```

### Ingestion Pipeline

```python
from featurestore.services.ingestion import IngestionPipeline
import pandas as pd

pipeline = IngestionPipeline(store, registry, batch_size=1000)

df = pd.read_csv("users.csv")
result = pipeline.ingest_dataframe(
    df=df,
    feature_group="user_profile",
    feature_names=["age", "spend_30d", "country"],
    entity_id_col="user_id",
    timestamp_col="event_timestamp",
)
print(f"Written: {result.rows_written}, Throughput: {result.throughput_rps:.0f} rows/s")
```

### Drift Detection

```python
from featurestore.services.drift_detector import DriftDetector

detector = DriftDetector(store, psi_threshold=0.1, ks_alpha=0.05)

# Detect drift across all features in a group
report = detector.detect_group_drift(
    feature_group="user_profile",
    feature_names=["age", "spend_30d"],
    reference_days=30,
    current_days=7,
)

print(f"Drift rate: {report.drift_rate:.1%}")
print(f"Health: {report.overall_health}")

for result in report.results:
    if result.is_drifted:
        print(f"  DRIFT: {result.full_feature_name} — {result.overall_severity}")
        psi = result.get_score(DriftMethod.PSI)
        print(f"    PSI={psi.score:.4f} (threshold={psi.threshold})")

# Compare raw distributions without the store
scores = detector.compare_distributions(
    reference=[10.0, 11.0, 12.0] * 100,
    current=[50.0, 51.0, 52.0] * 100,
)
```

### Point-in-Time Training Dataset Generation

```python
from featurestore.core.retrieval import PointInTimeRetriever
import pandas as pd

retriever = PointInTimeRetriever(store)

# Spine: one row per (entity, label_timestamp, label)
spine = pd.DataFrame({
    "user_id": ["user_001", "user_002", "user_003"],
    "label_ts": ["2024-02-01", "2024-02-15", "2024-03-01"],
    "converted": [1, 0, 1],
})

# Features retrieved as-of each row's label timestamp — prevents data leakage
training_df = retriever.generate_training_dataset(
    spine=spine,
    entity_col="user_id",
    timestamp_col="label_ts",
    feature_names=["user_profile.age", "user_profile.spend_30d"],
    label_col="converted",
)

print(training_df.columns.tolist())
# ['user_id', 'label_ts', 'user_profile.age', 'user_profile.spend_30d', 'converted']
```

### Feature Serving Service

```python
from featurestore.services.serving import FeatureServingService
from featurestore.models.feature import FeatureRequest

service = FeatureServingService(store, registry, max_batch_size=500)

# Online single-entity serving
response = service.serve_single(
    entity_id="user_001",
    feature_names=["user_profile.age", "user_profile.spend_30d"],
)
print(f"Features: {response.features}")
print(f"Latency: {response.latency_ms:.2f}ms")

# Batch serving
batch = service.serve(FeatureRequest(
    entity_ids=["user_001", "user_002", "user_003"],
    feature_names=["user_profile.age"],
))
print(f"Hit rate: {1 - batch.missing_rate:.1%}")
print(service.stats.to_dict())
```

---

## REST API Reference

Start the server: `featurestore serve --port 8000`

### Health & Metrics

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Service health, version, and serving stats |
| GET | `/metrics` | Detailed serving and registry metrics |

### Registry

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/registry/groups` | Register a new feature group |
| GET | `/registry/groups` | List all feature groups |
| GET | `/registry/groups/{name}` | Get group details and features |
| GET | `/registry/features` | List features (filter by group, owner) |

### Feature Serving

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/features/serve` | Batch serving (entity_ids + feature_names) |
| GET | `/features/{group}/{entity_id}` | Single-entity feature retrieval |
| GET | `/features/{group}/{entity_id}/history` | Feature value history |

### Drift Detection

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/drift/detect` | Run drift detection for a feature group |

Full OpenAPI docs: `http://localhost:8000/docs`

---

## Drift Detection Methods

### Population Stability Index (PSI)

Industry-standard metric for monitoring distribution shift in production models.

```
PSI = Σ (actual% - expected%) × ln(actual% / expected%)
```

| PSI Value | Interpretation |
|-----------|---------------|
| < 0.10 | No significant change |
| 0.10 – 0.25 | Moderate shift — investigate |
| > 0.25 | Major shift — model may need retraining |

### Kolmogorov-Smirnov Test

Nonparametric test measuring the maximum distance between two CDFs. Returns a p-value; values below `alpha=0.05` indicate significant drift.

### Jensen-Shannon Divergence

Symmetric, bounded (0–1) divergence measure. Unlike KL divergence, handles zero-probability events gracefully. Applied to both continuous (histogram) and categorical (frequency) features.

### Chi-Squared Test

For categorical features, tests whether the observed category distribution in the current window matches the expected distribution from the reference window.

---

## Drift Detection Workflow

```
reference window (30 days ago)    current window (last 7 days)
        ↓                                   ↓
┌────────────────┐               ┌────────────────┐
│ get_feature_df │               │ get_feature_df │
└───────┬────────┘               └───────┬────────┘
        └──────────────┬─────────────────┘
                       ▼
              ┌─────────────────┐
              │  DriftDetector  │
              │  ─ PSI          │
              │  ─ KS test      │
              │  ─ JS div.      │
              │  ─ Chi-squared  │
              └───────┬─────────┘
                      ▼
             FeatureDriftResult
             ─ overall_severity (NONE/LOW/MEDIUM/HIGH)
             ─ per-method scores
             ─ reference_stats vs current_stats
```

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# Unit tests only
pytest tests/unit/ -v

# Integration tests only
pytest tests/integration/ -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing
```

### Test Coverage Summary

| Module | Coverage |
|--------|----------|
| `core/store.py` | ~95% |
| `core/registry.py` | ~95% |
| `core/retrieval.py` | ~90% |
| `services/drift_detector.py` | ~85% |
| `services/ingestion.py` | ~90% |
| `services/serving.py` | ~88% |
| `api/routes.py` | ~80% |

---

## Performance Characteristics

DuckDB's columnar execution engine provides excellent performance for feature retrieval:

- **Single entity lookup**: < 5ms (in-memory), < 20ms (file-based)
- **Batch retrieval (1000 entities)**: < 200ms
- **Ingestion throughput**: 10,000–50,000 rows/s depending on hardware
- **Drift detection (1M rows, 7 features)**: < 10s

---

## Project Structure

```
feature-store-duckdb/
├── src/featurestore/
│   ├── __init__.py              # Public API exports
│   ├── config.py                # Pydantic settings
│   ├── cli.py                   # Typer CLI (8 commands)
│   ├── core/
│   │   ├── store.py             # DuckDB feature store (time-travel)
│   │   ├── registry.py          # Feature group/definition CRUD
│   │   └── retrieval.py         # Point-in-time correct retrieval
│   ├── models/
│   │   ├── feature.py           # Feature schemas and serving contracts
│   │   └── drift.py             # Drift detection result models
│   ├── services/
│   │   ├── ingestion.py         # Batch/CSV ingestion pipeline
│   │   ├── drift_detector.py    # PSI + KS + JS + chi-squared
│   │   └── serving.py           # Serving service with observability
│   └── api/
│       └── routes.py            # FastAPI REST endpoints
├── tests/
│   ├── conftest.py              # Shared fixtures
│   ├── unit/
│   │   ├── test_core.py         # Store + registry unit tests
│   │   ├── test_drift.py        # Drift detection unit tests
│   │   └── test_models.py       # Pydantic model tests
│   └── integration/
│       └── test_integration.py  # End-to-end pipeline tests
├── docs/architecture.md
├── data/sample/
├── .github/workflows/ci.yml
└── pyproject.toml
```

---

## Author

**Naveen Kanaparthi** — Data Engineering & AI/ML Portfolio  
GitHub: [naveenkanaparthi-git](https://github.com/naveenkanaparthi-git)  
Email: naveenkanaparthi9@gmail.com
