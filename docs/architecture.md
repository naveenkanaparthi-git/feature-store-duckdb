# Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                       feature-store-duckdb                       │
│                                                                   │
│  ┌───────────────┐  ┌───────────────┐  ┌────────────────────┐   │
│  │  Ingestion    │  │   Feature     │  │  Drift Detector    │   │
│  │  Pipeline     │  │   Registry    │  │  PSI / KS / JS     │   │
│  └──────┬────────┘  └──────┬────────┘  └────────┬───────────┘   │
│         │                  │                     │                │
│         ▼                  ▼                     ▼                │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │              FeatureStore (DuckDB)                          │ │
│  │  feature_values table (append-only, timestamped rows)       │ │
│  │  feature_registry table (schemas and metadata)             │ │
│  │  feature_groups table (group definitions)                  │ │
│  └──────────────────────────────┬──────────────────────────────┘ │
│                                 │                                  │
│         ┌───────────────────────┼───────────────────────┐         │
│         ▼                       ▼                        ▼         │
│  ┌─────────────┐  ┌─────────────────────────┐  ┌──────────────┐  │
│  │PointInTime  │  │  FeatureServingService   │  │  FastAPI     │  │
│  │ Retriever   │  │  (online/batch serving)  │  │  REST API    │  │
│  └─────────────┘  └─────────────────────────┘  └──────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Key Design Decisions

### Append-Only Storage
All feature writes are immutable. The store never updates or deletes rows.
This enables time-travel queries and maintains a complete audit trail.

### Time-Travel with Window Functions
Point-in-time correct retrieval uses SQL window functions:
```sql
WITH ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (
               PARTITION BY entity_id, feature_name
               ORDER BY event_timestamp DESC
           ) AS rn
    FROM feature_values
    WHERE entity_id = ?
      AND feature_name IN (?)
      AND event_timestamp <= ?  -- the as_of cutoff
)
SELECT * FROM ranked WHERE rn = 1;
```

### Drift Detection Methods
| Method | Best For | Threshold |
|--------|----------|-----------|
| PSI | Binned distributions | < 0.1 stable, > 0.25 major |
| KS Test | Continuous univariate | p-value < 0.05 |
| JS Divergence | Any distribution | 0.1 (bounded 0–1) |
| Chi-Squared | Categorical features | p-value < 0.05 |

### Separation of Concerns
- `FeatureStore` — raw read/write SQL operations, no business logic
- `FeatureRegistry` — schema management and metadata
- `IngestionPipeline` — type coercion, validation, batching
- `DriftDetector` — statistical analysis only
- `FeatureServingService` — orchestration, validation, observability
- `PointInTimeRetriever` — time-travel logic for training data
