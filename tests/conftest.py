"""Shared pytest fixtures for the feature store test suite.

All fixtures use in-memory DuckDB databases so tests are:
- Isolated: each test gets a fresh store
- Fast: no disk I/O
- Repeatable: no shared state between tests
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Generator

import pandas as pd
import pytest

from featurestore.core.registry import FeatureRegistry
from featurestore.core.retrieval import PointInTimeRetriever
from featurestore.core.store import FeatureStore
from featurestore.models.feature import (
    FeatureDefinition,
    FeatureDtype,
    FeatureGroup,
    FeatureValue,
)
from featurestore.services.drift_detector import DriftDetector
from featurestore.services.ingestion import IngestionPipeline
from featurestore.services.serving import FeatureServingService

# ---------------------------------------------------------------------------
# Core fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> Generator[FeatureStore, None, None]:
    """Fresh in-memory FeatureStore for each test."""
    s = FeatureStore(db_path=":memory:")
    yield s
    s.close()


@pytest.fixture
def registry(store: FeatureStore) -> FeatureRegistry:
    """FeatureRegistry backed by the in-memory store."""
    return FeatureRegistry(store)


@pytest.fixture
def retriever(store: FeatureStore) -> PointInTimeRetriever:
    """PointInTimeRetriever backed by the in-memory store."""
    return PointInTimeRetriever(store)


@pytest.fixture
def drift_detector(store: FeatureStore) -> DriftDetector:
    """DriftDetector with default thresholds backed by in-memory store."""
    return DriftDetector(store)


@pytest.fixture
def ingestion_pipeline(
    store: FeatureStore, registry: FeatureRegistry
) -> IngestionPipeline:
    """IngestionPipeline backed by the in-memory store."""
    return IngestionPipeline(store, registry, batch_size=100)


@pytest.fixture
def serving_service(
    store: FeatureStore, registry: FeatureRegistry
) -> FeatureServingService:
    """FeatureServingService backed by the in-memory store."""
    return FeatureServingService(store, registry, max_batch_size=100)


# ---------------------------------------------------------------------------
# Feature group / definition fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def user_feature_group() -> FeatureGroup:
    """Sample user profile feature group with 4 features."""
    return FeatureGroup(
        name="user_profile",
        description="User demographic and behavioral features",
        entity_key="user_id",
        owner="data-team",
        tags=["user", "profile", "demographic"],
        features=[
            FeatureDefinition(
                name="age",
                group="user_profile",
                dtype=FeatureDtype.FLOAT,
                description="User age in years",
            ),
            FeatureDefinition(
                name="spend_30d",
                group="user_profile",
                dtype=FeatureDtype.FLOAT,
                description="Total spend in last 30 days USD",
            ),
            FeatureDefinition(
                name="country",
                group="user_profile",
                dtype=FeatureDtype.STRING,
                description="ISO 3166-1 alpha-2 country code",
            ),
            FeatureDefinition(
                name="is_premium",
                group="user_profile",
                dtype=FeatureDtype.BOOLEAN,
                description="Whether the user has a premium subscription",
            ),
        ],
    )


@pytest.fixture
def transaction_feature_group() -> FeatureGroup:
    """Sample transaction statistics feature group."""
    return FeatureGroup(
        name="transaction_stats",
        description="Rolling transaction statistics per user",
        entity_key="user_id",
        owner="ml-team",
        tags=["transaction", "stats"],
        features=[
            FeatureDefinition(
                name="tx_count_7d",
                group="transaction_stats",
                dtype=FeatureDtype.INTEGER,
                description="Transaction count in last 7 days",
            ),
            FeatureDefinition(
                name="avg_tx_amount",
                group="transaction_stats",
                dtype=FeatureDtype.FLOAT,
                description="Average transaction amount",
            ),
            FeatureDefinition(
                name="max_tx_amount",
                group="transaction_stats",
                dtype=FeatureDtype.FLOAT,
                description="Maximum transaction amount",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Data fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def now() -> datetime:
    """Fixed reference timestamp for time-travel tests."""
    return datetime(2024, 6, 15, 12, 0, 0)


@pytest.fixture
def sample_feature_values(now: datetime) -> list[FeatureValue]:
    """10 sample feature values across 3 users, 2 features, 2 timestamps."""
    values = []
    users = ["user_1", "user_2", "user_3"]
    timestamps = [now - timedelta(days=5), now - timedelta(days=1)]

    for user in users:
        for i, ts in enumerate(timestamps):
            values.append(
                FeatureValue(
                    entity_id=user,
                    feature_name="age",
                    feature_group="user_profile",
                    value=25.0 + i * 3.0,
                    dtype=FeatureDtype.FLOAT,
                    event_timestamp=ts,
                )
            )
            values.append(
                FeatureValue(
                    entity_id=user,
                    feature_name="spend_30d",
                    feature_group="user_profile",
                    value=100.0 * (i + 1),
                    dtype=FeatureDtype.FLOAT,
                    event_timestamp=ts,
                )
            )
    return values


@pytest.fixture
def populated_store(
    store: FeatureStore,
    user_feature_group: FeatureGroup,
    sample_feature_values: list[FeatureValue],
    registry: FeatureRegistry,
) -> FeatureStore:
    """Store pre-populated with a registered group and sample feature values."""
    registry.register_group(user_feature_group)
    store.write_features_batch(sample_feature_values)
    return store


@pytest.fixture
def sample_dataframe(now: datetime) -> pd.DataFrame:
    """Sample DataFrame suitable for ingestion pipeline testing."""
    import numpy as np

    rng = np.random.default_rng(42)
    n = 50
    users = [f"user_{i}" for i in range(n)]
    timestamps = [now - timedelta(hours=int(rng.integers(1, 168))) for _ in range(n)]

    return pd.DataFrame(
        {
            "entity_id": users,
            "event_timestamp": timestamps,
            "age": rng.uniform(18, 80, n).round(1),
            "spend_30d": rng.exponential(200, n).round(2),
            "country": rng.choice(["US", "GB", "DE", "FR", "JP"], n),
        }
    )


@pytest.fixture
def drift_dataframe(now: datetime) -> tuple[list[float], list[float]]:
    """Reference and current distributions for drift testing.

    Reference: Normal(50, 10) — stable
    Current:   Normal(65, 15) — shifted (should trigger drift)
    """
    import numpy as np

    rng = np.random.default_rng(seed=0)
    reference = rng.normal(loc=50, scale=10, size=500).tolist()
    current = rng.normal(loc=65, scale=15, size=200).tolist()
    return reference, current
