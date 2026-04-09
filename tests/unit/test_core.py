"""Unit tests for core FeatureStore and FeatureRegistry."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from featurestore.core.registry import FeatureRegistry
from featurestore.core.store import FeatureStore
from featurestore.models.feature import (
    FeatureDefinition,
    FeatureDtype,
    FeatureGroup,
    FeatureValue,
)


class TestFeatureStore:
    """Tests for DuckDB-backed FeatureStore."""

    def test_store_initializes(self, store: FeatureStore) -> None:
        """Store should initialize without errors."""
        assert store is not None
        assert store.db_path == ":memory:"

    def test_write_and_read_float_feature(self, store: FeatureStore) -> None:
        """Write a float feature and read it back."""
        fv = FeatureValue(
            entity_id="user_1",
            feature_name="age",
            feature_group="user_profile",
            value=28.5,
            dtype=FeatureDtype.FLOAT,
            event_timestamp=datetime(2024, 1, 1),
        )
        store.write_feature(fv)
        result = store.get_features("user_1", ["user_profile.age"])
        assert "user_profile.age" in result
        assert abs(result["user_profile.age"] - 28.5) < 1e-9

    def test_write_and_read_integer_feature(self, store: FeatureStore) -> None:
        """Write an integer feature and read it back."""
        fv = FeatureValue(
            entity_id="entity_a",
            feature_name="tx_count",
            feature_group="transactions",
            value=42,
            dtype=FeatureDtype.INTEGER,
            event_timestamp=datetime(2024, 1, 1),
        )
        store.write_feature(fv)
        result = store.get_features("entity_a", ["transactions.tx_count"])
        assert result["transactions.tx_count"] == 42

    def test_write_and_read_string_feature(self, store: FeatureStore) -> None:
        """Write a string feature and read it back."""
        fv = FeatureValue(
            entity_id="user_x",
            feature_name="country",
            feature_group="user_profile",
            value="US",
            dtype=FeatureDtype.STRING,
            event_timestamp=datetime(2024, 1, 1),
        )
        store.write_feature(fv)
        result = store.get_features("user_x", ["user_profile.country"])
        assert result["user_profile.country"] == "US"

    def test_write_and_read_boolean_feature(self, store: FeatureStore) -> None:
        """Write a boolean feature and read it back."""
        fv = FeatureValue(
            entity_id="user_b",
            feature_name="is_premium",
            feature_group="user_profile",
            value=True,
            dtype=FeatureDtype.BOOLEAN,
            event_timestamp=datetime(2024, 1, 1),
        )
        store.write_feature(fv)
        result = store.get_features("user_b", ["user_profile.is_premium"])
        assert result["user_profile.is_premium"] is True

    def test_write_and_read_json_feature(self, store: FeatureStore) -> None:
        """Write a JSON feature and read it back."""
        payload = {"scores": [1, 2, 3], "label": "A"}
        fv = FeatureValue(
            entity_id="item_1",
            feature_name="metadata",
            feature_group="items",
            value=payload,
            dtype=FeatureDtype.JSON,
            event_timestamp=datetime(2024, 1, 1),
        )
        store.write_feature(fv)
        result = store.get_features("item_1", ["items.metadata"])
        assert result["items.metadata"] == payload

    def test_time_travel_returns_latest_before_cutoff(
        self, store: FeatureStore
    ) -> None:
        """Time-travel: as_of should return the latest value before the cutoff."""
        base = datetime(2024, 1, 1)
        for i in range(5):
            store.write_feature(
                FeatureValue(
                    entity_id="user_1",
                    feature_name="score",
                    feature_group="ml",
                    value=float(i * 10),
                    dtype=FeatureDtype.FLOAT,
                    event_timestamp=base + timedelta(days=i),
                )
            )

        # As of day 2 — should return value from day 2 (20.0), not later
        result = store.get_features(
            "user_1", ["ml.score"], as_of=base + timedelta(days=2)
        )
        assert result["ml.score"] == 20.0

        # As of end — should return latest (40.0)
        result_latest = store.get_features("user_1", ["ml.score"])
        assert result_latest["ml.score"] == 40.0

    def test_missing_entity_returns_empty(self, store: FeatureStore) -> None:
        """Querying a non-existent entity should return empty dict."""
        result = store.get_features("ghost_user", ["user_profile.age"])
        assert result == {}

    def test_batch_write_and_read(
        self, store: FeatureStore, sample_feature_values: list[FeatureValue]
    ) -> None:
        """Batch write should persist all values."""
        count = store.write_features_batch(sample_feature_values)
        assert count == len(sample_feature_values)
        total = store.count_features()
        assert total == len(sample_feature_values)

    def test_batch_feature_retrieval(
        self, populated_store: FeatureStore, now: datetime
    ) -> None:
        """Batch retrieval should return features for all requested entities."""
        entity_ids = ["user_1", "user_2", "user_3"]
        results = populated_store.get_features_batch(
            entity_ids=entity_ids,
            feature_names=["user_profile.age", "user_profile.spend_30d"],
        )
        assert set(results.keys()) == set(entity_ids)
        for entity_id in entity_ids:
            assert "user_profile.age" in results[entity_id]
            assert "user_profile.spend_30d" in results[entity_id]

    def test_feature_history(self, store: FeatureStore) -> None:
        """History query should return multiple time-ordered records."""
        base = datetime(2024, 3, 1)
        for i in range(5):
            store.write_feature(
                FeatureValue(
                    entity_id="user_h",
                    feature_name="score",
                    feature_group="ml",
                    value=float(i),
                    dtype=FeatureDtype.FLOAT,
                    event_timestamp=base + timedelta(hours=i),
                )
            )

        history = store.get_feature_history("user_h", "score", "ml")
        assert len(history) == 5
        # Most recent first
        assert history[0]["value"] == 4.0
        assert history[-1]["value"] == 0.0

    def test_count_features_with_filter(self, populated_store: FeatureStore) -> None:
        """count_features should respect group and feature_name filters."""
        total = populated_store.count_features()
        assert total > 0

        age_count = populated_store.count_features(
            feature_group="user_profile", feature_name="age"
        )
        assert age_count > 0
        assert age_count < total

    def test_ingest_dataframe(self, store: FeatureStore, sample_dataframe) -> None:
        """ingest_dataframe should persist numeric and string columns."""
        count = store.ingest_dataframe(
            df=sample_dataframe,
            feature_group="user_profile",
            feature_names=["age", "spend_30d"],
        )
        assert count == len(sample_dataframe) * 2

    def test_get_feature_dataframe(self, populated_store: FeatureStore) -> None:
        """get_feature_dataframe should return a non-empty DataFrame."""
        df = populated_store.get_feature_dataframe(
            feature_group="user_profile",
            feature_names=["age"],
        )
        assert not df.empty
        assert "entity_id" in df.columns
        assert "value" in df.columns

    def test_fully_qualified_name_required(self, store: FeatureStore) -> None:
        """get_features should raise if feature names are not fully qualified."""
        with pytest.raises(ValueError, match="fully qualified"):
            store.get_features("user_1", ["age"])

    def test_null_value_roundtrip(self, store: FeatureStore) -> None:
        """Null feature values should be stored and retrieved as None."""
        store.write_feature(
            FeatureValue(
                entity_id="user_null",
                feature_name="score",
                feature_group="ml",
                value=None,
                dtype=FeatureDtype.FLOAT,
                event_timestamp=datetime(2024, 1, 1),
            )
        )
        result = store.get_features("user_null", ["ml.score"])
        assert result["ml.score"] is None

    def test_multiple_groups_in_batch_request(self, store: FeatureStore) -> None:
        """Batch retrieval should support features from multiple groups."""
        base_ts = datetime(2024, 1, 1)
        for group, name, val in [
            ("user_profile", "age", 30.0),
            ("transaction_stats", "tx_count", 5.0),
        ]:
            store.write_feature(
                FeatureValue(
                    entity_id="user_m",
                    feature_name=name,
                    feature_group=group,
                    value=val,
                    dtype=FeatureDtype.FLOAT,
                    event_timestamp=base_ts,
                )
            )

        result = store.get_features(
            "user_m",
            ["user_profile.age", "transaction_stats.tx_count"],
        )
        assert result["user_profile.age"] == 30.0
        assert result["transaction_stats.tx_count"] == 5.0


class TestFeatureRegistry:
    """Tests for the FeatureRegistry metadata layer."""

    def test_register_and_get_group(
        self, registry: FeatureRegistry, user_feature_group: FeatureGroup
    ) -> None:
        """Registered group should be retrievable by name."""
        registry.register_group(user_feature_group)
        group = registry.get_group("user_profile")
        assert group is not None
        assert group.name == "user_profile"
        assert len(group.features) == 4

    def test_register_group_is_idempotent(
        self, registry: FeatureRegistry, user_feature_group: FeatureGroup
    ) -> None:
        """Registering the same group twice should not raise errors."""
        registry.register_group(user_feature_group)
        registry.register_group(user_feature_group)
        groups = registry.list_groups()
        assert len(groups) == 1

    def test_get_nonexistent_group_returns_none(
        self, registry: FeatureRegistry
    ) -> None:
        """Querying an unregistered group should return None."""
        assert registry.get_group("does_not_exist") is None

    def test_list_groups_returns_all(
        self,
        registry: FeatureRegistry,
        user_feature_group: FeatureGroup,
        transaction_feature_group: FeatureGroup,
    ) -> None:
        """list_groups should return all registered groups."""
        registry.register_group(user_feature_group)
        registry.register_group(transaction_feature_group)
        groups = registry.list_groups()
        assert len(groups) == 2
        names = {g.name for g in groups}
        assert "user_profile" in names
        assert "transaction_stats" in names

    def test_deactivate_group(
        self, registry: FeatureRegistry, user_feature_group: FeatureGroup
    ) -> None:
        """Deactivated groups should not appear in list_groups(active_only=True)."""
        registry.register_group(user_feature_group)
        registry.deactivate_group("user_profile")
        active_groups = registry.list_groups(active_only=True)
        assert not any(g.name == "user_profile" for g in active_groups)

    def test_get_feature(
        self, registry: FeatureRegistry, user_feature_group: FeatureGroup
    ) -> None:
        """get_feature should return the correct feature definition."""
        registry.register_group(user_feature_group)
        feat = registry.get_feature("user_profile", "age")
        assert feat is not None
        assert feat.dtype == FeatureDtype.FLOAT

    def test_feature_exists(
        self, registry: FeatureRegistry, user_feature_group: FeatureGroup
    ) -> None:
        """feature_exists should return True for registered features."""
        registry.register_group(user_feature_group)
        assert registry.feature_exists("user_profile", "age") is True
        assert registry.feature_exists("user_profile", "nonexistent") is False

    def test_list_features_by_group(
        self,
        registry: FeatureRegistry,
        user_feature_group: FeatureGroup,
        transaction_feature_group: FeatureGroup,
    ) -> None:
        """list_features should filter by group correctly."""
        registry.register_group(user_feature_group)
        registry.register_group(transaction_feature_group)
        user_features = registry.list_features(group="user_profile")
        assert len(user_features) == 4
        assert all(f.group == "user_profile" for f in user_features)

    def test_registry_stats(
        self, registry: FeatureRegistry, user_feature_group: FeatureGroup
    ) -> None:
        """get_registry_stats should return correct counts."""
        registry.register_group(user_feature_group)
        stats = registry.get_registry_stats()
        assert stats["total_groups"] == 1
        assert stats["total_features"] == 4
        assert stats["active_features"] == 4

    def test_register_standalone_feature(self, registry: FeatureRegistry) -> None:
        """register_feature should work independently of register_group."""
        feat = FeatureDefinition(
            name="score",
            group="ml_output",
            dtype=FeatureDtype.FLOAT,
            description="ML model score",
        )
        registry.register_feature(feat)
        retrieved = registry.get_feature("ml_output", "score")
        assert retrieved is not None
        assert retrieved.description == "ML model score"
