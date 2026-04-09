"""Point-in-time correct feature retrieval for training data generation.

The PointInTimeRetriever solves the training-serving skew problem by ensuring
that when generating training datasets, historical feature values are retrieved
as of the label timestamp — not as of the time the dataset is created.

This prevents data leakage: a model trained today on tomorrow's data would
perform unrealistically well in experiments but fail in production.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from featurestore.core.store import FeatureStore
from featurestore.models.feature import (
    BatchFeatureResponse,
    FeatureRequest,
    FeatureResponse,
)

logger = logging.getLogger(__name__)


class PointInTimeRetriever:
    """Generates point-in-time correct training datasets from the feature store.

    For each (entity_id, label_timestamp) pair in a spine DataFrame, this class
    retrieves the most recent feature values where event_timestamp <= label_timestamp.

    Example:
        spine = pd.DataFrame({
            "user_id": ["u1", "u2", "u3"],
            "timestamp": ["2024-01-10", "2024-01-15", "2024-01-20"],
            "label": [1, 0, 1],
        })

        retriever = PointInTimeRetriever(store)
        training_df = retriever.generate_training_dataset(
            spine=spine,
            entity_col="user_id",
            timestamp_col="timestamp",
            feature_names=["user_profile.age", "user_profile.spend_30d"],
        )
    """

    def __init__(self, store: FeatureStore) -> None:
        """Initialize the retriever with a backing FeatureStore.

        Args:
            store: The FeatureStore to retrieve features from.
        """
        self._store = store

    def serve_online(self, request: FeatureRequest) -> BatchFeatureResponse:
        """Serve features online for a batch of entities (low-latency path).

        Retrieves the latest features for each entity in the request. If as_of
        is specified, returns features as they were at that point in time.

        Args:
            request: Feature serving request specifying entities, features, and optional as_of.

        Returns:
            BatchFeatureResponse with per-entity feature values and serving statistics.
        """
        t0 = time.monotonic()
        logger.info(
            "Online serving: %d entities, %d features, as_of=%s",
            len(request.entity_ids),
            len(request.feature_names),
            request.as_of,
        )

        batch_results = self._store.get_features_batch(
            entity_ids=request.entity_ids,
            feature_names=request.feature_names,
            as_of=request.as_of,
        )

        responses: list[FeatureResponse] = []
        feature_set = set(request.feature_names)

        for entity_id in request.entity_ids:
            entity_features = batch_results.get(entity_id, {})
            missing = [f for f in feature_set if f not in entity_features]
            responses.append(
                FeatureResponse(
                    entity_id=entity_id,
                    features=entity_features,
                    as_of=request.as_of,
                    missing_features=missing,
                    latency_ms=(time.monotonic() - t0) * 1000,
                )
            )

        total_ms = (time.monotonic() - t0) * 1000
        logger.info("Online serving completed in %.2f ms", total_ms)
        return BatchFeatureResponse.from_responses(responses)

    def generate_training_dataset(
        self,
        spine: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        feature_names: list[str],
        label_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Generate a point-in-time correct training dataset.

        For each row in the spine DataFrame, fetches feature values as of the
        row's timestamp. This ensures the training data matches production serving
        behavior and prevents data leakage from future feature values.

        Args:
            spine: DataFrame with at minimum entity_col and timestamp_col.
            entity_col: Column containing entity identifiers.
            timestamp_col: Column containing the label/prediction timestamps.
            feature_names: Fully-qualified feature names to retrieve.
            label_col: Optional label column to include in the output.

        Returns:
            DataFrame with entity_col, timestamp_col, all feature columns,
            and optionally label_col. Null values indicate missing features.
        """
        t0 = time.monotonic()

        if entity_col not in spine.columns:
            raise ValueError(f"Entity column '{entity_col}' not found in spine")
        if timestamp_col not in spine.columns:
            raise ValueError(f"Timestamp column '{timestamp_col}' not found in spine")

        spine = spine.copy()
        spine[timestamp_col] = pd.to_datetime(spine[timestamp_col])

        logger.info(
            "Generating training dataset: %d rows, %d features",
            len(spine),
            len(feature_names),
        )

        all_rows: list[dict[str, Any]] = []

        for _, row in spine.iterrows():
            entity_id = str(row[entity_col])
            as_of = row[timestamp_col].to_pydatetime()

            features = self._store.get_features(
                entity_id=entity_id,
                feature_names=feature_names,
                as_of=as_of,
            )

            record: dict[str, Any] = {
                entity_col: entity_id,
                timestamp_col: as_of,
            }
            record.update(features)
            if label_col and label_col in row.index:
                record[label_col] = row[label_col]
            all_rows.append(record)

        elapsed_ms = (time.monotonic() - t0) * 1000
        logger.info(
            "Training dataset generated: %d rows in %.2f ms",
            len(all_rows),
            elapsed_ms,
        )

        if not all_rows:
            cols = [entity_col, timestamp_col] + feature_names
            if label_col:
                cols.append(label_col)
            return pd.DataFrame(columns=cols)

        df = pd.DataFrame(all_rows)
        # Ensure feature columns exist even if all values are missing
        for feat in feature_names:
            if feat not in df.columns:
                df[feat] = None

        return df

    def get_feature_snapshot(
        self,
        entity_ids: list[str],
        feature_names: list[str],
        as_of: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Return a wide-format DataFrame snapshot of features for a set of entities.

        One row per entity, one column per feature. Useful for batch scoring jobs.

        Args:
            entity_ids: List of entity IDs to include.
            feature_names: Fully-qualified feature names.
            as_of: Point-in-time cutoff. None = latest.

        Returns:
            Wide-format DataFrame with entity_id as index and features as columns.
        """
        batch_results = self._store.get_features_batch(
            entity_ids=entity_ids,
            feature_names=feature_names,
            as_of=as_of,
        )

        rows: list[dict[str, Any]] = []
        for entity_id, feat_vals in batch_results.items():
            row: dict[str, Any] = {"entity_id": entity_id}
            row.update(feat_vals)
            rows.append(row)

        if not rows:
            return pd.DataFrame(columns=["entity_id"] + feature_names)

        df = pd.DataFrame(rows).set_index("entity_id")
        for feat in feature_names:
            if feat not in df.columns:
                df[feat] = None
        return df[feature_names]

    def compute_coverage(
        self,
        entity_ids: list[str],
        feature_names: list[str],
        as_of: Optional[datetime] = None,
    ) -> dict[str, float]:
        """Compute the data coverage rate for each feature across entities.

        Args:
            entity_ids: List of entity IDs to check.
            feature_names: Fully-qualified feature names.
            as_of: Point-in-time cutoff.

        Returns:
            Dict mapping feature_name -> coverage_rate (0.0 to 1.0).
        """
        if not entity_ids or not feature_names:
            return {}

        batch_results = self._store.get_features_batch(
            entity_ids=entity_ids,
            feature_names=feature_names,
            as_of=as_of,
        )

        coverage: dict[str, int] = {f: 0 for f in feature_names}
        for feat_vals in batch_results.values():
            for feat_name, val in feat_vals.items():
                if feat_name in coverage and val is not None:
                    coverage[feat_name] += 1

        n = len(entity_ids)
        return {feat: count / n for feat, count in coverage.items()}
