"""Feature serving service — coordinates online and batch feature retrieval.

Provides a high-level service layer on top of PointInTimeRetriever with
in-memory caching, request validation, and observability hooks.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from featurestore.core.registry import FeatureRegistry
from featurestore.core.retrieval import PointInTimeRetriever
from featurestore.core.store import FeatureStore
from featurestore.models.feature import (
    BatchFeatureResponse,
    FeatureRequest,
    FeatureResponse,
)

logger = logging.getLogger(__name__)


class ServingStats:
    """Lightweight counter for serving observability."""

    def __init__(self) -> None:
        """Initialize all counters to zero."""
        self.total_requests: int = 0
        self.total_entities_served: int = 0
        self.total_feature_hits: int = 0
        self.total_feature_misses: int = 0
        self.total_latency_ms: float = 0.0
        self._started_at: datetime = datetime.utcnow()

    @property
    def avg_latency_ms(self) -> float:
        """Average latency per request in milliseconds."""
        if self.total_requests == 0:
            return 0.0
        return self.total_latency_ms / self.total_requests

    @property
    def hit_rate(self) -> float:
        """Feature hit rate (fraction of (entity, feature) pairs with values)."""
        total = self.total_feature_hits + self.total_feature_misses
        if total == 0:
            return 1.0
        return self.total_feature_hits / total

    @property
    def uptime_seconds(self) -> float:
        """Seconds since the service was initialized."""
        return (datetime.utcnow() - self._started_at).total_seconds()

    def to_dict(self) -> dict[str, Any]:
        """Serialize stats to a plain dict."""
        return {
            "total_requests": self.total_requests,
            "total_entities_served": self.total_entities_served,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "hit_rate": round(self.hit_rate, 4),
            "uptime_seconds": round(self.uptime_seconds, 1),
        }


class FeatureServingService:
    """High-level feature serving service with validation and observability.

    Wraps PointInTimeRetriever to add:
    - Request validation against the feature registry
    - Configurable batch size limits
    - Serving statistics for monitoring
    - Training dataset generation API

    Example:
        service = FeatureServingService(store, registry)
        response = service.serve(FeatureRequest(
            entity_ids=["user_1", "user_2"],
            feature_names=["user_profile.age", "user_profile.spend_30d"],
        ))
        print(response.missing_rate)
    """

    def __init__(
        self,
        store: FeatureStore,
        registry: FeatureRegistry,
        max_batch_size: int = 1000,
    ) -> None:
        """Initialize the serving service.

        Args:
            store: FeatureStore for data access.
            registry: FeatureRegistry for feature validation.
            max_batch_size: Maximum number of entities per batch request.
        """
        self._store = store
        self._registry = registry
        self._retriever = PointInTimeRetriever(store)
        self._max_batch_size = max_batch_size
        self.stats = ServingStats()

    def serve(self, request: FeatureRequest) -> BatchFeatureResponse:
        """Serve a batch feature request with validation.

        Validates entity count against max_batch_size, logs unknown features,
        and delegates retrieval to PointInTimeRetriever.

        Args:
            request: Feature request with entity IDs, feature names, and optional as_of.

        Returns:
            BatchFeatureResponse with per-entity results and aggregate statistics.

        Raises:
            ValueError: If the batch size exceeds the configured maximum.
        """
        t0 = time.monotonic()

        if len(request.entity_ids) > self._max_batch_size:
            raise ValueError(
                f"Batch size {len(request.entity_ids)} exceeds maximum {self._max_batch_size}. "
                "Split into smaller batches."
            )

        self._warn_unknown_features(request.feature_names)

        response = self._retriever.serve_online(request)

        elapsed_ms = (time.monotonic() - t0) * 1000
        self._update_stats(response, elapsed_ms)

        logger.debug(
            "Served %d entities, %d features, %.1f ms, hit_rate=%.2f%%",
            response.total_entities,
            response.features_served,
            elapsed_ms,
            (1 - response.missing_rate) * 100,
        )
        return response

    def serve_single(
        self,
        entity_id: str,
        feature_names: list[str],
        as_of: Optional[datetime] = None,
    ) -> FeatureResponse:
        """Serve features for a single entity.

        Convenience wrapper for single-entity lookups (e.g., real-time inference).

        Args:
            entity_id: Entity to retrieve features for.
            feature_names: Fully-qualified feature names.
            as_of: Point-in-time cutoff. None = latest.

        Returns:
            FeatureResponse with feature values for the entity.
        """
        t0 = time.monotonic()
        features = self._store.get_features(
            entity_id=entity_id,
            feature_names=feature_names,
            as_of=as_of,
        )
        missing = [f for f in feature_names if f not in features]
        elapsed_ms = (time.monotonic() - t0) * 1000
        return FeatureResponse(
            entity_id=entity_id,
            features=features,
            as_of=as_of,
            missing_features=missing,
            latency_ms=elapsed_ms,
        )

    def generate_training_data(
        self,
        spine: pd.DataFrame,
        entity_col: str,
        timestamp_col: str,
        feature_names: list[str],
        label_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Generate a point-in-time correct training dataset.

        Delegates to PointInTimeRetriever.generate_training_dataset.

        Args:
            spine: DataFrame with entity IDs and label timestamps.
            entity_col: Column with entity IDs.
            timestamp_col: Column with label timestamps.
            feature_names: Fully-qualified feature names to retrieve.
            label_col: Optional label column to include in output.

        Returns:
            Training DataFrame with features and optional label column.
        """
        return self._retriever.generate_training_dataset(
            spine=spine,
            entity_col=entity_col,
            timestamp_col=timestamp_col,
            feature_names=feature_names,
            label_col=label_col,
        )

    def get_snapshot(
        self,
        entity_ids: list[str],
        feature_names: list[str],
        as_of: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Return a wide-format feature snapshot for batch scoring.

        Args:
            entity_ids: Entities to include in the snapshot.
            feature_names: Features to retrieve.
            as_of: Point-in-time cutoff.

        Returns:
            Wide-format DataFrame (entity_id as index, features as columns).
        """
        return self._retriever.get_feature_snapshot(
            entity_ids=entity_ids,
            feature_names=feature_names,
            as_of=as_of,
        )

    def compute_coverage(
        self,
        entity_ids: list[str],
        feature_names: list[str],
        as_of: Optional[datetime] = None,
    ) -> dict[str, float]:
        """Compute feature coverage rates across entities.

        Args:
            entity_ids: Entities to check.
            feature_names: Features to assess.
            as_of: Point-in-time cutoff.

        Returns:
            Dict mapping feature_name -> coverage_rate (0.0 to 1.0).
        """
        return self._retriever.compute_coverage(
            entity_ids=entity_ids,
            feature_names=feature_names,
            as_of=as_of,
        )

    def _warn_unknown_features(self, feature_names: list[str]) -> None:
        """Log a warning for feature names not found in the registry."""
        for full_name in feature_names:
            if "." not in full_name:
                logger.warning(
                    "Feature name '%s' is not fully qualified (group.name)", full_name
                )
                continue
            group, name = full_name.split(".", 1)
            if not self._registry.feature_exists(group, name):
                logger.warning(
                    "Feature '%s' is not registered in the registry", full_name
                )

    def _update_stats(self, response: BatchFeatureResponse, elapsed_ms: float) -> None:
        """Update serving statistics from a completed response."""
        self.stats.total_requests += 1
        self.stats.total_entities_served += response.total_entities
        self.stats.total_feature_hits += response.features_served
        self.stats.total_feature_misses += sum(
            len(r.missing_features) for r in response.responses
        )
        self.stats.total_latency_ms += elapsed_ms
