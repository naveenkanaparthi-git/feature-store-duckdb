"""Feature ingestion pipeline for batch and incremental loading.

Supports ingestion from pandas DataFrames, CSV files, and Python dicts.
Applies validation against the registry, computes derived features, and
writes to the feature store in optimized batches.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from featurestore.core.registry import FeatureRegistry
from featurestore.core.store import FeatureStore
from featurestore.models.feature import FeatureDtype, FeatureValue

logger = logging.getLogger(__name__)


class IngestionResult:
    """Summary statistics for an ingestion run."""

    def __init__(
        self,
        rows_written: int,
        rows_skipped: int,
        duration_ms: float,
        feature_group: str,
    ) -> None:
        """Initialize ingestion result.

        Args:
            rows_written: Number of feature value rows successfully written.
            rows_skipped: Number of rows skipped due to validation failures.
            duration_ms: Total ingestion time in milliseconds.
            feature_group: Feature group that was ingested into.
        """
        self.rows_written = rows_written
        self.rows_skipped = rows_skipped
        self.duration_ms = duration_ms
        self.feature_group = feature_group
        self.timestamp = datetime.utcnow()

    @property
    def throughput_rps(self) -> float:
        """Rows written per second."""
        if self.duration_ms <= 0:
            return 0.0
        return self.rows_written / (self.duration_ms / 1000)

    def __repr__(self) -> str:
        return (
            f"IngestionResult(group={self.feature_group!r}, "
            f"written={self.rows_written}, skipped={self.rows_skipped}, "
            f"duration={self.duration_ms:.1f}ms, "
            f"throughput={self.throughput_rps:.0f} rows/s)"
        )


class IngestionPipeline:
    """High-throughput feature ingestion pipeline.

    Validates incoming data against the feature registry, coerces types,
    and writes to the feature store in configurable batch sizes for efficiency.

    Example:
        pipeline = IngestionPipeline(store, registry, batch_size=500)
        result = pipeline.ingest_dataframe(
            df=user_features_df,
            feature_group="user_profile",
            feature_names=["age", "spend_30d", "country"],
            entity_id_col="user_id",
            timestamp_col="as_of_date",
        )
        print(result)  # IngestionResult(group='user_profile', written=50000, ...)
    """

    def __init__(
        self,
        store: FeatureStore,
        registry: FeatureRegistry,
        batch_size: int = 1000,
        skip_validation: bool = False,
    ) -> None:
        """Initialize the ingestion pipeline.

        Args:
            store: Feature store to write to.
            registry: Feature registry for schema validation.
            batch_size: Number of FeatureValue rows per write batch.
            skip_validation: Skip registry validation (faster, use with care).
        """
        self._store = store
        self._registry = registry
        self._batch_size = batch_size
        self._skip_validation = skip_validation

    def ingest_dataframe(
        self,
        df: pd.DataFrame,
        feature_group: str,
        feature_names: list[str],
        entity_id_col: str = "entity_id",
        timestamp_col: str = "event_timestamp",
        dtype_overrides: Optional[dict[str, FeatureDtype]] = None,
    ) -> IngestionResult:
        """Ingest features from a pandas DataFrame.

        Each row in the DataFrame becomes one FeatureValue per feature column.
        The DataFrame is expected to have at minimum an entity ID column.
        If the timestamp column is missing, the current time is used for all rows.

        Args:
            df: Source DataFrame containing feature data.
            feature_group: Feature group to ingest into.
            feature_names: Columns in df to treat as features.
            entity_id_col: Column containing entity IDs.
            timestamp_col: Column containing event timestamps.
            dtype_overrides: Override auto-detected dtypes for specific features.

        Returns:
            IngestionResult with statistics about the ingestion run.
        """
        t0 = time.monotonic()

        if entity_id_col not in df.columns:
            raise ValueError(
                f"Entity ID column '{entity_id_col}' not found in DataFrame"
            )

        missing_cols = [c for c in feature_names if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Feature columns not found in DataFrame: {missing_cols}")

        # Resolve dtypes from registry or auto-detection
        dtype_map = self._resolve_dtypes(feature_group, feature_names, dtype_overrides)

        # Prepare default timestamp
        has_timestamp = timestamp_col in df.columns
        now = datetime.utcnow()

        rows_written = 0
        rows_skipped = 0
        batch: list[FeatureValue] = []

        for _, row in df.iterrows():
            entity_id = str(row[entity_id_col])

            event_ts: datetime
            if has_timestamp:
                raw_ts = row[timestamp_col]
                if isinstance(raw_ts, datetime):
                    event_ts = raw_ts
                else:
                    event_ts = pd.to_datetime(raw_ts).to_pydatetime()
            else:
                event_ts = now

            for feat_name in feature_names:
                raw_val = row[feat_name]
                dtype = dtype_map.get(feat_name, FeatureDtype.FLOAT)

                try:
                    value = self._coerce_value(raw_val, dtype)
                except (ValueError, TypeError) as exc:
                    logger.warning(
                        "Skipping %s.%s for entity %s: %s",
                        feature_group,
                        feat_name,
                        entity_id,
                        exc,
                    )
                    rows_skipped += 1
                    continue

                batch.append(
                    FeatureValue(
                        entity_id=entity_id,
                        feature_name=feat_name,
                        feature_group=feature_group,
                        value=value,
                        dtype=dtype,
                        event_timestamp=event_ts,
                        created_at=now,
                    )
                )

                if len(batch) >= self._batch_size:
                    self._store.write_features_batch(batch)
                    rows_written += len(batch)
                    batch = []

        if batch:
            self._store.write_features_batch(batch)
            rows_written += len(batch)

        duration_ms = (time.monotonic() - t0) * 1000
        result = IngestionResult(
            rows_written=rows_written,
            rows_skipped=rows_skipped,
            duration_ms=duration_ms,
            feature_group=feature_group,
        )
        logger.info("Ingestion complete: %s", result)
        return result

    def ingest_csv(
        self,
        file_path: str | Path,
        feature_group: str,
        feature_names: list[str],
        entity_id_col: str = "entity_id",
        timestamp_col: str = "event_timestamp",
        dtype_overrides: Optional[dict[str, FeatureDtype]] = None,
    ) -> IngestionResult:
        """Ingest features from a CSV file.

        Args:
            file_path: Path to the CSV file.
            feature_group: Feature group to ingest into.
            feature_names: Column names in the CSV to ingest as features.
            entity_id_col: Column containing entity IDs.
            timestamp_col: Column containing event timestamps.
            dtype_overrides: Override auto-detected dtypes.

        Returns:
            IngestionResult with ingestion statistics.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        df = pd.read_csv(path)
        logger.info(
            "Loaded CSV: %s (%d rows, %d columns)", path, len(df), len(df.columns)
        )
        return self.ingest_dataframe(
            df=df,
            feature_group=feature_group,
            feature_names=feature_names,
            entity_id_col=entity_id_col,
            timestamp_col=timestamp_col,
            dtype_overrides=dtype_overrides,
        )

    def ingest_records(
        self,
        records: list[dict[str, Any]],
        feature_group: str,
        feature_names: list[str],
        entity_id_col: str = "entity_id",
        timestamp_col: str = "event_timestamp",
    ) -> IngestionResult:
        """Ingest features from a list of Python dicts.

        Args:
            records: List of dicts, each representing one entity observation.
            feature_group: Feature group to ingest into.
            feature_names: Keys in each dict to treat as features.
            entity_id_col: Key containing the entity ID.
            timestamp_col: Key containing the event timestamp.

        Returns:
            IngestionResult with ingestion statistics.
        """
        df = pd.DataFrame(records)
        return self.ingest_dataframe(
            df=df,
            feature_group=feature_group,
            feature_names=feature_names,
            entity_id_col=entity_id_col,
            timestamp_col=timestamp_col,
        )

    def _resolve_dtypes(
        self,
        feature_group: str,
        feature_names: list[str],
        overrides: Optional[dict[str, FeatureDtype]],
    ) -> dict[str, FeatureDtype]:
        """Resolve the dtype for each feature from registry or overrides.

        Args:
            feature_group: Feature group name.
            feature_names: Feature names to resolve dtypes for.
            overrides: User-specified dtype overrides.

        Returns:
            Dict mapping feature_name -> FeatureDtype.
        """
        dtype_map: dict[str, FeatureDtype] = {}
        for feat_name in feature_names:
            if overrides and feat_name in overrides:
                dtype_map[feat_name] = overrides[feat_name]
            elif not self._skip_validation:
                feat_def = self._registry.get_feature(feature_group, feat_name)
                if feat_def:
                    dtype_map[feat_name] = feat_def.dtype
                else:
                    logger.warning(
                        "Feature '%s.%s' not in registry — defaulting to FLOAT",
                        feature_group,
                        feat_name,
                    )
                    dtype_map[feat_name] = FeatureDtype.FLOAT
            else:
                dtype_map[feat_name] = FeatureDtype.FLOAT
        return dtype_map

    @staticmethod
    def _coerce_value(value: Any, dtype: FeatureDtype) -> Any:
        """Coerce a raw value to the appropriate Python type.

        Args:
            value: Raw value from source data.
            dtype: Target feature dtype.

        Returns:
            Coerced value, or None for null/NaN inputs.

        Raises:
            ValueError: If the value cannot be coerced to the target type.
        """
        if value is None:
            return None
        try:
            if isinstance(value, float) and pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        if dtype == FeatureDtype.FLOAT:
            return float(value)
        if dtype == FeatureDtype.INTEGER:
            return int(float(value))
        if dtype == FeatureDtype.BOOLEAN:
            if isinstance(value, str):
                return value.lower() in ("true", "1", "yes")
            return bool(value)
        if dtype == FeatureDtype.STRING:
            return str(value)
        if dtype == FeatureDtype.JSON:
            if isinstance(value, (dict, list)):
                return value
            import json as _json

            return _json.loads(str(value))
        return value
