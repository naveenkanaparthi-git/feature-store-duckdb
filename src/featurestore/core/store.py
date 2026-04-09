"""DuckDB-backed feature store with time-travel support.

Implements an append-only columnar store using DuckDB for high-throughput
feature reads and writes. All feature writes are immutable; time-travel
retrieval uses window functions to reconstruct historical state.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from typing import Any, Optional

import duckdb
import pandas as pd

from featurestore.models.feature import FeatureDtype, FeatureValue

logger = logging.getLogger(__name__)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS feature_values (
    entity_id    VARCHAR   NOT NULL,
    feature_name VARCHAR   NOT NULL,
    feature_group VARCHAR  NOT NULL,
    value_float  DOUBLE,
    value_integer BIGINT,
    value_string VARCHAR,
    value_boolean BOOLEAN,
    value_json   VARCHAR,
    dtype        VARCHAR   NOT NULL,
    event_timestamp TIMESTAMP NOT NULL,
    created_at   TIMESTAMP NOT NULL DEFAULT current_timestamp,
    version      INTEGER   NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS feature_registry (
    full_name    VARCHAR   PRIMARY KEY,
    group_name   VARCHAR   NOT NULL,
    feature_name VARCHAR   NOT NULL,
    dtype        VARCHAR   NOT NULL,
    description  VARCHAR   DEFAULT '',
    owner        VARCHAR   DEFAULT '',
    tags         VARCHAR   DEFAULT '[]',
    version      INTEGER   NOT NULL DEFAULT 1,
    is_active    BOOLEAN   NOT NULL DEFAULT TRUE,
    created_at   TIMESTAMP NOT NULL DEFAULT current_timestamp,
    updated_at   TIMESTAMP NOT NULL DEFAULT current_timestamp
);

CREATE TABLE IF NOT EXISTS feature_groups (
    name         VARCHAR   PRIMARY KEY,
    description  VARCHAR   DEFAULT '',
    entity_key   VARCHAR   NOT NULL DEFAULT 'entity_id',
    owner        VARCHAR   DEFAULT '',
    tags         VARCHAR   DEFAULT '[]',
    is_active    BOOLEAN   NOT NULL DEFAULT TRUE,
    created_at   TIMESTAMP NOT NULL DEFAULT current_timestamp,
    updated_at   TIMESTAMP NOT NULL DEFAULT current_timestamp
);
"""


class FeatureStore:
    """DuckDB-backed feature store with time-travel retrieval.

    Provides an append-only storage layer for ML features. Key properties:
    - **Immutable writes**: Every write creates a new row, old rows are never modified.
    - **Time-travel**: `as_of` parameter retrieves the latest value as of a given timestamp.
    - **Thread-safe**: Uses a threading lock around DuckDB connection access.
    - **Columnar storage**: DuckDB's vectorized execution makes bulk reads extremely fast.

    Example:
        store = FeatureStore(db_path=":memory:")
        store.write_feature(FeatureValue(
            entity_id="user_42",
            feature_name="age",
            feature_group="user_profile",
            value=28.0,
            dtype=FeatureDtype.FLOAT,
        ))
        result = store.get_features(
            entity_id="user_42",
            feature_names=["user_profile.age"],
        )
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        """Initialize the feature store and create schema tables.

        Args:
            db_path: DuckDB database path. Use ':memory:' for testing or
                     a file path for persistence (e.g. 'features.duckdb').
        """
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = duckdb.connect(db_path)
        self._init_schema()
        logger.info("FeatureStore initialized at %s", db_path)

    def _init_schema(self) -> None:
        """Create all required tables if they don't exist."""
        with self._lock:
            self._conn.execute(_SCHEMA_SQL)

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        with self._lock:
            self._conn.close()
        logger.info("FeatureStore connection closed")

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    def write_feature(self, feature_value: FeatureValue) -> None:
        """Write a single feature value to the store.

        Args:
            feature_value: The feature value to persist.
        """
        row = self._feature_value_to_row(feature_value)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO feature_values
                    (entity_id, feature_name, feature_group,
                     value_float, value_integer, value_string,
                     value_boolean, value_json, dtype,
                     event_timestamp, created_at, version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                row,
            )

    def write_features_batch(self, feature_values: list[FeatureValue]) -> int:
        """Bulk-write a list of feature values using a single transaction.

        Args:
            feature_values: List of feature values to persist.

        Returns:
            Number of rows successfully written.
        """
        if not feature_values:
            return 0
        rows = [self._feature_value_to_row(fv) for fv in feature_values]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO feature_values
                    (entity_id, feature_name, feature_group,
                     value_float, value_integer, value_string,
                     value_boolean, value_json, dtype,
                     event_timestamp, created_at, version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        logger.debug("Wrote %d feature values in batch", len(rows))
        return len(rows)

    def ingest_dataframe(
        self,
        df: pd.DataFrame,
        feature_group: str,
        feature_names: list[str],
        entity_id_col: str = "entity_id",
        timestamp_col: str = "event_timestamp",
        dtype_map: Optional[dict[str, FeatureDtype]] = None,
    ) -> int:
        """Ingest features from a pandas DataFrame into the store.

        The DataFrame must have at minimum an entity_id column and a timestamp column.
        Each column in feature_names becomes a separate feature row.

        Args:
            df: Source DataFrame with feature data.
            feature_group: Feature group name for all features in this DataFrame.
            feature_names: Column names to ingest as features.
            entity_id_col: Name of the entity ID column.
            timestamp_col: Name of the event timestamp column.
            dtype_map: Optional map from feature_name to FeatureDtype.
                       Defaults to auto-detection from column dtype.

        Returns:
            Number of feature value rows written.
        """
        if entity_id_col not in df.columns:
            raise ValueError(
                f"Entity ID column '{entity_id_col}' not found in DataFrame"
            )
        missing = [c for c in feature_names if c not in df.columns]
        if missing:
            raise ValueError(f"Feature columns not found in DataFrame: {missing}")

        rows: list[FeatureValue] = []
        now = datetime.utcnow()

        for _, row in df.iterrows():
            entity_id = str(row[entity_id_col])
            event_ts = row[timestamp_col] if timestamp_col in df.columns else now
            if not isinstance(event_ts, datetime):
                event_ts = pd.to_datetime(event_ts).to_pydatetime()

            for feat_name in feature_names:
                raw_value = row[feat_name]
                dtype = dtype_map.get(feat_name) if dtype_map else None
                if dtype is None:
                    dtype = self._infer_dtype(raw_value)
                value = self._coerce_value(raw_value, dtype)
                rows.append(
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

        return self.write_features_batch(rows)

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_features(
        self,
        entity_id: str,
        feature_names: list[str],
        as_of: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Retrieve the latest feature values for a single entity.

        Uses a point-in-time correct query: returns the most recent value
        for each feature that has event_timestamp <= as_of (or all time if as_of is None).

        Args:
            entity_id: The entity to retrieve features for.
            feature_names: List of fully-qualified names ('group.feature').
            as_of: Point-in-time cutoff. None returns latest.

        Returns:
            Dict mapping feature_name -> value.
        """
        parsed = self._parse_feature_names(feature_names)
        if not parsed:
            return {}

        results: dict[str, Any] = {}
        for group, features in parsed.items():
            group_results = self._query_features(
                entity_id=entity_id,
                feature_group=group,
                feature_names=features,
                as_of=as_of,
            )
            results.update(group_results)
        return results

    def get_features_batch(
        self,
        entity_ids: list[str],
        feature_names: list[str],
        as_of: Optional[datetime] = None,
    ) -> dict[str, dict[str, Any]]:
        """Retrieve features for multiple entities in a single query.

        Args:
            entity_ids: List of entity IDs.
            feature_names: List of fully-qualified feature names.
            as_of: Point-in-time cutoff for all entities.

        Returns:
            Dict mapping entity_id -> {feature_name -> value}.
        """
        parsed = self._parse_feature_names(feature_names)
        results: dict[str, dict[str, Any]] = {eid: {} for eid in entity_ids}

        for group, features in parsed.items():
            rows = self._query_features_batch(
                entity_ids=entity_ids,
                feature_group=group,
                feature_names=features,
                as_of=as_of,
            )
            for entity_id, feat_vals in rows.items():
                results[entity_id].update(feat_vals)

        return results

    def get_feature_history(
        self,
        entity_id: str,
        feature_name: str,
        feature_group: str,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve the full history of a feature for an entity over a time range.

        Args:
            entity_id: The entity to retrieve history for.
            feature_name: Feature name (without group prefix).
            feature_group: Feature group name.
            start: Start of time range (inclusive). None = no lower bound.
            end: End of time range (inclusive). None = no upper bound.
            limit: Maximum number of records to return.

        Returns:
            List of records, ordered by event_timestamp descending.
        """
        conditions = [
            "entity_id = ?",
            "feature_name = ?",
            "feature_group = ?",
        ]
        params: list[Any] = [entity_id, feature_name, feature_group]

        if start:
            conditions.append("event_timestamp >= ?")
            params.append(start)
        if end:
            conditions.append("event_timestamp <= ?")
            params.append(end)

        where = " AND ".join(conditions)
        sql = f"""
            SELECT entity_id, feature_name, feature_group,
                   value_float, value_integer, value_string,
                   value_boolean, value_json, dtype, event_timestamp
            FROM feature_values
            WHERE {where}
            ORDER BY event_timestamp DESC
            LIMIT {limit}
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        return [self._row_to_dict(row) for row in rows]

    def get_feature_dataframe(
        self,
        feature_group: str,
        feature_names: list[str],
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Load historical feature data as a pandas DataFrame for drift analysis.

        Returns one row per (entity_id, feature_name, event_timestamp) triple,
        with the value column containing the parsed Python value.

        Args:
            feature_group: Feature group to load from.
            feature_names: Feature names to include.
            start: Start timestamp filter.
            end: End timestamp filter.

        Returns:
            DataFrame with columns: entity_id, feature_name, value, event_timestamp.
        """
        conditions = ["feature_group = ?"]
        params: list[Any] = [feature_group]

        if feature_names:
            placeholders = ", ".join(["?"] * len(feature_names))
            conditions.append(f"feature_name IN ({placeholders})")
            params.extend(feature_names)
        if start:
            conditions.append("event_timestamp >= ?")
            params.append(start)
        if end:
            conditions.append("event_timestamp <= ?")
            params.append(end)

        where = " AND ".join(conditions)
        sql = f"""
            SELECT entity_id, feature_name, feature_group,
                   value_float, value_integer, value_string,
                   value_boolean, value_json, dtype, event_timestamp
            FROM feature_values
            WHERE {where}
            ORDER BY feature_name, event_timestamp
        """
        with self._lock:
            df = self._conn.execute(sql, params).df()

        if df.empty:
            return pd.DataFrame(
                columns=["entity_id", "feature_name", "value", "event_timestamp"]
            )

        df["value"] = df.apply(self._extract_value_from_row, axis=1)
        return df[["entity_id", "feature_name", "value", "event_timestamp"]].copy()

    def count_features(
        self,
        feature_group: Optional[str] = None,
        feature_name: Optional[str] = None,
    ) -> int:
        """Count total feature value rows in the store.

        Args:
            feature_group: Optional group filter.
            feature_name: Optional feature name filter.

        Returns:
            Total row count matching the filters.
        """
        conditions = ["1=1"]
        params: list[Any] = []
        if feature_group:
            conditions.append("feature_group = ?")
            params.append(feature_group)
        if feature_name:
            conditions.append("feature_name = ?")
            params.append(feature_name)
        where = " AND ".join(conditions)
        with self._lock:
            result = self._conn.execute(
                f"SELECT COUNT(*) FROM feature_values WHERE {where}", params
            ).fetchone()
        return result[0] if result else 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _query_features(
        self,
        entity_id: str,
        feature_group: str,
        feature_names: list[str],
        as_of: Optional[datetime],
    ) -> dict[str, Any]:
        """Execute a point-in-time correct feature query for a single entity."""
        ts_filter = "AND event_timestamp <= ?" if as_of else ""
        placeholders = ", ".join(["?"] * len(feature_names))
        params: list[Any] = [entity_id, feature_group] + feature_names
        if as_of:
            params.append(as_of)

        sql = f"""
            WITH ranked AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY feature_name
                           ORDER BY event_timestamp DESC
                       ) AS rn
                FROM feature_values
                WHERE entity_id = ?
                  AND feature_group = ?
                  AND feature_name IN ({placeholders})
                  {ts_filter}
            )
            SELECT feature_name, value_float, value_integer, value_string,
                   value_boolean, value_json, dtype
            FROM ranked
            WHERE rn = 1
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        result: dict[str, Any] = {}
        for row in rows:
            feat_name, vf, vi, vs, vb, vj, dtype = row
            full_name = f"{feature_group}.{feat_name}"
            result[full_name] = self._parse_value(vf, vi, vs, vb, vj, dtype)
        return result

    def _query_features_batch(
        self,
        entity_ids: list[str],
        feature_group: str,
        feature_names: list[str],
        as_of: Optional[datetime],
    ) -> dict[str, dict[str, Any]]:
        """Execute a point-in-time correct batch query for multiple entities."""
        ts_filter = "AND event_timestamp <= ?" if as_of else ""
        eid_placeholders = ", ".join(["?"] * len(entity_ids))
        feat_placeholders = ", ".join(["?"] * len(feature_names))
        params: list[Any] = list(entity_ids) + [feature_group] + list(feature_names)
        if as_of:
            params.append(as_of)

        sql = f"""
            WITH ranked AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY entity_id, feature_name
                           ORDER BY event_timestamp DESC
                       ) AS rn
                FROM feature_values
                WHERE entity_id IN ({eid_placeholders})
                  AND feature_group = ?
                  AND feature_name IN ({feat_placeholders})
                  {ts_filter}
            )
            SELECT entity_id, feature_name, value_float, value_integer,
                   value_string, value_boolean, value_json, dtype
            FROM ranked
            WHERE rn = 1
        """
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        results: dict[str, dict[str, Any]] = {eid: {} for eid in entity_ids}
        for row in rows:
            entity_id, feat_name, vf, vi, vs, vb, vj, dtype = row
            full_name = f"{feature_group}.{feat_name}"
            results[entity_id][full_name] = self._parse_value(vf, vi, vs, vb, vj, dtype)
        return results

    @staticmethod
    def _parse_feature_names(feature_names: list[str]) -> dict[str, list[str]]:
        """Group fully-qualified feature names by their group prefix.

        Args:
            feature_names: List of 'group.feature' strings.

        Returns:
            Dict mapping group_name -> [feature_name, ...].
        """
        grouped: dict[str, list[str]] = {}
        for name in feature_names:
            if "." not in name:
                raise ValueError(
                    f"Feature name '{name}' must be fully qualified as 'group.feature'"
                )
            group, feat = name.split(".", 1)
            grouped.setdefault(group, []).append(feat)
        return grouped

    @staticmethod
    def _feature_value_to_row(fv: FeatureValue) -> list[Any]:
        """Convert a FeatureValue model to a list of SQL parameters."""
        vf = vi = vs = vb = vj = None
        val = fv.value
        if fv.dtype == FeatureDtype.FLOAT:
            vf = float(val) if val is not None else None  # type: ignore[arg-type]
        elif fv.dtype == FeatureDtype.INTEGER:
            vi = int(val) if val is not None else None  # type: ignore[arg-type]
        elif fv.dtype == FeatureDtype.STRING:
            vs = str(val) if val is not None else None
        elif fv.dtype == FeatureDtype.BOOLEAN:
            vb = bool(val) if val is not None else None
        elif fv.dtype == FeatureDtype.JSON:
            vj = json.dumps(val) if val is not None else None

        return [
            fv.entity_id,
            fv.feature_name,
            fv.feature_group,
            vf,
            vi,
            vs,
            vb,
            vj,
            fv.dtype.value,
            fv.event_timestamp,
            fv.created_at,
            fv.version,
        ]

    @staticmethod
    def _parse_value(
        vf: Optional[float],
        vi: Optional[int],
        vs: Optional[str],
        vb: Optional[bool],
        vj: Optional[str],
        dtype: str,
    ) -> Any:
        """Reconstruct a Python value from the typed storage columns."""
        if dtype == "float":
            return vf
        if dtype == "integer":
            return vi
        if dtype == "string":
            return vs
        if dtype == "boolean":
            return vb
        if dtype == "json" and vj is not None:
            return json.loads(vj)
        return None

    @staticmethod
    def _infer_dtype(value: Any) -> FeatureDtype:
        """Infer the FeatureDtype from a Python value's type."""
        if isinstance(value, bool):
            return FeatureDtype.BOOLEAN
        if isinstance(value, int):
            return FeatureDtype.INTEGER
        if isinstance(value, float):
            return FeatureDtype.FLOAT
        if isinstance(value, dict):
            return FeatureDtype.JSON
        return FeatureDtype.STRING

    @staticmethod
    def _coerce_value(value: Any, dtype: FeatureDtype) -> Any:
        """Coerce a raw value to the appropriate Python type for the given dtype."""
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        if dtype == FeatureDtype.FLOAT:
            return float(value)
        if dtype == FeatureDtype.INTEGER:
            return int(value)
        if dtype == FeatureDtype.BOOLEAN:
            return bool(value)
        if dtype == FeatureDtype.JSON and isinstance(value, str):
            return json.loads(value)
        return value

    @staticmethod
    def _row_to_dict(row: tuple) -> dict[str, Any]:
        """Convert a raw DB row tuple to a human-readable dict."""
        entity_id, feat_name, feat_group, vf, vi, vs, vb, vj, dtype, event_ts = row
        val = None
        if dtype == "float":
            val = vf
        elif dtype == "integer":
            val = vi
        elif dtype == "string":
            val = vs
        elif dtype == "boolean":
            val = vb
        elif dtype == "json" and vj:
            val = json.loads(vj)
        return {
            "entity_id": entity_id,
            "feature_name": f"{feat_group}.{feat_name}",
            "value": val,
            "event_timestamp": event_ts,
        }

    @staticmethod
    def _extract_value_from_row(row: pd.Series) -> Any:
        """Extract the typed value from a DataFrame row (used with df.apply)."""
        dtype = row.get("dtype", "float")
        if dtype == "float":
            return row.get("value_float")
        if dtype == "integer":
            return row.get("value_integer")
        if dtype == "string":
            return row.get("value_string")
        if dtype == "boolean":
            return row.get("value_boolean")
        if dtype == "json":
            vj = row.get("value_json")
            return json.loads(vj) if vj else None
        return None
