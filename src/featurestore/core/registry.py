"""Feature registry — manages feature group and feature definition metadata.

The registry is the schema layer of the feature store. It tracks what features
exist, their types, ownership, and lineage. It is separate from the storage layer
(FeatureStore) which handles the actual data.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Optional

from featurestore.core.store import FeatureStore
from featurestore.models.feature import FeatureDefinition, FeatureDtype, FeatureGroup

logger = logging.getLogger(__name__)


class FeatureRegistry:
    """Manages feature group and feature definition metadata.

    Wraps the FeatureStore's registry tables to provide higher-level
    CRUD operations for feature schemas. All metadata changes are persisted
    to the underlying DuckDB database.

    Example:
        store = FeatureStore(":memory:")
        registry = FeatureRegistry(store)

        group = FeatureGroup(
            name="user_profile",
            description="User demographic and behavioral features",
            features=[
                FeatureDefinition(name="age", group="user_profile", dtype=FeatureDtype.FLOAT),
                FeatureDefinition(name="country", group="user_profile", dtype=FeatureDtype.STRING),
            ],
        )
        registry.register_group(group)
    """

    def __init__(self, store: FeatureStore) -> None:
        """Initialize the registry with a backing FeatureStore.

        Args:
            store: The FeatureStore instance providing the DuckDB connection.
        """
        self._store = store
        logger.info("FeatureRegistry initialized")

    # ------------------------------------------------------------------
    # Group operations
    # ------------------------------------------------------------------

    def register_group(self, group: FeatureGroup) -> None:
        """Register a feature group and all its feature definitions.

        If the group already exists, updates its metadata. All contained
        feature definitions are upserted into the registry.

        Args:
            group: The feature group to register.
        """
        now = datetime.utcnow()
        tags_json = json.dumps(group.tags)

        with self._store._lock:
            self._store._conn.execute(
                """
                INSERT INTO feature_groups
                    (name, description, entity_key, owner, tags, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (name) DO UPDATE SET
                    description = excluded.description,
                    entity_key  = excluded.entity_key,
                    owner       = excluded.owner,
                    tags        = excluded.tags,
                    is_active   = excluded.is_active,
                    updated_at  = excluded.updated_at
                """,
                [
                    group.name,
                    group.description,
                    group.entity_key,
                    group.owner,
                    tags_json,
                    group.is_active,
                    now,
                    now,
                ],
            )

        for feature in group.features:
            self.register_feature(feature, group_name=group.name)

        logger.info(
            "Registered feature group '%s' with %d features",
            group.name,
            len(group.features),
        )

    def get_group(self, name: str) -> Optional[FeatureGroup]:
        """Retrieve a feature group by name, including all its features.

        Args:
            name: The group name.

        Returns:
            FeatureGroup if found, else None.
        """
        with self._store._lock:
            row = self._store._conn.execute(
                "SELECT name, description, entity_key, owner, tags, is_active, created_at "
                "FROM feature_groups WHERE name = ?",
                [name],
            ).fetchone()

        if not row:
            return None

        grp_name, desc, entity_key, owner, tags_json, is_active, created_at = row
        features = self.list_features(group=grp_name)

        return FeatureGroup(
            name=grp_name,
            description=desc or "",
            entity_key=entity_key or "entity_id",
            owner=owner or "",
            tags=json.loads(tags_json) if tags_json else [],
            features=features,
            is_active=is_active,
            created_at=(
                created_at if isinstance(created_at, datetime) else datetime.utcnow()
            ),
        )

    def list_groups(self, active_only: bool = True) -> list[FeatureGroup]:
        """List all registered feature groups.

        Args:
            active_only: If True, return only active groups.

        Returns:
            List of FeatureGroup instances.
        """
        condition = "WHERE is_active = TRUE" if active_only else ""
        with self._store._lock:
            rows = self._store._conn.execute(
                f"SELECT name FROM feature_groups {condition} ORDER BY name"
            ).fetchall()

        return [self.get_group(row[0]) for row in rows if self.get_group(row[0])]

    def deactivate_group(self, name: str) -> bool:
        """Soft-delete a feature group by marking it inactive.

        Args:
            name: Group name to deactivate.

        Returns:
            True if the group was found and deactivated.
        """
        with self._store._lock:
            self._store._conn.execute(
                "UPDATE feature_groups SET is_active = FALSE, updated_at = ? WHERE name = ?",
                [datetime.utcnow(), name],
            )
        logger.info("Deactivated feature group '%s'", name)
        return self.get_group(name) is not None

    # ------------------------------------------------------------------
    # Feature operations
    # ------------------------------------------------------------------

    def register_feature(
        self,
        feature: FeatureDefinition,
        group_name: Optional[str] = None,
    ) -> None:
        """Register or update a single feature definition.

        Args:
            feature: Feature definition to register.
            group_name: Override the group name (defaults to feature.group).
        """
        group = group_name or feature.group
        full_name = f"{group}.{feature.name}"
        tags_json = json.dumps(feature.tags)
        now = datetime.utcnow()

        with self._store._lock:
            self._store._conn.execute(
                """
                INSERT INTO feature_registry
                    (full_name, group_name, feature_name, dtype, description,
                     owner, tags, version, is_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (full_name) DO UPDATE SET
                    dtype       = excluded.dtype,
                    description = excluded.description,
                    owner       = excluded.owner,
                    tags        = excluded.tags,
                    version     = excluded.version,
                    is_active   = excluded.is_active,
                    updated_at  = excluded.updated_at
                """,
                [
                    full_name,
                    group,
                    feature.name,
                    feature.dtype.value,
                    feature.description,
                    feature.owner,
                    tags_json,
                    feature.version,
                    feature.is_active,
                    now,
                    now,
                ],
            )

        logger.debug(
            "Registered feature '%s' (dtype=%s)", full_name, feature.dtype.value
        )

    def get_feature(self, group: str, name: str) -> Optional[FeatureDefinition]:
        """Retrieve a single feature definition.

        Args:
            group: Feature group name.
            name: Feature name within the group.

        Returns:
            FeatureDefinition if found, else None.
        """
        full_name = f"{group}.{name}"
        with self._store._lock:
            row = self._store._conn.execute(
                """
                SELECT group_name, feature_name, dtype, description, owner,
                       tags, version, is_active, created_at
                FROM feature_registry
                WHERE full_name = ?
                """,
                [full_name],
            ).fetchone()

        if not row:
            return None

        (
            grp,
            feat_name,
            dtype,
            desc,
            owner,
            tags_json,
            version,
            is_active,
            created_at,
        ) = row
        return FeatureDefinition(
            name=feat_name,
            group=grp,
            dtype=FeatureDtype(dtype),
            description=desc or "",
            owner=owner or "",
            tags=json.loads(tags_json) if tags_json else [],
            version=version,
            is_active=is_active,
            created_at=(
                created_at if isinstance(created_at, datetime) else datetime.utcnow()
            ),
        )

    def list_features(
        self,
        group: Optional[str] = None,
        owner: Optional[str] = None,
        active_only: bool = True,
    ) -> list[FeatureDefinition]:
        """List feature definitions, optionally filtered by group or owner.

        Args:
            group: Filter by feature group name.
            owner: Filter by owner.
            active_only: If True, return only active features.

        Returns:
            Sorted list of FeatureDefinition instances.
        """
        conditions = []
        params: list = []
        if group:
            conditions.append("group_name = ?")
            params.append(group)
        if owner:
            conditions.append("owner = ?")
            params.append(owner)
        if active_only:
            conditions.append("is_active = TRUE")
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

        with self._store._lock:
            rows = self._store._conn.execute(
                f"""
                SELECT group_name, feature_name, dtype, description, owner,
                       tags, version, is_active, created_at
                FROM feature_registry
                {where}
                ORDER BY group_name, feature_name
                """,
                params,
            ).fetchall()

        features = []
        for row in rows:
            (
                grp,
                feat_name,
                dtype,
                desc,
                owner_val,
                tags_json,
                version,
                is_active,
                created_at,
            ) = row
            features.append(
                FeatureDefinition(
                    name=feat_name,
                    group=grp,
                    dtype=FeatureDtype(dtype),
                    description=desc or "",
                    owner=owner_val or "",
                    tags=json.loads(tags_json) if tags_json else [],
                    version=version,
                    is_active=is_active,
                    created_at=(
                        created_at
                        if isinstance(created_at, datetime)
                        else datetime.utcnow()
                    ),
                )
            )
        return features

    def feature_exists(self, group: str, name: str) -> bool:
        """Check if a feature is registered.

        Args:
            group: Feature group name.
            name: Feature name.

        Returns:
            True if the feature is registered and active.
        """
        full_name = f"{group}.{name}"
        with self._store._lock:
            result = self._store._conn.execute(
                "SELECT COUNT(*) FROM feature_registry WHERE full_name = ? AND is_active = TRUE",
                [full_name],
            ).fetchone()
        return (result[0] if result else 0) > 0

    def get_registry_stats(self) -> dict:
        """Return summary statistics about the registry.

        Returns:
            Dict with total_groups, total_features, active_features, dtype_distribution.
        """
        with self._store._lock:
            total_groups = self._store._conn.execute(
                "SELECT COUNT(*) FROM feature_groups"
            ).fetchone()[0]
            total_features = self._store._conn.execute(
                "SELECT COUNT(*) FROM feature_registry"
            ).fetchone()[0]
            active_features = self._store._conn.execute(
                "SELECT COUNT(*) FROM feature_registry WHERE is_active = TRUE"
            ).fetchone()[0]
            dtype_rows = self._store._conn.execute(
                "SELECT dtype, COUNT(*) FROM feature_registry GROUP BY dtype"
            ).fetchall()

        return {
            "total_groups": total_groups,
            "total_features": total_features,
            "active_features": active_features,
            "dtype_distribution": {row[0]: row[1] for row in dtype_rows},
        }
