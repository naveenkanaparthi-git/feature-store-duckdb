"""FastAPI REST API routes for the feature store.

Exposes three resource groups:
- /features  — feature serving (online, batch, history)
- /registry  — feature group and definition management
- /drift     — drift detection and reports
- /health    — service health and statistics
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from featurestore.config import settings
from featurestore.core.registry import FeatureRegistry
from featurestore.core.store import FeatureStore
from featurestore.models.drift import DriftReport
from featurestore.models.feature import (
    BatchFeatureResponse,
    FeatureDefinition,
    FeatureGroup,
    FeatureRequest,
    FeatureResponse,
)
from featurestore.services.drift_detector import DriftDetector
from featurestore.services.serving import FeatureServingService

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Request/Response schemas (API-layer only)
# ---------------------------------------------------------------------------


class RegisterGroupRequest(BaseModel):
    """Request body for registering a feature group."""

    name: str
    description: str = ""
    entity_key: str = "entity_id"
    owner: str = ""
    tags: list[str] = []
    features: list[dict[str, Any]] = []


class IngestRequest(BaseModel):
    """Inline feature value ingestion request."""

    feature_group: str
    entity_id: str
    features: dict[str, Any]
    event_timestamp: Optional[datetime] = None


class DriftRequest(BaseModel):
    """Request parameters for drift detection."""

    feature_group: str
    feature_names: list[str]
    reference_days: int = 30
    current_days: int = 7


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    db_path: str
    timestamp: datetime
    serving_stats: dict[str, Any]
    registry_stats: dict[str, Any]


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(
    store: Optional[FeatureStore] = None,
    registry: Optional[FeatureRegistry] = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        store: Optional FeatureStore instance (created from settings if None).
        registry: Optional FeatureRegistry instance.

    Returns:
        Configured FastAPI application ready to serve requests.
    """
    app = FastAPI(
        title="Feature Store API",
        description=(
            "Production feature store with DuckDB backend, "
            "time-travel retrieval, and ML drift detection."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Initialize dependencies
    _store = store or FeatureStore(db_path=settings.db_path)
    _registry = registry or FeatureRegistry(_store)
    _serving = FeatureServingService(
        _store, _registry, max_batch_size=settings.max_batch_size
    )
    _drift = DriftDetector(
        _store,
        psi_threshold=settings.drift_psi_threshold,
        ks_alpha=settings.drift_ks_alpha,
        js_threshold=settings.drift_js_threshold,
    )

    # ------------------------------------------------------------------
    # Health endpoints
    # ------------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        """Check service health and return serving statistics."""
        return HealthResponse(
            status="ok",
            version="0.1.0",
            db_path=_store.db_path,
            timestamp=datetime.utcnow(),
            serving_stats=_serving.stats.to_dict(),
            registry_stats=_registry.get_registry_stats(),
        )

    @app.get("/metrics", tags=["Health"])
    async def get_metrics() -> dict[str, Any]:
        """Return detailed serving and registry metrics."""
        return {
            "serving": _serving.stats.to_dict(),
            "registry": _registry.get_registry_stats(),
            "store": {
                "total_rows": _store.count_features(),
            },
        }

    # ------------------------------------------------------------------
    # Registry endpoints
    # ------------------------------------------------------------------

    @app.post("/registry/groups", status_code=201, tags=["Registry"])
    async def register_group(request: RegisterGroupRequest) -> dict[str, str]:
        """Register a new feature group with its feature definitions."""
        feature_defs = []
        for fd in request.features:
            try:
                feature_defs.append(FeatureDefinition(**fd))
            except Exception as exc:
                raise HTTPException(
                    status_code=422, detail=f"Invalid feature definition: {exc}"
                )

        group = FeatureGroup(
            name=request.name,
            description=request.description,
            entity_key=request.entity_key,
            owner=request.owner,
            tags=request.tags,
            features=feature_defs,
        )
        try:
            _registry.register_group(group)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        return {
            "status": "registered",
            "group": group.name,
            "features": str(len(feature_defs)),
        }

    @app.get("/registry/groups", tags=["Registry"])
    async def list_groups(
        active_only: bool = Query(default=True),
    ) -> list[dict[str, Any]]:
        """List all registered feature groups."""
        groups = _registry.list_groups(active_only=active_only)
        return [
            {
                "name": g.name,
                "description": g.description,
                "entity_key": g.entity_key,
                "owner": g.owner,
                "tags": g.tags,
                "feature_count": len(g.features),
                "is_active": g.is_active,
            }
            for g in groups
        ]

    @app.get("/registry/groups/{group_name}", tags=["Registry"])
    async def get_group(group_name: str) -> dict[str, Any]:
        """Get details for a specific feature group."""
        group = _registry.get_group(group_name)
        if not group:
            raise HTTPException(
                status_code=404, detail=f"Group '{group_name}' not found"
            )
        return {
            "name": group.name,
            "description": group.description,
            "entity_key": group.entity_key,
            "owner": group.owner,
            "tags": group.tags,
            "is_active": group.is_active,
            "features": [
                {
                    "name": f.name,
                    "dtype": f.dtype.value,
                    "description": f.description,
                    "version": f.version,
                }
                for f in group.features
            ],
        }

    @app.get("/registry/features", tags=["Registry"])
    async def list_features(
        group: Optional[str] = Query(default=None),
        owner: Optional[str] = Query(default=None),
        active_only: bool = Query(default=True),
    ) -> list[dict[str, Any]]:
        """List feature definitions, optionally filtered by group or owner."""
        features = _registry.list_features(
            group=group, owner=owner, active_only=active_only
        )
        return [
            {
                "full_name": f.full_name,
                "group": f.group,
                "name": f.name,
                "dtype": f.dtype.value,
                "description": f.description,
                "owner": f.owner,
                "version": f.version,
            }
            for f in features
        ]

    # ------------------------------------------------------------------
    # Feature serving endpoints
    # ------------------------------------------------------------------

    @app.post("/features/serve", response_model=BatchFeatureResponse, tags=["Serving"])
    async def serve_features(request: FeatureRequest) -> BatchFeatureResponse:
        """Serve features for a batch of entities (online serving).

        Supports point-in-time correct retrieval via the as_of parameter.
        """
        try:
            return _serving.serve(request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Serving error")
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/features/{group}/{entity_id}", tags=["Serving"])
    async def get_entity_features(
        group: str,
        entity_id: str,
        features: Optional[str] = Query(
            default=None, description="Comma-separated feature names"
        ),
        as_of: Optional[datetime] = Query(default=None),
    ) -> FeatureResponse:
        """Get features for a single entity (low-latency path)."""
        feat_list: list[str]
        if features:
            feat_list = [f"{group}.{f.strip()}" for f in features.split(",")]
        else:
            group_obj = _registry.get_group(group)
            if not group_obj:
                raise HTTPException(
                    status_code=404, detail=f"Group '{group}' not found"
                )
            feat_list = [f"{group}.{f.name}" for f in group_obj.features]

        return _serving.serve_single(
            entity_id=entity_id,
            feature_names=feat_list,
            as_of=as_of,
        )

    @app.get("/features/{group}/{entity_id}/history", tags=["Serving"])
    async def get_feature_history(
        group: str,
        entity_id: str,
        feature: str = Query(..., description="Feature name (without group prefix)"),
        start: Optional[datetime] = Query(default=None),
        end: Optional[datetime] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        """Retrieve the history of a single feature for an entity."""
        return _store.get_feature_history(
            entity_id=entity_id,
            feature_name=feature,
            feature_group=group,
            start=start,
            end=end,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # Drift detection endpoints
    # ------------------------------------------------------------------

    @app.post("/drift/detect", response_model=DriftReport, tags=["Drift"])
    async def detect_drift(request: DriftRequest) -> DriftReport:
        """Run drift detection for a feature group.

        Compares reference window (older) vs current window (recent) distributions
        using PSI, KS test, JS divergence, and chi-squared tests.
        """
        try:
            return _drift.detect_group_drift(
                feature_group=request.feature_group,
                feature_names=request.feature_names,
                reference_days=request.reference_days,
                current_days=request.current_days,
            )
        except Exception as exc:
            logger.exception("Drift detection error")
            raise HTTPException(status_code=500, detail=str(exc))

    return app


# Module-level app instance for use with uvicorn
app = create_app()
