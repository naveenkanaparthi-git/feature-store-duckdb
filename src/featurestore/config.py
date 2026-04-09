"""Configuration settings for the Feature Store."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application-wide settings loaded from environment variables or .env file."""

    # Database
    db_path: str = Field(
        default=":memory:", description="DuckDB database path (:memory: or file path)"
    )
    db_pool_size: int = Field(default=4, description="Connection pool size")

    # Feature store behavior
    max_history_days: int = Field(
        default=365, description="Max days of feature history to retain"
    )
    default_drift_window_days: int = Field(
        default=7, description="Default drift detection window in days"
    )
    drift_psi_threshold: float = Field(
        default=0.1, description="PSI threshold for drift alert (low=0.1, high=0.25)"
    )
    drift_ks_alpha: float = Field(
        default=0.05, description="KS test significance level"
    )
    drift_js_threshold: float = Field(
        default=0.1, description="Jensen-Shannon divergence threshold"
    )

    # API server
    serve_host: str = Field(default="0.0.0.0", description="API server host")
    serve_port: int = Field(default=8000, description="API server port")
    serve_workers: int = Field(default=1, description="Number of Uvicorn workers")

    # Logging
    log_level: str = Field(default="INFO", description="Logging level")

    # Feature serving
    max_batch_size: int = Field(
        default=1000, description="Max entities per batch request"
    )
    serving_cache_ttl_seconds: int = Field(
        default=60, description="In-memory cache TTL for serving"
    )

    model_config = {
        "env_prefix": "FEATURE_STORE_",
        "env_file": ".env",
        "extra": "ignore",
    }


settings = Settings()
