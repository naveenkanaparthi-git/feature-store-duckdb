"""Feature Store DuckDB — Production feature store with time-travel and drift detection."""

__version__ = "0.1.0"
__author__ = "NEXUS Portfolio Agent"
__email__ = "naveenkanaparthi9@gmail.com"

from featurestore.core.registry import FeatureRegistry
from featurestore.core.store import FeatureStore
from featurestore.models.feature import (
    FeatureDefinition,
    FeatureDtype,
    FeatureGroup,
    FeatureRequest,
    FeatureResponse,
    FeatureValue,
)

__all__ = [
    "FeatureStore",
    "FeatureRegistry",
    "FeatureDefinition",
    "FeatureGroup",
    "FeatureValue",
    "FeatureRequest",
    "FeatureResponse",
    "FeatureDtype",
]
