"""Feature store service layer: ingestion, drift detection, and serving."""

__version__ = "0.1.0"

from featurestore.services.drift_detector import DriftDetector
from featurestore.services.ingestion import IngestionPipeline
from featurestore.services.serving import FeatureServingService

__all__ = ["IngestionPipeline", "DriftDetector", "FeatureServingService"]
