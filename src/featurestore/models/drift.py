"""Pydantic models for feature drift detection results and reports."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field


class DriftSeverity(str, Enum):
    """Severity classification for detected feature drift."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class DriftMethod(str, Enum):
    """Statistical method used for drift detection."""

    PSI = "psi"
    KS_TEST = "ks_test"
    JS_DIVERGENCE = "js_divergence"
    CHI_SQUARED = "chi_squared"


class DriftScore(BaseModel):
    """Result of a single drift detection method applied to a feature.

    Contains the raw score, threshold, and whether drift was detected.
    """

    method: DriftMethod = Field(..., description="Detection method used")
    score: float = Field(..., description="Raw drift score (method-specific scale)")
    threshold: float = Field(..., description="Threshold above which drift is flagged")
    is_drifted: bool = Field(..., description="True if score exceeds threshold")
    p_value: Optional[float] = Field(
        default=None, description="Statistical p-value (for hypothesis-test methods)"
    )
    details: dict = Field(
        default_factory=dict,
        description="Additional method-specific metadata (e.g., bin distributions)",
    )

    @property
    def severity(self) -> DriftSeverity:
        """Classify severity based on score relative to threshold.

        Returns:
            DriftSeverity enum value.
        """
        if not self.is_drifted:
            return DriftSeverity.NONE
        ratio = self.score / self.threshold if self.threshold > 0 else float("inf")
        if ratio < 1.5:
            return DriftSeverity.LOW
        if ratio < 3.0:
            return DriftSeverity.MEDIUM
        return DriftSeverity.HIGH


class FeatureDriftResult(BaseModel):
    """Comprehensive drift analysis result for a single feature.

    Aggregates scores from multiple detection methods and computes
    an overall severity classification.
    """

    feature_name: str = Field(..., description="Feature name (without group prefix)")
    feature_group: str = Field(..., description="Feature group name")
    feature_dtype: str = Field(default="float", description="Feature data type")
    reference_start: datetime = Field(
        ..., description="Start of the reference (baseline) window"
    )
    reference_end: datetime = Field(
        ..., description="End of the reference (baseline) window"
    )
    current_start: datetime = Field(
        ..., description="Start of the current (comparison) window"
    )
    current_end: datetime = Field(
        ..., description="End of the current (comparison) window"
    )
    drift_scores: list[DriftScore] = Field(
        default_factory=list, description="Per-method drift scores"
    )
    reference_stats: dict = Field(
        default_factory=dict, description="Descriptive statistics for reference window"
    )
    current_stats: dict = Field(
        default_factory=dict, description="Descriptive statistics for current window"
    )
    reference_count: int = Field(default=0, description="Number of reference samples")
    current_count: int = Field(default=0, description="Number of current samples")
    detected_at: datetime = Field(default_factory=datetime.utcnow)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def overall_severity(self) -> DriftSeverity:
        """Return the most severe drift classification across all methods."""
        if not self.drift_scores:
            return DriftSeverity.NONE
        severities = [score.severity for score in self.drift_scores]
        order = [
            DriftSeverity.HIGH,
            DriftSeverity.MEDIUM,
            DriftSeverity.LOW,
            DriftSeverity.NONE,
        ]
        for severity in order:
            if severity in severities:
                return severity
        return DriftSeverity.NONE

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_drifted(self) -> bool:
        """True if any detection method flagged drift."""
        return self.overall_severity != DriftSeverity.NONE

    @computed_field  # type: ignore[prop-decorator]
    @property
    def full_feature_name(self) -> str:
        """Fully-qualified feature name."""
        return f"{self.feature_group}.{self.feature_name}"

    def get_score(self, method: DriftMethod) -> Optional[DriftScore]:
        """Retrieve drift score for a specific method.

        Args:
            method: The drift detection method to look up.

        Returns:
            DriftScore if that method was run, else None.
        """
        for score in self.drift_scores:
            if score.method == method:
                return score
        return None


class DriftReport(BaseModel):
    """Summary drift report for an entire feature group.

    Aggregates individual feature results into group-level statistics.
    """

    feature_group: str = Field(..., description="Feature group analyzed")
    reference_window_days: int = Field(
        ..., description="Reference window length in days"
    )
    current_window_days: int = Field(..., description="Current window length in days")
    total_features_checked: int = Field(default=0)
    drifted_features: int = Field(default=0)
    results: list[FeatureDriftResult] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.utcnow)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def drift_rate(self) -> float:
        """Fraction of checked features that show drift."""
        if self.total_features_checked == 0:
            return 0.0
        return self.drifted_features / self.total_features_checked

    @computed_field  # type: ignore[prop-decorator]
    @property
    def overall_health(self) -> str:
        """Human-readable health status for the group."""
        rate = self.drift_rate
        if rate == 0:
            return "healthy"
        if rate < 0.25:
            return "warning"
        if rate < 0.5:
            return "degraded"
        return "critical"

    def drifted_feature_names(self) -> list[str]:
        """Return names of all features where drift was detected."""
        return [r.full_feature_name for r in self.results if r.is_drifted]

    def by_severity(self, severity: DriftSeverity) -> list[FeatureDriftResult]:
        """Filter results by severity level.

        Args:
            severity: The severity level to filter by.

        Returns:
            List of drift results matching the given severity.
        """
        return [r for r in self.results if r.overall_severity == severity]
