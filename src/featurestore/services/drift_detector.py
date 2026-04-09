"""Statistical feature drift detection using PSI, KS test, JS divergence, and chi-squared.

Drift detection compares a reference (baseline) distribution against a current
(production) distribution to alert when model inputs have shifted significantly.

Methods implemented:
- PSI (Population Stability Index): Industry-standard for binned distributions.
  PSI < 0.1 = no change, 0.1-0.25 = moderate, > 0.25 = major shift.
- KS Test (Kolmogorov-Smirnov): Nonparametric test for continuous distributions.
- JS Divergence (Jensen-Shannon): Symmetric divergence bounded in [0, 1].
- Chi-Squared: For categorical/string features.
"""

from __future__ import annotations

import logging
import warnings
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from featurestore.core.store import FeatureStore
from featurestore.models.drift import (
    DriftMethod,
    DriftReport,
    DriftScore,
    DriftSeverity,
    FeatureDriftResult,
)
from featurestore.models.feature import FeatureDtype

logger = logging.getLogger(__name__)

# Default thresholds
_PSI_THRESHOLD_LOW = 0.1
_PSI_THRESHOLD_HIGH = 0.25
_KS_ALPHA = 0.05
_JS_THRESHOLD = 0.1
_CHI_ALPHA = 0.05
_N_BINS = 10


class DriftDetector:
    """Detects feature drift by comparing reference and current distributions.

    Supports both continuous (FLOAT, INTEGER) and categorical (STRING, BOOLEAN)
    features. Uses multiple statistical tests to provide a robust signal.

    Example:
        detector = DriftDetector(store)
        report = detector.detect_group_drift(
            feature_group="user_profile",
            feature_names=["age", "spend_30d"],
            reference_days=30,
            current_days=7,
        )
        print(f"Drift rate: {report.drift_rate:.1%}")
        for result in report.results:
            if result.is_drifted:
                print(f"  {result.full_feature_name}: {result.overall_severity}")
    """

    def __init__(
        self,
        store: FeatureStore,
        psi_threshold: float = _PSI_THRESHOLD_LOW,
        ks_alpha: float = _KS_ALPHA,
        js_threshold: float = _JS_THRESHOLD,
        chi_alpha: float = _CHI_ALPHA,
        n_bins: int = _N_BINS,
    ) -> None:
        """Initialize the drift detector with configurable thresholds.

        Args:
            store: FeatureStore to load historical data from.
            psi_threshold: PSI threshold for flagging drift (default 0.1).
            ks_alpha: KS test significance level (default 0.05).
            js_threshold: Jensen-Shannon divergence threshold (default 0.1).
            chi_alpha: Chi-squared significance level for categorical drift (default 0.05).
            n_bins: Number of bins for PSI and JS histogram computation.
        """
        self._store = store
        self._psi_threshold = psi_threshold
        self._ks_alpha = ks_alpha
        self._js_threshold = js_threshold
        self._chi_alpha = chi_alpha
        self._n_bins = n_bins

    def detect_group_drift(
        self,
        feature_group: str,
        feature_names: list[str],
        reference_days: int = 30,
        current_days: int = 7,
        reference_end: Optional[datetime] = None,
    ) -> DriftReport:
        """Detect drift for all specified features in a group.

        Args:
            feature_group: Feature group to analyze.
            feature_names: Feature names (without group prefix) to check.
            reference_days: Length of the reference window in days.
            current_days: Length of the current window in days.
            reference_end: End of reference window. Defaults to (now - current_days).

        Returns:
            DriftReport aggregating results for all features.
        """
        now = datetime.utcnow()
        current_end = now
        current_start = now - timedelta(days=current_days)
        ref_end = reference_end or current_start
        ref_start = ref_end - timedelta(days=reference_days)

        logger.info(
            "Running drift detection for group '%s', %d features. "
            "Reference: %s to %s, Current: %s to %s",
            feature_group,
            len(feature_names),
            ref_start.date(),
            ref_end.date(),
            current_start.date(),
            current_end.date(),
        )

        results: list[FeatureDriftResult] = []
        drifted_count = 0

        for feat_name in feature_names:
            result = self.detect_feature_drift(
                feature_group=feature_group,
                feature_name=feat_name,
                reference_start=ref_start,
                reference_end=ref_end,
                current_start=current_start,
                current_end=current_end,
            )
            results.append(result)
            if result.is_drifted:
                drifted_count += 1
                logger.warning(
                    "Drift detected: %s (%s)",
                    result.full_feature_name,
                    result.overall_severity,
                )

        report = DriftReport(
            feature_group=feature_group,
            reference_window_days=reference_days,
            current_window_days=current_days,
            total_features_checked=len(feature_names),
            drifted_features=drifted_count,
            results=results,
        )
        logger.info(
            "Drift report: group=%s, drift_rate=%.1f%%, health=%s",
            feature_group,
            report.drift_rate * 100,
            report.overall_health,
        )
        return report

    def detect_feature_drift(
        self,
        feature_group: str,
        feature_name: str,
        reference_start: datetime,
        reference_end: datetime,
        current_start: datetime,
        current_end: datetime,
        dtype: Optional[FeatureDtype] = None,
    ) -> FeatureDriftResult:
        """Detect drift for a single feature between two time windows.

        Loads the reference and current distributions from the feature store
        and applies all applicable statistical tests.

        Args:
            feature_group: Feature group name.
            feature_name: Feature name (without group prefix).
            reference_start: Start of the reference (baseline) window.
            reference_end: End of the reference window.
            current_start: Start of the current (comparison) window.
            current_end: End of the current window.
            dtype: Feature dtype (auto-detected if None).

        Returns:
            FeatureDriftResult with per-method scores and overall severity.
        """
        ref_df = self._store.get_feature_dataframe(
            feature_group=feature_group,
            feature_names=[feature_name],
            start=reference_start,
            end=reference_end,
        )
        cur_df = self._store.get_feature_dataframe(
            feature_group=feature_group,
            feature_names=[feature_name],
            start=current_start,
            end=current_end,
        )

        ref_values = (
            ref_df[ref_df["feature_name"] == feature_name]["value"].dropna().tolist()
            if not ref_df.empty
            else []
        )
        cur_values = (
            cur_df[cur_df["feature_name"] == feature_name]["value"].dropna().tolist()
            if not cur_df.empty
            else []
        )

        ref_stats = self._compute_stats(ref_values)
        cur_stats = self._compute_stats(cur_values)

        # Infer dtype from values
        inferred_dtype = dtype or self._infer_dtype(ref_values or cur_values)
        drift_scores: list[DriftScore] = []

        if len(ref_values) < 2 or len(cur_values) < 2:
            logger.warning(
                "Insufficient data for drift detection: %s.%s (ref=%d, cur=%d)",
                feature_group,
                feature_name,
                len(ref_values),
                len(cur_values),
            )
        elif inferred_dtype in (FeatureDtype.FLOAT, FeatureDtype.INTEGER):
            # Continuous feature: PSI + KS + JS
            ref_arr = np.array([float(v) for v in ref_values], dtype=float)
            cur_arr = np.array([float(v) for v in cur_values], dtype=float)

            drift_scores.append(self._compute_psi(ref_arr, cur_arr))
            drift_scores.append(self._compute_ks(ref_arr, cur_arr))
            drift_scores.append(self._compute_js(ref_arr, cur_arr))
        else:
            # Categorical feature: chi-squared + JS on category frequencies
            ref_strs = [str(v) for v in ref_values]
            cur_strs = [str(v) for v in cur_values]
            drift_scores.append(self._compute_chi_squared(ref_strs, cur_strs))
            drift_scores.append(self._compute_js_categorical(ref_strs, cur_strs))

        return FeatureDriftResult(
            feature_name=feature_name,
            feature_group=feature_group,
            feature_dtype=inferred_dtype.value,
            reference_start=reference_start,
            reference_end=reference_end,
            current_start=current_start,
            current_end=current_end,
            drift_scores=drift_scores,
            reference_stats=ref_stats,
            current_stats=cur_stats,
            reference_count=len(ref_values),
            current_count=len(cur_values),
        )

    def compare_distributions(
        self,
        reference: list[float],
        current: list[float],
        feature_name: str = "unknown",
    ) -> list[DriftScore]:
        """Compare two raw distributions and return all applicable drift scores.

        Convenience method for testing drift without loading from the store.

        Args:
            reference: Reference distribution values.
            current: Current distribution values.
            feature_name: Name used in logging messages.

        Returns:
            List of DriftScore for each method applied.
        """
        if len(reference) < 2 or len(current) < 2:
            logger.warning("Too few samples for drift comparison on '%s'", feature_name)
            return []
        ref_arr = np.array(reference, dtype=float)
        cur_arr = np.array(current, dtype=float)
        return [
            self._compute_psi(ref_arr, cur_arr),
            self._compute_ks(ref_arr, cur_arr),
            self._compute_js(ref_arr, cur_arr),
        ]

    # ------------------------------------------------------------------
    # Statistical test implementations
    # ------------------------------------------------------------------

    def _compute_psi(self, reference: np.ndarray, current: np.ndarray) -> DriftScore:
        """Compute Population Stability Index (PSI).

        PSI = sum((actual% - expected%) * ln(actual%/expected%))
        Bins are determined from the reference distribution using equal-frequency buckets.

        Args:
            reference: Reference distribution values.
            current: Current distribution values.

        Returns:
            DriftScore with PSI score and threshold.
        """
        # Use quantile-based bins from reference to handle skewed distributions
        quantiles = np.linspace(0, 100, self._n_bins + 1)
        bin_edges = np.percentile(reference, quantiles)
        bin_edges = np.unique(bin_edges)  # Remove duplicate edges

        if len(bin_edges) < 2:
            return DriftScore(
                method=DriftMethod.PSI,
                score=0.0,
                threshold=self._psi_threshold,
                is_drifted=False,
                details={"error": "insufficient bin edges"},
            )

        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        cur_counts, _ = np.histogram(current, bins=bin_edges)

        # Add small epsilon to avoid division by zero and log(0)
        eps = 1e-6
        ref_pct = (ref_counts + eps) / (len(reference) + eps * len(ref_counts))
        cur_pct = (cur_counts + eps) / (len(current) + eps * len(cur_counts))

        psi_values = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
        psi = float(np.sum(psi_values))

        severity = (
            DriftSeverity.HIGH
            if psi > _PSI_THRESHOLD_HIGH
            else (
                DriftSeverity.MEDIUM
                if psi > self._psi_threshold
                else DriftSeverity.NONE
            )
        )

        return DriftScore(
            method=DriftMethod.PSI,
            score=round(psi, 6),
            threshold=self._psi_threshold,
            is_drifted=psi > self._psi_threshold,
            details={
                "n_bins": len(bin_edges) - 1,
                "severity_label": severity.value,
                "psi_high_threshold": _PSI_THRESHOLD_HIGH,
            },
        )

    def _compute_ks(self, reference: np.ndarray, current: np.ndarray) -> DriftScore:
        """Compute Kolmogorov-Smirnov two-sample test.

        Args:
            reference: Reference distribution values.
            current: Current distribution values.

        Returns:
            DriftScore with KS statistic and p-value.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ks_stat, p_value = stats.ks_2samp(reference, current)

        return DriftScore(
            method=DriftMethod.KS_TEST,
            score=round(float(ks_stat), 6),
            threshold=self._ks_alpha,
            is_drifted=p_value < self._ks_alpha,
            p_value=round(float(p_value), 6),
            details={
                "interpretation": (
                    "distributions differ significantly"
                    if p_value < self._ks_alpha
                    else "distributions are similar"
                )
            },
        )

    def _compute_js(self, reference: np.ndarray, current: np.ndarray) -> DriftScore:
        """Compute Jensen-Shannon divergence between histograms.

        JS divergence is symmetric and bounded in [0, 1].
        Unlike KL divergence, JS handles zero probabilities gracefully.

        Args:
            reference: Reference distribution values.
            current: Current distribution values.

        Returns:
            DriftScore with JS divergence value.
        """
        combined_min = min(reference.min(), current.min())
        combined_max = max(reference.max(), current.max())

        if combined_min == combined_max:
            return DriftScore(
                method=DriftMethod.JS_DIVERGENCE,
                score=0.0,
                threshold=self._js_threshold,
                is_drifted=False,
                details={"note": "constant distribution"},
            )

        bins = np.linspace(combined_min, combined_max, self._n_bins + 1)
        ref_hist, _ = np.histogram(reference, bins=bins, density=False)
        cur_hist, _ = np.histogram(current, bins=bins, density=False)

        eps = 1e-9
        ref_prob = (ref_hist + eps) / (ref_hist.sum() + eps * len(ref_hist))
        cur_prob = (cur_hist + eps) / (cur_hist.sum() + eps * len(cur_hist))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            js_div = float(jensenshannon(ref_prob, cur_prob, base=2))

        # JS divergence with base=2 is bounded in [0, 1]
        js_div = min(js_div, 1.0)

        return DriftScore(
            method=DriftMethod.JS_DIVERGENCE,
            score=round(js_div, 6),
            threshold=self._js_threshold,
            is_drifted=js_div > self._js_threshold,
            details={"n_bins": self._n_bins},
        )

    def _compute_chi_squared(
        self, reference: list[str], current: list[str]
    ) -> DriftScore:
        """Compute chi-squared test for categorical feature drift.

        Args:
            reference: Reference category labels.
            current: Current category labels.

        Returns:
            DriftScore with chi-squared statistic and p-value.
        """
        all_categories = sorted(set(reference) | set(current))
        ref_counts = pd.Series(reference).value_counts()
        cur_counts = pd.Series(current).value_counts()

        ref_freq = np.array([ref_counts.get(c, 0) for c in all_categories], dtype=float)
        cur_freq = np.array([cur_counts.get(c, 0) for c in all_categories], dtype=float)

        # Normalize reference to match current total
        if ref_freq.sum() > 0 and cur_freq.sum() > 0:
            expected = ref_freq / ref_freq.sum() * cur_freq.sum()
            expected = np.where(expected < 1, 1, expected)  # Avoid zero expected
        else:
            return DriftScore(
                method=DriftMethod.CHI_SQUARED,
                score=0.0,
                threshold=self._chi_alpha,
                is_drifted=False,
                details={"error": "empty distribution"},
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chi2, p_value = stats.chisquare(f_obs=cur_freq, f_exp=expected)

        return DriftScore(
            method=DriftMethod.CHI_SQUARED,
            score=round(float(chi2), 6),
            threshold=self._chi_alpha,
            is_drifted=p_value < self._chi_alpha,
            p_value=round(float(p_value), 6),
            details={
                "n_categories": len(all_categories),
                "top_categories": all_categories[:5],
            },
        )

    def _compute_js_categorical(
        self, reference: list[str], current: list[str]
    ) -> DriftScore:
        """Compute JS divergence for categorical features.

        Args:
            reference: Reference category labels.
            current: Current category labels.

        Returns:
            DriftScore with JS divergence based on category frequencies.
        """
        all_categories = sorted(set(reference) | set(current))
        eps = 1e-9

        ref_counts = pd.Series(reference).value_counts()
        cur_counts = pd.Series(current).value_counts()

        ref_freq = np.array(
            [ref_counts.get(c, 0) + eps for c in all_categories], dtype=float
        )
        cur_freq = np.array(
            [cur_counts.get(c, 0) + eps for c in all_categories], dtype=float
        )

        ref_prob = ref_freq / ref_freq.sum()
        cur_prob = cur_freq / cur_freq.sum()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            js_div = float(jensenshannon(ref_prob, cur_prob, base=2))

        js_div = min(js_div, 1.0)

        return DriftScore(
            method=DriftMethod.JS_DIVERGENCE,
            score=round(js_div, 6),
            threshold=self._js_threshold,
            is_drifted=js_div > self._js_threshold,
            details={"n_categories": len(all_categories)},
        )

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_stats(values: list) -> dict:
        """Compute descriptive statistics for a list of values.

        Args:
            values: List of numeric values.

        Returns:
            Dict with count, mean, std, min, max, p25, p50, p75, null_count.
        """
        if not values:
            return {"count": 0, "null_count": 0}

        numeric_vals = []
        null_count = 0
        for v in values:
            if v is None:
                null_count += 1
            else:
                try:
                    numeric_vals.append(float(v))
                except (TypeError, ValueError):
                    null_count += 1

        if not numeric_vals:
            return {"count": len(values), "null_count": null_count}

        arr = np.array(numeric_vals)
        return {
            "count": len(values),
            "non_null_count": len(numeric_vals),
            "null_count": null_count,
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
            "p25": round(float(np.percentile(arr, 25)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p75": round(float(np.percentile(arr, 75)), 4),
        }

    @staticmethod
    def _infer_dtype(values: list) -> FeatureDtype:
        """Infer FeatureDtype from a list of sample values.

        Args:
            values: Sample values to inspect.

        Returns:
            Most appropriate FeatureDtype for the given values.
        """
        for v in values:
            if v is None:
                continue
            if isinstance(v, bool):
                return FeatureDtype.BOOLEAN
            if isinstance(v, (int, float)):
                return FeatureDtype.FLOAT
            if isinstance(v, dict):
                return FeatureDtype.JSON
            return FeatureDtype.STRING
        return FeatureDtype.FLOAT
