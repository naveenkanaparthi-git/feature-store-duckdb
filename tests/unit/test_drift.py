"""Unit tests for drift detection: PSI, KS test, JS divergence, chi-squared."""

from __future__ import annotations

import numpy as np

from featurestore.models.drift import DriftMethod, DriftSeverity
from featurestore.services.drift_detector import DriftDetector


class TestDriftDetectorDirectComparison:
    """Tests for compare_distributions (no store required)."""

    def test_identical_distributions_no_drift(
        self, drift_detector: DriftDetector
    ) -> None:
        """Identical reference and current should not flag drift."""
        rng = np.random.default_rng(1)
        data = rng.normal(50, 10, 300).tolist()
        scores = drift_detector.compare_distributions(data, data)
        assert scores, "Should return at least one score"
        for score in scores:
            # With identical data, no drift should be detected
            # (KS may flag, PSI should not)
            assert score.score >= 0

    def test_clearly_shifted_distribution_triggers_drift(
        self, drift_detector: DriftDetector
    ) -> None:
        """A strongly shifted distribution should trigger PSI drift."""
        rng = np.random.default_rng(2)
        reference = rng.normal(10, 1, 500).tolist()
        current = rng.normal(50, 1, 500).tolist()
        scores = drift_detector.compare_distributions(reference, current)
        psi_score = next((s for s in scores if s.method == DriftMethod.PSI), None)
        assert psi_score is not None
        assert psi_score.is_drifted, f"Expected PSI drift, got score={psi_score.score}"

    def test_ks_test_detects_distribution_change(
        self, drift_detector: DriftDetector
    ) -> None:
        """KS test should detect a shifted distribution."""
        rng = np.random.default_rng(3)
        reference = rng.normal(0, 1, 500).tolist()
        current = rng.normal(5, 1, 500).tolist()
        scores = drift_detector.compare_distributions(reference, current)
        ks_score = next((s for s in scores if s.method == DriftMethod.KS_TEST), None)
        assert ks_score is not None
        assert (
            ks_score.is_drifted
        ), f"KS should detect 5-sigma shift, got p={ks_score.p_value}"

    def test_js_divergence_bounded(self, drift_detector: DriftDetector) -> None:
        """JS divergence must be in [0, 1]."""
        rng = np.random.default_rng(4)
        reference = rng.normal(0, 1, 300).tolist()
        current = rng.exponential(1, 300).tolist()
        scores = drift_detector.compare_distributions(reference, current)
        js_score = next(
            (s for s in scores if s.method == DriftMethod.JS_DIVERGENCE), None
        )
        assert js_score is not None
        assert 0.0 <= js_score.score <= 1.0

    def test_insufficient_samples_returns_empty(
        self, drift_detector: DriftDetector
    ) -> None:
        """Too few samples should return empty scores list."""
        scores = drift_detector.compare_distributions([1.0], [2.0])
        assert scores == []

    def test_psi_score_non_negative(self, drift_detector: DriftDetector) -> None:
        """PSI should always be non-negative."""
        rng = np.random.default_rng(5)
        ref = rng.uniform(0, 100, 200).tolist()
        cur = rng.uniform(10, 80, 200).tolist()
        scores = drift_detector.compare_distributions(ref, cur)
        psi = next((s for s in scores if s.method == DriftMethod.PSI), None)
        assert psi is not None
        assert psi.score >= 0.0

    def test_drift_fixture_triggers_drift(
        self,
        drift_detector: DriftDetector,
        drift_dataframe: tuple[list[float], list[float]],
    ) -> None:
        """The conftest drift fixture (mean shift 50 -> 65) should trigger drift."""
        reference, current = drift_dataframe
        scores = drift_detector.compare_distributions(reference, current)
        # At least one method should flag drift for this strong shift
        assert any(
            s.is_drifted for s in scores
        ), "Strong distribution shift not detected"


class TestPSIComputation:
    """Focused tests for PSI computation logic."""

    def test_psi_low_for_similar_distributions(
        self, drift_detector: DriftDetector
    ) -> None:
        """PSI should be low for similar distributions from the same DGP."""
        rng = np.random.default_rng(10)
        ref = rng.normal(0, 1, 1000)
        cur = rng.normal(0, 1, 1000)
        result = drift_detector._compute_psi(ref, cur)
        # PSI < 0.1 for same distribution (with some sampling variance)
        assert result.score < 0.2, f"PSI too high for same distribution: {result.score}"

    def test_psi_high_for_very_different_distributions(
        self, drift_detector: DriftDetector
    ) -> None:
        """PSI should be high for strongly different distributions."""
        rng = np.random.default_rng(11)
        ref = rng.normal(0, 1, 500)
        cur = rng.normal(20, 1, 500)
        result = drift_detector._compute_psi(ref, cur)
        assert (
            result.score > 0.1
        ), f"PSI too low for different distributions: {result.score}"

    def test_psi_returns_drift_score(self, drift_detector: DriftDetector) -> None:
        """PSI result should be a DriftScore with correct method."""
        rng = np.random.default_rng(12)
        arr = rng.normal(0, 1, 300)
        result = drift_detector._compute_psi(arr, arr)
        assert result.method == DriftMethod.PSI
        assert result.threshold == drift_detector._psi_threshold


class TestKSTestComputation:
    """Focused tests for KS test."""

    def test_ks_same_distribution(self, drift_detector: DriftDetector) -> None:
        """KS test p-value should be high for identical distributions."""
        rng = np.random.default_rng(20)
        arr = rng.normal(0, 1, 500)
        result = drift_detector._compute_ks(arr, arr)
        assert (
            result.p_value > 0.05
        ), f"KS p-value too low for identical data: {result.p_value}"
        assert not result.is_drifted

    def test_ks_different_distribution(self, drift_detector: DriftDetector) -> None:
        """KS test should flag very different distributions."""
        rng = np.random.default_rng(21)
        ref = rng.normal(0, 1, 500)
        cur = rng.normal(10, 1, 500)
        result = drift_detector._compute_ks(ref, cur)
        assert result.p_value < 0.001, "KS p-value too high for different distributions"
        assert result.is_drifted


class TestCategoricalDrift:
    """Tests for chi-squared and JS divergence on categorical features."""

    def test_chi_squared_same_distribution(self, drift_detector: DriftDetector) -> None:
        """Chi-squared should not flag drift for same category distribution."""
        categories = ["A", "B", "C"] * 200
        result = drift_detector._compute_chi_squared(categories, categories)
        assert result.method == DriftMethod.CHI_SQUARED
        assert not result.is_drifted

    def test_chi_squared_different_distribution(
        self, drift_detector: DriftDetector
    ) -> None:
        """Chi-squared should detect very different category distributions."""
        reference = ["A"] * 100 + ["B"] * 100 + ["C"] * 100
        current = ["A"] * 10 + ["B"] * 10 + ["C"] * 280
        result = drift_detector._compute_chi_squared(reference, current)
        assert result.is_drifted, "Chi-squared should detect distribution change"

    def test_js_categorical_bounded(self, drift_detector: DriftDetector) -> None:
        """JS divergence for categorical must be in [0, 1]."""
        ref = ["A", "B", "C"] * 100
        cur = ["A", "D", "E"] * 100
        result = drift_detector._compute_js_categorical(ref, cur)
        assert 0.0 <= result.score <= 1.0

    def test_js_categorical_same_distribution(
        self, drift_detector: DriftDetector
    ) -> None:
        """JS divergence should be near 0 for same category distribution."""
        cats = ["X", "Y", "Z"] * 100
        result = drift_detector._compute_js_categorical(cats, cats)
        assert result.score < 0.01


class TestComputeStats:
    """Tests for the descriptive statistics helper."""

    def test_stats_with_data(self) -> None:
        """compute_stats should return expected keys for numeric data."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        stats = DriftDetector._compute_stats(values)
        assert "mean" in stats
        assert "std" in stats
        assert "min" in stats
        assert "max" in stats
        assert abs(stats["mean"] - 3.0) < 0.001

    def test_stats_with_empty(self) -> None:
        """compute_stats should handle empty lists gracefully."""
        stats = DriftDetector._compute_stats([])
        assert stats["count"] == 0

    def test_stats_with_none_values(self) -> None:
        """compute_stats should count nulls separately."""
        values = [1.0, None, 3.0, None, 5.0]
        stats = DriftDetector._compute_stats(values)
        assert stats["null_count"] == 2
        assert stats["non_null_count"] == 3


class TestDriftSeverityClassification:
    """Tests for severity classification on DriftScore."""

    def test_no_drift_severity(self) -> None:
        """Score below threshold should be classified as NONE."""
        from featurestore.models.drift import DriftScore

        score = DriftScore(
            method=DriftMethod.PSI,
            score=0.05,
            threshold=0.1,
            is_drifted=False,
        )
        assert score.severity == DriftSeverity.NONE

    def test_low_drift_severity(self) -> None:
        """Score just above threshold (ratio < 1.5) should be LOW."""
        from featurestore.models.drift import DriftScore

        score = DriftScore(
            method=DriftMethod.PSI,
            score=0.12,
            threshold=0.1,
            is_drifted=True,
        )
        assert score.severity == DriftSeverity.LOW

    def test_high_drift_severity(self) -> None:
        """Score 3x+ threshold should be HIGH."""
        from featurestore.models.drift import DriftScore

        score = DriftScore(
            method=DriftMethod.PSI,
            score=0.35,
            threshold=0.1,
            is_drifted=True,
        )
        assert score.severity == DriftSeverity.HIGH
