"""Unit tests for Pydantic models."""

from __future__ import annotations

from datetime import datetime

import pytest

from featurestore.models.drift import (
    DriftMethod,
    DriftReport,
    DriftScore,
    FeatureDriftResult,
)
from featurestore.models.feature import (
    BatchFeatureResponse,
    FeatureDefinition,
    FeatureDtype,
    FeatureGroup,
    FeatureRequest,
    FeatureResponse,
    FeatureValue,
)


class TestFeatureDefinition:
    """Tests for FeatureDefinition model."""

    def test_valid_definition(self) -> None:
        """Valid feature definitions should instantiate without error."""
        feat = FeatureDefinition(
            name="user_age",
            group="user_profile",
            dtype=FeatureDtype.FLOAT,
            description="Age of the user in years",
        )
        assert feat.name == "user_age"
        assert feat.full_name == "user_profile.user_age"
        assert feat.is_active is True
        assert feat.version == 1

    def test_name_lowercased(self) -> None:
        """Feature and group names should be lowercased."""
        feat = FeatureDefinition(
            name="Age", group="UserProfile", dtype=FeatureDtype.STRING
        )
        assert feat.name == "age"
        assert feat.group == "userprofile"

    def test_invalid_name_raises(self) -> None:
        """Names with special characters should raise ValidationError."""
        with pytest.raises(Exception):
            FeatureDefinition(name="age!", group="profile", dtype=FeatureDtype.FLOAT)

    def test_full_name_property(self) -> None:
        """full_name should concatenate group.name."""
        feat = FeatureDefinition(name="score", group="ml", dtype=FeatureDtype.FLOAT)
        assert feat.full_name == "ml.score"

    def test_default_tags_empty(self) -> None:
        """Default tags should be an empty list."""
        feat = FeatureDefinition(name="x", group="g", dtype=FeatureDtype.INTEGER)
        assert feat.tags == []


class TestFeatureGroup:
    """Tests for FeatureGroup model."""

    def test_add_feature(self) -> None:
        """add_feature should append to the features list."""
        group = FeatureGroup(name="payments", description="Payment features")
        feat = FeatureDefinition(
            name="amount", group="payments", dtype=FeatureDtype.FLOAT
        )
        group.add_feature(feat)
        assert len(group.features) == 1
        assert group.get_feature("amount") is not None

    def test_add_duplicate_feature_raises(self) -> None:
        """Adding a feature with a duplicate name should raise ValueError."""
        group = FeatureGroup(name="payments", description="")
        feat = FeatureDefinition(
            name="amount", group="payments", dtype=FeatureDtype.FLOAT
        )
        group.add_feature(feat)
        with pytest.raises(ValueError, match="already exists"):
            group.add_feature(feat)

    def test_get_feature_missing_returns_none(self) -> None:
        """get_feature for a non-existent feature should return None."""
        group = FeatureGroup(name="empty_group", description="")
        assert group.get_feature("nonexistent") is None

    def test_feature_names_sorted(self) -> None:
        """feature_names() should return a sorted list."""
        group = FeatureGroup(
            name="g",
            features=[
                FeatureDefinition(
                    name="z_feature", group="g", dtype=FeatureDtype.FLOAT
                ),
                FeatureDefinition(
                    name="a_feature", group="g", dtype=FeatureDtype.FLOAT
                ),
                FeatureDefinition(
                    name="m_feature", group="g", dtype=FeatureDtype.FLOAT
                ),
            ],
        )
        names = group.feature_names()
        assert names == sorted(names)

    def test_invalid_group_name_raises(self) -> None:
        """Group names with invalid characters should fail validation."""
        with pytest.raises(Exception):
            FeatureGroup(name="my group!", description="")


class TestFeatureValue:
    """Tests for FeatureValue model."""

    def test_full_feature_name(self) -> None:
        """full_feature_name should return group.name."""
        fv = FeatureValue(
            entity_id="e1",
            feature_name="age",
            feature_group="user_profile",
            value=25.0,
            dtype=FeatureDtype.FLOAT,
        )
        assert fv.full_feature_name == "user_profile.age"

    def test_none_value_allowed(self) -> None:
        """Null feature values should be valid."""
        fv = FeatureValue(
            entity_id="e1",
            feature_name="score",
            feature_group="ml",
            value=None,
            dtype=FeatureDtype.FLOAT,
        )
        assert fv.value is None


class TestFeatureRequest:
    """Tests for FeatureRequest model."""

    def test_valid_request(self) -> None:
        """Valid request with entity IDs and feature names."""
        req = FeatureRequest(
            entity_ids=["u1", "u2"],
            feature_names=["user_profile.age"],
        )
        assert len(req.entity_ids) == 2
        assert req.as_of is None

    def test_empty_entity_ids_raises(self) -> None:
        """Empty entity_ids should fail validation."""
        with pytest.raises(Exception):
            FeatureRequest(entity_ids=[], feature_names=["profile.age"])

    def test_empty_feature_names_raises(self) -> None:
        """Empty feature_names should fail validation."""
        with pytest.raises(Exception):
            FeatureRequest(entity_ids=["u1"], feature_names=[])


class TestBatchFeatureResponse:
    """Tests for BatchFeatureResponse aggregation."""

    def test_from_responses(self) -> None:
        """from_responses should compute correct aggregated statistics."""
        responses = [
            FeatureResponse(
                entity_id="u1",
                features={"g.f1": 1.0, "g.f2": 2.0},
                missing_features=[],
            ),
            FeatureResponse(
                entity_id="u2",
                features={"g.f1": 3.0},
                missing_features=["g.f2"],
            ),
        ]
        batch = BatchFeatureResponse.from_responses(responses)
        assert batch.total_entities == 2
        assert batch.features_served == 3
        assert batch.missing_rate == pytest.approx(1 / 4)

    def test_from_empty_responses(self) -> None:
        """from_responses with empty list should not raise."""
        batch = BatchFeatureResponse.from_responses([])
        assert batch.total_entities == 0
        assert batch.features_served == 0
        assert batch.missing_rate == 0.0


class TestDriftModels:
    """Tests for drift-related Pydantic models."""

    def test_feature_drift_result_computed_fields(self) -> None:
        """FeatureDriftResult should compute overall_severity and is_drifted."""
        score = DriftScore(
            method=DriftMethod.PSI,
            score=0.3,
            threshold=0.1,
            is_drifted=True,
        )
        result = FeatureDriftResult(
            feature_name="age",
            feature_group="user_profile",
            reference_start=datetime(2024, 1, 1),
            reference_end=datetime(2024, 1, 31),
            current_start=datetime(2024, 2, 1),
            current_end=datetime(2024, 2, 7),
            drift_scores=[score],
        )
        assert result.is_drifted is True
        assert result.full_feature_name == "user_profile.age"

    def test_drift_report_drift_rate(self) -> None:
        """DriftReport should compute drift_rate correctly."""
        report = DriftReport(
            feature_group="g",
            reference_window_days=30,
            current_window_days=7,
            total_features_checked=8,
            drifted_features=2,
        )
        assert report.drift_rate == pytest.approx(0.25)
        assert report.overall_health == "degraded"

    def test_drift_report_healthy(self) -> None:
        """DriftReport with 0 drifted features should be healthy."""
        report = DriftReport(
            feature_group="g",
            reference_window_days=30,
            current_window_days=7,
            total_features_checked=5,
            drifted_features=0,
        )
        assert report.drift_rate == 0.0
        assert report.overall_health == "healthy"

    def test_drift_score_get_method(self) -> None:
        """FeatureDriftResult.get_score should return correct method score."""
        psi_score = DriftScore(
            method=DriftMethod.PSI, score=0.2, threshold=0.1, is_drifted=True
        )
        ks_score = DriftScore(
            method=DriftMethod.KS_TEST,
            score=0.5,
            threshold=0.05,
            is_drifted=True,
            p_value=0.001,
        )
        result = FeatureDriftResult(
            feature_name="x",
            feature_group="g",
            reference_start=datetime(2024, 1, 1),
            reference_end=datetime(2024, 1, 31),
            current_start=datetime(2024, 2, 1),
            current_end=datetime(2024, 2, 7),
            drift_scores=[psi_score, ks_score],
        )
        found = result.get_score(DriftMethod.PSI)
        assert found is not None
        assert found.score == 0.2
        assert result.get_score(DriftMethod.JS_DIVERGENCE) is None
