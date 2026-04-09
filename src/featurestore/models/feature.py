"""Pydantic v2 models for feature definitions, values, and serving contracts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional, Union

from pydantic import BaseModel, Field, field_validator


class FeatureDtype(str, Enum):
    """Supported feature data types."""

    FLOAT = "float"
    INTEGER = "integer"
    STRING = "string"
    BOOLEAN = "boolean"
    JSON = "json"


class FeatureDefinition(BaseModel):
    """Schema and metadata for a single feature within a group.

    Defines what a feature is, its type, ownership, and versioning.
    Used by the registry to validate incoming data and enforce contracts.
    """

    name: str = Field(..., description="Unique feature name within the group")
    group: str = Field(..., description="Parent feature group name")
    dtype: FeatureDtype = Field(..., description="Data type of the feature values")
    description: str = Field(default="", description="Human-readable description")
    owner: str = Field(default="", description="Team or person responsible")
    tags: list[str] = Field(default_factory=list, description="Searchable tags")
    version: int = Field(default=1, ge=1, description="Schema version")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    is_active: bool = Field(default=True, description="Whether this feature is active")

    @field_validator("name", "group")
    @classmethod
    def validate_identifier(cls, v: str) -> str:
        """Ensure names are valid Python identifiers (alphanumeric + underscores)."""
        cleaned = v.replace("_", "").replace("-", "")
        if not cleaned.isalnum():
            raise ValueError(
                f"Invalid identifier '{v}': must contain only letters, digits, underscores, or hyphens"
            )
        return v.lower()

    @property
    def full_name(self) -> str:
        """Return fully-qualified feature name: group.name."""
        return f"{self.group}.{self.name}"


class FeatureGroup(BaseModel):
    """A logical grouping of related features sharing the same entity key.

    Groups represent a domain concept (e.g., 'user_profile', 'transaction_stats').
    All features within a group are retrieved together for an entity.
    """

    name: str = Field(..., description="Unique group name")
    description: str = Field(default="", description="Group description")
    entity_key: str = Field(
        default="entity_id", description="Primary entity identifier column"
    )
    features: list[FeatureDefinition] = Field(default_factory=list)
    owner: str = Field(default="", description="Group owner")
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    is_active: bool = Field(default=True)

    @field_validator("name")
    @classmethod
    def validate_group_name(cls, v: str) -> str:
        """Ensure group name is a valid identifier."""
        cleaned = v.replace("_", "").replace("-", "")
        if not cleaned.isalnum():
            raise ValueError(f"Invalid group name '{v}'")
        return v.lower()

    def get_feature(self, name: str) -> Optional[FeatureDefinition]:
        """Look up a feature definition by name within this group."""
        for feat in self.features:
            if feat.name == name:
                return feat
        return None

    def feature_names(self) -> list[str]:
        """Return sorted list of feature names in this group."""
        return sorted(f.name for f in self.features)

    def add_feature(self, feature: FeatureDefinition) -> None:
        """Add a feature definition to the group.

        Args:
            feature: The feature definition to add. Its group field must match this group's name.

        Raises:
            ValueError: If a feature with the same name already exists.
        """
        if self.get_feature(feature.name):
            raise ValueError(
                f"Feature '{feature.name}' already exists in group '{self.name}'"
            )
        feature.group = self.name
        self.features.append(feature)


class FeatureValue(BaseModel):
    """A single feature value for a specific entity at a specific time.

    Stored append-only in the feature store. Time-travel retrieval uses
    event_timestamp to return the most recent value as of a given point.
    """

    entity_id: str = Field(
        ..., description="Entity identifier (user_id, item_id, etc.)"
    )
    feature_name: str = Field(..., description="Feature name (without group prefix)")
    feature_group: str = Field(..., description="Feature group name")
    value: Optional[Union[float, int, str, bool, dict]] = Field(
        default=None, description="Feature value (None for null)"
    )
    dtype: FeatureDtype = Field(..., description="Data type of this value")
    event_timestamp: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this feature value became valid (business time)",
    )
    created_at: datetime = Field(
        default_factory=datetime.utcnow,
        description="When this record was written to the store",
    )
    version: int = Field(default=1, ge=1, description="Feature schema version")

    @property
    def full_feature_name(self) -> str:
        """Return fully-qualified feature name."""
        return f"{self.feature_group}.{self.feature_name}"


class FeatureRequest(BaseModel):
    """Request payload for feature serving (online or batch).

    Supports point-in-time correct retrieval via the as_of parameter.
    When as_of is None, returns the latest available value.
    """

    entity_ids: list[str] = Field(
        ..., min_length=1, description="List of entity IDs to serve"
    )
    feature_names: list[str] = Field(
        ...,
        min_length=1,
        description="Feature names to retrieve (format: group.feature)",
    )
    as_of: Optional[datetime] = Field(
        default=None,
        description="Point-in-time cutoff. None = latest. Used for training data generation.",
    )

    @field_validator("entity_ids", "feature_names")
    @classmethod
    def no_empty_strings(cls, v: list[str]) -> list[str]:
        """Ensure no empty strings in lists."""
        if any(s.strip() == "" for s in v):
            raise ValueError("Empty strings are not allowed")
        return v


class FeatureResponse(BaseModel):
    """Feature values for a single entity, returned by the serving layer."""

    entity_id: str
    features: dict[str, Any] = Field(
        default_factory=dict, description="feature_name -> value map"
    )
    as_of: Optional[datetime] = Field(
        default=None, description="Point-in-time cutoff used"
    )
    missing_features: list[str] = Field(
        default_factory=list, description="Features requested but not found"
    )
    latency_ms: float = Field(
        default=0.0, description="Serving latency in milliseconds"
    )


class BatchFeatureResponse(BaseModel):
    """Aggregated response for a batch feature serving request."""

    responses: list[FeatureResponse] = Field(default_factory=list)
    total_entities: int = Field(default=0)
    features_served: int = Field(default=0)
    missing_rate: float = Field(
        default=0.0, description="Fraction of (entity, feature) pairs with no value"
    )
    total_latency_ms: float = Field(default=0.0)

    @classmethod
    def from_responses(cls, responses: list[FeatureResponse]) -> "BatchFeatureResponse":
        """Construct a BatchFeatureResponse from a list of individual responses.

        Args:
            responses: Individual entity responses to aggregate.

        Returns:
            Aggregated batch response with computed statistics.
        """
        total_features = sum(
            len(r.features) + len(r.missing_features) for r in responses
        )
        total_missing = sum(len(r.missing_features) for r in responses)
        missing_rate = total_missing / total_features if total_features > 0 else 0.0
        total_latency = sum(r.latency_ms for r in responses)

        return cls(
            responses=responses,
            total_entities=len(responses),
            features_served=sum(len(r.features) for r in responses),
            missing_rate=missing_rate,
            total_latency_ms=total_latency,
        )
