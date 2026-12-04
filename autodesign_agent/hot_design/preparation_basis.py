"""Explicit hot A3/A4 design intents; no cold defaults or inferred physical regions."""

from typing import Literal

from pydantic import Field, model_validator

from ..simulation.hot.contracts import HotModel, Name, Positive, Vector
from .engineering import BasisEvidence


class ResolutionRegion(HotModel):
    region_id: Name
    purpose: Name
    anchor: Literal["injector", "ignition", "outlet", "hole_row"]
    feature_id: Name | None = None
    offset_m: Vector = (0, 0, 0)
    half_extent_m: tuple[Positive, Positive, Positive]
    max_cell_span_m: Positive
    evidence: BasisEvidence

    @model_validator(mode="after")
    def named_feature(self):
        if (self.anchor in {"injector", "hole_row"}) != (self.feature_id is not None):
            raise ValueError("HOT_REGION_ANCHOR_FEATURE_MISMATCH")
        return self


class WallMeshBasis(HotModel):
    treatment: Literal["sst_wall_functions"] = "sst_wall_functions"
    target_y_plus: tuple[Positive, Positive]
    reference_velocity_m_s: Positive
    kinematic_viscosity_m2_s: Positive
    skin_friction_coefficient_range: tuple[Positive, Positive]
    evidence: BasisEvidence

    @model_validator(mode="after")
    def ordered(self):
        if (self.target_y_plus[0] > self.target_y_plus[1]
                or self.skin_friction_coefficient_range[0] > self.skin_friction_coefficient_range[1]):
            raise ValueError("HOT_WALL_ESTIMATE_RANGE_REVERSED")
        return self


class PreparationBasis(HotModel):
    schema_version: Literal["hot-preparation-basis-v1"] = "hot-preparation-basis-v1"
    flow_domain: Literal["hot"] = "hot"
    regions: list[ResolutionRegion] = Field(min_length=1, max_length=8)
    wall: WallMeshBasis
    spray_envelope_length_m: Positive
    spray_evidence: BasisEvidence
    enforce_region_targets: bool = True

    @model_validator(mode="after")
    def unique_regions(self):
        if len({r.region_id for r in self.regions}) != len(self.regions):
            raise ValueError("HOT_DUPLICATE_RESOLUTION_REGION")
        return self
