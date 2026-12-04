"""Versioned SI contracts for an annular-sector research design.

Validation establishes consistent inputs only. Geometry topology and numerical
quality require separate, real kernel/mesher checks on the execution machine.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..contracts import ImmutableContractModel, Text

Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,63}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]
Finite = Annotated[float, Field(allow_inf_nan=False, strict=True)]
Count = Annotated[int, Field(gt=0, le=100000, strict=True)]


def unique(values, label):
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {label}")


class Evidence(ImmutableContractModel):
    source_id: Name
    source_sha256: Digest
    locator: Text
    note: Text


class DesignBasis(ImmutableContractModel):
    schema_version: Literal["annular-basis-v1"] = "annular-basis-v1"
    purpose: Literal["synthetic_contract_test", "research_design"]
    fuel: Text
    air_mass_flow_full_kg_s: Positive
    fuel_mass_flow_full_kg_s: Positive
    inlet_temperature_k: Positive
    inlet_temperature_kind: Literal["total", "static"]
    outlet_pressure_absolute_pa: Positive
    injector_count_full: Count
    sector_count: Count
    rotational_repeat_confirmed: bool = Field(strict=True)
    repeat_evidence: Text
    target_air_split: dict[Name, Positive] = Field(min_length=1)
    assumptions: list[Text] = Field(min_length=1)
    unresolved_questions: list[Text]
    evidence: list[Evidence] = Field(min_length=1)

    @model_validator(mode="after")
    def consistency(self):
        if self.injector_count_full % self.sector_count:
            raise ValueError("injectors must repeat exactly in each sector")
        if not math.isclose(sum(self.target_air_split.values()), 1.0, abs_tol=1e-8, rel_tol=0):
            raise ValueError("target air fractions must sum to one; never auto-normalize")
        if self.sector_count > 1 and not self.rotational_repeat_confirmed:
            raise ValueError("sector reduction requires explicit rotational repeat evidence")
        return self

    def sector_operating_point(self):
        return {
            "angle_deg": 360 / self.sector_count,
            "injectors": self.injector_count_full // self.sector_count,
            "air_mass_flow_kg_s": self.air_mass_flow_full_kg_s / self.sector_count,
            "fuel_mass_flow_kg_s": self.fuel_mass_flow_full_kg_s / self.sector_count,
            "inlet_temperature_k": self.inlet_temperature_k,
            "inlet_temperature_kind": self.inlet_temperature_kind,
            "outlet_pressure_absolute_pa": self.outlet_pressure_absolute_pa,
        }


class Section(ImmutableContractModel):
    z_m: Finite
    inner_radius_m: Positive
    outer_radius_m: Positive

    @model_validator(mode="after")
    def radii(self):
        if self.inner_radius_m >= self.outer_radius_m:
            raise ValueError("inner radius must be below outer radius")
        return self


class AnnularWall(ImmutableContractModel):
    component_id: Name
    role: Literal["inner_casing", "outer_casing", "inner_liner", "outer_liner"]
    sections: list[Section] = Field(min_length=2, max_length=100)

    @model_validator(mode="after")
    def axial_order(self):
        if any(a.z_m >= b.z_m for a, b in zip(self.sections, self.sections[1:])):
            raise ValueError("wall stations must be strictly increasing")
        return self

    def radii_at(self, z):
        for first, second in zip(self.sections, self.sections[1:]):
            if first.z_m <= z <= second.z_m:
                weight = (z - first.z_m) / (second.z_m - first.z_m)
                return tuple(
                    getattr(first, field) * (1 - weight) + getattr(second, field) * weight
                    for field in ("inner_radius_m", "outer_radius_m")
                )
        raise ValueError("axial coordinate outside wall profile")


class HolePattern(ImmutableContractModel):
    feature_id: Name
    wall_id: Name
    role: Literal["primary", "dilution", "cooling"]
    axial_position_m: Finite
    diameter_m: Positive
    count_full: Count
    phase_deg: Annotated[float, Field(ge=0, lt=360, allow_inf_nan=False, strict=True)]
    # Direction is relative to inward wall normal. Zero is a radial hole.
    tilt_from_inward_normal_deg: Annotated[
        float, Field(ge=0, lt=90, allow_inf_nan=False, strict=True)
    ]
    tangent_direction: Literal["axial_positive", "axial_negative", "circumferential"]


class SwirlerStage(ImmutableContractModel):
    stage_id: Name
    hub_radius_m: Positive
    tip_radius_m: Positive
    axial_length_m: Positive
    blade_count: Count
    blade_thickness_m: Positive
    blade_angle_deg: Annotated[float, Field(gt=0, lt=90, allow_inf_nan=False, strict=True)]
    rotation: Literal["clockwise", "counterclockwise"]

    @model_validator(mode="after")
    def opening(self):
        if self.hub_radius_m >= self.tip_radius_m:
            raise ValueError("swirler hub radius must be below tip radius")
        projected_area = math.pi * (self.tip_radius_m**2 - self.hub_radius_m**2) * math.cos(
            math.radians(self.blade_angle_deg)
        ) - self.blade_count * self.blade_thickness_m * (self.tip_radius_m - self.hub_radius_m)
        if projected_area <= 0:
            raise ValueError("swirler projected opening is blocked")
        return self


class InjectorAssembly(ImmutableContractModel):
    pitch_radius_m: Positive
    dome_z_m: Finite
    phase_deg: Annotated[float, Field(ge=0, lt=360, allow_inf_nan=False, strict=True)]
    nozzle_radius_m: Positive
    stages: list[SwirlerStage] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def stages_fit(self):
        unique([s.stage_id for s in self.stages], "swirler stages")
        last_tip = self.nozzle_radius_m
        for stage in self.stages:
            if stage.hub_radius_m <= last_tip:
                raise ValueError("nozzle and concentric swirler stages must have clearance")
            last_tip = stage.tip_radius_m
        return self


class StageMount(ImmutableContractModel):
    stage_id: Name
    sleeve_thickness_m: Positive
    blade_phase_deg: Annotated[float, Field(ge=0, lt=360, allow_inf_nan=False, strict=True)]


class AssemblyGeometry(ImmutableContractModel):
    """An explicitly selected idealized cold-flow construction, never a default."""

    schema_version: Literal["annular-assembly-v1"] = "annular-assembly-v1"
    template: Literal["flat_dome_concentric_axial_swirlers"]
    dome_reference: Literal["upstream_face"]
    stage_mounting: Literal["upstream_ending_at_dome"]
    blade_model: Literal["flat_vane_constant_angle"]
    blade_angle_reference: Literal["positive_z_axis"]
    rotation_view: Literal["from_downstream_toward_upstream"]
    nozzle_model: Literal["closed_cylinder_cold_flow"]
    inlet_z_m: Finite
    outlet_z_m: Finite
    nozzle_upstream_z_m: Finite
    rear_seal_thickness_m: Positive
    stage_mounts: list[StageMount] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def mounting_ids(self):
        unique([s.stage_id for s in self.stage_mounts], "stage mounts")
        return self


class CombustorDesign(ImmutableContractModel):
    schema_version: Literal["annular-design-v1"] = "annular-design-v1"
    template: Literal["annular_sector"]
    length_unit: Literal["m"]
    axis: Literal["z"]
    walls: list[AnnularWall] = Field(min_length=4, max_length=4)
    hole_patterns: list[HolePattern] = Field(min_length=1, max_length=100)
    injector: InjectorAssembly
    dome_thickness_m: Positive
    assembly: AssemblyGeometry | None = None
    # Missing geometry details remain visible; a contract is not a CAD recipe.
    unresolved_geometry: list[Text]
    evidence: list[Evidence] = Field(min_length=1)

    @model_validator(mode="after")
    def geometry_references(self):
        unique([w.component_id for w in self.walls], "wall IDs")
        unique([w.role for w in self.walls], "wall roles")
        unique([p.feature_id for p in self.hole_patterns], "hole IDs")
        lookup = {w.component_id: w for w in self.walls}
        roles = {w.role: w for w in self.walls}
        ordered = [
            roles[role] for role in ("inner_casing", "inner_liner", "outer_liner", "outer_casing")
        ]
        start = max(w.sections[0].z_m for w in ordered)
        end = min(w.sections[-1].z_m for w in ordered)
        if start >= end:
            raise ValueError("walls have no common combustor axial interval")
        stations = {start, end} | {
            s.z_m for w in ordered for s in w.sections if start <= s.z_m <= end
        }
        # Piecewise-linear profiles: checking the union of knots detects crossings
        # over the common axial interval without invoking a geometry kernel.
        for z in stations:
            bounds = [w.radii_at(z) for w in ordered]
            if any(a[1] >= b[0] for a, b in zip(bounds, bounds[1:])):
                raise ValueError("nested casing/liner profiles overlap or close a flow passage")
        if not start <= self.injector.dome_z_m <= end:
            raise ValueError("injector dome must lie within the common wall interval")
        inner = roles["inner_liner"].radii_at(self.injector.dome_z_m)[1]
        outer = roles["outer_liner"].radii_at(self.injector.dome_z_m)[0]
        tip = self.injector.stages[-1].tip_radius_m
        pitch = self.injector.pitch_radius_m
        if pitch - tip <= inner or pitch + tip >= outer:
            raise ValueError("injector envelope does not fit between liner walls")
        for pattern in self.hole_patterns:
            wall = lookup.get(pattern.wall_id)
            if wall is None or wall.role not in {"inner_liner", "outer_liner"}:
                raise ValueError("holes must reference an existing liner wall")
            if not wall.sections[0].z_m < pattern.axial_position_m < wall.sections[-1].z_m:
                raise ValueError("hole centre lies outside its wall axial range")
        return self


class Boundary(ImmutableContractModel):
    name: Name
    kind: Literal["air_inlet", "outlet", "wall", "periodic"]
    surface_id: Name
    region_id: Name


class PeriodicPair(ImmutableContractModel):
    first: Name
    second: Name
    transform: Literal["rotation_about_z"]
    angle_deg: Positive
    interface: Literal["cyclic", "cyclicAMI"]


class AssemblySurfaceBinding(ImmutableContractModel):
    surface_id: Name
    selector: Literal[
        "total_air_inlet", "combustor_outlet", "all_wetted_walls", "periodic_low", "periodic_high"
    ]


class FlowBranchBinding(ImmutableContractModel):
    branch_name: Name
    hole_pattern_ids: list[Name] = Field(max_length=100)
    swirler_stage_ids: list[Name] = Field(max_length=4)

    @model_validator(mode="after")
    def one_feature_family(self):
        if bool(self.hole_pattern_ids) == bool(self.swirler_stage_ids):
            raise ValueError("flow branch requires exactly one nonempty feature family")
        unique(self.hole_pattern_ids, "branch hole patterns")
        unique(self.swirler_stage_ids, "branch swirler stages")
        return self


class AssemblyInterfaces(ImmutableContractModel):
    schema_version: Literal["annular-interfaces-v1"] = "annular-interfaces-v1"
    boundary_bindings: list[AssemblySurfaceBinding] = Field(min_length=3, max_length=5)
    flow_branches: list[FlowBranchBinding] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def unique_bindings(self):
        unique([b.surface_id for b in self.boundary_bindings], "assembly boundary bindings")
        unique([b.selector for b in self.boundary_bindings], "assembly boundary selectors")
        unique([b.branch_name for b in self.flow_branches], "assembly flow branches")
        return self


class SimulationDomain(ImmutableContractModel):
    schema_version: Literal["annular-domain-v1"] = "annular-domain-v1"
    scope: Literal["plenum_and_combustor"]
    thermal_scope: Literal["fluid_only_adiabatic"]
    fluid_region_id: Name
    boundary_surfaces: list[Name] = Field(min_length=3)
    boundaries: list[Boundary] = Field(min_length=3)
    periodic_pairs: list[PeriodicPair]
    # Internal section integrals measure branch flows, not imposed branch inlets.
    flow_measurement_surfaces: dict[Name, Name] = Field(min_length=1)
    assembly_interfaces: AssemblyInterfaces | None = None

    @model_validator(mode="after")
    def boundary_coverage(self):
        unique(self.boundary_surfaces, "boundary surfaces")
        unique([b.name for b in self.boundaries], "boundary names")
        unique([b.surface_id for b in self.boundaries], "boundary surface assignments")
        if set(self.boundary_surfaces) != {b.surface_id for b in self.boundaries}:
            raise ValueError("every declared boundary surface must be assigned exactly once")
        if any(b.region_id != self.fluid_region_id for b in self.boundaries):
            raise ValueError("boundary references unknown fluid region")
        if sum(b.kind == "air_inlet" for b in self.boundaries) != 1:
            raise ValueError("first domain requires one total-air inlet")
        if sum(b.kind == "outlet" for b in self.boundaries) != 1:
            raise ValueError("first domain requires one outlet")
        if not any(b.kind == "wall" for b in self.boundaries):
            raise ValueError("domain requires wall boundaries")
        periodic = {b.name for b in self.boundaries if b.kind == "periodic"}
        paired = [name for pair in self.periodic_pairs for name in (pair.first, pair.second)]
        unique(paired, "periodic partners")
        if set(paired) != periodic:
            raise ValueError("periodic boundaries must have reciprocal unique partners")
        unique(list(self.flow_measurement_surfaces.values()), "flow measurement surfaces")
        if set(self.flow_measurement_surfaces.values()) & set(self.boundary_surfaces):
            raise ValueError("internal measurement surfaces cannot also be boundaries")
        return self


class MeshSpec(ImmutableContractModel):
    schema_version: Literal["annular-mesh-v1"] = "annular-mesh-v1"
    backend: Literal["snappyHexMesh"]
    length_unit: Literal["m"]
    base_cell_size_m: Positive
    hole_cells_across: Annotated[int, Field(ge=3, le=100, strict=True)]
    layer_count: Annotated[int, Field(ge=0, le=100, strict=True)]
    first_layer_height_m: Positive | None
    layer_expansion_ratio: Annotated[float, Field(ge=1, le=3, allow_inf_nan=False, strict=True)]
    max_non_orthogonality_deg: Annotated[
        float, Field(gt=0, lt=90, allow_inf_nan=False, strict=True)
    ]
    max_cells: Annotated[int, Field(ge=1000, le=1_000_000_000, strict=True)]
    refinement_surface_ids: list[Name] = Field(min_length=1)

    @model_validator(mode="after")
    def layer_contract(self):
        if (self.layer_count > 0) != (self.first_layer_height_m is not None):
            raise ValueError("first layer height must be supplied exactly when layers are enabled")
        unique(self.refinement_surface_ids, "refinement surfaces")
        return self


class ReferenceDecision(ImmutableContractModel):
    issue_id: Name
    disposition: Literal["adopt", "supply", "defer_out_of_scope"]
    rationale: Text
    evidence: list[Evidence] = Field(min_length=1)


class AdoptedReferenceValues(ImmutableContractModel):
    primary_air_fraction: Positive
    target_air_split: dict[Name, Positive] = Field(min_length=1)
    liner_length_m: Positive
    second_swirl_angle_deg: Annotated[float, Field(gt=0, lt=90, allow_inf_nan=False, strict=True)]
    sector_boundary: Literal["periodic", "full_annulus"]


class ReferenceResolution(ImmutableContractModel):
    schema_version: Literal["annular-reference-resolution-v1"] = "annular-reference-resolution-v1"
    source_id: Name
    source_sha256: Digest
    audit_sha256: Digest
    context_sha256: Digest
    scope: Literal["geometry_and_cold_flow"]
    adopted: AdoptedReferenceValues
    decisions: list[ReferenceDecision] = Field(min_length=1, max_length=30)

    @model_validator(mode="after")
    def decision_ids(self):
        unique([d.issue_id for d in self.decisions], "reference decisions")
        return self


class AnnularStudy(ImmutableContractModel):
    schema_version: Literal["annular-study-v1"] = "annular-study-v1"
    basis: DesignBasis
    design: CombustorDesign
    domain: SimulationDomain
    mesh: MeshSpec
    reference_resolution: ReferenceResolution | None = None

    @model_validator(mode="after")
    def cross_contract(self):
        if self.basis.purpose == "research_design" and any(
            e.source_sha256 == "0" * 64 for e in [*self.basis.evidence, *self.design.evidence]
        ):
            raise ValueError("research designs cannot use the synthetic zero-digest evidence")
        for row in self.design.hole_patterns:
            if row.count_full % self.basis.sector_count:
                raise ValueError("hole pattern does not repeat within the selected sector")
        injector = self.design.injector
        if self.basis.injector_count_full > 1:
            spacing = (
                2 * injector.pitch_radius_m * math.sin(math.pi / self.basis.injector_count_full)
            )
            if 2 * injector.stages[-1].tip_radius_m >= spacing:
                raise ValueError("adjacent injector envelopes overlap")
        pairs = self.domain.periodic_pairs
        if self.basis.sector_count == 1:
            if pairs:
                raise ValueError("full annulus must not declare sector periodic faces")
        elif len(pairs) != 1 or not math.isclose(
            pairs[0].angle_deg, 360 / self.basis.sector_count, abs_tol=1e-8, rel_tol=0
        ):
            raise ValueError("periodic rotation must match sector angle")
        if set(self.domain.flow_measurement_surfaces) != set(self.basis.target_air_split):
            raise ValueError("each target air branch requires an internal measurement surface")
        known = set(self.domain.boundary_surfaces) | set(
            self.domain.flow_measurement_surfaces.values()
        )
        if not set(self.mesh.refinement_surface_ids) <= known:
            raise ValueError("mesh refinement references unknown surface")
        # Import here keeps contract types independent of the derived-layout module.
        from .assembly import validate_assembly

        validate_assembly(self)
        return self
