"""SI-only hot contracts. Missing physical inputs are never filled by a model."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator, model_serializer

Positive = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
Name = Annotated[str, Field(min_length=1)]
Vector = tuple[float, float, float]


class HotModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class OperatingPoint(HotModel):
    point_id: Name
    sector_count: int = Field(ge=1)
    injectors_full: int = Field(ge=1)
    air_mass_flow_full_kg_s: Positive
    fuel_mass_flow_full_kg_s: Positive
    inlet_total_temperature_K: Positive
    outlet_static_pressure_Pa: Positive
    air_mass_fractions: dict[str, Nonnegative] = Field(min_length=1)
    inlet_turbulent_k_m2_s2: Positive
    inlet_turbulent_omega_s: Positive
    boundary_mode: Literal["mass_flow_total_temperature"] = "mass_flow_total_temperature"

    @model_validator(mode="after")
    def closed(self):
        if self.injectors_full % self.sector_count:
            raise ValueError("INJECTOR_PERIODICITY_MISMATCH")
        if abs(sum(self.air_mass_fractions.values()) - 1) > 1e-8:
            raise ValueError("AIR_SPECIES_NOT_CLOSED")
        return self

    @property
    def air_sector(self):
        return self.air_mass_flow_full_kg_s / self.sector_count

    @property
    def fuel_sector(self):
        return self.fuel_mass_flow_full_kg_s / self.sector_count


class FuelDefinition(HotModel):
    fuel_id: Name
    liquid_species: Name
    gas_species: Name
    mechanism_id: Name
    chemistry_file: Name
    thermo_file: Name
    transport_file: Name
    liquid_properties_file: Name
    lower_heating_value_J_kg: Positive
    elemental_mass_fractions: dict[str, Nonnegative] = Field(min_length=1)
    temperature_range_K: tuple[Positive, Positive]
    pressure_range_Pa: tuple[Positive, Positive]
    thermo_reference_pressure_Pa: Positive | None = None
    applicability_evidence: list[Name] = Field(min_length=1)

    @model_serializer(mode="wrap")
    def preserve_legacy_reference(self, handler):
        data = handler(self)
        if self.thermo_reference_pressure_Pa is None:
            data.pop("thermo_reference_pressure_Pa", None)
        return data

    @model_validator(mode="after")
    def closed(self):
        if abs(sum(self.elemental_mass_fractions.values()) - 1) > 1e-8:
            raise ValueError("FUEL_ELEMENTS_NOT_CLOSED")
        for lo, hi in (self.temperature_range_K, self.pressure_range_Pa):
            if lo >= hi:
                raise ValueError("FUEL_RANGE_NOT_ORDERED")
        return self


class DiameterDistribution(HotModel):
    """Discrete distribution avoids ambiguous D32-only or Rosin-Rammler inputs."""

    diameters_m: list[Positive] = Field(min_length=2)
    fractions: list[Nonnegative] = Field(min_length=2)
    basis: Literal["number", "mass"]

    @model_validator(mode="after")
    def closed(self):
        if len(self.diameters_m) != len(self.fractions):
            raise ValueError("DISTRIBUTION_LENGTH_MISMATCH")
        if sorted(set(self.diameters_m)) != self.diameters_m:
            raise ValueError("DIAMETERS_NOT_STRICTLY_ORDERED")
        if abs(sum(self.fractions) - 1) > 1e-8:
            raise ValueError("DISTRIBUTION_NOT_CLOSED")
        return self


class Injector(HotModel):
    injector_id: Name
    geometry_feature_id: Name
    position_m: Vector
    direction: Vector
    mass_fraction: Positive
    velocity_m_s: Positive
    temperature_K: Positive
    cone_half_angle_deg: float = Field(ge=0, lt=90)
    parcels_per_second: Positive
    outer_diameter_m: Positive | None = None
    inner_diameter_m: Nonnegative = 0
    axial_offset_from_nozzle_m: Positive | None = None
    distribution: DiameterDistribution

    @model_validator(mode="after")
    def normalized(self):
        if abs(sum(v * v for v in self.direction) - 1) > 1e-6:
            raise ValueError("INJECTION_DIRECTION_NOT_UNIT_VECTOR")
        if self.outer_diameter_m is not None and self.inner_diameter_m >= self.outer_diameter_m:
            raise ValueError("INJECTOR_DIAMETER_ORDER")
        return self


class ReitzKHRTCoefficients(HotModel):
    """Explicit OpenCFD 2312 coefficients; source defaults are not a calibration."""

    B0: Positive
    B1: Positive
    Ctau: Positive
    CRT: Positive
    msLimit: Positive
    WeberLimit: Positive
    source_evidence: list[Name] = Field(min_length=1)


class ModelSelection(HotModel):
    model_config = ConfigDict(json_schema_extra={
        "allOf": [{"if": {"properties": {"breakup": {"const": "ReitzKHRT"}}},
                   "then": {"required": ["reitz_khrt"], "properties": {"reitz_khrt": {"type": "object"}}},
                   "else": {"properties": {"reitz_khrt": {"type": "null"}}}}]
    })
    solver: Literal["sprayFoam"] = "sprayFoam"
    distribution: Literal["OpenCFD"] = "OpenCFD"
    version: Literal["2312"] = "2312"
    turbulence: Literal["kOmegaSST"] = "kOmegaSST"
    combustion: Literal["PaSR"] = "PaSR"
    thermodynamics: Literal["janaf", "piecewiseJanaf"] = "janaf"
    wall: Literal["adiabatic", "external_convection_layers"] = "adiabatic"
    radiation: Literal["none", "grey_P1"] = "none"
    atomization: Literal["prescribed_distribution"] = "prescribed_distribution"
    breakup: Name
    reitz_khrt: ReitzKHRTCoefficients | None = None
    wall_interaction: Name
    parcel_energy_transfer: Literal["native_v2312", "finite_enthalpy_impulse"] = "native_v2312"
    pending_injection_basis: Literal["volume", "mass"] = "volume"
    energy_basis: Literal["total_with_formation", "sensible_with_chemical_source"]
    model_recipe_id: Name
    limitations: list[Name] = Field(min_length=1)

    @model_validator(mode="after")
    def breakup_coefficients_match(self):
        if (self.breakup == "ReitzKHRT") != (self.reitz_khrt is not None):
            raise ValueError("REITZ_KHRT_REQUIRES_EXCLUSIVE_EXPLICIT_COEFFICIENTS")
        return self

    @model_serializer(mode="wrap")
    def preserve_no_breakup_context(self, handler):
        data = handler(self)
        if self.reitz_khrt is None:
            data.pop("reitz_khrt", None)
        if self.parcel_energy_transfer == "native_v2312":
            data.pop("parcel_energy_transfer", None)
        if self.pending_injection_basis == "volume":
            data.pop("pending_injection_basis", None)
        if self.thermodynamics == "janaf":
            data.pop("thermodynamics", None)
        return data


class MetricTolerance(HotModel):
    unit: Name
    absolute_uncertainty: Positive
    absolute_drift: Positive


class HotRunPlan(HotModel):
    schema_version: Literal["hot-run-plan-v1"] = "hot-run-plan-v1"
    flow_domain: Literal["hot"] = "hot"
    nonreacting_end_s: Positive
    evaporation_end_s: Positive
    ignition_end_s: Positive
    development_end_s: Positive
    end_time_s: Positive
    ignition_energy_J: Positive
    ignition_region: Name
    max_wall_seconds: Positive
    max_steps: int = Field(gt=0)
    initial_delta_t_s: Positive
    min_delta_t_s: Positive
    max_delta_t_s: Positive
    max_courant: Positive
    courant_control_target: Positive | None = None
    sample_interval_s: Positive
    retained_field_times: int = Field(default=0, ge=0, le=1000)
    cost_pilot_steps: int | None = Field(default=None, ge=2)
    minimum_sample_duration_s: Positive
    block_duration_s: Positive
    min_blocks: int = Field(ge=4)
    minimum_heat_release_W: Positive
    mass_relative_tolerance: Positive
    element_relative_tolerance: Positive
    energy_relative_tolerance: Positive
    metric_tolerances: dict[str, MetricTolerance] = Field(min_length=1)

    @model_validator(mode="after")
    def ordered(self):
        times = [
            0,
            self.nonreacting_end_s,
            self.evaporation_end_s,
            self.ignition_end_s,
            self.development_end_s,
            self.end_time_s,
        ]
        if any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("PHASE_TIMES_NOT_STRICTLY_ORDERED")
        if not self.min_delta_t_s <= self.initial_delta_t_s <= self.max_delta_t_s:
            raise ValueError("TIMESTEP_RANGE_INVALID")
        required = max(self.minimum_sample_duration_s, self.min_blocks * self.block_duration_s)
        if self.end_time_s - self.development_end_s < required - 1e-12:
            raise ValueError("INSUFFICIENT_PLANNED_STATISTICS")
        if self.sample_interval_s > self.block_duration_s / 2:
            raise ValueError("INSUFFICIENT_SAMPLES_PER_BLOCK")
        if self.cost_pilot_steps is not None and self.cost_pilot_steps >= self.max_steps:
            raise ValueError("COST_PILOT_MUST_PRECEDE_STEP_BUDGET")
        if self.courant_control_target is not None and self.courant_control_target > self.max_courant:
            raise ValueError("COURANT_CONTROL_TARGET_EXCEEDS_ACCEPTANCE_LIMIT")
        return self


class GeometryImport(HotModel):
    source_artifact_id: Name
    revision: Name
    geometry_file: Name
    unit: Literal["m", "mm"]
    configuration: Literal["annular_sector"] = "annular_sector"
    sector_count: int = Field(ge=1)
    parameter_values: dict[str, float]
    feature_ids: list[Name] = Field(min_length=1)
    annular_blueprint_file: Name | None = None
    parameter_paths: dict[str, Name] = Field(default_factory=dict)
    geometry_evidence_file: Name | None = None


class HotPreparationArtifact(HotModel):
    schema_version: Literal["hot-preparation-artifact-v1"] = "hot-preparation-artifact-v1"
    flow_domain: Literal["hot"] = "hot"
    candidate_id: Name
    geometry_revision: Name
    case_path: Name
    mesh_revision: Name
    injector_cell_ids: dict[str, int] = Field(min_length=1)
    boundary_patches: dict[str, Name]
    measurement_sets: list[Name] = Field(min_length=1)
    ranks: int = Field(ge=1)
    checks: dict[str, bool]
    evidence_files: list[Name]
    model_recipe_id: Name
    ready: bool
    issues: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def accepted(self):
        required = {
            "current_geometry",
            "mesh_quality",
            "boundary_fields",
            "injection_location",
            "periodic_gas",
            "periodic_parcels",
            "measurements",
            "model_compatibility",
        }
        if self.ranks > 1:
            required.add("parallel_parcels")
        if any(cell < 0 for cell in self.injector_cell_ids.values()):
            raise ValueError("INJECTOR_OUTSIDE_FLUID_MESH")
        if self.ready and (self.issues or not all(self.checks.get(k, False) for k in required)):
            raise ValueError("HOT_PREPARATION_READY_WITHOUT_REQUIRED_CHECKS")
        return self


class MetricResult(HotModel):
    value: float | None
    unit: Name
    uncertainty: Nonnegative | None
    definition: Name
    availability: Literal["available", "unavailable"]
    reason: str = ""

    @model_validator(mode="after")
    def valid(self):
        if self.availability == "available" and (self.value is None or self.uncertainty is None):
            raise ValueError("AVAILABLE_METRIC_REQUIRES_VALUE_AND_UNCERTAINTY")
        if self.availability == "unavailable" and (self.value is not None or not self.reason):
            raise ValueError("UNAVAILABLE_METRIC_REQUIRES_REASON_AND_NULL_VALUE")
        return self


class SurfaceStatisticsDiagnostic(HotModel):
    """Saved block evidence, including for an A5 statistical rejection."""

    unit: Name
    block_means: list[float] = Field(min_length=4)
    mean: float
    full_window_estimate: float
    uncertainty: Nonnegative
    drift: Nonnegative
    lag1: float
    absolute_uncertainty_limit: Nonnegative | None = None
    absolute_drift_limit: Nonnegative | None = None


class HotSolverArtifact(HotModel):
    schema_version: Literal["hot-solver-artifact-v1"] = "hot-solver-artifact-v1"
    flow_domain: Literal["hot"] = "hot"
    candidate_id: Name
    preparation_id: Name
    case_path: Name
    stop_reason: Literal[
        "statistics_complete",
        "physical_budget",
        "wall_budget",
        "step_budget",
        "numerical_failure",
        "ignition_failed",
        "missing_evidence",
        "interrupted",
        "operator_stop",
        "cost_pilot",
    ]
    final_time_s: Nonnegative
    statistical_window_s: tuple[Nonnegative, Nonnegative] | None
    numerics_valid: bool
    statistics_valid: bool
    self_sustained: bool
    checkpoint_complete: bool
    model_scope_valid: bool
    a6_ready: bool
    issues: list[str]
    evidence_files: list[Name]
    metrics: dict[str, MetricResult]
    surface_history_file: Name | None = None
    mesh_revision: Name | None = None
    surface_statistics_diagnostics: dict[str, SurfaceStatisticsDiagnostic] = Field(
        default_factory=dict
    )
    acceptance_evidence: dict = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def preserve_legacy_evidence(self, handler):
        data = handler(self)
        if not self.acceptance_evidence:
            data.pop("acceptance_evidence", None)
        return data

    @model_validator(mode="after")
    def accepted(self):
        valid = all(
            (
                self.numerics_valid,
                self.statistics_valid,
                self.self_sustained,
                self.checkpoint_complete,
                self.model_scope_valid,
            )
        )
        if self.a6_ready and (not valid or self.issues):
            raise ValueError("HOT_ACCEPTANCE_CONTRADICTS_EVIDENCE")
        if self.acceptance_evidence and self.a6_ready and (
            not self.acceptance_evidence.get("gates")
            or any(g.get("passed") is not True for g in self.acceptance_evidence["gates"].values())
        ):
            raise ValueError("HOT_ACCEPTANCE_CONTRADICTS_DETAILED_GATES")
        if self.a6_ready and (
            not self.statistical_window_s
            or not self.metrics
            or not self.evidence_files
            or self.statistical_window_s[1] <= self.statistical_window_s[0]
            or self.stop_reason
            in {"numerical_failure", "ignition_failed", "missing_evidence", "interrupted", "operator_stop", "cost_pilot"}
        ):
            raise ValueError("HOT_ACCEPTANCE_REQUIRES_COMPLETE_VALID_EXECUTION")
        return self
