"""Independent hot requirements; cold artifacts are never accepted as hot results."""

from typing import Literal

from pydantic import Field, model_serializer, model_validator

from .engineering import EngineeringBasis
from .preparation_basis import PreparationBasis
from .injector_basis import InjectorCalibrationBinding
from .capabilities import ModelCapabilityRequest
from .runtime_path import RuntimePath, validate_path_context
from ..simulation.hot.thermal_boundary import ExternalConvectionLayers
from ..simulation.hot.radiation import GreyP1

from ..simulation.hot.contracts import (
    FuelDefinition,
    GeometryImport,
    HotModel,
    HotRunPlan,
    Injector,
    MetricResult,
    ModelSelection,
    Name,
    OperatingPoint,
)


class Target(HotModel):
    unit: Name
    minimum: float | None = None
    maximum: float | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.minimum is None and self.maximum is None:
            raise ValueError("TARGET_BOUND_REQUIRED")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("TARGET_BOUNDS_REVERSED")
        return self


class Variable(HotModel):
    unit: Name
    minimum: float
    maximum: float
    integer: bool = False

    @model_validator(mode="after")
    def ordered(self):
        if self.minimum >= self.maximum:
            raise ValueError("VARIABLE_RANGE_INVALID")
        return self


class HotDesignRequirements(HotModel):
    schema_version: Literal["hot-design-requirements-v1"] = "hot-design-requirements-v1"
    flow_domain: Literal["hot"] = "hot"
    objective: Name
    operating_point: OperatingPoint | None = None
    fuel: FuelDefinition | None = None
    injectors: list[Injector] = Field(default_factory=list)
    geometry: GeometryImport | None = None
    models: ModelSelection | None = None
    run_plan: HotRunPlan | None = None
    targets: dict[str, Target] = Field(default_factory=dict)
    variables: dict[str, Variable] = Field(default_factory=dict)
    max_candidates: int = Field(default=1, ge=1, le=20)
    max_stage_repairs_per_candidate: int = Field(default=1, ge=0, le=3)
    unresolved: list[Name] = Field(default_factory=list)
    engineering_basis: EngineeringBasis | None = None
    preparation_basis: PreparationBasis | None = None
    injector_calibrations: list[InjectorCalibrationBinding] = Field(default_factory=list)
    model_capability: ModelCapabilityRequest | None = None
    runtime_path: RuntimePath | None = None
    thermal_boundary: ExternalConvectionLayers | None = None
    radiation_model: GreyP1 | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_context(self, handler):
        data = handler(self)
        if self.engineering_basis is None:
            data.pop("engineering_basis", None)
        if self.preparation_basis is None:
            data.pop("preparation_basis", None)
        if not self.injector_calibrations:
            data.pop("injector_calibrations", None)
        if self.model_capability is None:
            data.pop("model_capability", None)
        if self.runtime_path is None:
            data.pop("runtime_path", None)
        if self.thermal_boundary is None:
            data.pop("thermal_boundary", None)
        if self.radiation_model is None:
            data.pop("radiation_model", None)
        return data

    def missing_inputs(self) -> list[str]:
        missing = [
            name
            for name in (
                "operating_point",
                "fuel",
                "injectors",
                "geometry",
                "models",
                "run_plan",
                "targets",
            )
            if not getattr(self, name)
        ]
        if self.models and self.models.wall == "external_convection_layers" and self.thermal_boundary is None:
            missing.append("thermal_boundary")
        if self.models and self.models.radiation != "none" and self.radiation_model is None:
            missing.append("radiation_model")
        return missing + self.unresolved

    @model_validator(mode="after")
    def consistent(self):
        if self.thermal_boundary and self.models and self.models.wall != "external_convection_layers":
            raise ValueError("HOT_ADIABATIC_WALL_HAS_THERMAL_BOUNDARY")
        if self.radiation_model and self.models and self.models.radiation != "grey_P1":
            raise ValueError("HOT_RADIATION_SPECIFICATION_MODEL_MISMATCH")
        if self.models and self.models.radiation != "none" and self.models.wall != "external_convection_layers":
            raise ValueError("HOT_RADIATION_REQUIRES_TOTAL_WALL_HEAT_BALANCE")
        point = self.operating_point
        basis = self.engineering_basis
        if basis:
            if set(basis.target_basis) != set(self.targets):
                raise ValueError("ENGINEERING_TARGET_BASIS_MISMATCH")
            flow = basis.flow_scale
            if flow and flow.length_parameter:
                value = self.geometry.parameter_values.get(flow.length_parameter) if self.geometry else None
                if value is None or value <= 0:
                    raise ValueError("ENGINEERING_FLOW_LENGTH_PARAMETER_MISSING_OR_NONPOSITIVE")
                variable = self.variables.get(flow.length_parameter)
                if variable and (variable.unit != "m" or variable.minimum <= 0):
                    raise ValueError("ENGINEERING_FLOW_LENGTH_REQUIRES_POSITIVE_METRES")
            loss = self.targets.get("total_pressure_loss")
            if basis.pressure_loss_budget and (
                loss is None or loss.unit != "1" or loss.maximum is None
                or sum(basis.pressure_loss_budget.values()) > loss.maximum + 1e-12
            ):
                raise ValueError("ENGINEERING_PRESSURE_BUDGET_EXCEEDS_TARGET")
        if self.injectors:
            if abs(sum(i.mass_fraction for i in self.injectors) - 1) > 1e-8:
                raise ValueError("SECTOR_INJECTOR_MASS_NOT_CLOSED")
            if len({i.injector_id for i in self.injectors}) != len(self.injectors):
                raise ValueError("DUPLICATE_INJECTOR")
            if point and len(self.injectors) != point.injectors_full // point.sector_count:
                raise ValueError("SECTOR_INJECTOR_COUNT_MISMATCH")
        injectors = {i.injector_id: i for i in self.injectors}
        if len({b.injector_id for b in self.injector_calibrations}) != len(self.injector_calibrations):
            raise ValueError("DUPLICATE_INJECTOR_CALIBRATION_BINDING")
        for binding in self.injector_calibrations:
            if binding.injector_id not in injectors or binding.geometry_feature_id != injectors[binding.injector_id].geometry_feature_id:
                raise ValueError("INJECTOR_CALIBRATION_GEOMETRY_BINDING_MISMATCH")
        if self.geometry:
            if point and self.geometry.sector_count != point.sector_count:
                raise ValueError("GEOMETRY_PERIODICITY_MISMATCH")
            if any(i.geometry_feature_id not in self.geometry.feature_ids for i in self.injectors):
                raise ValueError("INJECTOR_FEATURE_NOT_IN_GEOMETRY")
            for name, variable in self.variables.items():
                value = self.geometry.parameter_values.get(name)
                if value is None or not variable.minimum <= value <= variable.maximum:
                    raise ValueError(f"GEOMETRY_VARIABLE_OUT_OF_RANGE: {name}")
                if variable.integer and value != int(value):
                    raise ValueError(f"GEOMETRY_VARIABLE_NOT_INTEGER: {name}")
        if len(self.variables) > 2:
            raise ValueError("HOT_V1_SUPPORTS_AT_MOST_TWO_GEOMETRY_VARIABLES")
        if self.run_plan:
            for name, target in self.targets.items():
                tolerance = self.run_plan.metric_tolerances.get(name)
                if tolerance is None or tolerance.unit != target.unit:
                    raise ValueError(f"TARGET_STATISTICS_UNDEFINED: {name}")
        validate_path_context(self)
        return self


class HotPerformanceArtifact(HotModel):
    schema_version: Literal["hot-performance-artifact-v1"] = "hot-performance-artifact-v1"
    flow_domain: Literal["hot"] = "hot"
    candidate_id: Name
    solver_artifact_id: Name
    window_s: tuple[float, float]
    metrics: dict[str, MetricResult]
    target_verdicts: dict[str, Literal["pass", "fail", "indeterminate", "unavailable"]]
    design_targets_met: bool
    model_scope: list[str]
    report_files: list[str] = Field(default_factory=list)
    engineering_release_ready: Literal[False] = False
    target_assessments: dict[str, dict] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def preserve_legacy_performance(self, handler):
        data = handler(self)
        if not self.target_assessments:
            data.pop("target_assessments", None)
        return data

    @model_validator(mode="after")
    def verdict_consistency(self):
        passed = bool(self.target_verdicts) and all(
            v == "pass" for v in self.target_verdicts.values()
        )
        if self.design_targets_met != passed:
            raise ValueError("HOT_TARGET_VERDICT_CONTRADICTION")
        if self.target_assessments and (
            set(self.target_assessments) != set(self.target_verdicts)
            or any(self.target_assessments[k].get("formal_verdict") != v for k, v in self.target_verdicts.items())
        ):
            raise ValueError("HOT_TARGET_ASSESSMENT_CONTRADICTS_VERDICT")
        if self.window_s[1] <= self.window_s[0]:
            raise ValueError("HOT_PERFORMANCE_WINDOW_INVALID")
        return self
