"""Separate implemented outputs, declared kinetic limits and validation evidence.

Study ranges are explicit applicability statements, never inferred from the
bounding box of a few observations. A reactor check cannot validate a chamber.
"""

import json
import re
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from ..simulation.hot.contracts import HotModel, Injector, ModelSelection, Name, Nonnegative, OperatingPoint, Positive
from ..simulation.hot.thermal_boundary import ExternalConvectionLayers
from ..simulation.hot.radiation import GreyP1
from ..simulation.hot.spray_observation import DiluteSprayEnvelope, spray_scope_report

NATIVE_OUTPUT_UNITS = {
    **dict.fromkeys(["Tt_in", "Tt_out", "max_timeMean_Tt", "timeMean_max_Tt"], "K"),
    **dict.fromkeys(["Pt_in", "Pt_out"], "Pa"),
    **dict.fromkeys(["OTDF_mean", "total_pressure_loss", "evaporated_fraction",
                     "parent_fuel_consumption_fraction", "combustion_efficiency"], "1"),
    **dict.fromkeys(["outlet_forward_mass_flow", "inlet_reverse_mass_flow", "fuel_conversion_rate"], "kg/s"),
    "ht_out": "J/kg", "reaction_heat_release": "W",
}
UNSUPPORTED_OUTPUTS = {
    "NOx": "Species-resolved nitrogen kinetics, emission sampling/basis and independent NOx validation are required; elemental N balance is insufficient.",
    "soot": "Soot formation/oxidation and particle diagnostics are not implemented.",
    "flashback": "Premixed propagation, near-wall resolution and flashback validation are required.",
    "metal_temperature": "Native adiabatic or steady resistance walls do not supply independently validated metal temperatures; a validated wall/CHT model is required.",
    "life": "Stress, time, material and manufacturing-dependent damage models are required.",
    "crossfire": "Cross-can geometry and transient propagation validation are required; periodic sectors are insufficient.",
}
Level = Literal["foundation", "component", "combustor"]


class KineticEnvelope(HotModel):
    """Local reacting-state range, not an experiment's initial temperature range."""

    temperature_range_K: tuple[Positive, Positive]
    pressure_range_Pa: tuple[Positive, Positive]
    basis: Literal["local_gas_static_state"] = "local_gas_static_state"
    evidence: Name

    @model_validator(mode="after")
    def ordered(self):
        if any(lo >= hi for lo, hi in [self.temperature_range_K, self.pressure_range_Pa]):
            raise ValueError("KINETIC_ENVELOPE_NOT_ORDERED")
        return self


class ValidationObservation(HotModel):
    dataset_id: Name
    condition_id: Name
    role: Literal["calibration", "validation"]
    conditions: dict[str, float | str] = Field(min_length=1)
    reference_value: float
    predicted_value: float
    reference_absolute_uncertainty: Nonnegative | None = None
    uncertainty_definition: Name | None = None
    source_reference: Name
    prediction_reference: Name


class ValidationScope(HotModel):
    fuel_id: Name
    mechanism_id: Name
    organization: Name
    # These are application boundary conditions, explicitly distinct from each
    # reactor/flame experiment's initial conditions in observation.conditions.
    outlet_static_pressure_range_Pa: tuple[Positive, Positive]
    inlet_total_temperature_range_K: tuple[Positive, Positive]
    fuel_air_mass_ratio_range: tuple[Positive, Positive]
    oxidizer_mass_fractions: dict[str, Nonnegative] = Field(min_length=1)
    application_range_evidence: Name
    models: ModelSelection | None = None
    geometry_source_artifact_id: Name | None = None
    geometry_parameters: dict[str, float] | None = None
    operating_point: OperatingPoint | None = None
    injectors: list[Injector] | None = None
    thermal_boundary: ExternalConvectionLayers | None = None
    radiation_model: GreyP1 | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_scope(self, handler):
        data = handler(self)
        if self.thermal_boundary is None:
            data.pop("thermal_boundary", None)
        if self.radiation_model is None:
            data.pop("radiation_model", None)
        return data

    @model_validator(mode="after")
    def ordered(self):
        for lo, hi in [self.outlet_static_pressure_range_Pa,
                       self.inlet_total_temperature_range_K, self.fuel_air_mass_ratio_range]:
            if lo > hi:
                raise ValueError("VALIDATION_APPLICATION_RANGE_REVERSED")
        if abs(sum(self.oxidizer_mass_fractions.values()) - 1) > 1e-8:
            raise ValueError("VALIDATION_OXIDIZER_NOT_CLOSED")
        return self


class ValidationStudy(HotModel):
    study_id: Name
    level: Level
    experiment_type: Literal["reactor", "laminar_flame", "injector", "burner", "combustor"]
    evidence_kind: Literal["independent_measurement", "numerical_comparison", "analytic", "synthetic"]
    output: Name
    unit: Name
    observable_definition: Name
    supports_outputs: list[Name] = Field(min_length=1)
    scope: ValidationScope
    observations: list[ValidationObservation] = Field(min_length=1)
    maximum_absolute_error: Positive
    minimum_independent_conditions: int = Field(ge=1)
    acceptance_basis: Name

    @model_validator(mode="after")
    def level_matches(self):
        options = {"foundation": {"reactor", "laminar_flame"},
                   "component": {"injector", "burner"}, "combustor": {"combustor"}}
        if self.experiment_type not in options[self.level]:
            raise ValueError("VALIDATION_LEVEL_AND_EXPERIMENT_MISMATCH")
        identities = [(o.dataset_id, o.condition_id, o.role) for o in self.observations]
        if len(identities) != len(set(identities)):
            raise ValueError("DUPLICATE_VALIDATION_OBSERVATION")
        return self


class ModelCapabilityRequest(HotModel):
    schema_version: Literal["hot-model-capability-v1"] = "hot-model-capability-v1"
    purpose: Literal["exploratory", "validated_prediction"]
    fuel_delivery: Literal["single_component_liquid", "multicomponent_liquid", "gaseous"]
    organization: Literal["nonpremixed_spray", "premixed", "micromix", "staged_spray"]
    requested_outputs: dict[str, Name] = Field(default_factory=dict)
    kinetic_envelope: KineticEnvelope | None = None
    dilute_spray_envelope: DiluteSprayEnvelope | None = None
    validation_studies: list[ValidationStudy] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def preserve_missing_spray_envelope(self, handler):
        data = handler(self)
        if self.dilute_spray_envelope is None:
            data.pop("dilute_spray_envelope", None)
        return data

    @model_validator(mode="after")
    def unique(self):
        if len({s.study_id for s in self.validation_studies}) != len(self.validation_studies):
            raise ValueError("DUPLICATE_MODEL_VALIDATION_STUDY")
        return self


def output_capability(name, unit):
    from ..simulation.hot.surfaces import FUEL_METRICS, fuel_metric_definition, metric_metadata
    expected = NATIVE_OUTPUT_UNITS.get(name)
    if re.fullmatch(r"branch\.[^.]+\.(forward_kg_s|reverse_kg_s|net_fraction)", name):
        expected = "1" if name.endswith("net_fraction") else "kg/s"
    if expected is None:
        reason = next((v for k, v in UNSUPPORTED_OUTPUTS.items() if k.lower() in name.lower()),
                      "No native measurement and definition for this output; add the physical model and measurement implementation first.")
        return {"implemented": False, "reason": reason}
    definition = (fuel_metric_definition(name) if name in FUEL_METRICS else
                  "Native volume integral of chemical heat release, physical-time mean" if name == "reaction_heat_release" else
                  "Native integrated parent fuel consumption rate, physical-time mean" if name == "fuel_conversion_rate" else
                  metric_metadata(name)[1])
    return {"implemented": unit == expected, "expected_unit": expected, "definition": definition,
            "reason": "Requires matching native measurement surfaces, statistics and A5 acceptance."
            if unit == expected else "Requested output unit differs from the native definition."}


def study_report(study, req, parameters, fit_identities, fit_conditions):
    issues, rows = [], []
    scope, point = study.scope, req.operating_point
    if study.evidence_kind != "independent_measurement":
        issues.append("NOT_INDEPENDENT_EXPERIMENTAL_EVIDENCE")
    if scope.fuel_id != req.fuel.fuel_id or scope.mechanism_id != req.fuel.mechanism_id:
        issues.append("FUEL_OR_MECHANISM_MISMATCH")
    if scope.organization != req.model_capability.organization:
        issues.append("COMBUSTION_ORGANIZATION_MISMATCH")
    for name, value, bounds in [
        ("OUTLET_STATIC_PRESSURE", point.outlet_static_pressure_Pa, scope.outlet_static_pressure_range_Pa),
        ("INLET_TOTAL_TEMPERATURE", point.inlet_total_temperature_K, scope.inlet_total_temperature_range_K),
        ("FUEL_AIR_RATIO", point.fuel_mass_flow_full_kg_s / point.air_mass_flow_full_kg_s, scope.fuel_air_mass_ratio_range),
    ]:
        if not bounds[0] <= value <= bounds[1]:
            issues.append(name + "_OUTSIDE_DECLARED_VALIDATION_APPLICATION_SCOPE")
    if scope.oxidizer_mass_fractions != point.air_mass_fractions:
        issues.append("OXIDIZER_COMPOSITION_MISMATCH")
    if study.level != "foundation":
        if scope.models != req.models:
            issues.append("PHYSICAL_MODEL_SELECTION_MISMATCH")
        if scope.thermal_boundary != req.thermal_boundary:
            issues.append("THERMAL_BOUNDARY_VALIDATION_SCOPE_MISMATCH")
        if scope.radiation_model != req.radiation_model:
            issues.append("RADIATION_VALIDATION_SCOPE_MISMATCH")
        if (req.geometry is None or scope.geometry_source_artifact_id != req.geometry.source_artifact_id
                or scope.geometry_parameters is None or scope.geometry_parameters != parameters):
            issues.append("HARDWARE_VALIDATION_SCOPE_MISMATCH")
        # No extrapolation from a similar geometry, another control setting, or
        # equal phi at a different mass flow. Future range models need evidence.
        actual_point = point.model_dump(exclude={"point_id"})
        if scope.operating_point is None or scope.operating_point.model_dump(exclude={"point_id"}) != actual_point:
            issues.append("OPERATING_CONDITIONS_NOT_IN_COMPONENT_OR_CHAMBER_VALIDATION")
        if scope.injectors != req.injectors:
            issues.append("INJECTION_CONTROL_AND_DISTRIBUTION_MISMATCH")
    else:
        expected = {"ignition_delay": "s", "laminar_burning_velocity": "m/s"}.get(study.output)
        if expected is None and re.fullmatch(r"reactor_species\.[A-Za-z0-9_()+-]+", study.output):
            expected = "mol/mol"
        expected_experiment = "laminar_flame" if study.output == "laminar_burning_velocity" else "reactor"
        if expected != study.unit or study.experiment_type != expected_experiment:
            issues.append("FOUNDATION_REQUIRES_KINETIC_OR_FLAME_OBSERVABLE")
    if study.level == "combustor":
        implemented = output_capability(study.output, study.unit)
        if not implemented["implemented"] or study.observable_definition != implemented.get("definition"):
            issues.append("COMBUSTOR_OBSERVABLE_DEFINITION_OR_UNIT_MISMATCH")
    distinct = set()
    for observation in study.observations:
        if observation.role != "validation":
            continue
        identity = (observation.dataset_id, observation.condition_id)
        conditions = json.dumps(observation.conditions, sort_keys=True, ensure_ascii=False)
        if identity in fit_identities or conditions in fit_conditions:
            issues.append("CALIBRATION_AND_VALIDATION_CONDITION_OVERLAP")
        distinct.add(conditions)
        difference = abs(observation.predicted_value - observation.reference_value)
        uncertainty = observation.reference_absolute_uncertainty
        if uncertainty is None or observation.uncertainty_definition is None:
            verdict = "unknown"
        else:
            # Conservative compatibility with the declared absolute uncertainty,
            # not a calibrated probabilistic confidence interval.
            verdict = "pass" if difference + uncertainty <= study.maximum_absolute_error else (
                "fail" if max(0, difference - uncertainty) > study.maximum_absolute_error else "unknown")
        rows.append({"dataset_id": observation.dataset_id, "condition_id": observation.condition_id,
                     "absolute_error": difference, "reference_absolute_uncertainty": uncertainty,
                     "unit": study.unit, "verdict": verdict})
    if len(distinct) < study.minimum_independent_conditions:
        issues.append("INSUFFICIENT_INDEPENDENT_VALIDATION_CONDITIONS")
    status = "unknown" if issues or not rows else "fail" if any(r["verdict"] == "fail" for r in rows) else (
        "unknown" if any(r["verdict"] == "unknown" for r in rows) else "pass")
    return {"study_id": study.study_id, "level": study.level, "output": study.output,
            "supports_outputs": study.supports_outputs,
            "unit": study.unit, "observable_definition": study.observable_definition,
            "verdict": status, "scope_issues": sorted(set(issues)), "observations": rows,
            "application_range_evidence": scope.application_range_evidence}


def capability_report(req, parameters=None, telemetry=None):
    """A1/A2 declared scope and A5 recorded local p/T; never infer missing limits."""
    binding = req.model_capability
    outputs = {k: v.unit for k, v in req.targets.items()}
    if binding:
        for key, unit in binding.requested_outputs.items():
            if key in outputs and outputs[key] != unit:
                raise ValueError("CAPABILITY_TARGET_UNIT_CONFLICT:" + key)
            outputs[key] = unit
    rows = {k: output_capability(k, unit) for k, unit in outputs.items()}
    issues = ["OUTPUT_NOT_IMPLEMENTED_OR_UNIT_MISMATCH:" + k for k, r in rows.items() if not r["implemented"]]
    for key, row in rows.items():
        tolerance = req.run_plan.metric_tolerances.get(key) if req.run_plan else None
        if row["implemented"] and (tolerance is None or tolerance.unit != outputs[key]):
            issues.append("REQUESTED_OUTPUT_STATISTICS_NOT_DECLARED:" + key)
    warnings, studies = [], []
    if binding and binding.fuel_delivery != "single_component_liquid":
        issues.append("FUEL_DELIVERY_REQUIRES_GAS_OR_MULTICOMPONENT_INJECTION_MODEL")
    if binding and binding.organization not in {"nonpremixed_spray", "staged_spray"}:
        issues.append("COMBUSTION_ORGANIZATION_NOT_IMPLEMENTED_IN_CURRENT_NATIVE_ROUTE")
    if req.fuel and (req.fuel.elemental_mass_fractions.get("C", 0) <= 0
                     or req.fuel.elemental_mass_fractions.get("N", 0) > 0):
        issues.append("HYDROGEN_OR_NITROGEN_FUEL_REQUIRES_SEPARATE_PHASE_CHEMISTRY_AND_VALIDATION_ROUTE")
    if req.fuel is None or req.operating_point is None or req.models is None:
        issues.append("FUEL_OPERATING_POINT_AND_MODELS_REQUIRED")
    if req.operating_point:
        composition = req.operating_point.air_mass_fractions
        if any(value > 0 and species not in {"O2", "N2", "Ar", "AR", "CO2", "H2O"}
               for species, value in composition.items()):
            issues.append("OXIDIZER_REACTIVE_SPECIES_REQUIRE_MIXED_DELIVERY_AND_FUEL_ACCOUNTING")
        if composition.get("O2", 0) <= 0:
            issues.append("CURRENT_HYDROCARBON_OXIDATION_ROUTE_REQUIRES_O2")
    if req.models:
        from ..simulation.hot.spray_models import spray_model_issues
        if req.models.radiation == "grey_P1":
            warnings.append("GREY_P1_DIFFUSION_AND_CONSTANT_OPACITY_REQUIRE_SEPARATE_PHYSICAL_VALIDATION")
        if req.models.breakup == "ReitzKHRT":
            warnings.append("REITZ_KHRT_SECONDARY_BREAKUP_REQUIRES_MATCHED_INJECTION_AND_PHYSICAL_VALIDATION")
            warnings.append("REITZ_KHRT_V2312_CHILD_PARCEL_CREATION_NOT_VALIDATED")
        unsupported = spray_model_issues(req.models)
        if req.models.energy_basis != "total_with_formation":
            unsupported.append("energy_basis")
        issues.extend("NATIVE_MODEL_AND_ENERGY_LEDGER_UNSUPPORTED:" + key for key in unsupported)
    envelope = binding.kinetic_envelope if binding else None
    local = None
    if envelope is None:
        warnings.append("KINETIC_APPLICABILITY_NOT_ESTABLISHED_BY_THERMODYNAMIC_RANGE")
        if binding and binding.purpose == "validated_prediction":
            issues.append("LOCAL_KINETIC_ENVELOPE_REQUIRED")
    elif req.operating_point:
        # Total inlet T is a boundary value, not a measured local gas T. A1/A2
        # only screen known outlet static pressure; A5 checks recorded extrema.
        if not envelope.pressure_range_Pa[0] <= req.operating_point.outlet_static_pressure_Pa <= envelope.pressure_range_Pa[1]:
            issues.append("OUTLET_PRESSURE_OUTSIDE_KINETIC_ENVELOPE")
        if telemetry is not None:
            samples = [s for s in telemetry.samples if req.run_plan is not None
                       and s.time_s + 1e-12 >= req.run_plan.evaporation_end_s]
            if not samples:
                warnings.append("NO_CHEMISTRY_ACTIVE_LOCAL_SAMPLES")
            elif any(s.pressure_max_Pa is None for s in samples):
                issues.append("LOCAL_PRESSURE_MAXIMUM_HISTORY_MISSING")
            else:
                local = {"pressure_range_Pa": [min(s.pressure_min_Pa for s in samples), max(s.pressure_max_Pa for s in samples)],
                         "temperature_range_K": [min(s.temperature_min_K for s in samples), max(s.temperature_max_K for s in samples)],
                         "sample_count": len(samples), "time_range_s": [samples[0].time_s, samples[-1].time_s],
                         "candidate_id": telemetry.candidate_id, "preparation_id": telemetry.preparation_id}
                for key in ["pressure_range_Pa", "temperature_range_K"]:
                    lo, hi = getattr(envelope, key)
                    if local[key][0] < lo or local[key][1] > hi:
                        issues.append("LOCAL_" + key.upper() + "_OUTSIDE_KINETIC_ENVELOPE")
    spray = spray_scope_report(telemetry.samples if telemetry is not None else None,
                              binding.dilute_spray_envelope if binding else None)
    if binding and binding.purpose == "validated_prediction" and binding.dilute_spray_envelope is None:
        issues.append("DILUTE_SPRAY_ENVELOPE_REQUIRED_FOR_VALIDATED_PREDICTION")
    if telemetry is not None and binding and binding.dilute_spray_envelope is not None:
        if spray["status"] != "within_declared_envelope":
            issues.append(spray["reason"])
    if spray["reason"] is not None:
        warnings.append(spray["reason"])
    warnings.append("POINT_SPRAY_GAS_VOLUME_DISPLACEMENT_IS_OMITTED_PHYSICAL_ENERGY_GATE_REMAINS_REQUIRED")
    from ..simulation.hot.parcel_energy import FINITE, transfer_scheme
    energy_route = transfer_scheme(req.models) if req.models else None
    if energy_route == FINITE:
        warnings.append("LOCAL_PARCEL_ENERGY_CONSERVATION_IS_NOT_EXPERIMENTAL_VALIDATION")
        warnings.append("LIQUID_WALL_IMPACT_ENERGY_IS_NOT_COUPLED_TO_SOLID_TEMPERATURE")
        if telemetry is not None and any(s.liquid_wall_transfer_cumulative is None for s in telemetry.samples):
            issues.append("FINITE_PARCEL_WALL_TRANSFER_HISTORY_MISSING")
    if binding and req.fuel and req.operating_point and req.models:
        fitted = [o for s in binding.validation_studies for o in s.observations if o.role == "calibration"]
        identities = {(o.dataset_id, o.condition_id) for o in fitted}
        conditions = {json.dumps(o.conditions, sort_keys=True, ensure_ascii=False) for o in fitted}
        parameters = parameters if parameters is not None else req.geometry.parameter_values if req.geometry else {}
        studies = [study_report(s, req, parameters, identities, conditions) for s in binding.validation_studies]
    passed = [s for s in studies if s["verdict"] == "pass"]
    for key, row in rows.items():
        relevant = [s for s in passed if key in s["supports_outputs"]]
        foundation = any(s["level"] == "foundation" for s in relevant)
        component = any(s["level"] == "component" for s in relevant)
        chamber = any(s["level"] == "combustor" and s["output"] == key and s["unit"] == outputs[key]
                      for s in relevant)
        row["independent_validation_chain"] = {"foundation": foundation, "component": component, "combustor_output": chamber}
        row["validation_evidence_sufficient"] = row["implemented"] and foundation and component and chamber
        if binding and binding.purpose == "validated_prediction" and not row["validation_evidence_sufficient"]:
            issues.append("INDEPENDENT_VALIDATION_CHAIN_INCOMPLETE:" + key)
    return {"schema_version": "hot-model-capability-report-v1",
            "native_route": "OpenCFD-2312/sprayFoam/kOmegaSST/PaSR/single-liquid/"
                            + (req.models.wall if req.models else "unresolved-wall") + "/"
                            + ("no-radiation" if not req.models or req.models.radiation == "none" else req.models.radiation),
            "purpose": binding.purpose if binding else "legacy_exploratory",
            "design_constraint": "pass" if not issues else "unknown",
            "issues": sorted(set(issues)), "warnings": warnings, "outputs": rows,
            "validation_studies": studies, "observed_local_envelope": local,
            "kinetic_envelope": envelope.model_dump(mode="json") if envelope else None,
            "spray_volume_scope": spray,
            **({"parcel_energy_transfer": energy_route, "liquid_wall_impact_heat_feedback_to_solid": False}
               if energy_route == FINITE else {}),
            "runtime_scope_checked": local is not None and spray["runtime_scope_checked"],
            "engineering_release_ready": False,
            "scope": "Implemented-output screening and supplied independent-data comparisons within explicitly declared application ranges. Not a source authenticity audit, CFD acceptance, whole-model certification, RTD measurement or engineering release."}
