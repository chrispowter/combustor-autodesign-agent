"""Apply only the declared measured scalar constraints; do not invent a PDF."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from combustor_design_tool.injector_calibration import (
    InjectorCalibration,
    PressureAxis,
    Quantity,
    predict_injector,
    distribution_moments,
)
from ..simulation.hot.contracts import HotModel, Name, Positive, Nonnegative


class FixedSupplyPressure(HotModel):
    kind: Literal["fixed_absolute_supply_pressure"] = "fixed_absolute_supply_pressure"
    pressure_Pa: Positive
    absolute_uncertainty_Pa: Nonnegative
    evidence: Name

    @model_validator(mode="after")
    def positive_interval(self):
        if self.absolute_uncertainty_Pa >= self.pressure_Pa:
            raise ValueError("INJECTOR_SUPPLY_PRESSURE_INTERVAL_REACHES_ZERO")
        return self


class InjectorCalibrationBinding(HotModel):
    injector_id: Name
    geometry_feature_id: Name
    hardware_id: Name
    calibration: InjectorCalibration
    pressure_axis: PressureAxis
    pressure_drop_Pa: Positive
    pressure_uncertainty_Pa: Nonnegative
    ambient_pressure_Pa: Positive
    ambient_temperature_K: Positive
    supply_control: FixedSupplyPressure | None = None
    fixed_conditions: dict[str, float | str] = Field(default_factory=dict)
    maximum_boundary_deviation: dict[Quantity, Annotated[float, Field(gt=0)]] = Field(min_length=1)
    evidence: Name

    @model_validator(mode="after")
    def quantities_declared(self):
        if not self.maximum_boundary_deviation.keys() <= self.calibration.policies.keys():
            raise ValueError("INJECTOR_BOUNDARY_QUANTITY_HAS_NO_CALIBRATION_POLICY")
        if self.pressure_uncertainty_Pa >= self.pressure_drop_Pa:
            raise ValueError("INJECTOR_BOUNDARY_PRESSURE_INTERVAL_REACHES_ZERO")
        return self


def calibration_preflight(req, *, runtime_conditions=None):
    rows = []
    injectors = {i.injector_id: i for i in req.injectors}
    for binding in req.injector_calibrations:
        inj = injectors[binding.injector_id]
        if req.fuel is None or req.operating_point is None:
            rows.append(
                {
                    "injector_id": inj.injector_id,
                    "design_constraint": "unknown",
                    "reason": "fuel and operating point required",
                }
            )
            continue
        conditions = {
            "pressure_drop_Pa": binding.pressure_drop_Pa,
            "pressure_uncertainty_Pa": binding.pressure_uncertainty_Pa,
            "ambient_pressure_Pa": binding.ambient_pressure_Pa,
            "ambient_temperature_K": binding.ambient_temperature_K,
        }
        if runtime_conditions is not None:
            conditions.update(runtime_conditions[inj.injector_id])
        prediction = predict_injector(
            binding.calibration,
            **conditions,
            pressure_axis=binding.pressure_axis,
            fuel_id=req.fuel.fuel_id,
            hardware_id=binding.hardware_id,
            liquid_temperature_K=inj.temperature_K,
            fixed_conditions=binding.fixed_conditions,
        )
        basis = binding.calibration.basis
        issues = list(prediction["scope_issues"])
        if binding.supply_control is None:
            issues.append("RUNTIME_SUPPLY_CONTROL_MISSING")
        if binding.supply_control is not None and runtime_conditions is None:
            control = binding.supply_control
            difference = abs(
                control.pressure_Pa - binding.ambient_pressure_Pa - binding.pressure_drop_Pa
            )
            if difference > control.absolute_uncertainty_Pa + binding.pressure_uncertainty_Pa:
                issues.append("DECLARED_SUPPLY_AND_PRESSURE_DROP_INCONSISTENT")
        plane = inj.axial_offset_from_nozzle_m or 0
        plane_mismatch = (
            basis.plane_distance_from_nozzle_m is None
            or abs(plane - basis.plane_distance_from_nozzle_m) > 1e-9
        )
        if basis.spatial_scope != "whole_spray":
            issues.append("LOCAL_MEASUREMENT_CANNOT_DEFINE_WHOLE_INJECTOR")
        actual = {
            "mass_flow_kg_s": req.operating_point.fuel_sector * inj.mass_fraction,
            "velocity_m_s": inj.velocity_m_s,
            "cone_angle_deg": inj.cone_half_angle_deg,
            "d32_m": distribution_moments(
                inj.distribution.diameters_m, inj.distribution.fractions, inj.distribution.basis
            )["d32_m"],
        }
        checks = {}
        for quantity, limit in binding.maximum_boundary_deviation.items():
            result = prediction["outputs"][quantity]
            # An explicit whole-nozzle throughput needs no droplet observation
            # plane. Downstream liquid flux may differ through evaporation.
            quantity_issues = list(issues)
            requires_plane = (
                quantity != "mass_flow_kg_s" or basis.mass_flow_basis != "nozzle_throughput"
            )
            if requires_plane and plane_mismatch:
                quantity_issues.append("MEASURED_PLANE_DIFFERS_FROM_INJECTION_PLANE")
            reason = None
            if quantity == "velocity_m_s" and basis.velocity_weighting != "mass_flux":
                reason = "VELOCITY_WEIGHTING_IS_NOT_MASS_FLUX"
            if quantity == "d32_m" and basis.size_population not in {"number_flux", "mass_flux"}:
                reason = "SIZE_POPULATION_IS_NOT_BOUNDARY_FLUX"
            if (
                reason
                or quantity_issues
                or result["availability"] != "available"
                or result.get("validation_status") == "insufficient_evidence"
            ):
                checks[quantity] = {
                    "verdict": "unknown",
                    "reason": reason
                    or result.get("reason")
                    or "CALIBRATION_SCOPE_OR_EVIDENCE_INSUFFICIENT",
                    "scope_issues": quantity_issues,
                }
                continue
            if result["validation_status"] == "failed":
                checks[quantity] = {
                    "verdict": "fail",
                    "reason": "HELD_OUT_VALIDATION_ERROR_EXCEEDS_DECLARED_LIMIT",
                }
                continue
            uncertainty = result["screening_uncertainty"]
            if uncertainty is None:
                checks[quantity] = {
                    "verdict": "unknown",
                    "reason": "CALIBRATION_UNCERTAINTY_UNAVAILABLE",
                }
                continue
            difference = abs(actual[quantity] - result["value"])
            lower, upper = max(0, difference - uncertainty), difference + uncertainty
            verdict = "pass" if upper <= limit else "fail" if lower > limit else "unknown"
            checks[quantity] = {
                "verdict": verdict,
                "input_value": actual[quantity],
                "calibrated_value": result["value"],
                "difference_interval": [lower, upper],
                "allowed_deviation": limit,
                "unit": result["unit"],
            }
        if plane_mismatch and any(
            q != "mass_flow_kg_s" or basis.mass_flow_basis != "nozzle_throughput" for q in checks
        ):
            issues.append("MEASURED_PLANE_DIFFERS_FROM_INJECTION_PLANE")
        statuses = {c["verdict"] for c in checks.values()}
        verdict = (
            "fail"
            if "fail" in statuses
            else "unknown"
            if "unknown" in statuses or issues
            else "pass"
        )
        rows.append(
            {
                "injector_id": inj.injector_id,
                "design_constraint": verdict,
                "scope_issues": issues,
                "checks": checks,
                "calibration": prediction,
                "scope": "Declared scalar boundary quantities only; matching D32 does not validate the full droplet size/velocity distribution.",
            }
        )
    return {
        "bindings": rows,
        "design_constraint": "fail"
        if any(r["design_constraint"] == "fail" for r in rows)
        else "unknown"
        if any(r["design_constraint"] == "unknown" for r in rows)
        else "pass",
        "runtime_local_state_validated": False,
        "distribution_shape_validated": False,
        "engineering_release_ready": False,
    }


def calibration_runtime_check(req, telemetry):
    """Check the observed injection-cell envelope under an explicit supply control.

    The upstream supply is an input boundary assumption, not measured by CFD.
    Full pressure intervals include internal interpolation knots. This screens
    the imposed scalar spray boundary, not its unmeasured joint distribution.
    """
    declared = calibration_preflight(req)
    issues, envelopes, conditions = [], {}, {}
    frames = telemetry.injector_environment
    times = [s.time_s for s in telemetry.samples]
    if [f.time_s for f in frames] != times:
        issues.append("INJECTOR_ENVIRONMENT_HISTORY_INCOMPLETE")
    active = [
        f for f in frames if f.cloud_active and f.time_s + 1e-12 >= req.run_plan.nonreacting_end_s
    ]
    if not active:
        issues.append("INJECTOR_ENVIRONMENT_NO_ACTIVE_SPRAY_SAMPLES")
    for binding in req.injector_calibrations:
        key = binding.injector_id
        injector = next(i for i in req.injectors if i.injector_id == key)
        if binding.supply_control is None:
            issues.append(f"INJECTOR_SUPPLY_CONTROL_MISSING:{key}")
            continue
        if not active or any(key not in f.injectors for f in active):
            issues.append(f"INJECTOR_ENVIRONMENT_MISSING:{key}")
            continue
        observations = [f.injectors[key] for f in active]
        if any(
            any(abs(a - b) > 1e-9 for a, b in zip(o.position_m, injector.position_m))
            for o in observations
        ):
            issues.append(f"INJECTOR_ENVIRONMENT_POSITION_MISMATCH:{key}")
            continue
        p = [o.pressure_Pa for o in observations]
        t = [o.temperature_K for o in observations]
        supply = binding.supply_control
        drop_low = supply.pressure_Pa - supply.absolute_uncertainty_Pa - max(p)
        drop_high = supply.pressure_Pa + supply.absolute_uncertainty_Pa - min(p)
        envelopes[key] = {
            "pressure_Pa": [min(p), max(p)],
            "temperature_K": [min(t), max(t)],
            "pressure_drop_Pa": [drop_low, drop_high],
            "active_samples": len(active),
            "time_range_s": [active[0].time_s, active[-1].time_s],
            "supply_control": supply.model_dump(mode="json"),
        }
        if drop_low <= 0:
            issues.append(f"INJECTOR_RUNTIME_PRESSURE_DROP_NOT_POSITIVE:{key}")
            continue
        for name, values, bounds in [
            ("PRESSURE", p, binding.calibration.scope.ambient_pressure_range_Pa),
            ("TEMPERATURE", t, binding.calibration.scope.ambient_temperature_range_K),
        ]:
            if bounds is None or min(values) < bounds[0] or max(values) > bounds[1]:
                issues.append(f"INJECTOR_RUNTIME_{name}_OUTSIDE_CALIBRATION_SCOPE:{key}")
        conditions[key] = {
            "pressure_drop_Pa": (drop_low + drop_high) / 2,
            "pressure_uncertainty_Pa": (drop_high - drop_low) / 2,
            "ambient_pressure_Pa": (min(p) + max(p)) / 2,
            "ambient_temperature_K": (min(t) + max(t)) / 2,
        }
    evaluated = (
        calibration_preflight(req, runtime_conditions=conditions)
        if len(conditions) == len(req.injector_calibrations)
        else None
    )
    accepted = (
        not issues
        and declared["design_constraint"] == "pass"
        and evaluated is not None
        and evaluated["design_constraint"] == "pass"
    )
    return {
        "declared_boundary": declared,
        "observed_boundary": evaluated,
        "observed_envelopes": envelopes,
        "runtime_issues": issues,
        "runtime_local_state_validated": accepted,
        "runtime_constraint": "pass" if accepted else "not_satisfied",
        "scope": "Native containing-cell p/T at the injection position at every recorded active step, under declared fixed upstream supply pressure. No upstream-supply, mesh-independence, continuous-time or experimental validation is implied.",
        "distribution_shape_validated": False,
        "engineering_release_ready": False,
    }
