"""Pressure-conditioned injector measurements with separate calibration/test cases.

Interpolation is a declared local model, not a universal atomization law. Missing
measurement uncertainty and unmeasured distribution shape remain visible.
"""

from math import isfinite, sqrt
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

Positive = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
Text = Annotated[str, Field(min_length=1)]
Quantity = Literal["mass_flow_kg_s", "velocity_m_s", "d32_m", "cone_angle_deg"]
PressureAxis = Literal[
    "fuel_supply_minus_chamber",
    "atomizing_air_total_minus_chamber",
    "atomizing_air_pressure_drop_unspecified_taps",
]
UNITS = {"mass_flow_kg_s": "kg/s", "velocity_m_s": "m/s", "d32_m": "m", "cone_angle_deg": "deg"}


class CalibrationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class MeasuredQuantity(CalibrationInput):
    value: Positive
    uncertainty: Nonnegative | None
    uncertainty_definition: Text
    uncertainty_type: Literal[
        "absolute_bound", "standard_uncertainty", "expanded_uncertainty", "unspecified"
    ] = "unspecified"


class CalibrationPoint(CalibrationInput):
    point_id: Text
    condition_id: Text
    role: Literal["calibration", "validation"]
    pressure_drop_Pa: Positive
    pressure_uncertainty_Pa: Nonnegative | None
    pressure_uncertainty_type: Literal[
        "absolute_bound", "standard_uncertainty", "expanded_uncertainty", "unspecified"
    ] = "unspecified"
    pressure_uncertainty_definition: Text
    values: dict[Quantity, MeasuredQuantity] = Field(min_length=1)
    source_reference: Text

    @model_validator(mode="after")
    def positive_pressure_interval(self):
        if (
            self.pressure_uncertainty_Pa is not None
            and self.pressure_uncertainty_Pa >= self.pressure_drop_Pa
        ):
            raise ValueError("INJECTOR_PRESSURE_INTERVAL_REACHES_ZERO")
        return self


class ObservablePolicy(CalibrationInput):
    transform: Literal["linear_pressure", "sqrt_pressure"]
    maximum_absolute_validation_error: Positive | None
    minimum_validation_conditions: Annotated[int, Field(ge=1)]
    evidence: Text


class MeasurementBasis(CalibrationInput):
    plane_distance_from_nozzle_m: Nonnegative | None
    spatial_scope: Literal["whole_spray", "local_point", "local_traverse", "unspecified"]
    mass_flow_basis: Literal["nozzle_throughput", "spray_plane_flux", "unspecified"] = "unspecified"
    velocity_weighting: Literal["mass_flux", "number_flux", "area", "event_count", "not_measured"]
    size_population: Literal[
        "number_flux",
        "mass_flux",
        "event_count",
        "number_concentration",
        "not_measured",
        "unspecified",
    ]
    cone_angle_convention: Literal["half_angle", "full_angle", "not_measured"]
    diagnostic_method: Text
    evidence: Text

    @model_serializer(mode="wrap")
    def preserve_legacy_basis(self, handler):
        data = handler(self)
        if self.mass_flow_basis == "unspecified":
            data.pop("mass_flow_basis", None)
        return data


class CalibrationScope(CalibrationInput):
    fuel_id: Text
    hardware_id: Text
    pressure_axis: PressureAxis
    ambient_pressure_range_Pa: tuple[Positive, Positive] | None
    ambient_temperature_range_K: tuple[Positive, Positive] | None
    liquid_temperature_range_K: tuple[Positive, Positive] | None
    fixed_conditions: dict[str, float | str] = Field(default_factory=dict)
    evidence: Text

    @model_validator(mode="after")
    def ordered(self):
        for name in (
            "ambient_pressure_range_Pa",
            "ambient_temperature_range_K",
            "liquid_temperature_range_K",
        ):
            bounds = getattr(self, name)
            if bounds and bounds[0] > bounds[1]:
                raise ValueError("INJECTOR_CALIBRATION_SCOPE_RANGE_REVERSED:" + name)
        return self


class InjectorCalibration(CalibrationInput):
    schema_version: Literal["injector-pressure-calibration-v1"] = "injector-pressure-calibration-v1"
    calibration_id: Text
    evidence_kind: Literal["measurement", "setpoint", "model_prediction", "synthetic"]
    scope: CalibrationScope
    basis: MeasurementBasis
    points: list[CalibrationPoint] = Field(min_length=3)
    policies: dict[Quantity, ObservablePolicy] = Field(min_length=1)
    limitations: list[Text] = Field(min_length=1)

    @model_validator(mode="after")
    def independent(self):
        if len({p.point_id for p in self.points}) != len(self.points):
            raise ValueError("INJECTOR_CALIBRATION_DUPLICATE_POINT")
        train = [p for p in self.points if p.role == "calibration"]
        test = [p for p in self.points if p.role == "validation"]
        if len(train) < 2 or not test:
            raise ValueError("INJECTOR_CALIBRATION_REQUIRES_TRAIN_AND_HELD_OUT_CONDITIONS")
        if {p.condition_id for p in train} & {p.condition_id for p in test} or {
            p.pressure_drop_Pa for p in train
        } & {p.pressure_drop_Pa for p in test}:
            raise ValueError("INJECTOR_CALIBRATION_VALIDATION_CONDITION_LEAKAGE")
        if len({p.pressure_drop_Pa for p in train}) != len(train):
            raise ValueError("INJECTOR_CALIBRATION_REPLICATES_REQUIRE_EXPLICIT_AGGREGATION")
        used = {key for p in self.points for key in p.values}
        if not used <= self.policies.keys():
            raise ValueError("INJECTOR_CALIBRATION_OUTPUT_POLICY_REQUIRED")
        if "velocity_m_s" in used and self.basis.velocity_weighting == "not_measured":
            raise ValueError("INJECTOR_VELOCITY_WEIGHTING_REQUIRED")
        if "d32_m" in used and self.basis.size_population == "not_measured":
            raise ValueError("INJECTOR_SIZE_POPULATION_REQUIRED")
        if "cone_angle_deg" in used:
            if self.basis.cone_angle_convention == "not_measured":
                raise ValueError("INJECTOR_ANGLE_CONVENTION_REQUIRED")
            maximum = 180 if self.basis.cone_angle_convention == "full_angle" else 90
            if any(
                p.values["cone_angle_deg"].value >= maximum
                for p in self.points
                if "cone_angle_deg" in p.values
            ):
                raise ValueError("INJECTOR_CONE_ANGLE_OUT_OF_RANGE")
        return self


def _anchors(spec, quantity):
    points = sorted(
        (p for p in spec.points if p.role == "calibration" and quantity in p.values),
        key=lambda p: p.pressure_drop_Pa,
    )
    if len(points) < 2:
        raise ValueError("INJECTOR_CALIBRATION_NEEDS_TWO_OUTPUT_ANCHORS:" + quantity)
    return points


def _segment(spec, quantity, pressure, a, b):
    transform = sqrt if spec.policies[quantity].transform == "sqrt_pressure" else float
    x, left, right = (
        transform(pressure),
        transform(a.pressure_drop_Pa),
        transform(b.pressure_drop_Pa),
    )
    fraction = (x - left) / (right - left)
    va, vb = a.values[quantity], b.values[quantity]
    value = va.value * (1 - fraction) + vb.value * fraction
    return {
        "value": value,
        "anchor_ids": [a.point_id, b.point_id],
        "fraction": fraction,
    }


def _interpolate(spec, quantity, pressure):
    points = _anchors(spec, quantity)
    if not points[0].pressure_drop_Pa <= pressure <= points[-1].pressure_drop_Pa:
        raise ValueError("INJECTOR_CALIBRATION_PRESSURE_OUTSIDE_TRAINING_RANGE:" + quantity)
    a, b = next(
        (a, b)
        for a, b in zip(points, points[1:])
        if a.pressure_drop_Pa <= pressure <= b.pressure_drop_Pa
    )
    result = _segment(spec, quantity, pressure, a, b)
    return result | {
        "measurement_uncertainty": _interval_uncertainty(
            spec, quantity, pressure, 0, result["value"]
        ),
        "pressure_range_Pa": [points[0].pressure_drop_Pa, points[-1].pressure_drop_Pa]
    }


def _interval_uncertainty(spec, quantity, pressure, pressure_uncertainty, central_value):
    if pressure_uncertainty is None:
        return None
    if not isfinite(pressure_uncertainty) or pressure_uncertainty < 0:
        raise ValueError("INJECTOR_QUERY_PRESSURE_UNCERTAINTY_INVALID")
    points = _anchors(spec, quantity)
    lo, hi = pressure - pressure_uncertainty, pressure + pressure_uncertainty
    if not points[0].pressure_drop_Pa <= lo <= hi <= points[-1].pressure_drop_Pa:
        raise ValueError("INJECTOR_CALIBRATION_PRESSURE_OUTSIDE_TRAINING_RANGE:" + quantity)
    if any(
        p.pressure_uncertainty_Pa is None or p.pressure_uncertainty_type != "absolute_bound"
        for p in points
    ):
        return None
    intervals = [
        (p.pressure_drop_Pa - p.pressure_uncertainty_Pa,
         p.pressure_drop_Pa + p.pressure_uncertainty_Pa)
        for p in points
    ]
    if any(a[1] >= b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("INJECTOR_CALIBRATION_ANCHOR_PRESSURE_ORDER_UNCERTAIN")
    # A nominally in-range query may be outside the actual end anchors. There
    # is no declared extrapolation model for those admissible pressure states.
    if lo < intervals[0][1] or hi > intervals[-1][0]:
        raise ValueError("INJECTOR_PRESSURE_OUTSIDE_GUARANTEED_CALIBRATION_RANGE:" + quantity)
    transform = sqrt if spec.policies[quantity].transform == "sqrt_pressure" else float
    bounds = []
    for index, (a, b) in enumerate(zip(points, points[1:])):
        a_low, a_high = intervals[index]
        b_low, b_high = intervals[index + 1]
        if hi < a_low or lo > b_high:
            continue
        va, vb = a.values[quantity], b.values[quantity]
        if any(v.uncertainty is None or v.uncertainty_type != "absolute_bound" for v in (va, vb)):
            return None
        # For ordered anchors and a query within the actual segment, the
        # interpolation fraction increases with query pressure and decreases
        # with either anchor pressure (also after the monotone sqrt transform).
        # Clipping includes a movable knot itself. Visit every POSSIBLE segment,
        # not just segments intersecting the query at the nominal knot positions.
        t_low = max(0.0, (transform(lo) - transform(a_high)) /
                    (transform(b_high) - transform(a_high)))
        t_high = min(1.0, (transform(hi) - transform(a_low)) /
                     (transform(b_low) - transform(a_low)))
        for t in (t_low, t_high):
            lower = (1 - t) * (va.value - va.uncertainty) + t * (vb.value - vb.uncertainty)
            upper = (1 - t) * (va.value + va.uncertainty) + t * (vb.value + vb.uncertainty)
            bounds.extend((abs(lower - central_value), abs(upper - central_value)))
    return max(bounds)


def validation_report(inputs):
    spec = InjectorCalibration.model_validate(inputs)
    output = {}
    for quantity, policy in spec.policies.items():
        errors, missing = [], []
        anchors = [p for p in spec.points if p.role == "calibration" and quantity in p.values]
        if len(anchors) < 2:
            missing.append("at least two calibration anchors for this output")
        for point in spec.points:
            if point.role != "validation" or quantity not in point.values:
                continue
            try:
                prediction = _interpolate(spec, quantity, point.pressure_drop_Pa)
            except ValueError as exc:
                missing.append(str(exc))
                continue
            measured = point.values[quantity]
            difference = prediction["value"] - measured.value
            prediction_uncertainty = None
            if point.pressure_uncertainty_type == "absolute_bound":
                try:
                    prediction_uncertainty = _interval_uncertainty(
                        spec,
                        quantity,
                        point.pressure_drop_Pa,
                        point.pressure_uncertainty_Pa,
                        prediction["value"],
                    )
                except ValueError as exc:
                    missing.append(str(exc))
            error_interval = None
            if (
                prediction_uncertainty is not None
                and measured.uncertainty is not None
                and measured.uncertainty_type == "absolute_bound"
            ):
                width = measured.uncertainty + prediction_uncertainty
                error_interval = [max(0, abs(difference) - width), abs(difference) + width]
            errors.append(
                {
                    "point_id": point.point_id,
                    "condition_id": point.condition_id,
                    "pressure_drop_Pa": point.pressure_drop_Pa,
                    "measured": measured.value,
                    "predicted": prediction["value"],
                    "signed_error": difference,
                    "relative_error": difference / measured.value,
                    "measurement_uncertainty": measured.uncertainty,
                    "prediction_uncertainty": prediction_uncertainty,
                    "absolute_error_interval": error_interval,
                }
            )
        if len({r["condition_id"] for r in errors}) < policy.minimum_validation_conditions:
            missing.append("insufficient independent in-range validation conditions")
        used = [p for p in spec.points if quantity in p.values]
        if any(
            p.values[quantity].uncertainty is None or p.pressure_uncertainty_Pa is None
            for p in used
        ):
            missing.append("measurement or pressure uncertainty not reported")
        if any(
            p.values[quantity].uncertainty_type != "absolute_bound"
            or p.pressure_uncertainty_type != "absolute_bound"
            for p in used
        ):
            missing.append(
                "reported uncertainty is not an explicit absolute bound; no automatic conversion from standard/expanded uncertainty"
            )
        if spec.evidence_kind != "measurement":
            missing.append("evidence is not an experimental measurement")
        if policy.maximum_absolute_validation_error is None:
            missing.append("validation error allowance not declared")
        maximum = max((abs(row["signed_error"]) for row in errors), default=None)
        bounded_errors = [row["absolute_error_interval"] for row in errors]
        upper = (
            max((v[1] for v in bounded_errors), default=None)
            if all(v is not None for v in bounded_errors)
            else None
        )
        lower = (
            max((v[0] for v in bounded_errors), default=None)
            if all(v is not None for v in bounded_errors)
            else None
        )
        passed = (
            not missing and upper is not None and upper <= policy.maximum_absolute_validation_error
        )
        if (
            not missing
            and not passed
            and (lower is None or lower <= policy.maximum_absolute_validation_error)
        ):
            missing.append("validation error interval overlaps allowance or is unavailable")
        output[quantity] = {
            "status": "insufficient_evidence" if missing else "passed" if passed else "failed",
            "unit": UNITS[quantity],
            "validation_points": errors,
            "maximum_absolute_error": maximum,
            "maximum_validation_error_bound": upper,
            "output_convention": spec.basis.cone_angle_convention
            if quantity == "cone_angle_deg"
            else quantity,
            "rmse": sqrt(sum(row["signed_error"] ** 2 for row in errors) / len(errors))
            if errors
            else None,
            "maximum_allowed_absolute_error": policy.maximum_absolute_validation_error,
            "missing": missing,
        }
    return {
        "calibration_id": spec.calibration_id,
        "outputs": output,
        "scope": "Held-out conditions from this declared experiment; not independent-laboratory or combustor validation.",
        "distribution_shape_validated": False,
        "engineering_release_ready": False,
    }


def predict_injector(
    inputs,
    *,
    pressure_drop_Pa,
    pressure_uncertainty_Pa,
    pressure_axis,
    fuel_id,
    hardware_id,
    ambient_pressure_Pa,
    ambient_temperature_K,
    liquid_temperature_K,
    fixed_conditions,
):
    spec = InjectorCalibration.model_validate(inputs)
    scope = spec.scope
    issues = []
    if pressure_axis != scope.pressure_axis:
        issues.append("PRESSURE_AXIS_MISMATCH")
    if scope.pressure_axis == "atomizing_air_pressure_drop_unspecified_taps":
        issues.append("PRESSURE_TAP_DEFINITION_MISSING")
    if fuel_id != scope.fuel_id or hardware_id != scope.hardware_id:
        issues.append("FUEL_OR_HARDWARE_MISMATCH")
    for name, value, bounds in (
        ("ambient_pressure", ambient_pressure_Pa, scope.ambient_pressure_range_Pa),
        ("ambient_temperature", ambient_temperature_K, scope.ambient_temperature_range_K),
        ("liquid_temperature", liquid_temperature_K, scope.liquid_temperature_range_K),
    ):
        if bounds is None:
            issues.append(name.upper() + "_CALIBRATION_SCOPE_MISSING")
        elif not bounds[0] <= value <= bounds[1]:
            issues.append(name.upper() + "_OUTSIDE_CALIBRATION_SCOPE")
    if fixed_conditions != scope.fixed_conditions:
        issues.append("FIXED_CONDITIONS_MISMATCH")
    if (
        pressure_uncertainty_Pa is None
        or not isfinite(pressure_uncertainty_Pa)
        or pressure_uncertainty_Pa < 0
    ):
        issues.append("PRESSURE_UNCERTAINTY_REQUIRED")
    report = validation_report(spec)
    outputs = {}
    for quantity, validation in report["outputs"].items():
        try:
            result = _interpolate(spec, quantity, pressure_drop_Pa)
            bounded = _interval_uncertainty(
                spec, quantity, pressure_drop_Pa, pressure_uncertainty_Pa, result["value"]
            )
            discrepancy = validation["maximum_validation_error_bound"]
            total = (
                bounded + discrepancy if bounded is not None and discrepancy is not None else None
            )
            factor = (
                0.5
                if quantity == "cone_angle_deg" and spec.basis.cone_angle_convention == "full_angle"
                else 1
            )
            outputs[quantity] = result | {
                "value": factor * result["value"],
                "unit": UNITS[quantity],
                "measurement_uncertainty": factor * result["measurement_uncertainty"]
                if result["measurement_uncertainty"] is not None
                else None,
                "screening_uncertainty": factor * total if total is not None else None,
                "output_convention": "half_angle" if quantity == "cone_angle_deg" else quantity,
                "validation_status": validation["status"],
                "availability": "available",
            }
        except ValueError as exc:
            outputs[quantity] = {"availability": "unavailable", "reason": str(exc)}
    return {
        "calibration_id": spec.calibration_id,
        "scope_issues": issues,
        "outputs": outputs,
        "validation": report,
        "measurement_basis": spec.basis.model_dump(mode="json"),
        "uncertainty_scope": "Screening sum of the piecewise interpolation envelope over explicit measurement/anchor-pressure bounds and the full query-pressure interval, plus maximum held-out error bound. Includes every segment reachable as knots move; anchor order and coverage by the actual end anchors must hold throughout their bounds. The observed validation bound is not a proven interpolation/model-error bound at unsampled conditions; no confidence-coverage or distribution-shape claim.",
        "distribution_shape_validated": False,
        "engineering_release_ready": False,
    }


def distribution_moments(diameters_m, fractions, basis):
    """Same-density bins; return number/mass conversions without inventing shape."""
    if (
        basis not in {"number", "mass"}
        or len(diameters_m) != len(fractions)
        or not diameters_m
        or not all(isfinite(x) for x in [*diameters_m, *fractions])
        or any(d <= 0 for d in diameters_m)
        or any(f < 0 for f in fractions)
        or abs(sum(fractions) - 1) > 1e-8
    ):
        raise ValueError("CALIBRATION_DISTRIBUTION_INVALID")
    weights = [f / d**3 if basis == "mass" else f for d, f in zip(diameters_m, fractions)]
    normalizer = sum(weights)
    number = [w / normalizer for w in weights]
    third = sum(n * d**3 for n, d in zip(number, diameters_m))
    return {
        "d32_m": third / sum(n * d**2 for n, d in zip(number, diameters_m)),
        "number_fractions": number,
        "mass_fractions": [n * d**3 / third for n, d in zip(number, diameters_m)],
    }
