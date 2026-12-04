"""Explicit same-fuel paths; no dual-fuel or crossfire capability implied."""

import math
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from ..simulation.hot.contracts import HotModel, Name, Nonnegative, Positive


PATH_UNITS = {
    "temperature_max_K": "K",
    "reaction_heat_release_W": "W",
    "fuel_conversion_rate_kg_s": "kg/s",
    "pressure_Pa": "Pa",
}

# Every path must assess outlet quality and both-phase fuel fate at both holds.
ENDPOINT_PERFORMANCE_METRICS = frozenset({
    "Tt_out", "max_timeMean_Tt", "OTDF_mean", "total_pressure_loss",
    "evaporated_fraction", "parent_fuel_consumption_fraction", "combustion_efficiency",
})


class PathKnot(HotModel):
    time_s: Nonnegative
    injector_mass_flow_kg_s: dict[Name, Nonnegative] = Field(min_length=1)


class EndpointLimit(HotModel):
    unit: Name
    minimum: float
    maximum: float
    absolute_uncertainty: Positive
    absolute_drift: Positive

    @model_validator(mode="after")
    def ordered(self):
        if self.minimum >= self.maximum:
            raise ValueError("PATH_ENDPOINT_BOUNDS_NOT_ORDERED")
        return self


class PathEndpoint(HotModel):
    state_id: Name
    window_s: tuple[Positive, Positive]
    limits: dict[str, EndpointLimit]
    performance_limits: dict[str, EndpointLimit] | None = None

    @model_serializer(mode="wrap")
    def preserve_existing_endpoint(self, handler):
        data = handler(self)
        if self.performance_limits is None:
            data.pop("performance_limits", None)
        return data

    @model_validator(mode="after")
    def complete(self):
        if self.window_s[0] >= self.window_s[1]:
            raise ValueError("PATH_ENDPOINT_WINDOW_NOT_ORDERED")
        if set(self.limits) != set(PATH_UNITS) or any(
            v.unit != PATH_UNITS[k] for k, v in self.limits.items()
        ):
            raise ValueError("PATH_ENDPOINT_METRICS_OR_UNITS_INCOMPLETE")
        if any(self.limits[k].minimum <= 0 for k in PATH_UNITS):
            raise ValueError("PATH_REACTING_ENDPOINT_REQUIRES_POSITIVE_BOUNDS")
        if self.performance_limits is not None:
            from ..simulation.hot.evaluation import expected_definition

            if not ENDPOINT_PERFORMANCE_METRICS <= self.performance_limits.keys():
                raise ValueError("PATH_ENDPOINT_PERFORMANCE_INCOMPLETE")
            for name, limit in self.performance_limits.items():
                definition = expected_definition(name)
                if definition is None or definition[0] != limit.unit:
                    raise ValueError("PATH_ENDPOINT_PERFORMANCE_METRIC_OR_UNIT_UNSUPPORTED:" + name)
        return self


class IgnitionPulse(HotModel):
    start_s: Positive
    end_s: Positive
    energy_J: Positive = Field(description="Thermal energy deposited in gas in the existing ignition cellSet; not electrical discharge energy.")

    @model_validator(mode="after")
    def ordered(self):
        if self.start_s >= self.end_s:
            raise ValueError("PATH_IGNITION_PULSE_NOT_ORDERED")
        return self


class PathReignition(HotModel):
    pulses: list[IgnitionPulse] = Field(min_length=1, max_length=8)
    maximum_energy_error_J: Positive

    @model_validator(mode="after")
    def ordered(self):
        if any(a.end_s > b.start_s for a, b in zip(self.pulses, self.pulses[1:])):
            raise ValueError("PATH_IGNITION_PULSES_OVERLAP_OR_UNORDERED")
        if self.maximum_energy_error_J >= min(p.energy_J for p in self.pulses):
            raise ValueError("PATH_IGNITION_ENERGY_ERROR_CANNOT_HIDE_MISSING_PULSE")
        return self


class RuntimePath(HotModel):
    schema_version: Literal["hot-runtime-path-v1"] = "hot-runtime-path-v1"
    path_id: Name
    purpose: Literal["same_fuel_staging", "same_fuel_shutdown_restart"]
    geometry_scope: Literal["annular_sector"]
    control_basis: Literal["sector_injector_mass_flow_kg_s"]
    knots: list[PathKnot] = Field(min_length=2, max_length=100)
    maximum_control_rate_kg_s2: dict[Name, Positive]
    initial: PathEndpoint
    final: PathEndpoint
    endpoint_block_duration_s: Positive
    endpoint_min_blocks: int = Field(ge=4)
    pressure_sensor_injector_id: Name
    maximum_observation_gap_s: Positive
    pressure_resolution_hz: Positive
    minimum_pressure_cycles: Positive
    maximum_pressure_rms_Pa: Positive
    maximum_temperature_K: Positive
    maximum_temperature_overshoot_K: Nonnegative
    minimum_heat_release_W: Positive
    maximum_low_heat_duration_s: Nonnegative
    maximum_recovery_time_s: Positive
    recovery_hold_s: Positive
    maximum_injection_mass_error_kg: Positive
    basis_evidence: list[Name] = Field(min_length=1)
    reignition: PathReignition | None = None

    @model_serializer(mode="wrap")
    def preserve_existing_paths(self, handler):
        data = handler(self)
        if self.reignition is None:
            data.pop("reignition", None)
        return data

    @model_validator(mode="after")
    def ordered(self):
        keys = set(self.maximum_control_rate_kg_s2)
        if any(set(k.injector_mass_flow_kg_s) != keys for k in self.knots):
            raise ValueError("PATH_CONTROL_KEYS_DIFFER")
        if self.pressure_sensor_injector_id not in keys:
            raise ValueError("PATH_PRESSURE_SENSOR_NOT_AN_INJECTOR")
        if self.purpose == "same_fuel_staging":
            if len(keys) < 2:
                raise ValueError("PATH_STAGING_REQUIRES_MULTIPLE_INJECTORS")
            if any(v <= 0 for k in self.knots for v in k.injector_mass_flow_kg_s.values()):
                raise ValueError("PATH_STAGING_REQUIRES_POSITIVE_INJECTOR_FLOWS")
        else:
            # A single complete shutdown, bracketed by ramps and reacting holds.
            # No free-form exemptions can hide failed intervals in a staging path.
            if len(self.knots) != 4:
                raise ValueError("PATH_SHUTDOWN_REQUIRES_FOUR_KNOTS")
            if any(v != 0 for k in self.knots[1:3] for v in k.injector_mass_flow_kg_s.values()):
                raise ValueError("PATH_SHUTDOWN_REQUIRES_ALL_INJECTORS_OFF")
            if any(v <= 0 for k in (self.knots[0], self.knots[-1]) for v in k.injector_mass_flow_kg_s.values()):
                raise ValueError("PATH_SHUTDOWN_REQUIRES_POSITIVE_ENDPOINT_FLOWS")
        for a, b in zip(self.knots, self.knots[1:]):
            if a.time_s >= b.time_s:
                raise ValueError("PATH_KNOTS_NOT_ORDERED")
            if self.maximum_observation_gap_s > (b.time_s - a.time_s) / 5 * (1 + 1e-12):
                raise ValueError("PATH_SAMPLING_TOO_COARSE_FOR_CONTROL_RAMP")
            for key in keys:
                rate = abs(b.injector_mass_flow_kg_s[key] - a.injector_mass_flow_kg_s[key]) / (b.time_s - a.time_s)
                if rate > self.maximum_control_rate_kg_s2[key] * (1 + 1e-12):
                    raise ValueError(f"PATH_CONTROL_RATE_EXCEEDED:{key}")
        if not self.initial.window_s[1] <= self.knots[0].time_s < self.knots[-1].time_s <= self.final.window_s[0]:
            raise ValueError("PATH_ENDPOINT_AND_TRANSITION_TIMES_OVERLAP")
        for endpoint in (self.initial, self.final):
            blocks = (endpoint.window_s[1] - endpoint.window_s[0]) / self.endpoint_block_duration_s
            if blocks < self.endpoint_min_blocks - 1e-10 or not math.isclose(blocks, round(blocks), abs_tol=1e-10):
                raise ValueError("PATH_ENDPOINT_REQUIRES_COMPLETE_STATISTICAL_BLOCKS")
        if self.maximum_observation_gap_s * self.pressure_resolution_hz > .1 + 1e-12:
            raise ValueError("PATH_PRESSURE_REQUIRES_TEN_SAMPLES_PER_PERIOD")
        if self.maximum_observation_gap_s > min(self.endpoint_block_duration_s / 2, self.recovery_hold_s / 5):
            raise ValueError("PATH_SAMPLING_TOO_COARSE_FOR_ENDPOINT_OR_RECOVERY")
        if self.maximum_low_heat_duration_s and self.maximum_observation_gap_s > self.maximum_low_heat_duration_s / 5:
            raise ValueError("PATH_SAMPLING_TOO_COARSE_FOR_LOW_REACTION_DURATION")
        if (self.final.window_s[1] - self.knots[0].time_s) * self.pressure_resolution_hz < self.minimum_pressure_cycles:
            raise ValueError("PATH_PRESSURE_WINDOW_TOO_SHORT")
        if self.knots[-1].time_s + self.maximum_recovery_time_s + self.recovery_hold_s > self.final.window_s[1] + 1e-12:
            raise ValueError("PATH_RECOVERY_OBSERVATION_WINDOW_TOO_SHORT")
        if self.reignition:
            if self.purpose != "same_fuel_shutdown_restart":
                raise ValueError("PATH_REIGNITION_REQUIRES_SHUTDOWN")
            pulses = self.reignition.pulses
            if pulses[0].start_s < self.knots[2].time_s:
                raise ValueError("PATH_REIGNITION_PRECEDES_FUEL_RESTART")
            if any(p.end_s - p.start_s < 5 * self.maximum_observation_gap_s * (1-1e-12) for p in pulses):
                raise ValueError("PATH_IGNITION_PULSE_UNDERSAMPLED")
            if pulses[-1].end_s + self.maximum_observation_gap_s > self.final.window_s[0] + 1e-12:
                raise ValueError("PATH_FINAL_ENDPOINT_REQUIRES_SOURCE_FREE_HISTORY")
            if pulses[-1].end_s > self.knots[-1].time_s + self.maximum_recovery_time_s:
                raise ValueError("PATH_IGNITION_EXCEEDS_RECOVERY_DEADLINE")
        return self


def validate_path_context(req):
    path = req.runtime_path
    if path is None:
        return
    # A campaign supplies shared geometry after parsing its individual points.
    if any(name != "geometry" for name in req.missing_inputs()):
        raise ValueError("PATH_REQUIRES_COMPLETE_HOT_REQUIREMENTS")
    if req.injector_calibrations:
        raise ValueError("PATH_DYNAMIC_INJECTOR_CALIBRATION_NOT_SUPPORTED")
    if req.geometry and req.geometry.configuration != path.geometry_scope:
        raise ValueError("PATH_GEOMETRY_SCOPE_MISMATCH")
    keys = {i.injector_id for i in req.injectors}
    if set(path.maximum_control_rate_kg_s2) != keys:
        raise ValueError("PATH_INJECTOR_COVERAGE_MISMATCH")
    if path.purpose == "same_fuel_staging":
        for knot in path.knots:
            if not math.isclose(sum(knot.injector_mass_flow_kg_s.values()), req.operating_point.fuel_sector, rel_tol=1e-10):
                raise ValueError("PATH_V1_REQUIRES_CONSTANT_TOTAL_FUEL_FLOW")
    for injector in req.injectors:
        if path.purpose == "same_fuel_shutdown_restart" and not math.isclose(
            path.knots[0].injector_mass_flow_kg_s[injector.injector_id],
            req.operating_point.fuel_sector * injector.mass_fraction, rel_tol=1e-10
        ):
            raise ValueError("PATH_SHUTDOWN_INITIAL_CONTROL_DIFFERS_FROM_OPERATING_POINT")
        if not math.isclose(path.knots[-1].injector_mass_flow_kg_s[injector.injector_id],
                            req.operating_point.fuel_sector * injector.mass_fraction, rel_tol=1e-10):
            raise ValueError("PATH_FINAL_CONTROL_DIFFERS_FROM_OPERATING_POINT")
    plan = req.run_plan
    if plan.max_delta_t_s > path.maximum_observation_gap_s * (1 + 1e-12):
        raise ValueError("PATH_MAX_TIMESTEP_EXCEEDS_OBSERVATION_GAP")
    if path.initial.window_s[0] <= plan.ignition_end_s:
        raise ValueError("PATH_INITIAL_ENDPOINT_MUST_FOLLOW_IGNITION_REMOVAL")
    if path.final.window_s != (plan.development_end_s, plan.end_time_s):
        raise ValueError("PATH_FINAL_ENDPOINT_MUST_MATCH_FINAL_STATISTICAL_WINDOW")
    for endpoint in (path.initial, path.final):
        if endpoint.performance_limits is not None and not req.targets.keys() <= endpoint.performance_limits.keys():
            raise ValueError("PATH_ENDPOINT_PERFORMANCE_MISSING_DESIGN_TARGET")
    if path.final.performance_limits is not None:
        for name, target in req.targets.items():
            limit = path.final.performance_limits[name]
            if (limit.unit != target.unit
                    or target.minimum is not None and limit.minimum < target.minimum
                    or target.maximum is not None and limit.maximum > target.maximum):
                raise ValueError("PATH_FINAL_PERFORMANCE_RELAXES_DESIGN_TARGET:" + name)


def injector_profile(req, injector_id):
    """Absolute physical seconds and kg/s, including constant pre/post path holds."""
    plan, path = req.run_plan, req.runtime_path
    if path is None:
        injector = next(i for i in req.injectors if i.injector_id == injector_id)
        flow = req.operating_point.fuel_sector * injector.mass_fraction
        return [(plan.nonreacting_end_s, flow), (plan.end_time_s, flow)]
    points = [(k.time_s, k.injector_mass_flow_kg_s[injector_id]) for k in path.knots]
    return [(plan.nonreacting_end_s, points[0][1]), *points, (plan.end_time_s, points[-1][1])]


def integrated_mass(profile, end_s):
    """Exact integral of piecewise linear requested mass flow, starting at SOI."""
    total = 0.0
    for (a, fa), (b, fb) in zip(profile, profile[1:]):
        end = min(b, end_s)
        if end > a:
            last = fa + (fb - fa) * (end - a) / (b - a)
            total += (fa + last) * (end - a) / 2
    return total
