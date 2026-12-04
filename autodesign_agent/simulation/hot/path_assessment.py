"""Sample-resolved transient screening; independent from final steady A5 statistics."""

from bisect import bisect_left, bisect_right
import math

from ...hot_design.runtime_path import injector_profile, integrated_mass
from .monitoring import block_statistics
from .reignition import assess_reignition
from .shutdown_observation import observe_shutdown
from .interval_series import (
    INTERVAL_BASIS, INTERVAL_PATH_METRICS, interval_recovery_entry, longest_low_interval,
)


def require_path_acceptance(req, solver):
    if req.runtime_path is None:
        return
    report = solver.acceptance_evidence.get("runtime_path", {})
    gate = solver.acceptance_evidence.get("gates", {}).get("runtime_path", {})
    if (report.get("definition") != req.runtime_path.model_dump(mode="json") or report.get("passed") is not True
            or gate.get("passed") is not True
            or report.get("schema_version") != "hot-runtime-path-assessment-v3"
            or any(report.get("endpoints", {}).get(label, {}).get("performance", {}).get("passed") is not True
                   for label in ("initial", "final"))):
        raise ValueError("HOT_RUNTIME_PATH_NOT_ACCEPTED")


def clipped(times, values, start, end):
    def at(t):
        i = min(max(bisect_right(times, t) - 1, 0), len(times) - 2)
        return values[i] + (values[i + 1] - values[i]) * (t - times[i]) / (times[i + 1] - times[i])

    interior = [(t, y) for t, y in zip(times, values) if start < t < end]
    return [(start, at(start)), *interior, (end, at(end))]


def longest_below(points, threshold):
    """Duration of continuous low response with interpolated threshold crossings."""
    longest = current = 0.0
    for (a, x), (b, y) in zip(points, points[1:]):
        if x < threshold and y < threshold:
            current += b - a
        elif x < threshold <= y:
            current += (b - a) * (threshold - x) / (y - x)
            longest, current = max(longest, current), 0.0
        elif y < threshold <= x:
            current = (b - a) * (threshold - y) / (x - y)
        else:
            current = 0.0
        longest = max(longest, current)
    return longest


def rms_about_mean(points):
    duration = points[-1][0] - points[0][0]
    mean = sum((b - a) * (x + y) / 2 for (a, x), (b, y) in zip(points, points[1:])) / duration
    # Integrate squared LINEAR signal, not linear interpolation of squared values.
    variance = sum(
        (b - a) * ((x - mean) ** 2 + (x - mean) * (y - mean) + (y - mean) ** 2) / 3
        for (a, x), (b, y) in zip(points, points[1:])
    ) / duration
    return mean, math.sqrt(max(0, variance))


def variance_decomposition(points, block_duration_s):
    """Time-weighted variance budget of the same piecewise-linear signal.

    Uses every interval, including the final partial block. Within-block
    variation is not a band-pass result; between-block variation is not proof
    of a physical trend. Neither component replaces the full-path RMS gate.
    """
    if (len(points) < 2 or not math.isfinite(block_duration_s) or block_duration_s <= 0
            or any(not math.isfinite(v) for point in points for v in point)
            or any(b[0] <= a[0] for a, b in zip(points, points[1:]))):
        raise ValueError("INVALID_VARIANCE_HISTORY_OR_BLOCK_DURATION")
    times = [p[0] for p in points]
    origin, end = times[0], times[-1]
    duration = end - origin
    mean, rms = rms_about_mean(points)
    count = max(1, math.ceil(math.nextafter(duration / block_duration_s, -math.inf)))

    def at(time):
        i = min(max(bisect_right(times, time) - 1, 0), len(times) - 2)
        a, b = points[i:i + 2]
        return a[1] + (b[1] - a[1]) * (time - a[0]) / (b[0] - a[0])

    blocks = []
    start = origin
    for index in range(count):
        stop = end if index == count - 1 else origin + (index + 1) * block_duration_s
        first, last = bisect_right(times, start), bisect_left(times, stop)
        local = [(start, at(start)), *points[first:last], (stop, at(stop))]
        block_mean, block_rms = rms_about_mean(local)
        blocks.append((stop - start, block_mean, block_rms))
        start = stop
    within = math.fsum(d * r * r for d, _, r in blocks) / duration
    between = math.fsum(d * (m - mean) ** 2 for d, m, _ in blocks) / duration
    total = rms * rms
    return {
        "window_s": [origin, end], "block_duration_s": block_duration_s,
        "block_count": len(blocks), "last_block_duration_s": blocks[-1][0],
        "mean": mean, "total_variance": total,
        "within_block_variance": within, "between_block_mean_variance": between,
        "variance_closure_error": abs(total - within - between),
        "between_block_fraction": between / total if total else None,
        "interpretation": "Same linear signal and physical-time weighting; block-scale variance partition, not frequency filtering or a unique physical-cause diagnosis.",
    }


def recovery_time(times, series, limits, start, end, hold, *, interval_metrics=()):
    """Earliest joint re-entry after the last excursion, retained through the end."""
    entry = start
    for key, limit in limits.items():
        if key in interval_metrics:
            recovered = interval_recovery_entry(times, series[key], start, end, limit.minimum, limit.maximum)
            if recovered is None:
                return None
            entry = max(entry, recovered)
            continue
        points = clipped(times, series[key], start, end)
        if not limit.minimum <= points[-1][1] <= limit.maximum:
            return None
        for (a, x), (b, y) in zip(points, points[1:]):
            if not limit.minimum <= y <= limit.maximum:
                entry = max(entry, b)
            elif not limit.minimum <= x <= limit.maximum:
                bound = limit.minimum if x < limit.minimum else limit.maximum
                entry = max(entry, a + (b - a) * (bound - x) / (y - x))
    return entry - start if end - entry >= hold - 1e-12 else None


def assess_path(req, telemetry, *, surface_history=None, mesh_revision=None):
    path = req.runtime_path
    if path is None:
        return None
    times = [s.time_s for s in telemetry.samples]
    start, end = path.initial.window_s[0], path.final.window_s[1]
    issues = []
    result = {
        "schema_version": "hot-runtime-path-assessment-v3", "path_id": path.path_id,
        "definition": path.model_dump(mode="json"),
        "status": "unavailable", "passed": False, "issues": issues,
        "scope": "Same liquid fuel, prescribed spray velocity/size and air flow, annular sector only; staging or one complete shutdown/restart of fuel supply.",
        "pressure_sampling": "Containing cell at the declared fixed injector position; mean-removed full-path RMS, not a modal stability or limit-cycle proof.",
        "physical_validation": False, "crossfire_supported": False, "dual_fuel_supported": False,
        "external_reignition_supported": True,
        "endpoint_uncertainty_interpretation": "correlation-inflated block screening bound; confidence uncalibrated",
        "reaction_sampling_basis": INTERVAL_BASIS,
        "state_sampling_basis": "Temperature and fixed-position pressure use piecewise-linear instantaneous samples.",
    }
    if times[0] > min(start, req.run_plan.nonreacting_end_s) + 1e-12 or times[-1] < end - 1e-12:
        issues.append("PATH_HISTORY_INCOMPLETE")
    gaps = [b - a for a, b in zip(times, times[1:]) if b > start and a < end]
    if not gaps or max(gaps) > path.maximum_observation_gap_s * (1 + 1e-10):
        issues.append("PATH_OBSERVATION_GAP_EXCEEDED")
    frames = telemetry.injector_environment
    sensor = path.pressure_sensor_injector_id
    position = next(i.position_m for i in req.injectors if i.injector_id == sensor)
    if [f.time_s for f in frames] != times or any(
        sensor not in f.injectors or f.injectors[sensor].position_m != position for f in frames
    ):
        issues.append("PATH_FIXED_PRESSURE_HISTORY_MISSING_OR_MISMATCHED")
    masses = telemetry.injection_mass
    keys = set(path.maximum_control_rate_kg_s2)
    if [f.time_s for f in masses] != times or any(set(f.cumulative_mass_kg) != keys for f in masses):
        issues.append("PATH_ACTUAL_INJECTION_HISTORY_MISSING_OR_MISMATCHED")
    if issues:
        return result
    controls = {}
    for key in sorted(keys):
        profile = injector_profile(req, key)
        observed = [f.cumulative_mass_kg[key] for f in masses]
        error = max(abs(m - integrated_mass(profile, t)) for m, t in zip(observed, times))
        monotonic = all(b >= a - 1e-15 for a, b in zip(observed, observed[1:]))
        passed = monotonic and error <= path.maximum_injection_mass_error_kg
        controls[key] = {"maximum_absolute_mass_error_kg": error, "counter_monotonic": monotonic,
                        "limit_kg": path.maximum_injection_mass_error_kg, "passed": passed}
        if not passed:
            issues.append(f"PATH_ACTUAL_INJECTION_MISMATCH:{key}")
    series = {key: [getattr(s, key) for s in telemetry.samples] for key in (
        "temperature_max_K", "reaction_heat_release_W", "fuel_conversion_rate_kg_s"
    )}
    series["pressure_Pa"] = [f.injectors[sensor].pressure_Pa for f in frames]
    endpoints = {}
    for label, endpoint in (("initial", path.initial), ("final", path.final)):
        metrics = {}
        for key, limit in endpoint.limits.items():
            stats = block_statistics(times, series[key], start=endpoint.window_s[0], end=endpoint.window_s[1],
                                     block_duration=path.endpoint_block_duration_s, min_blocks=path.endpoint_min_blocks,
                                     interval_average=key in INTERVAL_PATH_METRICS)
            passed = (limit.minimum <= stats["mean"] - stats["uncertainty"]
                      and stats["mean"] + stats["uncertainty"] <= limit.maximum
                      and stats["uncertainty"] <= limit.absolute_uncertainty
                      and stats["drift"] <= limit.absolute_drift)
            metrics[key] = stats | {"unit": limit.unit, "limits": limit.model_dump(), "passed": passed}
            if not passed:
                issues.append(f"PATH_ENDPOINT_NOT_ACCEPTED:{label}:{key}")
        endpoints[label] = {"state_id": endpoint.state_id, "window_s": endpoint.window_s, "metrics": metrics}
        from .path_performance import endpoint_performance

        total_mass = [sum(f.cumulative_mass_kg.values()) for f in masses]
        window_mass = clipped(times, total_mass, *endpoint.window_s)
        identity = ((telemetry.candidate_id, telemetry.preparation_id, mesh_revision)
                    if surface_history is not None and mesh_revision is not None else None)
        performance = endpoint_performance(req, endpoint, surface_history, source_identity=identity,
                                          injected_mass_kg=window_mass[-1][1]-window_mass[0][1])
        endpoints[label]["performance"] = performance
        issues.extend(f"PATH_ENDPOINT_PERFORMANCE:{label}:{issue}" for issue in performance["issues"])
    # Include the initial hold and any waiting gap before the first control knot.
    transition = path.initial.window_s[0]
    temperature = clipped(times, series["temperature_max_K"], transition, end)
    peak = max(v for _, v in temperature)
    reference = max(e["metrics"]["temperature_max_K"]["mean"] for e in endpoints.values())
    overshoot = max(0.0, peak - reference)
    if peak > path.maximum_temperature_K or overshoot > path.maximum_temperature_overshoot_K:
        issues.append("PATH_TEMPERATURE_EXCURSION")
    low_heat = longest_low_interval(times, series["reaction_heat_release_W"], transition, end, path.minimum_heat_release_W)
    # During an explicitly commanded shutdown the flame may extinguish. Still
    # record its complete low-heat interval; screen both reacting holds and
    # require recovery after the final ramp. No user-selected exclusion windows.
    shutdown = path.purpose == "same_fuel_shutdown_restart"
    recovery_start = max(path.knots[-1].time_s, path.reignition.pulses[-1].end_s if path.reignition else 0)
    reacting_windows = ([[transition, path.knots[0].time_s], [recovery_start, end]]
                        if shutdown else [[transition, end]])
    low_by_window = [{"window_s": [a, b], "longest_low_reaction_duration_s": longest_low_interval(
        times, series["reaction_heat_release_W"], a, b, path.minimum_heat_release_W
    )} for a, b in reacting_windows]
    unexpected_low_heat = max(w["longest_low_reaction_duration_s"] for w in low_by_window)
    if unexpected_low_heat > path.maximum_low_heat_duration_s + 1e-12:
        issues.append("PATH_LOW_REACTION_DURATION_EXCEEDED")
    pressure_points = clipped(times, series["pressure_Pa"], transition, end)
    pressure_mean, pressure_rms = rms_about_mean(pressure_points)
    pressure_variance = variance_decomposition(pressure_points, path.endpoint_block_duration_s)
    if pressure_rms > path.maximum_pressure_rms_Pa:
        issues.append("PATH_PRESSURE_FLUCTUATION_EXCEEDED")
    recovery = recovery_time(times, series, path.final.limits, recovery_start, end, path.recovery_hold_s,
                             interval_metrics=INTERVAL_PATH_METRICS)
    if recovery is not None:
        recovery += recovery_start - path.knots[-1].time_s
    if recovery is None or recovery > path.maximum_recovery_time_s:
        issues.append("PATH_RECOVERY_NOT_ESTABLISHED")
    ignition = assess_reignition(path, telemetry.samples) if path.reignition else None
    if ignition and not ignition["passed"]:
        issues.append("PATH_REIGNITION_ENERGY_OR_REMOVAL_NOT_ACCEPTED")
    if not path.reignition and any(s.ignition_power_W != 0 for s in telemetry.samples if start <= s.time_s <= end):
        issues.append("PATH_EXTERNAL_IGNITION_NOT_REMOVED")
    result.update(status="pass" if not issues else "fail", passed=not issues, endpoints=endpoints,
                  actual_injection=controls, reignition=ignition, transient={
                      "shutdown_response": observe_shutdown(path, telemetry.samples),
                      "window_s": [transition, end], "peak_temperature_K": peak,
                      "control_transition_window_s": [path.knots[0].time_s, path.knots[-1].time_s],
                      "temperature_overshoot_above_endpoint_means_K": overshoot,
                      "longest_low_reaction_duration_s": low_heat,
                      "longest_uncommanded_low_reaction_duration_s": unexpected_low_heat,
                      "reacting_hold_checks": low_by_window,
                      "commanded_shutdown_window_s": ([path.knots[1].time_s, path.knots[2].time_s] if shutdown else None),
                      "low_reaction_excluded_control_window_s": ([path.knots[0].time_s, recovery_start] if shutdown else None),
                      "source_free_recovery_start_s": recovery_start,
                      "low_reaction_interpretation": "Duration of reconstructed low interval-average heat release; substep threshold crossings are unresolved. Not a validated lean extinction boundary.",
                      "pressure_mean_Pa": pressure_mean, "pressure_rms_Pa": pressure_rms,
                      "pressure_variance_diagnostic": {
                          **pressure_variance, "value_unit": "Pa", "variance_unit": "Pa^2",
                          "block_basis": "existing endpoint_block_duration_s; no new acceptance limit",
                          "diagnostic_only": True,
                      },
                      "recovery_time_after_control_end_s": recovery,
                      "maximum_observed_gap_s": max(gaps),
                      "declared_pressure_resolution_hz": path.pressure_resolution_hz,
                      "limits": {k: getattr(path, k) for k in (
                          "maximum_temperature_K", "maximum_temperature_overshoot_K", "minimum_heat_release_W",
                          "maximum_low_heat_duration_s", "maximum_pressure_rms_Pa", "maximum_recovery_time_s", "recovery_hold_s")},
                  })
    return result
