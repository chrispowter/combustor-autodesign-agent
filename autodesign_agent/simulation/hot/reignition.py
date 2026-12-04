"""Prescribed thermal pulses and observation checks, not ignition reliability."""


def pulse_energy(pulses, start, end):
    return sum(p.energy_J * max(0.0, min(end, p.end_s) - max(start, p.start_s))
               / (p.end_s - p.start_s) for p in pulses)


def source_removal_time(req):
    path = req.runtime_path
    return path.reignition.pulses[-1].end_s if path and path.reignition else req.run_plan.ignition_end_s


def assess_reignition(path, samples):
    """Native powers are interval averages; use right-endpoint energy increments."""
    pulses = path.reignition.pulses
    start = path.initial.window_s[0]
    actual = expected = max_cumulative_error = max_step_error = 0.0
    source_free_count = 0
    source_off = True
    for a, b in zip(samples, samples[1:]):
        if b.time_s < start:
            continue
        declared = pulse_energy(pulses, a.time_s, b.time_s)
        observed = b.ignition_power_W * (b.time_s-a.time_s)
        actual += observed
        expected += declared
        max_cumulative_error = max(max_cumulative_error, abs(actual-expected))
        max_step_error = max(max_step_error, abs(observed-declared))
        if a.time_s >= pulses[-1].end_s:
            source_free_count += 1
            source_off = source_off and b.ignition_power_W == 0
    limit = path.reignition.maximum_energy_error_J
    return {"declared_energy_J": sum(p.energy_J for p in pulses), "measured_energy_J": actual,
            "maximum_cumulative_error_J": max_cumulative_error, "maximum_step_error_J": max_step_error,
            "limit_J": limit, "source_removed_at_s": pulses[-1].end_s,
            "source_free_intervals": source_free_count, "source_off_after_last_pulse": source_off,
            "passed": (source_free_count > 0 and source_off and max(max_cumulative_error, max_step_error) <= limit)}
