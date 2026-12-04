"""Observe shutdown response without treating a fuel command as extinction."""

import math


def observe_shutdown(path, samples):
    if path.purpose != "same_fuel_shutdown_restart":
        return None
    start, end = path.knots[1].time_s, path.knots[2].time_s
    # Native powers are averages over (previous time, current time]. A step
    # straddling a control knot cannot resolve the response inside shutdown.
    intervals = [(a.time_s, b.time_s, b.reaction_heat_release_W)
                 for a, b in zip(samples, samples[1:])
                 if a.time_s >= start - 1e-12 and b.time_s <= end + 1e-12]
    result = {
        "commanded_window_s": [start, end],
        "basis": "Complete native intervals; right-endpoint recorded interval-average reaction power.",
        "minimum_heat_release_W": path.minimum_heat_release_W,
        "complete_intervals": len(intervals),
        "physical_extinction_validated": False,
        "pulse_causality_established": False,
        "interpretation": "Resolved low reaction is a screening observation, not a validated flame-extinction boundary. Recovery or delivered pulse energy alone does not establish pulse-caused reignition.",
    }
    if not intervals:
        return result | {"status": "unavailable", "reason": "NO_COMPLETE_SHUTDOWN_INTERVAL"}
    if any(b <= a or b-a > path.maximum_observation_gap_s*(1+1e-10)
           or not math.isfinite(q) for a, b, q in intervals):
        return result | {"status": "unavailable", "reason": "INVALID_SHUTDOWN_SAMPLING"}
    longest = current = total = 0.0
    for a, b, q in intervals:
        if q < path.minimum_heat_release_W:
            current += b-a
            total += b-a
        else:
            current = 0.0
        longest = max(longest, current)
    return result | {
        "status": "low_reaction_observed" if total else "reaction_persisted",
        "observed_window_s": [intervals[0][0], intervals[-1][1]],
        "observed_duration_s": sum(b-a for a, b, _ in intervals),
        "unresolved_edge_duration_s": max(0, intervals[0][0]-start) + max(0, end-intervals[-1][1]),
        "minimum_recorded_reaction_heat_W": min(q for _, _, q in intervals),
        "maximum_recorded_reaction_heat_W": max(q for _, _, q in intervals),
        "reaction_energy_J": math.fsum((b-a)*q for a, b, q in intervals),
        "total_low_reaction_duration_s": total,
        "longest_low_reaction_duration_s": longest,
        "trailing_low_reaction_duration_s": current,
    }
