"""Right-recorded solver interval averages, not instantaneous observations.

Clipping a step assumes its recorded average is uniform within that step. This
preserves full-step integrals but cannot resolve a physical substep event.
"""

import math


INTERVAL_BASIS = "right-recorded interval average; clipped steps use a constant reconstruction"
INTERVAL_METRICS = frozenset({"reaction_heat_release", "fuel_conversion_rate"})
INTERVAL_PATH_METRICS = frozenset({"reaction_heat_release_W", "fuel_conversion_rate_kg_s"})


def interval_segments(times, values, start, end):
    if len(times) != len(values) or len(times) < 2 or not start < end:
        raise ValueError("INVALID_TIME_SERIES")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("NONMONOTONIC_PHYSICAL_HISTORY")
    if start < times[0] - 1e-12 or end > times[-1] + 1e-12:
        raise ValueError("WINDOW_OUTSIDE_HISTORY")
    return [(max(a, start), min(b, end), value)
            for a, b, value in zip(times, times[1:], values[1:])
            if min(b, end) > max(a, start)]


def interval_mean(times, values, start, end):
    segments = interval_segments(times, values, start, end)
    return math.fsum((b-a)*value for a, b, value in segments) / (end-start)


def longest_low_interval(times, values, start, end, threshold):
    longest = current = 0.0
    for a, b, value in interval_segments(times, values, start, end):
        current = current + b-a if value < threshold else 0.0
        longest = max(longest, current)
    return longest


def interval_recovery_entry(times, values, start, end, minimum, maximum):
    """Start of the final run of in-band interval means, or None if ending out."""
    segments = interval_segments(times, values, start, end)
    if not minimum <= segments[-1][2] <= maximum:
        return None
    return max([start, *[b for _, b, value in segments if not minimum <= value <= maximum]])
