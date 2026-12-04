"""Declared thermodynamic and averaging definitions for hot A6."""

import math

from ...hot_design.contracts import HotPerformanceArtifact
from .monitoring import time_mean

R_UNIVERSAL = 8314.46261815324  # J/(kmol K)


def nasa7_stagnation(temperature, pressure, velocity, species):
    """Ideal-gas frozen-composition Tt/Pt using NASA7 cp/h/s, never constant rho.

    species: [{Y, molecular_weight_kg_kmol, ranges:[{low_K,high_K,a:[7]}]}].
    Formation enthalpy cancels in the stagnation conversion, composition stays fixed.
    """
    if pressure <= 0 or temperature <= 0 or not species:
        raise ValueError("INVALID_THERMODYNAMIC_STATE")
    if abs(sum(s["Y"] for s in species) - 1) > 1e-8 or any(s["Y"] < 0 for s in species):
        raise ValueError("SPECIES_NOT_CLOSED")
    r_mix = sum(s["Y"] * R_UNIVERSAL / s["molecular_weight_kg_kmol"] for s in species)

    def thermo(t):
        h, entropy = 0.0, 0.0
        for s in species:
            entry = next((r for r in s["ranges"] if r["low_K"] <= t <= r["high_K"]), None)
            if entry is None:
                raise ValueError("THERMO_TEMPERATURE_OUT_OF_RANGE")
            a = entry["a"]
            if len(a) != 7:
                raise ValueError("NASA7_COEFFICIENTS_REQUIRED")
            r = s["Y"] * R_UNIVERSAL / s["molecular_weight_kg_kmol"]
            cp_r = a[0] + a[1] * t + a[2] * t * t + a[3] * t**3 + a[4] * t**4
            if cp_r <= 0:
                raise ValueError("NONPOSITIVE_CP")
            h += r * (
                a[0] * t
                + a[1] * t * t / 2
                + a[2] * t**3 / 3
                + a[3] * t**4 / 4
                + a[4] * t**5 / 5
                + a[5]
            )
            entropy += r * (
                a[0] * math.log(t)
                + a[1] * t
                + a[2] * t * t / 2
                + a[3] * t**3 / 3
                + a[4] * t**4 / 4
                + a[6]
            )
        return h, entropy

    h, entropy = thermo(temperature)
    target = h + sum(v * v for v in velocity) / 2
    low = temperature
    high = min(max(r["high_K"] for r in s["ranges"]) for s in species)
    if thermo(high)[0] < target:
        raise ValueError("STAGNATION_STATE_OUTSIDE_THERMO_RANGE")
    for _ in range(80):
        mid = (low + high) / 2
        if thermo(mid)[0] < target:
            low = mid
        else:
            high = mid
    tt = (low + high) / 2
    pt = pressure * math.exp((thermo(tt)[1] - entropy) / r_mix)
    if not all(math.isfinite(v) for v in (tt, pt, target)):
        raise ValueError("NONFINITE_TOTAL_STATE")
    return {"Tt_K": tt, "Pt_Pa": pt, "ht_J_kg": target}


def surface_mean(values, signed_mass_flux):
    if len(values) != len(signed_mass_flux) or not values:
        raise ValueError("SURFACE_SHAPE_MISMATCH")
    if not all(math.isfinite(v) for v in (*values, *signed_mass_flux)):
        raise ValueError("NONFINITE_SURFACE")
    forward = sum(max(0, m) for m in signed_mass_flux)
    reverse = -sum(min(0, m) for m in signed_mass_flux)
    if forward <= 0:
        raise ValueError("NO_FORWARD_MASS_FLOW")
    return sum(v * max(0, m) for v, m in zip(values, signed_mass_flux)) / forward, reverse


def time_mean_otdf(times, outlet_tt, outlet_mass_flux, inlet_tt_mean, start, end):
    """max(timeMean(Tt)); weights are each face's timeMean(positive mdot)."""
    if not (len(times) == len(outlet_tt) == len(outlet_mass_flux) == len(inlet_tt_mean)):
        raise ValueError("SURFACE_TIME_SHAPE_MISMATCH")
    n = len(outlet_tt[0])
    if not n or any(len(row) != n for row in outlet_tt + outlet_mass_flux):
        raise ValueError("CHANGING_SURFACE_TOPOLOGY")
    tt = [time_mean(times, [row[i] for row in outlet_tt], start, end) for i in range(n)]
    weights = [
        time_mean(times, [max(0, row[i]) for row in outlet_mass_flux], start, end) for i in range(n)
    ]
    avg, _ = surface_mean(tt, weights)
    inlet = time_mean(times, inlet_tt_mean, start, end)
    if avg - inlet <= 1e-8:
        raise ValueError("OTDF_NONPOSITIVE_TEMPERATURE_RISE")
    return {
        "OTDF_mean": (max(tt) - avg) / (avg - inlet),
        "Tt_out": avg,
        "max_timeMean_Tt": max(tt),
        "timeMean_max_Tt": time_mean(times, [max(row) for row in outlet_tt], start, end),
        "reverse_mass_flow_kg_s": time_mean(
            times, [-sum(min(0, m) for m in row) for row in outlet_mass_flux], start, end
        ),
    }


def target_verdict(metric, target):
    if metric is None or metric.availability != "available" or metric.unit != target.unit:
        return "unavailable"
    lo, hi = metric.value - metric.uncertainty, metric.value + metric.uncertainty
    if (
        target.minimum is not None
        and hi < target.minimum
        or target.maximum is not None
        and lo > target.maximum
    ):
        return "fail"
    if (
        target.minimum is not None
        and lo < target.minimum
        or target.maximum is not None
        and hi > target.maximum
    ):
        return "indeterminate"
    return "pass"


def performance(solver, requirements, solver_artifact_id):
    if not solver.a6_ready or solver.statistical_window_s is None:
        raise ValueError("HOT_A5_NOT_ACCEPTED")
    from .path_assessment import require_path_acceptance
    require_path_acceptance(requirements, solver)
    from .evaluation import target_assessments

    assessments = target_assessments(solver, requirements)
    verdicts = {name: row["formal_verdict"] for name, row in assessments.items()}
    return HotPerformanceArtifact(
        candidate_id=solver.candidate_id,
        solver_artifact_id=solver_artifact_id,
        window_s=solver.statistical_window_s,
        metrics=solver.metrics,
        target_verdicts=verdicts,
        design_targets_met=bool(verdicts) and all(v == "pass" for v in verdicts.values()),
        model_scope=requirements.models.limitations,
        target_assessments=assessments,
    )
