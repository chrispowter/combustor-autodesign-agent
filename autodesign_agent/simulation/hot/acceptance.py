"""Observable A5 reaction evidence, distinct from validated flame stability."""

import math

from .interval_series import INTERVAL_BASIS, interval_mean
from .reignition import source_removal_time


def reaction_evidence(telemetry, req, window):
    plan = req.run_plan
    times = [s.time_s for s in telemetry.samples]
    removal = source_removal_time(req)
    if req.runtime_path and req.runtime_path.reignition:
        # An interval ending just after pulse removal can still contain its
        # final partial energy. Require complete intervals after source removal.
        after = [b for a, b in zip(telemetry.samples, telemetry.samples[1:]) if a.time_s >= removal]
    else:
        after = [s for s in telemetry.samples if s.time_s > removal
                 and not math.isclose(s.time_s, removal, rel_tol=1e-13, abs_tol=1e-15)]
    coverage = (times[0] <= removal < times[-1] and bool(after)
                and all(b-a <= plan.sample_interval_s * 1.5 for a, b in zip(times, times[1:])
                        if b > removal))
    source_off = bool(after) and all(s.ignition_power_W == 0 for s in after)
    power = req.operating_point.fuel_sector * req.fuel.lower_heating_value_J_kg
    blocks = []
    if window and window[1] > window[0]:
        count = int(round((window[1] - window[0]) / plan.block_duration_s))
        for i in range(count):
            a, b = window[0] + i * plan.block_duration_s, window[0] + (i+1) * plan.block_duration_s
            heat = interval_mean(times, [s.reaction_heat_release_W for s in telemetry.samples], a, b)
            conversion = interval_mean(times, [s.fuel_conversion_rate_kg_s for s in telemetry.samples], a, b)
            blocks.append({"window_s": [a, b], "mean_heat_release_W": heat,
                "mean_parent_consumption_kg_s": conversion,
                "heat_release_over_nominal_fuel_power": heat/power,
                "parent_consumption_over_nominal_fuel_rate": conversion/req.operating_point.fuel_sector,
                "heat_release_screen_passed": heat >= plan.minimum_heat_release_W,
                "positive_parent_consumption": conversion > 0})
    return {"post_ignition_history_covered": coverage, "ignition_source_off": source_off,
        "last_declared_ignition_removal_s": removal,
        "nominal_sector_fuel_power_W": power, "minimum_heat_release_W": plan.minimum_heat_release_W,
        "minimum_heat_release_over_nominal_fuel_power": plan.minimum_heat_release_W/power,
        "blocks": blocks, "reaction_sampling_basis": INTERVAL_BASIS,
        "screen_passed": coverage and source_off and bool(blocks) and all(
            b["heat_release_screen_passed"] and b["positive_parent_consumption"] for b in blocks),
        "flame_stability_validated": False,
        "interpretation": "Persistent reaction after declared ignition removal under this model; normalized rates are diagnostics, not efficiency, ignition reliability or extinction margin."}


def acceptance_evidence(req, telemetry, numeric, balance_maxima, stat_issues, reaction, checkpoint, scope, issues):
    limits = {"mass": req.run_plan.mass_relative_tolerance, "energy": req.run_plan.energy_relative_tolerance}
    balance = {key: {"maximum_interval_relative_error": value,
                    "limit": limits.get(key, req.run_plan.element_relative_tolerance),
                    "passed": value is not None and value <= limits.get(key, req.run_plan.element_relative_tolerance)}
               for key, value in balance_maxima.items()}
    return {"schema_version": "hot-acceptance-evidence-v1", "flow_domain": "hot",
        "gates": {
            "numerical_health": {"passed": not any(not i.startswith("BALANCE_UNCLOSED:") for i in numeric),
                                 "issues": [i for i in numeric if not i.startswith("BALANCE_UNCLOSED:")]},
            "interval_balances": {"passed": bool(balance) and all(v["passed"] for v in balance.values()), "quantities": balance},
            "persistent_reaction": {"passed": reaction["screen_passed"]},
            "statistics": {"passed": not stat_issues, "issues": list(stat_issues),
                           "uncertainty_interpretation": "screening_bound", "confidence_calibrated": False},
            "checkpoint": {"passed": checkpoint},
            "declared_operating_scope": {"passed": scope, "checks": telemetry.scope_checks,
                "interpretation": "Declared thermo/model interfaces and preparation scope only; does not validate target physics or grid independence."},
            "execution_and_budget": {"passed": not any(i.startswith(("NATIVE_EXECUTION_NOT_ACCEPTABLE:", "PHYSICAL_BUDGET_", "WALL_BUDGET_", "STEP_BUDGET_")) for i in issues)}},
        "reaction": reaction, "blocking_issues": list(issues),
        "engineering_release_ready": False}
