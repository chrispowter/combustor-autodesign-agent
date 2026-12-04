"""A6 engineering interpretation; rejected A5 data remain diagnostic only."""


def expected_definition(name):
    from .surfaces import FUEL_METRICS, fuel_metric_definition, metric_metadata

    if name in FUEL_METRICS:
        return "1", fuel_metric_definition(name)
    if name in {"Tt_out", "Tt_in", "max_timeMean_Tt", "timeMean_max_Tt", "Pt_in", "Pt_out",
                "ht_out", "total_pressure_loss", "OTDF_mean", "reverse_mass_flow_kg_s",
                "outlet_forward_mass_flow", "inlet_reverse_mass_flow"} or (
                    name.startswith("branch.") and name.endswith((".forward_kg_s", ".reverse_kg_s", ".net_fraction"))):
        return metric_metadata(name)
    return None


def target_assessments(solver, req):
    from .postprocess import target_verdict

    rows = {}
    for name, target in req.targets.items():
        metric = solver.metrics.get(name)
        available = metric is not None and metric.availability == "available"
        definition = expected_definition(name)
        # Keep explicit scalar test/extension providers usable, but native face
        # claims must retain the canonical observable, not merely matching units.
        semantic = available and (not solver.surface_history_file or (
            definition is not None and (metric.unit, metric.definition) == definition))
        basis = req.engineering_basis.target_basis[name] if req.engineering_basis else None
        applicability = basis.applicability if basis else "legacy_unspecified"
        supported = basis is None or applicability == "model_comparison_only"
        diagnostic = target_verdict(metric, target) if available and semantic else "unavailable"
        reasons = []
        if not solver.a6_ready:
            reasons.append("A5_NOT_ACCEPTED")
        if not available:
            reasons.append(metric.reason if metric else "METRIC_MISSING")
        if available and not semantic:
            reasons.append("METRIC_DEFINITION_NOT_SUPPORTED_BY_SAVED_FIELD_CONTRACT")
        if available and metric.unit != target.unit:
            reasons.append("TARGET_UNIT_MISMATCH")
        if not supported:
            reasons.append("TARGET_PHYSICS_" + applicability.upper())
        rows[name] = {"target": target.model_dump(mode="json"),
            "metric": metric.model_dump(mode="json") if metric else None,
            "diagnostic_interval_comparison": diagnostic,
            "formal_verdict": diagnostic if not reasons else "unavailable",
            "blocking_reasons": reasons,
            "model_applicability": applicability,
            "applicability_reason": basis.reason if basis else "Legacy input has no per-target engineering validation claim.",
            "statistical_issues": [i for i in solver.issues if i.startswith(("STATISTICAL_", "REQUIRED_METRIC_", "STATISTICS_")) and name in i.split(":")],
            "uncertainty_kind": "screening_bound", "confidence_calibrated": False,
            "evidence_kind": "saved_face_contract" if solver.surface_history_file else "legacy_scalar_service"}
    return rows


def fuel_budget_interpretation(budget):
    if not budget or "injected_cumulative_kg" not in budget:
        return {"availability": "unavailable", "reason": "No complete window fuel ledger available."}
    injected = budget["injected_cumulative_kg"]
    if injected <= 0:
        return {"availability": "unavailable", "reason": "No positive window injection."}
    components = {"parent_consumed": "parent_consumed_cumulative_kg",
                  "liquid_escape_net": "liquid_escape_net_cumulative_kg",
                  "gas_parent_escape_net": "gas_parent_escape_net_cumulative_kg",
                  "suspended_liquid_change": "suspended_liquid_kg",
                  "deposited_liquid_change": "deposited_liquid_kg", "gas_parent_change": "gas_parent_kg"}
    if not all(key in budget for key in components.values()):
        return {"availability": "unavailable", "reason": "Incomplete fuel-fate components."}
    fractions = {name: budget[key]/injected for name, key in components.items()}
    return {"availability": "available", "injected_kg": injected, "fractions_of_window_injection": fractions,
        "closure_residual_fraction": 1-sum(fractions.values()),
        "evaporated_fraction": budget["evaporated_cumulative_kg"]/injected,
        "chemical_release_over_input": budget.get("chemical_energy_release_over_input"),
        "interpretation": "Signed escapes and inventory CHANGES, not final inventories. Evaporation is an internal phase transfer and is not an additional fate share. Neither evaporation nor parent consumption is engineering combustion efficiency."}


def engineering_evaluation(solver, req):
    def metric(name):
        return solver.metrics[name].value if name in solver.metrics and solver.metrics[name].availability == "available" else None
    inlet, outlet, peak = metric("Tt_in"), metric("Tt_out"), metric("max_timeMean_Tt")
    return {"schema_version": "hot-engineering-evaluation-v1", "flow_domain": "hot",
        "a5_accepted": solver.a6_ready, "formal_a6_report_generated": False,
        "target_assessments": target_assessments(solver, req),
        "temperature": {"inlet_Tt_K": inlet, "outlet_Tt_K": outlet, "max_time_mean_Tt_K": peak,
            "mean_temperature_rise_K": outlet-inlet if inlet is not None and outlet is not None else None,
            "peak_excess_over_outlet_mean_K": peak-outlet if peak is not None and outlet is not None else None,
            "forward_advected_outlet_ht_J_kg": metric("ht_out"),
            "interpretation": "Mean total temperature is not mixed-out enthalpy temperature; OTDF uses the declared mean-field maximum, not the time-mean instantaneous maximum."},
        "fuel_fate": fuel_budget_interpretation(solver.acceptance_evidence.get("fuel_budget")),
        "unmeasured": ["validated ignition/extinction margin", "NOx/soot prediction", "metal wall temperature/life",
                       "post-solution yPlus assessment", "grid/time-step/parcel independence"],
        "limitations": req.models.limitations,
        "uncertainty_scope": "Existing bounds retain all gates but have no calibrated confidence coverage; grid, time-step, parcel and model errors are not included.",
        "engineering_release_ready": False}
