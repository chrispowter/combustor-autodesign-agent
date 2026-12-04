"""Hot A7 evidence-bounded search decisions, also usable without executing stages."""

from ..contracts import AgentId
from ..flow_domain import require_domain, state_domain
from ..simulation.hot.contracts import HotSolverArtifact
from .contracts import HotPerformanceArtifact
from .optimization import candidates, comparison_context, rank_observations


def observation_sources(state, store):
    require_domain(state_domain(state), "hot")
    approved = {identity: store.get(state.task_id, identity) for identity in state.approved_artifact_ids}
    observations, attempted = [], []
    current_candidate = None
    for item in approved.values():
        require_domain(item.data.get("flow_domain"), "hot")
        if item.agent_id == AgentId.A2:
            current_candidate = item.data["candidate_id"]
            if item.data["parameters"] not in attempted:
                attempted.append(item.data["parameters"])
        if item.agent_id != AgentId.A6:
            continue
        result = HotPerformanceArtifact.model_validate(item.data["performance"])
        source = approved.get(result.solver_artifact_id)
        valid = False
        if source and source.agent_id == AgentId.A5:
            solver = HotSolverArtifact.model_validate(source.data["solver"])
            a4 = approved.get(solver.preparation_id)
            a3 = next((approved[i] for i in a4.source_artifact_ids if i in approved
                       and approved[i].agent_id == AgentId.A3), None) if a4 and a4.agent_id == AgentId.A4 else None
            a2 = next((approved[i] for i in a3.source_artifact_ids if i in approved
                       and approved[i].agent_id == AgentId.A2), None) if a3 else None
            valid = (solver.a6_ready and solver.candidate_id == result.candidate_id
                     and solver.statistical_window_s == result.window_s
                     and solver.metrics == result.metrics and source.artifact_id in item.source_artifact_ids
                     and a4 is not None and a4.artifact_id in source.source_artifact_ids
                     and a2 is not None and a2.data["candidate_id"] == result.candidate_id
                     and a2.data["parameters"] == item.data["parameters"])
        source_eligibility = {"approved_a5_a6": valid, "a5_artifact_id": result.solver_artifact_id}
        if valid:
            source_eligibility["surface_source"] = {
                "path": solver.surface_history_file, "mesh_revision": solver.mesh_revision,
                "candidate_id": solver.candidate_id, "preparation_id": solver.preparation_id,
                "window_s": solver.statistical_window_s}
        observations.append({"artifact_id": item.artifact_id, **item.data,
            "source_eligibility": source_eligibility})
    current = next((row for row in reversed(observations)
                    if row["performance"]["candidate_id"] == current_candidate), None)
    return observations, attempted, current


def decision_plan(req, observations, attempted, current, *, service_context=None):
    """Absence of eligible evidence is a bounded stop, not a tool execution error."""
    context = comparison_context(req, service_context)
    remaining = max(0, req.max_candidates-len(attempted))
    evidence = {
        "current_performance": {"artifact_id": current["artifact_id"], "performance": current["performance"]} if current else None,
        "budget": {"attempted_candidates": len(attempted), "maximum_candidates": req.max_candidates,
                   "remaining_candidates": remaining},
        "target_applicability": {name: req.engineering_basis.target_basis[name].model_dump(mode="json")
                                 if req.engineering_basis else {"applicability": "legacy_unspecified"}
                                 for name in req.targets},
    }
    best, comparisons = (rank_observations(req, observations, current, service_context=service_context,
                                          require_source=True, allow_empty=True) if current else (None, []))
    evidence["eligibility"] = comparisons
    current_eligible = bool(current and any(r["artifact_id"] == current["artifact_id"] and r["eligible"] for r in comparisons))
    generated = []
    if not current:
        reason, owner = "current_a6_unavailable", "A5/A6"
    elif not current_eligible:
        physics = any(r.get("reason", "").startswith(("target_physics_", "target_assessment_"))
                      for r in comparisons if r["artifact_id"] == current["artifact_id"])
        reason, owner = ("target_applicability_review_required", "A1/A2") if physics else ("current_observation_ineligible", "A5/A6")
    elif current["performance"]["design_targets_met"]:
        reason, owner = "targets_met", None
    elif remaining == 0:
        reason, owner = "candidate_budget_exhausted", None
    else:
        generated = candidates(req, best["parameters"], attempted)
        reason, owner = ("candidate_available", "A2") if generated else ("candidate_range_exhausted", None)
    selection_reason = "Bounded untried coordinate poll" if generated else reason
    references = ["current_performance", "eligibility", "budget"]
    network = req.engineering_basis.network_design if req.engineering_basis else None
    if generated and network and network.feedback_surface_ids:
        from .flow_feedback import screen_with_flow_feedback

        generated, feedback = screen_with_flow_feedback(req, best, generated)
        evidence["flow_feedback"] = feedback
        references.append("flow_feedback")
        if generated:
            selection_reason = "Bounded coordinate poll screened by declared network and measured branch discrepancy"
        else:
            reason, owner = "flow_feedback_requires_review", feedback.get("suggested_review_stage", "A2")
            selection_reason = reason
    for candidate in generated:
        candidate["test_plan"] = {"required_stages": ["A2", "A3", "A4", "A5", "A6"],
            "comparison_reference": best["artifact_id"], "target_metrics": list(req.targets),
            "same_physics_and_statistics_required": True,
            "interpretation": "Bounded coordinate experiment only; overlap is indistinguishable, opposing resolved changes are a tradeoff; no calibrated significance or physical causality claim."}
    return {"candidates": generated, "selected": generated[0] if generated else None,
        "selection_mode": "rules", "selection_reason": selection_reason,
        "selection_evidence_refs": references,
        "hypothesis_status": "untested" if generated else "not_applicable",
        "best_observed_artifact_id": best["artifact_id"] if best else None,
        "poll_centre_parameters": best["parameters"] if best else None,
        "comparisons": comparisons, "context": context, "evidence": evidence,
        "current_observation_eligible": current_eligible, "reason": reason,
        "suggested_review_stage": owner, "review_is_automatic_revision": False,
        "optimality_proven": False, "engineering_release_ready": False}
