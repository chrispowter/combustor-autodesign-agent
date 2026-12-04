"""New plans from rejected hot evidence; never mutate or accept the source run."""

import json
import math
from pathlib import Path
from typing import Literal

from pydantic import Field, create_model

from ..contracts import AgentId, TaskStatus
from ..execution import read_json, save_json
from ..flow_domain import require_domain, state_domain
from ..simulation.hot.contracts import HotModel, HotRunPlan, HotSolverArtifact, Name
from .contracts import HotDesignRequirements
from .runners import approved


def replay_preserves_source(req, old, new):
    """Permit only the deterministic, non-promoting capability annotation on legacy evidence."""
    from .capabilities import capability_report

    comparable = dict(new)
    evidence = dict(new.get("acceptance_evidence", {}))
    previous_capability = old.get("acceptance_evidence", {}).get("model_capability")
    current_capability = evidence.get("model_capability")
    if previous_capability is not None and current_capability is not None and "spray_volume_scope" not in previous_capability:
        from ..simulation.hot.spray_observation import spray_scope_report

        # A legacy history has no parcel-volume observations. Strip only this
        # exact new unknown annotation for comparison; retain all original
        # decisions, metrics and validation results. Never mutate saved evidence.
        if (current_capability.get("spray_volume_scope") == spray_scope_report()
                and current_capability.get("runtime_scope_checked") is False):
            legacy = dict(current_capability)
            legacy.pop("spray_volume_scope")
            added = {"DILUTE_SPRAY_ENVELOPE_NOT_DECLARED",
                     "POINT_SPRAY_GAS_VOLUME_DISPLACEMENT_IS_OMITTED_PHYSICAL_ENERGY_GATE_REMAINS_REQUIRED"}
            legacy["warnings"] = [w for w in legacy["warnings"] if w not in added]
            legacy["runtime_scope_checked"] = legacy["observed_local_envelope"] is not None
            evidence["model_capability"] = legacy
            comparable["acceptance_evidence"] = evidence
    if req.model_capability is None and "model_capability" not in old.get("acceptance_evidence", {}):
        expected = capability_report(req)
        if expected["design_constraint"] == "pass" and evidence.get("model_capability") == expected:
            evidence.pop("model_capability")
            if "acceptance_evidence" in old:
                comparable["acceptance_evidence"] = evidence
            else:
                # Pre-evidence legacy artifacts never saved the diagnostic
                # breakdown. Preserve every original flag/metric/issue below;
                # the newly computed breakdown cannot change those decisions.
                comparable.pop("acceptance_evidence", None)
    excluded = {"surface_statistics_diagnostics", "evidence_files"}
    return {k: v for k, v in old.items() if k not in excluded} == {
        k: v for k, v in comparable.items() if k not in excluded}


class HotReplanPolicy(HotModel):
    """Declared planning heuristics, not new numerical acceptance criteria."""

    statistics_duration_factor: int = Field(default=2, ge=2, le=4)
    cost_margin: float = Field(default=1.25, ge=1, le=2)
    gross_target_mismatch_fraction: float = Field(default=0.25, gt=0, le=1)


class HotReplanChoice(HotModel):
    option_id: Name
    rationale: Name
    evidence_refs: list[Name] = Field(min_length=1, max_length=12)
    hypotheses: list[Name] = Field(default_factory=list, max_length=3)


def current_solver_evidence(state, store):
    require_domain(state_domain(state), "hot")
    if state.status not in {TaskStatus.FAILED, TaskStatus.COMPLETED}:
        return None
    artifact = next((store.get(state.task_id, identity)
                     for identity in reversed(state.available_artifact_ids)
                     if store.get(state.task_id, identity).agent_id == AgentId.A5), None)
    if artifact is None or "solver" not in artifact.data:
        return None
    require_domain(artifact.data.get("flow_domain"), "hot")
    solver = HotSolverArtifact.model_validate(artifact.data["solver"])
    a2, a3, a4 = (approved(state, store, role) for role in (AgentId.A2, AgentId.A3, AgentId.A4))
    if (not all((a2, a3, a4))
            or solver.candidate_id != a2.data["candidate_id"]
            or solver.preparation_id != a4.artifact_id
            or solver.mesh_revision != a4.data["preparation"]["mesh_revision"]
            or a4.artifact_id not in artifact.source_artifact_ids
            or a3.artifact_id not in a4.source_artifact_ids
            or a2.artifact_id not in a3.source_artifact_ids):
        return None
    return artifact, solver, a2, a3, a4


def current_rejected_solver(state, store):
    source = current_solver_evidence(state, store)
    return source if source and state.status == TaskStatus.FAILED and not source[1].a6_ready else None


def diagnose(req, solver, *, policy=None, cost=None):
    """Classify evidence and generate bounded choices. LLMs cannot author patches."""
    policy = policy or HotReplanPolicy()
    if req.missing_inputs():
        raise ValueError("HOT_REPLAN_REQUIRES_COMPLETE_SOURCE_INPUTS")
    if solver.a6_ready:
        raise ValueError("HOT_REPLAN_REQUIRES_REJECTED_SOLVER")
    facts = {
        "source_acceptance": {key: getattr(solver, key) for key in (
            "numerics_valid", "statistics_valid", "self_sustained",
            "checkpoint_complete", "model_scope_valid", "a6_ready")},
        "source_issues": solver.issues,
        "source_window": solver.statistical_window_s,
        "model_scope": req.models.model_dump(mode="json"),
    }
    statistical_only = (
        solver.numerics_valid and solver.self_sustained and solver.checkpoint_complete
        and solver.model_scope_valid and not solver.statistics_valid and bool(solver.issues)
        and all(issue.startswith(("STATISTICAL_UNCERTAINTY:", "STATISTICAL_DRIFT:"))
                or issue in {"INSUFFICIENT_SAMPLE_DURATION", "INSUFFICIENT_PHYSICAL_BLOCKS"}
                for issue in solver.issues)
    )
    mismatches = []
    for name, target in req.targets.items():
        metric = solver.metrics.get(name)
        if metric is None or metric.availability != "available" or metric.unit != target.unit:
            continue
        tolerance = req.run_plan.metric_tolerances[name]
        precision_ok = (metric.uncertainty <= tolerance.absolute_uncertainty
                        and not any(issue.endswith(":" + name) for issue in solver.issues))
        distance = max(0.0,
                       target.minimum - metric.value - metric.uncertainty
                       if target.minimum is not None else 0.0,
                       metric.value - metric.uncertainty - target.maximum
                       if target.maximum is not None else 0.0)
        scale = max(abs(v) for v in (target.minimum, target.maximum) if v is not None) or 1.0
        gross = precision_ok and distance / scale > policy.gross_target_mismatch_fraction
        facts[f"metric.{name}"] = {
            "estimate": metric.model_dump(mode="json"), "target": target.model_dump(mode="json"),
            "individual_precision_checks_pass": precision_ok,
            "normalized_interval_distance": distance / scale,
            "gross_mismatch_heuristic": gross,
            "scope": "Diagnostic prioritization only; not A6 acceptance or a design verdict.",
        }
        if gross:
            mismatches.append(name)
    for name, diagnostic in solver.surface_statistics_diagnostics.items():
        facts[f"blocks.{name}"] = diagnostic.model_dump(mode="json")
    options = [{"option_id": "stop", "action": "retain_failure", "owner": "MAIN",
                "execution_ready": False, "reason": "Retain the rejected evidence without another run."}]
    if not statistical_only:
        classification = "evidence_or_numerics_review"
        options.insert(0, {"option_id": "inspect_evidence", "action": "inspect_failed_checks",
                           "owner": "MAIN/A5", "execution_ready": False,
                           "reason": "Statistics extension cannot repair invalid numerics, missing evidence or failed self-sustain."})
    elif req.runtime_path:
        classification = "runtime_path_review"
        options.insert(0, {"option_id": "inspect_runtime_path", "action": "review_model_assumptions",
                           "owner": "MAIN/A1", "execution_ready": False,
                           "reason": "A runtime path binds endpoint windows and transient limits. Review its complete evidence before proposing a new path; a statistics-only extension would change that contract."})
        facts["runtime_path"] = solver.acceptance_evidence.get("runtime_path", {"status": "unavailable"})
    elif mismatches:
        classification = "physics_and_statistics_review"
        options.insert(0, {"option_id": "inspect_physics", "action": "review_model_assumptions",
                           "owner": "MAIN/A1", "execution_ready": False,
                           "reason": "Precise diagnostic estimates are far from targets: " + ", ".join(mismatches),
                           "required_work": [
                               "Measure saved outlet fuel/oxygen transport and temperature distribution.",
                               "Separate mixing, evaporation, chemistry and residence-time hypotheses; do not infer one root cause.",
                               "Declare model/input changes in a new task before A2-A5; do not rerun frozen A3/A4 on statistical failure alone.",
                               "Replan the statistical window after the physical assumptions are reviewed."]})
    else:
        classification = "statistics_replan"
        old = req.run_plan
        blocks = max(old.min_blocks, math.ceil(old.minimum_sample_duration_s / old.block_duration_s - 1e-12))
        block = old.block_duration_s * policy.statistics_duration_factor
        start = max(old.development_end_s, solver.final_time_s)
        plan = HotRunPlan.model_validate(old.model_dump(mode="json") | {
            "development_end_s": start, "block_duration_s": block,
            "minimum_sample_duration_s": blocks * block, "end_time_s": start + blocks * block,
        })
        estimate = None
        if (cost and cost.get("status") == "estimated"
                and cost.get("phase") == "development_statistics"
                and cost.get("mean_delta_t_s", 0) > 0
                and cost.get("wall_seconds_per_step", 0) > 0):
            rate = cost["wall_seconds_per_step"] / cost["mean_delta_t_s"]
            estimate = (cost["recorded_phase_wall_seconds"]
                        + max(0, plan.end_time_s - solver.final_time_s) * rate) * policy.cost_margin
        ready = estimate is not None and estimate <= old.max_wall_seconds
        options.insert(0, {
            "option_id": "plan_statistics", "action": "new_run_plan", "owner": "MAIN/A1",
            "execution_ready": ready, "run_plan": plan.model_dump(mode="json"),
            "conditional_fresh_run_wall_seconds": estimate,
            "reason": "Longer development and blocks; same physics, tolerances and wall/step limits. Fresh run, no old/new statistical stitching.",
            "cost_scope": "Conditional estimate from measured throughput; not a runtime guarantee.",
            "blocker": None if ready else "Measured cost unavailable or exceeds the original wall budget.",
        })
    return {
        "schema_version": "hot-replanning-v1", "flow_domain": "hot",
        "classification": classification, "candidate_id": solver.candidate_id,
        "preparation_id": solver.preparation_id, "policy": policy.model_dump(mode="json"),
        "facts": facts, "options": options, "recommended_option_id": options[0]["option_id"],
        "acceptance": False, "starts_solver": False,
        "scope": "A new plan from rejected evidence; never an A6/A7 observation or a source-task repair.",
    }


def choose(report, *, client=None, records=None, prompt_name="replan"):
    if client is None:
        refs = (["competing_diagnosis", "source_acceptance", "source_issues"]
                if prompt_name == "investigate" and "competing_diagnosis" in report["facts"]
                else ["source_acceptance", "source_issues"])
        return HotReplanChoice(option_id=report["recommended_option_id"],
                               rationale="Deterministic evidence-priority policy",
                               evidence_refs=refs)
    prompt = (Path(__file__).resolve().parents[1] / "prompts/hot" / (prompt_name + ".md")).read_text(encoding="utf-8")
    # Bind the generated option/evidence set to validation, including the existing
    # one-shot schema repair, rather than leaving references as unconstrained text.
    bound_choice = create_model(
        "HotBoundReplanChoice", __base__=HotReplanChoice,
        option_id=(Literal[tuple(option["option_id"] for option in report["options"])], ...),
        evidence_refs=(list[Literal[tuple(report["facts"])]], Field(min_length=1, max_length=12)),
    )
    reply = client.chat_with_repair(
        [{"role": "system", "content": prompt},
         {"role": "user", "content": json.dumps(report, ensure_ascii=False)}],
        records=[] if records is None else records,
        prompt_snapshot_id=f"hot-{prompt_name}-v2", response_model=bound_choice,
    )
    return HotReplanChoice.model_validate(reply.parsed.model_dump())


def replan_task(runtime, task_id, output, *, client=None, reassess=False, policy=None):
    """Read a terminal source task; save a distinct proposal without launching CFD."""
    from ..artifacts import ArtifactStore
    from ..state import StateStore
    from ..simulation.hot.assessment import assess
    from ..simulation.hot.contracts import HotPreparationArtifact
    from ..simulation.hot.cost import cost_report
    from ..simulation.hot.monitoring import HotTelemetry

    root, output = Path(runtime).resolve() / "hot", Path(output).resolve()
    state = StateStore(root / "states").latest(task_id).state
    source = current_rejected_solver(state, ArtifactStore(root / "artifacts"))
    if source is None:
        raise ValueError("HOT_REPLAN_REQUIRES_CURRENT_REJECTED_A5")
    artifact, solver, a2, a3, a4 = source
    req = HotDesignRequirements.model_validate(state.user_goal["requirements"])
    if output.is_relative_to(root):
        raise ValueError("HOT_REPLAN_OUTPUT_MUST_BE_SEPARATE_FROM_SOURCE_RUNTIME")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "source.json", {
        "task_id": task_id, "artifact_id": artifact.artifact_id,
        "requirements": req.model_dump(mode="json"), "solver": solver.model_dump(mode="json"),
        "service_context": state.user_goal.get("service_context"),
    })
    native = (state.user_goal.get("service_context") or {}).get("implementation") == "hot-native-services-v1"
    cost = None
    if native:
        directory = Path(artifact.data["execution_directory"])
        cost = cost_report(directory / "native")
        if cost["preparation_id"] != solver.preparation_id:
            raise ValueError("HOT_REPLAN_COST_SOURCE_MISMATCH")
    if reassess:
        if not native:
            raise ValueError("HOT_REPLAN_REASSESS_REQUIRES_NATIVE_EVIDENCE")
        case = Path(solver.case_path)
        measured = HotTelemetry.model_validate(read_json(case / "hot-collected/telemetry.json"))
        replay = assess(measured, req, HotPreparationArtifact.model_validate(a4.data["preparation"]),
                        solver.preparation_id, case_root=case, stop_reason=solver.stop_reason,
                        surface_history_file=solver.surface_history_file)
        old, new = solver.model_dump(mode="json"), replay.model_dump(mode="json")
        if not replay_preserves_source(req, old, new):
            raise ValueError("HOT_REPLAN_REPLAY_CHANGED_SOURCE_DECISION_OR_METRICS")
        solver = replay
        save_json(output / "reassessed-solver.json", new)
    report = diagnose(req, solver, policy=policy, cost=cost)
    report.update(source_task_id=task_id, source_artifact_id=artifact.artifact_id,
                  selection_mode="llm" if client else "rules", original_task_unchanged=True)
    if native and report["classification"] == "physics_and_statistics_review":
        from ..simulation.hot.physics_diagnostics import read_transport_diagnostics

        physics, faces = read_transport_diagnostics(req, solver)
        save_json(output / "physics-diagnostics.json", physics)
        save_json(output / "outlet-face-diagnostics.json", faces)
        report["facts"]["physics_transport"] = physics
        inspection = next(option for option in report["options"] if option["option_id"] == "inspect_physics")
        inspection["completed_work"] = ["Saved outlet transport, static temperature and fuel-fate diagnostics: physics_transport"]
        inspection["required_work"] = inspection["required_work"][1:]
    save_json(output / "request.json", report)
    records = []
    try:
        choice = choose(report, client=client, records=records)
    finally:
        save_json(output / "model-calls.json", [record.model_dump(mode="json") for record in records])
    selected = next(option for option in report["options"] if option["option_id"] == choice.option_id)
    report.update(choice=choice.model_dump(mode="json"), selected=selected,
                  hypotheses_verified=False, requirements_file=None, native_config_file=None)
    if selected["action"] == "new_run_plan" and selected["execution_ready"]:
        # Current A3 geometry preserves a rejected later candidate, not the initial baseline.
        effective = req.model_dump(mode="json") | {
            "geometry": a3.data["geometry"], "run_plan": selected["run_plan"],
        }
        next_req = HotDesignRequirements.model_validate(effective)
        if next_req.geometry.parameter_values != a2.data["parameters"]:
            raise ValueError("HOT_REPLAN_CURRENT_GEOMETRY_MISMATCH")
        save_json(output / "requirements.json", next_req.model_dump(mode="json"))
        report["requirements_file"] = str(output / "requirements.json")
        if native:
            config = dict(state.user_goal["service_context"]["config"])
            config["nonreacting_continuation"] = None
            save_json(output / "native.json", config)
            report["native_config_file"] = str(output / "native.json")
    save_json(output / "replanning.json", report)
    (output / "report.md").write_text(
        "# Hot rejected-run replanning\n\n"
        f"Source: `{task_id}` / `{artifact.artifact_id}`\n\n"
        f"Classification: `{report['classification']}`; selection: `{choice.option_id}`\n\n"
        f"{choice.rationale}\n\n"
        + "\n".join(f"- Unverified hypothesis: {item}" for item in choice.hypotheses)
        + "\n\nAcceptance: false. No solver started. Source task unchanged.\n"
        + "See replanning.json for evidence, bounded options and any new input files.\n",
        encoding="utf-8",
    )
    return report | {"output": str(output)}
