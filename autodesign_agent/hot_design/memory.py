"""Hot-scoped project evidence and independently reviewed terminal retrospective."""

import json
import re
from uuid import uuid4

from pydantic import model_validator

from ..artifacts import ArtifactStore
from ..contracts import (
    AgentArtifact,
    AgentId,
    DesignState,
    ResultStatus,
    RoutingDecision,
    TaskStatus,
)
from ..execution import read_json, save_json
from ..memory.contracts import (
    EvidenceBundle,
    EvidenceFact,
    ExperienceDraft,
    ExperienceDrafts,
    MemoryScope,
)
from ..memory.integration import ended
from ..memory.store import CaseMemory, validate_drafts
from ..orchestrator import Harness
from ..state import StateStore
from ..trace import TraceStore
from .contracts import HotDesignRequirements
from .optimization import comparison_context
from .workflow import HotMain, registries


def hot_scope(req, service_context=None):
    return MemoryScope(
        collection="hot-annular-spray",
        configuration="annular_sector",
        fuel=req.fuel.fuel_id if req.fuel else "unresolved",
        operating_condition="liquid_spray_reacting",
        regime="hot",
        operating_point=req.operating_point.point_id if req.operating_point else "unresolved",
        inputs=comparison_context(req, service_context),
    )


def advisory_cases(state, role):
    """Exact hot scope only. Memories never supply measurements or execution rights."""
    from ..flow_domain import require_domain, state_domain

    require_domain(state_domain(state), "hot")
    root = state.user_goal.get("memory_root")
    if not root:
        return []
    req = HotDesignRequirements.model_validate(state.user_goal["requirements"])
    records = CaseMemory(root).search(hot_scope(req, state.user_goal.get("service_context")),
                                    role=role, exclude_project=state.task_id, limit=3)
    return [{"record_id": r.record_id, "source_project": r.project_id,
             "lesson": r.lesson.model_dump(mode="json"), "evidence_refs": [f.ref for f in r.evidence],
             "use": "advisory_only_not_current_evidence", "requires_current_validation": True}
            for r in records]


def project_evidence(workflow, state):
    h = workflow.harness
    req = HotDesignRequirements.model_validate(state.user_goal["requirements"])
    facts = []
    for identity in state.available_artifact_ids:
        a = h.artifact_store.get(state.task_id, identity)
        facts.append(
            EvidenceFact(
                ref=identity,
                role=a.agent_id,
                kind="artifact",
                summary=a.artifact_type,
                status=a.status.value,
                approved=identity in state.approved_artifact_ids,
                values=a.data | {"errors": a.errors, "warnings": a.warnings},
            )
        )
    traces = h.trace_store.read(state.task_id)
    for event in traces:
        if event.event_type.value == "task_stopped":
            facts.append(
                EvidenceFact(
                    ref=event.event_id,
                    role=AgentId.MAIN,
                    kind="task_stopped",
                    summary="Original hot task stopped",
                    status=state.status.value,
                    values=event.payload,
                )
            )
    return EvidenceBundle(
        project_id=state.task_id,
        source_revision=traces[-1].event_id,
        project_status=state.status.value,
        scope=hot_scope(req, state.user_goal.get("service_context")),
        facts=facts,
        source_runtime=str(h.state_store.root.parent.resolve()),
    )


class RetrospectiveMain(HotMain):
    def route(self, state):
        done = bool(state.approved_artifact_ids)
        return RoutingDecision(
            route_id=f"hot-a8-route-{uuid4().hex}",
            task_id=state.task_id,
            action="FINISH" if done else "CALL_AGENT",
            next_agent=None if done else AgentId.A8,
            reason="Independent terminal hot evidence review",
        )


def unresolved_rejections(bundle):
    """A later approval of the same stage resolves its earlier failed attempt."""
    return [fact for i, fact in enumerate(bundle.facts) if fact.status in {"invalid", "error"}
            and not any(later.approved and later.role == fact.role for later in bundle.facts[i+1:])]


def terminal_assessment(bundle):
    """Explain recorded solver flags without conflating stage rejection and numerics."""
    plan = bundle.scope.inputs.get("run_plan") or {}
    planned_end = plan.get("end_time_s")
    solvers = []
    for fact in bundle.facts:
        solver = fact.values.get("solver") if fact.role == AgentId.A5 else None
        if not solver:
            continue
        achieved = solver["final_time_s"]
        reached = achieved >= planned_end - 1e-12 if planned_end is not None else None
        reason = solver["stop_reason"]
        interpretation = reason
        if reason == "physical_budget":
            interpretation = (
                "planned_horizon_completed" if reached else
                "physical_stop_before_planned_end" if reached is False else
                "planned_horizon_unknown"
            )
        metric_checks = {}
        for name, tolerance in plan.get("metric_tolerances", {}).items():
            metric = solver.get("metrics", {}).get(name, {})
            diagnostic = solver.get("surface_statistics_diagnostics", {}).get(name, {})
            available = metric.get("availability") == "available" and metric.get("unit") == tolerance["unit"]
            uncertainty, drift = metric.get("uncertainty"), diagnostic.get("drift")
            metric_checks[name] = {
                "estimate": metric.get("value"), "unit": metric.get("unit"),
                "uncertainty": uncertainty, "uncertainty_limit": tolerance["absolute_uncertainty"],
                "uncertainty_check": uncertainty <= tolerance["absolute_uncertainty"] if available and uncertainty is not None else None,
                "drift": drift, "drift_limit": tolerance["absolute_drift"],
                "drift_check": drift <= tolerance["absolute_drift"] if available and drift is not None else None,
                "design_target": bundle.scope.inputs.get("targets", {}).get(name),
            }
        performance = next((f for f in reversed(bundle.facts)
                            if f.role == AgentId.A6 and f.approved
                            and fact.approved and solver["a6_ready"]
                            and f.values.get("performance", {}).get("solver_artifact_id") == fact.ref
                            and f.values["performance"].get("candidate_id", solver["candidate_id"]) == solver["candidate_id"]), None)
        target_assessment = {
            "status": "reviewed_a6" if performance else "unavailable_without_reviewed_a6",
            "evidence_ref": performance.ref if performance else None,
            "target_verdicts": performance.values["performance"]["target_verdicts"] if performance else {},
            "target_assessments": performance.values["performance"].get("target_assessments", {}) if performance else {},
            "scope": "A5 estimates and individual statistical checks are diagnostic evidence. Only the reviewed A6 linked to this A5 supplies design-target verdicts; missing A6 is not a target failure.",
        }
        # Preserve the reviewed source verdict, but never promote unsupported
        # physics into a successful reusable target claim.
        if performance:
            original_verdicts = dict(target_assessment["target_verdicts"])
            basis = (bundle.scope.inputs.get("engineering_basis") or {}).get("target_basis", {})
            target_assessment["target_verdicts"] = {name: (
                "unavailable" if name in basis and basis[name]["applicability"] != "model_comparison_only" else verdict)
                for name, verdict in original_verdicts.items()}
            target_assessment["source_target_verdicts"] = original_verdicts
        solvers.append({
            "evidence_ref": fact.ref,
            "candidate_id": solver["candidate_id"],
            "artifact_status": fact.status,
            "approved": fact.approved,
            "planned_end_time_s": planned_end,
            "achieved_end_time_s": achieved,
            "reached_planned_end": reached,
            "stop_reason": reason,
            "stop_interpretation": interpretation,
            "metric_checks": metric_checks,
            "target_assessment": target_assessment,
            "acceptance_evidence": solver.get("acceptance_evidence", {}),
            "failure_categories": [category for flag, category in (
                ("numerics_valid", "numerical_or_execution_rejection"),
                ("statistics_valid", "statistical_rejection"),
                ("self_sustained", "persistent_reaction_not_established"),
                ("checkpoint_complete", "checkpoint_incomplete"),
                ("model_scope_valid", "declared_model_scope_unverified")) if not solver[flag]],
            **{key: solver[key] for key in (
                "numerics_valid", "statistics_valid", "self_sustained",
                "checkpoint_complete", "model_scope_valid", "a6_ready", "issues",
            )},
        })
    current_id = next((f.values.get("candidate_id") for f in reversed(bundle.facts)
                       if f.role == AgentId.A2 and f.approved), solvers[-1]["candidate_id"] if solvers else None)
    current = next((row for row in reversed(solvers) if row["candidate_id"] == current_id), None)
    search = next((f for f in reversed(bundle.facts) if f.role == AgentId.A7 and f.approved), None)
    search_current = bool(search and current and current["target_assessment"]["evidence_ref"] is not None
                          and current["target_assessment"]["evidence_ref"] ==
                          (search.values.get("evidence", {}).get("current_performance") or {}).get("artifact_id"))
    verdicts = current["target_assessment"]["target_verdicts"] if current else {}
    if not current:
        outcome = "pre_solver_failure" if unresolved_rejections(bundle) else "no_current_solver_evidence"
    elif current["failure_categories"]:
        outcome = "+".join(current["failure_categories"])
    elif not current["a6_ready"]:
        outcome = "execution_or_budget_rejection"
    elif not verdicts:
        outcome = "awaiting_reviewed_a6"
    elif "unavailable" in verdicts.values():
        outcome = "target_applicability_or_measurement_unavailable"
    elif all(v == "pass" for v in verdicts.values()):
        outcome = "targets_met_in_declared_scope"
    else:
        outcome = "targets_not_met_or_indeterminate"
    return {
        "source_project_status": bundle.project_status,
        "solver_evidence_available": bool(solvers),
        "solver_assessments": solvers,
        "current_candidate_id": current_id,
        "current_solver_evidence_ref": current["evidence_ref"] if current else None,
        "outcome_classification": outcome,
        "search_termination": search.values.get("reason") if search_current else None,
        "search_evidence_ref": search.ref if search_current else None,
        "engineering_release_ready": False,
        "scope": "Each assessment refers only to its cited A5 artifact, not to a later candidate. "
                 "Stage rejection does not imply numerical invalidity. Completing the planned "
                 "physical horizon does not establish statistical sufficiency.",
    }


def validate_hot_drafts(drafts, bundle):
    """Hot outcome claims need the corresponding stage evidence, not any approval."""
    if bundle.scope.regime != "hot":
        raise ValueError("HOT_A8_REQUIRES_HOT_EVIDENCE")
    validate_drafts(drafts, bundle)
    facts = {f.ref: f for f in bundle.facts}
    assessment = terminal_assessment(bundle)
    current = next((s for s in assessment["solver_assessments"]
                    if s["evidence_ref"] == assessment["current_solver_evidence_ref"]), None)
    scopes = []
    for lesson in drafts.experiences:
        cited = [facts[ref] for ref in lesson.evidence_refs]
        claim = "case_specific_observation_or_hypothesis"
        if lesson.outcome == "success":
            if any(role in lesson.roles for role in (AgentId.A6, AgentId.A7)):
                if not (current and assessment["outcome_classification"] == "targets_met_in_declared_scope"
                        and current["target_assessment"]["evidence_ref"] in lesson.evidence_refs):
                    raise ValueError("HOT_A8_PERFORMANCE_SUCCESS_REQUIRES_CURRENT_REVIEWED_TARGETS")
                claim = "targets_met_in_declared_model_only"
            elif AgentId.A5 in lesson.roles:
                if not any(f.role == AgentId.A5 and f.approved and f.values.get("solver", {}).get("a6_ready") for f in cited):
                    raise ValueError("HOT_A8_SOLVER_SUCCESS_REQUIRES_ACCEPTED_A5")
                claim = "accepted_solver_evidence_only"
            else:
                if not any(f.approved and f.role in lesson.roles for f in cited):
                    raise ValueError("HOT_A8_SUCCESS_REQUIRES_MATCHING_STAGE")
                claim = "approved_stage_result_only"
        scopes.append({"claim_scope": claim, "evidence_refs": lesson.evidence_refs,
                       "hypotheses_are_unverified": True, "engineering_release_ready": False})
    return scopes


class HotRetrospectiveRunner:
    flow_domain = "hot"

    def __init__(self, main, bundle):
        self.main, self.bundle = main, bundle

    def run(self, state, revision=None):
        bundle = self.bundle
        assessment = terminal_assessment(bundle)
        if self.main.client:

            class GroundedExperienceDrafts(ExperienceDrafts):
                @model_validator(mode="after")
                def grounded(self):
                    validate_hot_drafts(self, bundle)
                    return self

            result = self.main.client.chat_with_repair(
                [
                    {"role": "system", "content": self.main.prompts.read("hot_a8")},
                    {
                        "role": "user",
                        "content": json.dumps({
                            "terminal_assessment": assessment,
                            "frozen_evidence": bundle.model_dump(mode="json"),
                        }, ensure_ascii=False),
                    },
                ],
                prompt_snapshot_id=self.main.prompts.snapshot_id,
                response_model=GroundedExperienceDrafts,
                records=self.main.records,
            )
            drafts = ExperienceDrafts.model_validate(result.parsed.model_dump())
        else:
            rejected = unresolved_rejections(bundle)
            performance = [f for f in bundle.facts if f.role == AgentId.A6 and f.approved]
            unresolved_failure = bool(rejected) and bundle.project_status != "completed"
            source = (rejected[-1:] if unresolved_failure else performance[-1:]) or bundle.facts[
                -1:
            ]
            met = bool(
                performance
                and performance[-1].values["performance"]["design_targets_met"]
                and not unresolved_failure
                and bundle.project_status == "completed"
                and assessment["outcome_classification"] == "targets_met_in_declared_scope"
            )
            drafts = ExperienceDrafts(
                summary="Recorded hot workflow outcome; no inferred physical validation",
                experiences=[
                    ExperienceDraft(
                        title="Hot task " + bundle.project_id,
                        roles=[AgentId.MAIN, AgentId.A2, AgentId.A5, AgentId.A6, AgentId.A7],
                        outcome="failure"
                        if unresolved_failure
                        else "success"
                        if met
                        else "inconclusive",
                        observation="Design targets met in the declared evidence scope"
                        if met
                        else ("Recorded outcome: " + assessment["outcome_classification"]
                              + "; search termination: " + str(assessment["search_termination"])
                              + "; solver flags and target verdicts remain separate; no physical cause inferred"),
                        action="Revalidate current inputs, models and numerical evidence before reuse",
                        applicability="Exact hot fuel, operating point, model and statistics scope only",
                        limitations=[
                            "Software execution is not experimental validation",
                            "No engineering release",
                        ],
                        evidence_refs=[f.ref for f in source],
                    )
                ],
            )
        scopes = validate_hot_drafts(drafts, bundle)
        return AgentArtifact(
            artifact_id=f"hot-a8-{uuid4().hex}",
            task_id=state.task_id,
            agent_id=AgentId.A8,
            artifact_type="HotExperience",
            status=ResultStatus.WARNING,
            data={
                "flow_domain": "hot",
                "experience_drafts": drafts.model_dump(mode="json"),
                "source_revision": bundle.source_revision,
                "source_project_status": bundle.project_status,
                "terminal_assessment": assessment,
                "experience_assessments": scopes,
                "cited_facts": [
                    fact.model_dump(mode="json")
                    for fact in bundle.facts
                    if any(fact.ref in lesson.evidence_refs for lesson in drafts.experiences)
                ],
            },
            warnings=["CASE_SPECIFIC_REQUIRES_CURRENT_VALIDATION"],
        )

    def drain_call_records(self):
        return self.main.drain_call_records()


def after_result(workflow, state, *, revision=None, reason=None):
    root = workflow.memory_root
    bundle = project_evidence(workflow, state)
    project = root / "projects" / state.task_id
    save_json(project / "evidence.json", bundle.model_dump(mode="json"))
    for role in AgentId:
        facts = [f for f in bundle.facts if f.role in {role, AgentId.MAIN}]
        (project / f"{role.value}.md").write_text(
            f"# {role.value} 热态项目证据\n\n仅为轨迹视图；原始产物和审核为准。\n\n"
            + "\n".join(f"- {f.ref}: {f.summary}; {f.status}; approved={f.approved}" for f in facts)
            + "\n",
            encoding="utf-8",
        )
    if not workflow.with_a8 or not ended(state, workflow.harness.trace_store):
        return None
    status_file = project / "retrospective.json"
    previous = read_json(status_file) if status_file.exists() else {}
    revision = revision or previous.get("revision")
    base = root / "retrospectives" / state.task_id
    runtime = base
    context = {}
    if revision:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", revision):
            raise ValueError("HOT_A8_INVALID_REVISION")
        runtime = base / "revisions" / revision
        context_file = runtime / "revision.json"
        if context_file.exists():
            context = read_json(context_file)
            if previous.get("revision") != revision:
                raise ValueError("HOT_A8_REVISION_ALREADY_SUPERSEDED")
            if reason is not None and context["reason"] != reason.strip():
                raise ValueError("HOT_A8_REVISION_REASON_CHANGED")
        else:
            if not reason or not reason.strip():
                raise ValueError("HOT_A8_REVISION_REQUIRES_REASON")
            context = {
                "revision": revision, "reason": reason.strip(),
                "superseded_record_ids": list(dict.fromkeys(
                    previous.get("record_ids", []) + previous.get("superseded_record_ids", [])
                )),
            }
            # Re-review the same evidence; never silently replace the source case.
            if (base / "evidence.json").exists():
                if read_json(base / "evidence.json") != bundle.model_dump(mode="json"):
                    raise ValueError("HOT_A8_FROZEN_EVIDENCE_CHANGED")
            save_json(context_file, context)
            save_json(status_file, {**context, "status": "pending", "record_ids": [],
                                    "runtime": str(runtime)})
    evidence = runtime / "evidence.json"
    if evidence.exists():
        if read_json(evidence) != bundle.model_dump(mode="json"):
            raise ValueError("HOT_A8_FROZEN_EVIDENCE_CHANGED")
    else:
        save_json(evidence, bundle.model_dump(mode="json"))
    states, artifacts, traces = (
        StateStore(runtime / "states"),
        ArtifactStore(runtime / "artifacts"),
        TraceStore(runtime / "traces"),
    )
    # Only the A8 direct runner is installed here; all native roles remain unavailable.
    agents, prompts, tools = registries(states, artifacts, workflow.provider, runtime)
    main = RetrospectiveMain(artifacts, prompts, workflow.harness.router.client)
    h = Harness(
        agent_registry=agents,
        prompt_registry=prompts,
        tool_registry=tools,
        state_store=states,
        artifact_store=artifacts,
        trace_store=traces,
        router=main,
        reviewer=main,
        agents={AgentId.A8: HotRetrospectiveRunner(main, bundle)},
        flow_domain="hot",
        max_iterations=3,
    )
    task_id = "a8-" + state.task_id + ("-" + revision if revision else "")
    if states.history(task_id):
        final = h.resume(task_id)
    else:
        final = h.start(
            DesignState(
                task_id=task_id,
                task_type="hot_retrospective",
                model_id=state.model_id,
                user_goal={"flow_domain": "hot", "requirements": state.user_goal["requirements"]},
                prompt_snapshot_id=prompts.snapshot_id,
                toolset_snapshot_id=tools.snapshot_id,
            )
        )
    status = {**context, "status": final.status.value, "record_ids": [], "runtime": str(runtime)}
    if final.status == TaskStatus.COMPLETED:
        artifact = artifacts.get(task_id, final.approved_artifact_ids[-1])
        approval = next(
            a.approval
            for a in artifacts.approval_records(task_id)
            if a.approval.artifact_id == artifact.artifact_id
        )
        drafts = ExperienceDrafts.model_validate(artifact.data["experience_drafts"])
        validate_hot_drafts(drafts, bundle)
        published = CaseMemory(root).publish(
            bundle,
            drafts,
            summary_task_id=task_id,
            artifact_id=artifact.artifact_id,
            review_id=approval.review_id,
        )
        status.update(status="published", record_ids=[r.record_id for r in published])
        for record_id in context.get("superseded_record_ids", []):
            CaseMemory(root).withdraw(
                record_id, f"Superseded by reviewed hot retrospective {revision}: {context['reason']}"
            )
    save_json(status_file, status)
    return status
