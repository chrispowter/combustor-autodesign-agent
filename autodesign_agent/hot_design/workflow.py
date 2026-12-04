"""Independent hot application assembled on the common Harness infrastructure."""

import json
from pathlib import Path
from typing import Literal
from uuid import uuid4

from ..artifacts import ArtifactStore
from ..contracts import (
    AgentId,
    DesignState,
    ResultStatus,
    ReviewDecision,
    ReviewIssue,
    ReviewResult,
    RoutingAction,
    RoutingDecision,
    ToolCategory,
    ToolManifest,
)
from ..flow_domain import require_domain, state_domain
from ..orchestrator import Harness
from ..prompt_registry import (
    PromptManifest,
    PromptRegistry,
    PromptSpec,
    prompt_content_hash,
    prompt_manifest_snapshot_id,
)
from ..registry import AgentRegistry, AgentRegistryConfig, AgentSpec
from ..simulation.hot.contracts import HotModel, Name
from ..state import StateStore
from ..tools.registry import ToolRegistry, ToolRegistryConfig
from ..trace import TraceStore
from .contracts import HotDesignRequirements
from .runners import HotDispatch, HotRunner, ROLE_TO_TOOL, approved
from .service_context import execution_context, require_execution_context

PACKAGE = Path(__file__).resolve().parents[1]


class HotReviewDraft(HotModel):
    decision: Literal["APPROVE", "STOP", "REJECT", "REVISE"]
    reason: Name


def review_stage_context(role):
    """Current-stage obligations, not a request for future-stage results."""
    checks, permission, downstream = {
        AgentId.A1: (
            "Input completeness, engineering provenance, per-target applicability and executable stage plan; missing legacy engineering budgets are explicitly unavailable",
            "A2 parameter validation",
            ["CAD", "mesh", "CFD", "performance"],
        ),
        AgentId.A2: (
            "Bounded geometry, sector flow, CHON/zone budgets, explicit heat/flow-scale assumptions and their limitations, optional wall thermal/coolant/property-range constraint, frozen model context; estimates do not establish downstream performance",
            "A3 geometry generation",
            ["CAD", "mesh", "CFD logs", "ignition", "statistics", "performance targets"],
        ),
        AgentId.A3: (
            "Current candidate geometry, topology, sector consistency, represented air paths and geometry-bound hot region intents; spray envelopes are geometric diagnostics, not trajectories",
            "A4 mesh and case preparation",
            ["mesh", "CFD logs", "ignition", "statistics", "performance targets"],
        ),
        AgentId.A4: (
            "Current geometry lineage, mesh/boundaries, declared hot region cell spans, wall-treatment assumptions, parcel budget, fuel and numerical setup; a size target is not mesh independence or measured yPlus",
            "A5 native solver execution",
            ["CFD trajectory", "ignition", "statistics", "performance targets"],
        ),
        AgentId.A5: (
            "Current solver lineage, detailed numerical/balance/ignition-off reaction/statistics/checkpoint/budget gates; persistent reaction is not validated flame stability and operating scope is not target physics; a6_ready must hold",
            "A6 performance analysis",
            ["design target achievement"],
        ),
        AgentId.A6: (
            "Saved-field replay of accepted current A5; canonical observable definitions, screening bounds, separate diagnostic target comparisons and physics applicability, signed fuel-fate closure; no unmeasured engineering claims",
            "A7 bounded design decision",
            ["design target achievement as a condition of reporting valid performance"],
        ),
        AgentId.A7: (
            "Current linked approved A5/A6, per-target physics eligibility, screening-bound comparisons, bounded candidates and separate stop reasons; cited selection evidence and untested hypothesis; advisory memories cannot supply observations; selection must return through A2",
            "A2 for selected candidate, otherwise terminal report",
            [],
        ),
        AgentId.A8: (
            "Frozen current-candidate solver/target/search outcomes support each lesson; matching-stage success and current reviewed A6 for performance success; numerical/statistical/model/budget/target distinctions and unverified hypotheses; no physical validation claim",
            "Publish scoped experience only after approval",
            [
                "new CFD execution",
                "design target achievement as a condition of recording failure or inconclusive experience",
            ],
        ),
    }[role]
    return {
        "stage": role.value,
        "required_checks": checks,
        "approval_allows": permission,
        "not_required_at_this_stage": downstream,
        "approval_is_engineering_validation": False,
    }


def registries(states, artifacts, provider, runtime):
    prompts = []
    for role in AgentId:
        path = f"prompts/hot/{role.value.lower()}.md"
        text = (PACKAGE / path).read_text(encoding="utf-8")
        prompts.append(
            PromptSpec(
                prompt_id=f"hot_{role.value.lower()}",
                prompt_version="hot-v1",
                owner=role,
                purpose="review_artifact" if role == AgentId.MAIN else "plan_task",
                path=path,
                output_schema="schemas/hot_review.schema.json"
                if role == AgentId.MAIN
                else "schemas/agent_artifact.schema.json",
                content_sha256=prompt_content_hash(text),
            )
        )
    prompt_registry = PromptRegistry(
        PromptManifest(snapshot_id=prompt_manifest_snapshot_id(prompts), prompts=prompts), PACKAGE
    )
    specs, manifests, implementations = [], [], {}
    for role in AgentId:
        tool_id = ROLE_TO_TOOL.get(role)
        specs.append(
            AgentSpec(
                agent_id=role,
                description=f"Independent hot {role.value}",
                capabilities=[f"hot_{role.value.lower()}"],
                prompt_refs=[f"prompts/hot/{role.value.lower()}.md"],
                input_schemas=["schemas/hot_design_requirements.schema.json"],
                output_schemas=["schemas/agent_artifact.schema.json"],
                default_tool_ids=[tool_id] if tool_id else [],
            )
        )
        if tool_id:
            implementation = f"autodesign_agent.hot_design.runners.{tool_id}"
            manifests.append(
                ToolManifest(
                    tool_id=tool_id,
                    tool_version="hot-contract-v1",
                    description=f"{role.value}: fixed hot stage; task-bound inputs from state",
                    category=ToolCategory.PROFESSIONAL,
                    agents=[role],
                    deterministic=True,
                    input_schema="schemas/hot_tool_request.schema.json",
                    output_schema="schemas/tool_result.schema.json",
                    implementation=implementation,
                )
            )
            implementations[implementation] = HotDispatch(
                role, states, artifacts, provider, runtime / "stages"
            )
    tools = ToolRegistry(
        ToolRegistryConfig(tools=manifests),
        project_root=PACKAGE,
        implementations=implementations,
        flow_domain="hot",
    )
    return AgentRegistry(AgentRegistryConfig(agents=specs)), prompt_registry, tools


class HotMain:
    flow_domain = "hot"

    def __init__(self, artifacts, prompts, client=None, *, traces=None):
        self.artifacts, self.prompts, self.client = artifacts, prompts, client
        self.traces = traces
        self.records = []

    def drain_call_records(self):
        records, self.records = tuple(self.records), []
        return records

    def route(self, state):
        require_domain(state_domain(state), "hot")
        req = HotDesignRequirements.model_validate(state.user_goal["requirements"])
        last = (
            self.artifacts.get(state.task_id, state.approved_artifact_ids[-1])
            if state.approved_artifact_ids
            else None
        )
        action, next_agent, reason = RoutingAction.CALL_AGENT, AgentId.A1, "Build hot task plan"
        if last:
            missing = list(
                dict.fromkeys(req.missing_inputs() + last.data.get("missing_inputs", []))
            )
            if last.agent_id == AgentId.A1 and missing:
                action, next_agent, reason = (
                    RoutingAction.ASK_USER,
                    None,
                    "Missing hot inputs: " + ", ".join(missing),
                )
            elif last.agent_id == AgentId.A7:
                if last.data.get("selected"):
                    next_agent, reason = (
                        AgentId.A2,
                        "MAIN-approved bounded candidate returns to A2 validation",
                    )
                else:
                    action, next_agent, reason = RoutingAction.FINISH, None, last.data["reason"]
            else:
                next_agent = AgentId(f"A{int(last.agent_id.value[1:]) + 1}")
                reason = f"Current hot {last.agent_id.value} artifact approved"
        return RoutingDecision(
            route_id=f"hot-route-{uuid4().hex}",
            task_id=state.task_id,
            action=action,
            next_agent=next_agent,
            reason=reason,
            input_artifact_ids=[last.artifact_id] if last else [],
        )

    def review(self, state, artifact):
        from .diagnostics import verified_repair

        require_domain(artifact.data.get("flow_domain", "cold"), "hot")
        valid = artifact.status in {ResultStatus.OK, ResultStatus.WARNING}
        decision = ReviewDecision.APPROVE if valid else ReviewDecision.REJECT
        repair = None
        if not valid:
            req = HotDesignRequirements.model_validate(state.user_goal["requirements"])
            repair = verified_repair(state, artifact, self.artifacts, self.traces, req)
            if repair:
                decision = ReviewDecision.REVISE
        reason = (
            "Independent hot deterministic checks passed"
            if valid
            else "; ".join(artifact.errors or artifact.warnings)
        )
        if (valid or repair) and self.client is not None:
            from ..llm_client import LLMClientError

            try:
                result = self.client.chat(
                    [
                        {"role": "system", "content": self.prompts.read("hot_main")},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "review_stage": review_stage_context(artifact.agent_id),
                                    "artifact": artifact.model_dump(mode="json"),
                                    "requirements": state.user_goal["requirements"],
                                    "verified_repair": {
                                        "target_agent": repair["target_agent"].value,
                                        "action": repair["request"].action,
                                        "repairs_used": repair["repairs_used"],
                                        "budget": repair["budget"],
                                    }
                                    if repair
                                    else None,
                                },
                                ensure_ascii=False,
                            ),
                        },
                    ],
                    prompt_snapshot_id=self.prompts.snapshot_id,
                    response_model=HotReviewDraft,
                )
            except LLMClientError as exc:
                if exc.record is not None:
                    self.records.append(exc.record)
                raise
            self.records.append(result.record)
            decision, reason = ReviewDecision(result.parsed.decision), result.parsed.reason
        if decision == ReviewDecision.APPROVE and not valid:
            raise ValueError("HOT_MAIN_CANNOT_APPROVE_INVALID_ARTIFACT")
        if decision == ReviewDecision.REVISE and not repair:
            raise ValueError("HOT_MAIN_REVISION_REQUIRES_CURRENT_OWNER_EVIDENCE")
        # A per-step diagnostic list can exceed the shared review text contract.
        # Keep the complete evidence on its artifact; summarize without changing
        # the rejection, thresholds, or source errors.
        if len(reason) > 10000:
            suffix = f"; [Summary shortened; complete diagnostics retained in artifact {artifact.artifact_id}]"
            reason = reason[:10000 - len(suffix)] + suffix
        return ReviewResult(
            review_id=f"hot-review-{uuid4().hex}",
            task_id=state.task_id,
            artifact_id=artifact.artifact_id,
            decision=decision,
            deterministic_status=artifact.status,
            summary=reason or "Hot stage rejected",
            target_agent=repair["target_agent"] if decision == ReviewDecision.REVISE else None,
            issues=[
                ReviewIssue(
                    code="HOT_FROZEN_STAGE_REBUILD",
                    message="Rebuild the evidenced owning stage once with frozen inputs; do not change physics or tolerances",
                    evidence_refs=[artifact.artifact_id, repair["request"].candidate_id],
                )
            ]
            if decision == ReviewDecision.REVISE
            else [],
        )


class HotWorkflow:
    flow_domain = "hot"

    def __init__(self, harness, provider, *, with_a8=True, memory_root=None):
        self.harness = harness
        self.provider, self.with_a8 = provider, with_a8
        self.memory_root = Path(memory_root or harness.state_store.root.parent / "memory").resolve()

    def _after(self, state, *, revision=None, reason=None):
        from .memory import after_result
        from ..execution import read_json, save_json

        try:
            after_result(self, state, revision=revision, reason=reason)
        except Exception as exc:
            status_file = self.memory_root / "projects" / state.task_id / "retrospective.json"
            previous = read_json(status_file) if status_file.exists() else {}
            save_json(
                status_file,
                {**previous, "status": "retryable_error", "error": f"{type(exc).__name__}: {exc}"},
            )
        report = self.result(state.task_id)
        destination = self.harness.state_store.root.parent / "results" / state.task_id
        save_json(destination / "result.json", report)
        lines = [
            "# 热态任务结果",
            "",
            f"任务：{state.task_id}；状态：{state.status.value}。",
            f"当前候选数值验收：{report['numerical_acceptance']}；目标达标：{report['design_targets_met']}。",
            "工程发布就绪：否。软件执行、数值验收、设计目标与物理验证分别判断。",
            "",
        ]
        if report["performance"]:
            lines += ["当前 A6 报告：", ""] + [
                f"- [{Path(p).name}]({Path(p).as_posix()})"
                for p in report["performance"].get("report_files", [])
            ]
        if report["best_observed"]:
            lines += [
                "",
                f"搜索中选作中心的历史候选：{report['best_observed']['candidate_id']}。该排序不代表统计上更优，也不替代当前候选结果。",
            ]
        if report.get("search_decision"):
            decision = report["search_decision"]
            lines += ["", f"A7 决策：{decision['reason']}；当前观测可用于搜索：{decision['current_observation_eligible']}。",
                      "未达到目标、模型不支持、候选预算耗尽和范围耗尽分别处理；停止搜索不代表最优。"]
        if report.get("replanning_preview"):
            preview = report["replanning_preview"]
            lines += [
                "",
                "重规划诊断：",
                "",
                f"- 分类：{preview['classification']}；建议：{preview['recommended_option_id']}。",
                "- 这是基于拒绝证据的新计划建议，不授予 A6/A7 许可，也不启动求解。",
                "- 可使用 hot-design replan 保存并审核独立方案；源任务保持原结论。",
            ]
        lines += ["", "记录：", ""] + [
            f"- {item}" for item in report["warnings"] + report["errors"]
        ]
        (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return state

    def start(self, *, task_id, requirements, message=""):
        req = HotDesignRequirements.model_validate(requirements)
        # Relative paths refer to the submitting cwd, never a later resume directory.
        paths = {}
        for group, names in {
            "fuel": ("chemistry_file", "thermo_file", "transport_file", "liquid_properties_file"),
            "geometry": ("geometry_file", "annular_blueprint_file", "geometry_evidence_file"),
        }.items():
            value = getattr(req, group)
            if value is not None:
                paths[group] = value.model_copy(
                    update={
                        name: str(Path(path).expanduser().resolve())
                        for name in names
                        if (path := getattr(value, name))
                    }
                )
        req = req.model_copy(update=paths)
        state = DesignState(
            task_id=task_id,
            task_type="hot_design",
            user_goal={
                "flow_domain": "hot",
                "requirements": req.model_dump(mode="json"),
                "message": message,
                "review_mode": "llm" if self.harness.router.client is not None else "rules",
                "memory_root": str(self.memory_root),
                "with_a8": self.with_a8,
                "service_context": execution_context(self.provider),
            },
            model_id=self.harness.router.client.config.model_id
            if self.harness.router.client
            else "deterministic-hot-rules-v1",
            prompt_snapshot_id=self.harness.prompt_registry.snapshot_id,
            toolset_snapshot_id=self.harness.tool_registry.snapshot_id,
        )
        return self._after(self.harness.start(state))

    def resume(self, task_id):
        state = self.harness.state_store.latest(task_id).state
        require_domain(state_domain(state), "hot")
        require_execution_context(state, self.provider)
        mode = "llm" if self.harness.router.client is not None else "rules"
        if state.user_goal["review_mode"] != mode:
            raise ValueError("HOT_RESUME_REQUIRES_ORIGINAL_REVIEW_MODE")
        if (
            state.user_goal["memory_root"] != str(self.memory_root)
            or state.user_goal["with_a8"] != self.with_a8
        ):
            raise ValueError("HOT_RESUME_REQUIRES_ORIGINAL_MEMORY_SETTINGS")
        return self._after(self.harness.resume(task_id))

    def review_retrospective(self, task_id, *, revision, reason):
        """Review terminal evidence in a new A8 runtime without resuming the source task."""
        from .memory import ended

        state = self.harness.state_store.latest(task_id).state
        require_domain(state_domain(state), "hot")
        if not self.with_a8 or not ended(state, self.harness.trace_store):
            raise ValueError("HOT_A8_REVIEW_REQUIRES_TERMINAL_TASK")
        mode = "llm" if self.harness.router.client is not None else "rules"
        if state.user_goal["review_mode"] != mode:
            raise ValueError("HOT_A8_REVIEW_REQUIRES_ORIGINAL_REVIEW_MODE")
        if not revision or not reason.strip():
            raise ValueError("HOT_A8_REVISION_REQUIRES_ID_AND_REASON")
        return self._after(state, revision=revision, reason=reason)

    def result(self, task_id):
        from ..execution import read_json
        from .replanning import current_rejected_solver, diagnose

        state = self.harness.state_store.latest(task_id).state
        memory_status = self.memory_root / "projects" / task_id / "retrospective.json"
        a5 = approved(state, self.harness.artifact_store, AgentId.A5)
        a6 = approved(state, self.harness.artifact_store, AgentId.A6)
        a2 = approved(state, self.harness.artifact_store, AgentId.A2)
        a3 = approved(state, self.harness.artifact_store, AgentId.A3)
        a4 = approved(state, self.harness.artifact_store, AgentId.A4)
        lineage_current = bool(
            a2
            and a3
            and a4
            and a2.artifact_id in a3.source_artifact_ids
            and a3.artifact_id in a4.source_artifact_ids
        )
        if a5 and (
            not lineage_current
            or a5.data["solver"]["candidate_id"] != a2.data["candidate_id"]
            or a5.data["solver"]["preparation_id"] != a4.artifact_id
        ):
            a5 = None
        if a6 and (
            not a5
            or a6.data["performance"]["candidate_id"] != a2.data["candidate_id"]
            or a6.data["performance"]["solver_artifact_id"] != a5.artifact_id
        ):
            a6 = None
        a7 = approved(state, self.harness.artifact_store, AgentId.A7)
        best = None
        if a7 and a7.data.get("best_observed_artifact_id"):
            best = self.harness.artifact_store.get(
                state.task_id, a7.data["best_observed_artifact_id"]
            ).data["performance"]
        rejected = current_rejected_solver(state, self.harness.artifact_store)
        replanning = (
            diagnose(
                HotDesignRequirements.model_validate(state.user_goal["requirements"]), rejected[1]
            )
            if rejected
            else None
        )
        return {
            "task_id": task_id,
            "flow_domain": "hot",
            "status": state.status.value,
            "review_mode": state.user_goal["review_mode"],
            "service_context": state.user_goal.get("service_context"),
            "numerical_acceptance": bool(a5 and a5.data["solver"]["a6_ready"]),
            "design_targets_met": bool(a6 and a6.data["performance"]["design_targets_met"]),
            "performance": a6.data["performance"] if a6 else None,
            "best_observed": best,
            "search_decision": {key: a7.data.get(key) for key in (
                "reason", "current_observation_eligible", "suggested_review_stage", "optimality_proven")}
                if a7 and a6 and a6.artifact_id in a7.source_artifact_ids else None,
            "engineering_release_ready": False,
            "warnings": state.warnings,
            "errors": state.errors,
            "runtime": str(self.harness.state_store.root.parent),
            "retrospective": read_json(memory_status) if memory_status.exists() else None,
            "replanning_preview": replanning,
        }


def build_hot_design_workflow(
    *,
    runtime_dir,
    provider=None,
    native_config=None,
    llm_client=None,
    max_iterations=150,
    with_a8=True,
    memory_root=None,
):
    """Provider is a fixed hot service object, never a model-selected module or command."""
    if provider is not None and native_config is not None:
        raise ValueError("HOT_SERVICE_PROVIDER_AND_NATIVE_CONFIG_ARE_EXCLUSIVE")
    if provider is None:
        from .native_services import HotNativeServices

        provider = HotNativeServices(native_config)
    root = Path(runtime_dir).resolve() / "hot"
    states, artifacts, traces = (
        StateStore(root / "states"),
        ArtifactStore(root / "artifacts"),
        TraceStore(root / "traces"),
    )
    agents, prompts, tools = registries(states, artifacts, provider, root)
    main = HotMain(artifacts, prompts, llm_client, traces=traces)
    harness = Harness(
        agent_registry=agents,
        prompt_registry=prompts,
        tool_registry=tools,
        state_store=states,
        artifact_store=artifacts,
        trace_store=traces,
        router=main,
        reviewer=main,
        agents={
            role: HotRunner(role, client=llm_client, prompts=prompts)
            for role in ROLE_TO_TOOL
            if role != AgentId.A8
        },
        max_iterations=max_iterations,
        flow_domain="hot",
    )
    return HotWorkflow(harness, provider, with_a8=with_a8, memory_root=memory_root)
