"""All hot role execution uses the hot registry, including injected native services."""

from uuid import uuid4
from typing import Literal

from pydantic import Field

from ..contracts import AgentArtifact, AgentId, ResultStatus, ToolCall
from ..execution import StageRun, read_json
from ..flow_domain import require_domain, service_domain, state_domain
from ..simulation.hot.contracts import (
    GeometryImport,
    HotModel,
    HotPreparationArtifact,
    HotSolverArtifact,
    Name,
)
from ..tools.base import ToolExecution
from .contracts import HotDesignRequirements
from .optimization import comparison_context, validate_parameters
from .decisions import observation_sources, decision_plan
from .diagnostics import CHECK_OWNERS, HotStageFailure
from .service_context import missing_inputs, require_execution_context
from .engineering import task_basis, engineering_preflight

ROLE_TO_TOOL = {
    AgentId(f"A{i}"): name
    for i, name in enumerate(
        (
            "hot_plan",
            "hot_preflight",
            "hot_geometry",
            "hot_prepare",
            "hot_solve",
            "hot_analyze",
            "hot_candidates",
            "hot_retrospective",
        ),
        1,
    )
}
ARTIFACT_TYPES = dict(
    zip(
        ROLE_TO_TOOL,
        (
            "HotTaskPlan",
            "HotCandidate",
            "HotGeometry",
            "HotPreparation",
            "HotSolver",
            "HotPerformance",
            "HotCandidateSearch",
            "HotExperience",
        ),
    )
)


class HotToolRequest(HotModel):
    task_id: Name
    iteration: int = Field(ge=1)
    flow_domain: Literal["hot"] = "hot"


class HotCandidateChoice(HotModel):
    candidate_id: Name
    rationale: Name
    testable_hypothesis: Name
    evidence_refs: list[Name] = Field(min_length=1, max_length=8)


def approved(state, store, role):
    for identity in reversed(state.approved_artifact_ids):
        artifact = store.get(state.task_id, identity)
        if artifact.agent_id == role:
            require_domain(artifact.data.get("flow_domain", "cold"), "hot")
            return artifact
    return None


class HotRunner:
    flow_domain = "hot"

    def __init__(self, agent_id, *, client=None, prompts=None):
        self.agent_id = agent_id
        self.client, self.prompts, self.records = client, prompts, []

    def drain_call_records(self):
        records, self.records = tuple(self.records), []
        return records

    def request_tool(self, state, revision=None):
        require_domain(state_domain(state), "hot")
        return ToolCall(
            tool_call_id=f"hot-call-{uuid4().hex}",
            task_id=state.task_id,
            agent_id=self.agent_id,
            tool_id=ROLE_TO_TOOL[self.agent_id],
            arguments={
                "task_id": state.task_id,
                "iteration": state.iteration_count,
                "flow_domain": "hot",
            },
        )

    def finalize(self, state, tool_results, revision=None):
        result = tool_results[-1]
        if (
            result.status in {ResultStatus.ERROR, ResultStatus.INVALID}
            and "artifact" not in result.output
        ):
            return AgentArtifact(
                artifact_id=f"hot-error-{uuid4().hex}",
                task_id=state.task_id,
                agent_id=self.agent_id,
                artifact_type=ARTIFACT_TYPES[self.agent_id],
                status=result.status,
                data={"flow_domain": "hot"},
                warnings=result.warnings,
                errors=result.errors,
                tool_run_ids=[result.tool_call_id],
                version=2 if revision else 1,
                source_artifact_ids=[revision.artifact_id] if revision else [],
            )
        artifact = AgentArtifact.model_validate(result.output["artifact"])
        if artifact.task_id != state.task_id or artifact.agent_id != self.agent_id:
            raise ValueError("HOT_TOOL_ARTIFACT_IDENTITY_MISMATCH")
        if (
            self.agent_id == AgentId.A7
            and artifact.status == ResultStatus.OK
            and artifact.data.get("candidates")
            and self.client
        ):
            import json
            from ..llm_client import LLMClientError

            try:
                reply = self.client.chat(
                    [
                        {"role": "system", "content": self.prompts.read("hot_a7")},
                        {"role": "user", "content": json.dumps(artifact.data, ensure_ascii=False)},
                    ],
                    prompt_snapshot_id=self.prompts.snapshot_id,
                    response_model=HotCandidateChoice,
                )
            except LLMClientError as exc:
                if exc.record:
                    self.records.append(exc.record)
                raise
            self.records.append(reply.record)
            choice = reply.parsed
            selected = next(
                (
                    c
                    for c in artifact.data["candidates"]
                    if c["candidate_id"] == choice.candidate_id
                ),
                None,
            )
            if selected is None:
                raise ValueError("HOT_A7_CHOICE_NOT_IN_GENERATED_POOL")
            if not set(choice.evidence_refs) <= artifact.data["evidence"].keys():
                raise ValueError("HOT_A7_UNKNOWN_SELECTION_EVIDENCE")
            artifact = artifact.model_copy(
                update={
                    "data": artifact.data
                    | {
                        "selected": selected,
                        "selection_mode": "llm",
                        "selection_reason": choice.rationale,
                        "testable_hypothesis": choice.testable_hypothesis,
                        "selection_evidence_refs": choice.evidence_refs,
                        "hypothesis_status": "untested",
                    }
                }
            )
        return artifact.model_copy(update={"tool_run_ids": [result.tool_call_id]})


class HotDispatch:
    flow_domain = "hot"

    def __init__(self, role, state_store, artifact_store, provider, root):
        require_domain(service_domain(provider), "hot")
        self.role, self.states, self.artifacts = role, state_store, artifact_store
        self.provider, self.root = provider, root

    def __call__(self, arguments):
        call = HotToolRequest.model_validate(arguments)
        require_domain(call.flow_domain, "hot")
        state = self.states.latest(call.task_id).state
        require_domain(state_domain(state), "hot")
        if state.current_agent != self.role or state.iteration_count != call.iteration:
            raise ValueError("HOT_SERVICE_OUTSIDE_CURRENT_STAGE")
        require_execution_context(state, self.provider)
        req = HotDesignRequirements.model_validate(state.user_goal["requirements"])
        previous_role = (
            AgentId(f"A{int(self.role.value[1:]) - 1}") if self.role != AgentId.A1 else None
        )
        source = approved(state, self.artifacts, previous_role) if previous_role else None
        sources = [source.artifact_id] if source else []
        if state.status.value == "revising" and state.available_artifact_ids:
            sources.append(state.available_artifact_ids[-1])
        if self.role == AgentId.A2:
            latest = approved(state, self.artifacts, AgentId.A7)
            if latest and latest.data.get("selected"):
                sources.append(latest.artifact_id)
        stage = StageRun(self.root, state, self.role, sources)

        def execute(output, resuming):
            output.mkdir(parents=True, exist_ok=True)
            identity = f"hot-{uuid4().hex}"
            try:
                data, issues = self.run(state, req, source, output, resuming)
            except HotStageFailure as exc:
                request = exc.request
                owner_role = AgentId(CHECK_OWNERS[request.failed_check][0])
                owner = approved(state, self.artifacts, owner_role)
                owner_id = (
                    identity if owner_role == self.role else owner.artifact_id if owner else None
                )
                if request.owner_artifact_id and request.owner_artifact_id != owner_id:
                    raise ValueError("HOT_REPAIR_OWNER_SOURCE_MISMATCH") from exc
                request = request.model_copy(update={"owner_artifact_id": owner_id})
                data, issues = {"repair_request": request.model_dump(mode="json")}, [str(exc)]
            return AgentArtifact(
                artifact_id=identity,
                version=1
                + sum(
                    self.artifacts.get(state.task_id, i).agent_id == self.role
                    for i in state.available_artifact_ids
                ),
                task_id=state.task_id,
                agent_id=self.role,
                artifact_type=ARTIFACT_TYPES[self.role],
                status=ResultStatus.INVALID if issues else ResultStatus.OK,
                data={"flow_domain": "hot", "execution_directory": str(output.resolve()), **data},
                errors=issues,
                source_artifact_ids=sources,
            )

        artifact = stage.run(execute)
        return ToolExecution(
            status=artifact.status,
            output={"artifact": artifact.model_dump(mode="json")},
            errors=artifact.errors,
            warnings=artifact.warnings,
        )

    def run(self, state, req, source, output, resuming):
        role = self.role
        missing = missing_inputs(req, self.provider)
        service_context = state.user_goal.get("service_context")
        context = comparison_context(req, service_context)
        if role == AgentId.A1:
            return {
                "stages": [r.value for r in ROLE_TO_TOOL if r != AgentId.A8],
                "missing_inputs": missing,
                "max_candidates": req.max_candidates,
                "scope": "annular liquid spray; frozen physics; software orchestration",
                "engineering": task_basis(req),
            }, []
        if missing:
            return {"missing_inputs": missing}, ["HOT_INPUTS_REQUIRED"]
        if source is None:
            raise ValueError("HOT_APPROVED_SOURCE_REQUIRED")
        a2 = approved(state, self.artifacts, AgentId.A2)
        if role == AgentId.A2:
            selection = approved(state, self.artifacts, AgentId.A7)
            params = req.geometry.parameter_values
            if selection and selection.data.get("selected"):
                if selection.data["context"] != context:
                    raise ValueError("HOT_COMPARISON_CONTEXT_CHANGED")
                params = selection.data["selected"]["parameters"]
            params = validate_parameters(req, params)
            count = len(
                {
                    self.artifacts.get(state.task_id, i).data["candidate_id"]
                    for i in state.approved_artifact_ids
                    if self.artifacts.get(state.task_id, i).agent_id == AgentId.A2
                }
            )
            rebuilding = state.status.value == "revising" and a2 is not None
            if rebuilding:
                params = validate_parameters(req, a2.data["parameters"])
            if count >= req.max_candidates and not rebuilding:
                raise ValueError("HOT_CANDIDATE_BUDGET_EXHAUSTED")
            engineering = engineering_preflight(req, params)
            wall_check = engineering.get("wall_design")
            issues = (["HOT_WALL_DESIGN_" + wall_check["design_constraint"].upper()]
                      if wall_check and wall_check["design_constraint"] != "pass" else [])
            capability = engineering.get("model_capability")
            if capability and capability["design_constraint"] != "pass":
                issues.append("HOT_MODEL_CAPABILITY_NOT_SATISFIED")
                issues.extend(capability["issues"])
            network_check = engineering.get("air_network")
            if network_check and network_check["design_constraint"] != "pass":
                issues.append("HOT_AIR_NETWORK_" + network_check["design_constraint"].upper())
            calibration_check = engineering.get("injector_calibration")
            if calibration_check and calibration_check["design_constraint"] != "pass":
                issues.append("HOT_INJECTOR_CALIBRATION_" + calibration_check["design_constraint"].upper())
            return {
                "candidate_id": a2.data["candidate_id"] if rebuilding else f"candidate-{count}",
                "parameters": params,
                "context": context,
                "sector_air_kg_s": req.operating_point.air_sector,
                "sector_fuel_kg_s": req.operating_point.fuel_sector,
                "thermal_input_W": req.operating_point.fuel_sector
                * req.fuel.lower_heating_value_J_kg,
                "engineering": engineering,
            }, issues
        if role == AgentId.A3:
            geom = GeometryImport.model_validate(
                self.provider.geometry(req, a2.data, output, resume=resuming)
            )
            if (
                geom.parameter_values != a2.data["parameters"]
                or geom.sector_count != req.operating_point.sector_count
            ):
                raise ValueError("HOT_GEOMETRY_DOES_NOT_MATCH_CURRENT_CANDIDATE")
            design_evidence = {}
            if req.preparation_basis:
                design = read_json(output / "hot-geometry-design.json")
                require_domain(design.get("flow_domain"), "hot")
                if (design.get("candidate_id") != a2.data["candidate_id"]
                        or design.get("parameters") != a2.data["parameters"]
                        or not geom.annular_blueprint_file
                        or design.get("candidate_blueprint") != read_json(geom.annular_blueprint_file)):
                    raise ValueError("HOT_GEOMETRY_DESIGN_SOURCE_MISMATCH")
                design_evidence["geometry_design"] = design
            return {
                "candidate_id": a2.data["candidate_id"],
                "geometry": geom.model_dump(mode="json"),
                **design_evidence,
            }, []
        if role == AgentId.A4:
            if source.data["candidate_id"] != a2.data["candidate_id"]:
                raise ValueError("HOT_GEOMETRY_STALE")
            prep = HotPreparationArtifact.model_validate(
                self.provider.prepare(
                    req,
                    a2.data,
                    GeometryImport.model_validate(source.data["geometry"]),
                    output,
                    resume=resuming,
                )
            )
            if (
                prep.candidate_id != a2.data["candidate_id"]
                or prep.geometry_revision != source.data["geometry"]["revision"]
            ):
                raise ValueError("HOT_PREPARATION_SOURCE_MISMATCH")
            design_evidence = {}
            design_issues = []
            if req.preparation_basis:
                design_evidence = {"mesh_design": read_json(output / "hot-mesh-design.json"),
                                   "region_resolution": read_json(output / "hot-region-resolution.json")}
                planned, measured = design_evidence["mesh_design"], design_evidence["region_resolution"]
                for report in (planned, measured):
                    require_domain(report.get("flow_domain"), "hot")
                    if report.get("candidate_id") != a2.data["candidate_id"]:
                        raise ValueError("HOT_PREPARATION_DESIGN_SOURCE_MISMATCH")
                regions = source.data["geometry_design"]["regions"]
                expected = {r["region_id"]: r["max_cell_span_m"] for r in regions}
                actual = measured.get("regions", [])
                if (planned.get("regions") != regions or len(actual) != len(expected)
                        or {r["region_id"]: r["target_max_cell_span_m"] for r in actual} != expected):
                    raise ValueError("HOT_PREPARATION_REGION_PLAN_MISMATCH")
                if measured.get("passed") is not (bool(actual) and all(r["passed"] is True for r in actual)):
                    raise ValueError("HOT_PREPARATION_REGION_VERDICT_MISMATCH")
                if req.preparation_basis.enforce_region_targets and not measured["passed"]:
                    design_issues.append("HOT_PREPARATION_REGION_TARGETS_NOT_MET")
            return {"preparation": prep.model_dump(mode="json"), **design_evidence}, (
                list(prep.issues) + design_issues + ([] if prep.ready else ["HOT_PREPARATION_NOT_READY"]))
        if role == AgentId.A5:
            prep = HotPreparationArtifact.model_validate(source.data["preparation"])
            if not prep.ready or prep.candidate_id != a2.data["candidate_id"]:
                raise ValueError("HOT_PREPARATION_NOT_CURRENT_OR_READY")
            solver = HotSolverArtifact.model_validate(
                self.provider.solve(req, prep, source.artifact_id, output, resume=resuming)
            )
            if (
                solver.preparation_id != source.artifact_id
                or solver.candidate_id != prep.candidate_id
            ):
                raise ValueError("HOT_SOLVER_SOURCE_MISMATCH")
            if solver.a6_ready:
                from ..simulation.hot.path_assessment import require_path_acceptance
                require_path_acceptance(req, solver)
            return {"solver": solver.model_dump(mode="json")}, solver.issues or (
                [] if solver.a6_ready else ["HOT_A5_NOT_ACCEPTED"]
            )
        if role == AgentId.A6:
            solver = HotSolverArtifact.model_validate(source.data["solver"])
            from ..simulation.hot.report import analyze

            value = analyze(
                solver,
                req,
                source.artifact_id,
                output,
                plot_python=getattr(self.provider, "plot_python", None),
            )
            return {
                "performance": value.model_dump(mode="json"),
                "parameters": a2.data["parameters"],
                "context": context,
            }, []
        if role == AgentId.A7:
            from .memory import advisory_cases

            if source.data["context"] != context:
                raise ValueError("HOT_COMPARISON_CONTEXT_CHANGED")
            observations, attempted, current = observation_sources(state, self.artifacts)
            if not current or current["artifact_id"] != source.artifact_id:
                raise ValueError("HOT_A7_CURRENT_A6_SOURCE_REQUIRED")
            data = decision_plan(req, observations, attempted, current, service_context=service_context)
            data["advisory_memory"] = advisory_cases(state, AgentId.A7)
            return data, []
        raise ValueError("A8_REQUIRES_TERMINAL_EVIDENCE_HARNESS")
