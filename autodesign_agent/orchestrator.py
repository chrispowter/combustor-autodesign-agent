"""Explicit, model-agnostic event loop for the lightweight AutoDesign Harness."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from pydantic import JsonValue

from ._persistence import RecordNotFoundError
from .artifacts import ArtifactApproval, ArtifactStore
from .contracts import (
    AgentArtifact,
    AgentId,
    DesignState,
    ReviewDecision,
    ReviewResult,
    RoutingAction,
    RoutingDecision,
    TaskStatus,
    ToolCall,
    ToolResult,
)
from .registry import AgentRegistry
from .prompt_registry import PromptRegistry
from .llm_client import ModelCallRecord
from .config import ModelServiceConfig
from .state import StateStore, evolve_state
from .tools.registry import ToolRegistry
from .trace import TraceEventType, TraceStore
from .execution import ExecutionPending, read_json, save_json
from .validators import (
    HarnessValidationError,
    validate_artifact_submission,
    validate_registry_alignment,
    validate_review_result,
    validate_routing_decision,
    validate_snapshot_ids,
    validate_state_invariants,
    validate_state_snapshots,
    validate_state_transition,
    validate_tool_call,
)


class Router(Protocol):
    def route(self, state: DesignState) -> RoutingDecision: ...


class Reviewer(Protocol):
    def review(self, state: DesignState, artifact: AgentArtifact) -> ReviewResult: ...


class AgentRunner(Protocol):
    def run(
        self,
        state: DesignState,
        revision: ReviewResult | None = None,
    ) -> AgentArtifact: ...


@runtime_checkable
class ToolAgentRunner(Protocol):
    """Two-stage runner whose tool execution is owned by the Harness."""

    agent_id: AgentId

    def request_tool(
        self,
        state: DesignState,
        revision: ReviewResult | None = None,
    ) -> ToolCall: ...

    def finalize(
        self,
        state: DesignState,
        tool_results: Sequence[ToolResult],
        revision: ReviewResult | None = None,
    ) -> AgentArtifact: ...


class Harness:
    """Run one task through routing, Agent output, review, and state commits."""

    def __init__(
        self,
        *,
        agent_registry: AgentRegistry,
        prompt_registry: PromptRegistry,
        tool_registry: ToolRegistry,
        state_store: StateStore,
        artifact_store: ArtifactStore,
        trace_store: TraceStore,
        router: Router,
        reviewer: Reviewer,
        agents: Mapping[AgentId, AgentRunner | ToolAgentRunner],
        max_iterations: int = 3,
        knowledge_context=None,
        project_memory=None,
        flow_domain="cold",
    ) -> None:
        from .flow_domain import require_domain, service_domain

        self.flow_domain = flow_domain
        require_domain(tool_registry.flow_domain, flow_domain)
        for runner in agents.values():
            require_domain(service_domain(runner), flow_domain)
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        validate_registry_alignment(agent_registry, tool_registry)
        self.agent_registry = agent_registry
        self.prompt_registry = prompt_registry
        self.tool_registry = tool_registry
        self.state_store = state_store
        self.artifact_store = artifact_store
        self.trace_store = trace_store
        self.router = router
        self.reviewer = reviewer
        self.agents = dict(agents)
        self.max_iterations = max_iterations
        self.knowledge_context = knowledge_context
        self.project_memory = project_memory

    def start(
        self,
        initial_state: DesignState,
        *,
        prelude_model_calls: Sequence[ModelCallRecord] = (),
    ) -> DesignState:
        validate_state_invariants(initial_state)
        self._validate_domain(initial_state)
        validate_snapshot_ids(initial_state, self.prompt_registry, self.tool_registry)
        model = self._model_config()
        if model is not None and model.model_id != initial_state.model_id:
            raise HarnessValidationError("model configuration does not match task model_id")
        if initial_state.status is not TaskStatus.PENDING:
            raise HarnessValidationError("new Harness task must start as pending")
        for record in prelude_model_calls:
            self._validate_model_record(initial_state, record)
        self.state_store.initialize(initial_state)
        self.trace_store.append(
            initial_state.task_id,
            TraceEventType.TASK_CREATED,
            {
                "agent_registry_snapshot_id": self.agent_registry.snapshot_id,
                "prompt_snapshot_id": self.prompt_registry.snapshot_id,
                "tool_registry_snapshot_id": self.tool_registry.snapshot_id,
                "model_config_snapshot_id": model.snapshot_id if model is not None else None,
            },
        )
        for record in prelude_model_calls:
            self._append_model_record(
                initial_state,
                record,
                phase="intake",
                agent_id=AgentId.MAIN,
            )
        self.trace_store.append_state(initial_state)
        return self._drive(initial_state)

    def resume(self, task_id: str) -> DesignState:
        state_records = self.state_store.history(task_id)
        if not state_records:
            raise RecordNotFoundError(f"state log does not exist for {task_id!r}")
        states = tuple(record.state for record in state_records)
        validate_state_snapshots(states)
        state = states[-1]
        self._validate_domain(state)
        validate_snapshot_ids(state, self.prompt_registry, self.tool_registry)
        replayed = self.trace_store.replay_latest_state(task_id)
        if replayed != state:
            raise HarnessValidationError("StateStore and Trace replay disagree")
        model = self._model_config()
        if model is not None:
            if model.model_id != state.model_id:
                raise HarnessValidationError("resume requires the original model_id")
            for event in self.trace_store.read(task_id):
                if event.event_type is TraceEventType.TASK_CREATED:
                    snapshot = event.payload.get("model_config_snapshot_id")
                    if snapshot is None or snapshot != model.snapshot_id:
                        raise HarnessValidationError("resume requires the original model configuration snapshot")
        return self._drive(state)

    def _validate_domain(self, state):
        from .flow_domain import require_domain, state_domain

        require_domain(state_domain(state), self.flow_domain)

    def _model_config(self):
        config = getattr(getattr(self.router, "client", None), "config", None)
        return config if isinstance(config, ModelServiceConfig) else None

    def _drive(self, state: DesignState) -> DesignState:
        if self.knowledge_context is not None:
            self.knowledge_context.prepare(state)
        elif any(
            e.event_type is TraceEventType.KNOWLEDGE_BOUND
            for e in self.trace_store.read(state.task_id)
        ):
            raise HarnessValidationError(
                "task resume requires its original knowledge configuration"
            )
        while state.status not in {
            TaskStatus.COMPLETED,
            TaskStatus.BLOCKED,
            TaskStatus.FAILED,
        }:
            if state.status is TaskStatus.PENDING:
                state = self._commit(state, evolve_state(state, status=TaskStatus.RUNNING))
            elif state.status is TaskStatus.RUNNING and state.current_agent is None:
                state = self._route(state)
            elif state.status in {TaskStatus.RUNNING, TaskStatus.REVISING}:
                state = self._call_agent(state)
            elif state.status is TaskStatus.WAITING_REVIEW:
                state = self._review(state)
            else:
                raise HarnessValidationError(f"Harness cannot execute state {state.status.value!r}")
        if self.project_memory is not None:
            self.project_memory.refresh(state)
        return state

    def _route(self, state: DesignState) -> DesignState:
        try:
            try:
                decision = self.router.route(state)
            finally:
                self._record_model_calls(state, self.router, phase="router")
        except Exception as exc:
            self._record_error(state, "router", exc)
            raise
        self.trace_store.append(
            state.task_id,
            TraceEventType.ROUTING_RECORDED,
            {"routing_decision": decision.model_dump(mode="json")},
        )
        validation_limit = self.max_iterations
        if (
            decision.action is RoutingAction.CALL_AGENT
            and state.iteration_count >= self.max_iterations
        ):
            validation_limit = state.iteration_count + 1
        try:
            validate_routing_decision(
                state,
                decision,
                self.agent_registry,
                max_iterations=validation_limit,
            )
        except HarnessValidationError as exc:
            self._record_error(state, "routing_validation", exc)
            raise
        if (
            decision.action is RoutingAction.CALL_AGENT
            and state.iteration_count >= self.max_iterations
        ):
            return self._stop_for_maximum(state, decision)
        routing_history = [*state.routing_history_ids, decision.route_id]
        if decision.action is RoutingAction.CALL_AGENT:
            return self._commit(
                state,
                evolve_state(
                    state,
                    current_agent=decision.next_agent,
                    routing_history_ids=routing_history,
                    iteration_count=state.iteration_count + 1,
                ),
            )
        if decision.action is RoutingAction.FINISH:
            completed = self._commit(
                state,
                evolve_state(
                    state,
                    status=TaskStatus.COMPLETED,
                    routing_history_ids=routing_history,
                ),
            )
            self.trace_store.append(
                state.task_id,
                TraceEventType.TASK_FINISHED,
                {"route_id": decision.route_id},
            )
            return completed
        stopped = self._commit(
            state,
            evolve_state(
                state,
                status=TaskStatus.BLOCKED,
                routing_history_ids=routing_history,
                warnings=[*state.warnings, decision.reason],
            ),
        )
        self.trace_store.append(
            state.task_id,
            TraceEventType.TASK_STOPPED,
            {"route_id": decision.route_id, "action": decision.action.value},
        )
        return stopped

    def _call_agent(self, state: DesignState) -> DesignState:
        if state.current_agent is None:
            raise HarnessValidationError("Agent call requires current_agent")
        runner = self.agents.get(state.current_agent)
        if runner is not None:
            from .flow_domain import require_domain, service_domain
            require_domain(service_domain(runner), self.flow_domain)
        if runner is None:
            error = HarnessValidationError(
                f"no Agent runner is configured for {state.current_agent.value}"
            )
            self._record_error(state, "agent_lookup", error)
            raise error
        revision = (
            self._latest_review(state.task_id) if state.status is TaskStatus.REVISING else None
        )
        self.trace_store.append(
            state.task_id,
            TraceEventType.AGENT_CALLED,
            {
                "agent_id": state.current_agent.value,
                "iteration_count": state.iteration_count,
                "revision_review_id": revision.review_id if revision else None,
            },
        )
        try:
            if isinstance(runner, ToolAgentRunner):
                state, artifact = self._run_tool_agent(state, runner, revision)
            else:
                try:
                    artifact = runner.run(state, revision)
                finally:
                    self._record_model_calls(
                        state,
                        runner,
                        phase=getattr(runner, "trace_phase", "agent"),
                        agent_id=state.current_agent,
                    )
        except ExecutionPending:
            raise
        except Exception as exc:
            self._record_error(state, "agent", exc)
            raise
        try:
            validate_artifact_submission(state, artifact)
            if not any(r.artifact.artifact_id == artifact.artifact_id for r in self.artifact_store.records(state.task_id)):
                self.artifact_store.add(artifact)
        except Exception as exc:
            self._record_error(state, "artifact_validation", exc)
            raise
        self.trace_store.append(
            state.task_id,
            TraceEventType.ARTIFACT_RECORDED,
            {"artifact": artifact.model_dump(mode="json")},
        )
        return self._commit(
            state,
            evolve_state(
                state,
                status=TaskStatus.WAITING_REVIEW,
                available_artifact_ids=[
                    *state.available_artifact_ids,
                    artifact.artifact_id,
                ],
                candidate_artifact_id=artifact.artifact_id,
            ),
        )

    def _review(self, state: DesignState) -> DesignState:
        if state.candidate_artifact_id is None:
            raise HarnessValidationError("review requires candidate artifact")
        artifact = self.artifact_store.get(state.task_id, state.candidate_artifact_id)
        try:
            try:
                review = self.reviewer.review(state, artifact)
            finally:
                self._record_model_calls(state, self.reviewer, phase="reviewer")
        except Exception as exc:
            self._record_error(state, "reviewer", exc)
            raise
        self.trace_store.append(
            state.task_id,
            TraceEventType.REVIEW_RECORDED,
            {"review": review.model_dump(mode="json")},
        )
        try:
            validate_review_result(state, artifact, review)
        except HarnessValidationError as exc:
            self._record_error(state, "review_validation", exc)
            raise
        review_history = [*state.review_history_ids, review.review_id]
        if review.decision is ReviewDecision.APPROVE:
            approval_id = (
                "approval-" + hashlib.sha256(review.review_id.encode("utf-8")).hexdigest()[:24]
            )
            self.artifact_store.approve(
                ArtifactApproval(
                    approval_id=approval_id,
                    task_id=state.task_id,
                    artifact_id=artifact.artifact_id,
                    review_id=review.review_id,
                )
            )
            return self._commit(
                state,
                evolve_state(
                    state,
                    status=TaskStatus.RUNNING,
                    current_agent=None,
                    candidate_artifact_id=None,
                    approved_artifact_ids=[
                        *state.approved_artifact_ids,
                        artifact.artifact_id,
                    ],
                    review_history_ids=review_history,
                ),
            )
        if review.decision is ReviewDecision.REVISE:
            if state.iteration_count >= self.max_iterations:
                return self._stop_for_maximum(state, review)
            return self._commit(
                state,
                evolve_state(
                    state,
                    status=TaskStatus.REVISING,
                    current_agent=review.target_agent,
                    candidate_artifact_id=None,
                    review_history_ids=review_history,
                    iteration_count=state.iteration_count + 1,
                ),
            )
        terminal_status = (
            TaskStatus.FAILED if review.decision is ReviewDecision.REJECT else TaskStatus.BLOCKED
        )
        changes: dict[str, JsonValue] = {
            "status": terminal_status.value,
            "current_agent": None,
            "candidate_artifact_id": None,
            "review_history_ids": review_history,
        }
        if terminal_status is TaskStatus.FAILED:
            changes["errors"] = [*state.errors, review.summary]
        else:
            changes["warnings"] = [*state.warnings, review.summary]
        stopped = self._commit(state, evolve_state(state, **changes))
        self.trace_store.append(
            state.task_id,
            TraceEventType.TASK_STOPPED,
            {"review_id": review.review_id, "decision": review.decision.value},
        )
        return stopped

    def _stop_for_maximum(
        self,
        state: DesignState,
        decision: RoutingDecision | ReviewResult,
    ) -> DesignState:
        warning = f"maximum Agent iterations reached ({self.max_iterations})"
        changes: dict[str, JsonValue] = {
            "status": TaskStatus.BLOCKED.value,
            "current_agent": None,
            "candidate_artifact_id": None,
            "warnings": [*state.warnings, warning],
        }
        if isinstance(decision, RoutingDecision):
            changes["routing_history_ids"] = [
                *state.routing_history_ids,
                decision.route_id,
            ]
            decision_id = decision.route_id
        else:
            changes["review_history_ids"] = [
                *state.review_history_ids,
                decision.review_id,
            ]
            decision_id = decision.review_id
        stopped = self._commit(state, evolve_state(state, **changes))
        self.trace_store.append(
            state.task_id,
            TraceEventType.TASK_STOPPED,
            {"decision_id": decision_id, "reason": "maximum_iterations"},
        )
        return stopped

    def _commit(self, previous: DesignState, current: DesignState) -> DesignState:
        validate_state_transition(previous, current)
        sequence = self.state_store.latest(previous.task_id).sequence
        self.state_store.append(current, expected_sequence=sequence)
        self.trace_store.append_state(current)
        if self.project_memory is not None:
            self.project_memory.refresh(current)
        return current

    def _latest_review(self, task_id: str) -> ReviewResult:
        for event in reversed(self.trace_store.read(task_id)):
            if event.event_type is not TraceEventType.REVIEW_RECORDED:
                continue
            payload = event.payload.get("review")
            if isinstance(payload, dict):
                return ReviewResult.model_validate(payload)
        raise HarnessValidationError("revising state has no recorded review")

    def _run_tool_agent(
        self,
        state: DesignState,
        runner: ToolAgentRunner,
        revision: ReviewResult | None,
    ) -> tuple[DesignState, AgentArtifact]:
        if runner.agent_id is not state.current_agent:
            raise HarnessValidationError("tool runner agent_id does not match current Agent")
        tool_results = self._tool_results_for_iteration(state)
        if not tool_results:
            requests = [e.payload["tool_call"] for e in self.trace_store.read(state.task_id)
                        if e.event_type is TraceEventType.TOOL_REQUESTED
                        and e.payload["iteration_count"] == state.iteration_count
                        and e.payload["agent_id"] == runner.agent_id.value]
            if requests:
                call = ToolCall.model_validate(requests[-1])
            else:
                try:
                    call = runner.request_tool(state, revision)
                finally:
                    self._record_model_calls(state, runner, phase="tool_request", agent_id=runner.agent_id)
                self.trace_store.append(state.task_id, TraceEventType.TOOL_REQUESTED,
                                        {"agent_id": runner.agent_id.value, "iteration_count": state.iteration_count,
                                         "tool_call": call.model_dump(mode="json")})
            validate_tool_call(state, call, self.tool_registry)
            saved = self.state_store.root.parent / "tool-results" / state.task_id / (call.tool_call_id + ".json")
            if saved.exists():
                result = ToolResult.model_validate(read_json(saved))
            else:
                result = self.tool_registry.execute(call)
                save_json(saved, result.model_dump(mode="json"))
            self.trace_store.append(
                state.task_id,
                TraceEventType.TOOL_RECORDED,
                {
                    "agent_id": runner.agent_id.value,
                    "iteration_count": state.iteration_count,
                    "tool_call": call.model_dump(mode="json"),
                    "tool_result": result.model_dump(mode="json"),
                },
            )
            tool_results = [result]

        missing_run_ids = [
            result.tool_call_id
            for result in tool_results
            if result.tool_call_id not in state.tool_run_ids
        ]
        if missing_run_ids:
            state = self._commit(
                state,
                evolve_state(
                    state,
                    tool_run_ids=[*state.tool_run_ids, *missing_run_ids],
                ),
            )

        try:
            artifact = runner.finalize(state, tool_results, revision)
        finally:
            self._record_model_calls(
                state,
                runner,
                phase="agent_finalize",
                agent_id=runner.agent_id,
            )
        return state, artifact

    def _tool_results_for_iteration(self, state: DesignState) -> list[ToolResult]:
        results: list[ToolResult] = []
        for event in self.trace_store.read(state.task_id):
            if event.event_type is not TraceEventType.TOOL_RECORDED:
                continue
            if event.payload.get("iteration_count") != state.iteration_count:
                continue
            if event.payload.get("agent_id") != (
                state.current_agent.value if state.current_agent else None
            ):
                continue
            call_payload = event.payload.get("tool_call")
            result_payload = event.payload.get("tool_result")
            if not isinstance(call_payload, dict) or not isinstance(result_payload, dict):
                raise HarnessValidationError("tool trace payload is incomplete")
            call = ToolCall.model_validate(call_payload)
            result = ToolResult.model_validate(result_payload)
            validate_tool_call(state, call, self.tool_registry)
            manifest = self.tool_registry.get(call.tool_id)
            if (
                result.tool_call_id != call.tool_call_id
                or result.task_id != call.task_id
                or result.tool_id != call.tool_id
                or result.tool_version != manifest.tool_version
            ):
                raise HarnessValidationError("tool trace call and result do not match")
            results.append(result)
        if len(results) > 1:
            raise HarnessValidationError(
                "first-round tool Agent must have exactly one tool result per iteration"
            )
        return results

    def _record_model_calls(
        self,
        state: DesignState,
        source: object,
        *,
        phase: str,
        agent_id: AgentId = AgentId.MAIN,
    ) -> None:
        drain = getattr(source, "drain_call_records", None)
        if not callable(drain):
            return
        for record in drain():
            self._append_model_record(state, record, phase=phase, agent_id=agent_id)

    def _append_model_record(
        self,
        state: DesignState,
        record: ModelCallRecord,
        *,
        phase: str,
        agent_id: AgentId,
    ) -> None:
        self._validate_model_record(state, record)
        self.trace_store.append(
            state.task_id,
            TraceEventType.MODEL_RECORDED,
            {
                "phase": phase,
                "agent_id": agent_id.value,
                "iteration_count": state.iteration_count,
                "model_call": record.model_dump(mode="json"),
            },
        )

    @staticmethod
    def _validate_model_record(state: DesignState, record: ModelCallRecord) -> None:
        if record.prompt_snapshot_id != state.prompt_snapshot_id:
            raise HarnessValidationError("model call Prompt snapshot does not match task")
        if record.model_id != state.model_id:
            raise HarnessValidationError("model call model_id does not match task")

    def _record_error(self, state: DesignState, phase: str, error: Exception) -> None:
        self.trace_store.append(
            state.task_id,
            TraceEventType.ERROR_RECORDED,
            {
                "phase": phase,
                "error_type": type(error).__name__,
                "message": str(error),
            },
        )
        if self.project_memory is not None:
            self.project_memory.refresh(state)


__all__ = ["AgentRunner", "Harness", "Reviewer", "Router", "ToolAgentRunner"]
