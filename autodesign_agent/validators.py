"""Deterministic Harness rules for state, routing, review, and tool calls."""

from __future__ import annotations

from collections.abc import Sequence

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
    ToolCategory,
)
from .registry import AgentRegistry
from .prompt_registry import PromptRegistry
from .tools.registry import ToolRegistry


class HarnessValidationError(ValueError):
    """Raised when a candidate Harness action violates deterministic rules."""


_ALLOWED_STATUS_TRANSITIONS: dict[TaskStatus, set[TaskStatus]] = {
    TaskStatus.PENDING: {
        TaskStatus.RUNNING,
        TaskStatus.BLOCKED,
        TaskStatus.FAILED,
    },
    TaskStatus.RUNNING: {
        TaskStatus.RUNNING,
        TaskStatus.WAITING_REVIEW,
        TaskStatus.COMPLETED,
        TaskStatus.BLOCKED,
        TaskStatus.FAILED,
    },
    TaskStatus.WAITING_REVIEW: {
        TaskStatus.RUNNING,
        TaskStatus.REVISING,
        TaskStatus.BLOCKED,
        TaskStatus.FAILED,
    },
    TaskStatus.REVISING: {
        TaskStatus.REVISING,
        TaskStatus.WAITING_REVIEW,
        TaskStatus.BLOCKED,
        TaskStatus.FAILED,
    },
    TaskStatus.BLOCKED: {TaskStatus.RUNNING, TaskStatus.BLOCKED, TaskStatus.FAILED},
    TaskStatus.COMPLETED: set(),
    TaskStatus.FAILED: set(),
}


def validate_registry_alignment(
    agent_registry: AgentRegistry,
    tool_registry: ToolRegistry,
) -> None:
    agent_registry.validate_tool_manifests(tool_registry.all())


def validate_state_invariants(state: DesignState) -> None:
    _require_unique(state.available_artifact_ids, "available_artifact_ids")
    _require_unique(state.approved_artifact_ids, "approved_artifact_ids")
    _require_unique(state.routing_history_ids, "routing_history_ids")
    _require_unique(state.review_history_ids, "review_history_ids")
    _require_unique(state.tool_run_ids, "tool_run_ids")

    available = set(state.available_artifact_ids)
    if not set(state.approved_artifact_ids).issubset(available):
        raise HarnessValidationError("approved artifacts must also be available")
    if state.candidate_artifact_id is not None:
        if state.candidate_artifact_id not in available:
            raise HarnessValidationError("candidate artifact must also be available")

    if state.current_agent is AgentId.MAIN:
        raise HarnessValidationError("DesignState.current_agent cannot be MAIN")
    if state.status is TaskStatus.PENDING:
        if state.current_agent is not None or state.candidate_artifact_id is not None:
            raise HarnessValidationError("pending state cannot have active Agent or candidate")
    elif state.status is TaskStatus.WAITING_REVIEW:
        if state.current_agent is None or state.candidate_artifact_id is None:
            raise HarnessValidationError(
                "waiting_review requires producing Agent and candidate artifact"
            )
    elif state.status is TaskStatus.REVISING:
        if state.current_agent is None or state.candidate_artifact_id is not None:
            raise HarnessValidationError("revising requires target Agent and no active candidate")
    elif state.status in {
        TaskStatus.COMPLETED,
        TaskStatus.BLOCKED,
        TaskStatus.FAILED,
    }:
        if state.current_agent is not None or state.candidate_artifact_id is not None:
            raise HarnessValidationError(
                f"{state.status.value} state cannot have active Agent or candidate"
            )


def validate_state_transition(previous: DesignState, current: DesignState) -> None:
    validate_state_invariants(previous)
    validate_state_invariants(current)
    if current.status not in _ALLOWED_STATUS_TRANSITIONS[previous.status]:
        raise HarnessValidationError(
            f"state transition {previous.status.value} -> {current.status.value} is not allowed"
        )
    immutable_fields = (
        "schema_version",
        "task_id",
        "task_type",
        "user_goal",
        "model_id",
        "prompt_snapshot_id",
        "database_snapshot_id",
        "memory_snapshot_id",
        "toolset_snapshot_id",
        "created_at",
    )
    for field_name in immutable_fields:
        if getattr(previous, field_name) != getattr(current, field_name):
            raise HarnessValidationError(f"DesignState.{field_name} cannot change within a run")
    if current.updated_at < previous.updated_at:
        raise HarnessValidationError("DesignState.updated_at cannot move backwards")
    if (
        not previous.available_artifact_ids
        == current.available_artifact_ids[: len(previous.available_artifact_ids)]
    ):
        raise HarnessValidationError("available_artifact_ids must be append-only")
    if (
        not previous.approved_artifact_ids
        == current.approved_artifact_ids[: len(previous.approved_artifact_ids)]
    ):
        raise HarnessValidationError("approved_artifact_ids must be append-only")
    for field_name in (
        "routing_history_ids",
        "review_history_ids",
        "tool_run_ids",
        "warnings",
        "errors",
    ):
        _require_prefix(getattr(previous, field_name), getattr(current, field_name), field_name)
    if current.iteration_count not in {
        previous.iteration_count,
        previous.iteration_count + 1,
    }:
        raise HarnessValidationError(
            "iteration_count must stay unchanged or increase by exactly one"
        )


def validate_state_snapshots(states: Sequence[DesignState]) -> None:
    if not states:
        raise HarnessValidationError("state replay requires at least one snapshot")
    validate_state_invariants(states[0])
    for previous, current in zip(states, states[1:], strict=False):
        validate_state_transition(previous, current)


def validate_snapshot_ids(
    state: DesignState,
    prompt_registry: PromptRegistry,
    tool_registry: ToolRegistry,
) -> None:
    if state.prompt_snapshot_id != prompt_registry.snapshot_id:
        raise HarnessValidationError("DesignState Prompt snapshot does not match")
    if state.toolset_snapshot_id != tool_registry.snapshot_id:
        raise HarnessValidationError("DesignState Tool Registry snapshot does not match")


def validate_routing_decision(
    state: DesignState,
    decision: RoutingDecision,
    agent_registry: AgentRegistry,
    *,
    max_iterations: int,
) -> None:
    validate_state_invariants(state)
    if state.status is not TaskStatus.RUNNING or state.current_agent is not None:
        raise HarnessValidationError("routing requires idle running state")
    if decision.task_id != state.task_id:
        raise HarnessValidationError("routing task_id does not match state")
    if not set(decision.input_artifact_ids).issubset(state.approved_artifact_ids):
        raise HarnessValidationError("router inputs must be approved artifacts")
    if decision.action is RoutingAction.CALL_AGENT:
        if state.iteration_count >= max_iterations:
            raise HarnessValidationError("maximum Agent iterations reached")
        spec = agent_registry.get(decision.next_agent)
        if (
            decision.requested_capability is not None
            and decision.requested_capability not in spec.capabilities
        ):
            raise HarnessValidationError(
                f"Agent {spec.agent_id.value} does not provide capability "
                f"{decision.requested_capability!r}"
            )
    elif decision.action is RoutingAction.FINISH:
        if not state.approved_artifact_ids:
            raise HarnessValidationError("FINISH requires at least one approved artifact")


def validate_artifact_submission(
    state: DesignState,
    artifact: AgentArtifact,
) -> None:
    validate_state_invariants(state)
    from .flow_domain import require_domain, state_domain

    # Legacy artifacts, like legacy states, belong to cold. Check before storage
    # or MAIN review: matching task/role IDs do not establish application identity.
    require_domain(artifact.data.get("flow_domain", "cold"), state_domain(state))
    if state.status not in {TaskStatus.RUNNING, TaskStatus.REVISING}:
        raise HarnessValidationError("artifact submission requires running or revising state")
    if state.current_agent is None or artifact.agent_id is not state.current_agent:
        raise HarnessValidationError("artifact producer does not match current Agent")
    if artifact.task_id != state.task_id:
        raise HarnessValidationError("artifact task_id does not match state")
    if artifact.artifact_id in state.available_artifact_ids:
        raise HarnessValidationError("artifact_id is already present in DesignState")
    if not set(artifact.source_artifact_ids).issubset(state.available_artifact_ids):
        raise HarnessValidationError("artifact references unknown source artifacts")
    if not set(artifact.tool_run_ids).issubset(state.tool_run_ids):
        raise HarnessValidationError("artifact references unknown tool runs")
    if state.status is TaskStatus.REVISING:
        if artifact.version < 2 or not artifact.source_artifact_ids:
            raise HarnessValidationError(
                "revised artifact requires version >= 2 and a source artifact"
            )


def validate_review_result(
    state: DesignState,
    artifact: AgentArtifact,
    review: ReviewResult,
) -> None:
    validate_state_invariants(state)
    if state.status is not TaskStatus.WAITING_REVIEW:
        raise HarnessValidationError("review requires waiting_review state")
    if state.candidate_artifact_id != artifact.artifact_id:
        raise HarnessValidationError("reviewed artifact is not the active candidate")
    if review.task_id != state.task_id or review.artifact_id != artifact.artifact_id:
        raise HarnessValidationError("review references the wrong task or artifact")
    if review.deterministic_status is not artifact.status:
        raise HarnessValidationError("review deterministic_status must preserve artifact status")
    if review.decision is ReviewDecision.REVISE:
        if review.target_agent is not artifact.agent_id:
            a7_handoff = (
                artifact.agent_id is AgentId.A7 and review.target_agent is AgentId.A2
                and artifact.artifact_type == "OptimizationDecision"
                and artifact.status.value in {"ok", "warning"}
                and artifact.data.get("decision") == "candidate"
                and artifact.data.get("candidate") in artifact.data.get("candidates", [])
                and any(i.code == "A7_CANDIDATE_SELECTED" for i in review.issues)
            )
            order = {AgentId.A1: 0, AgentId.A2: 1, AgentId.A3: 2, AgentId.A4: 3, AgentId.A5: 4, AgentId.A6: 5}
            hot_handoff = False
            if state.task_type == "hot_design" and state.user_goal.get("flow_domain") == "hot":
                from .hot_design.diagnostics import CHECK_OWNERS
                request = artifact.data.get("repair_request", {})
                owner = CHECK_OWNERS.get(request.get("failed_check"), (None, ()))
                hot_handoff = (
                    artifact.data.get("flow_domain") == "hot"
                    and review.target_agent in {AgentId.A2, AgentId.A3, AgentId.A4}
                    and artifact.agent_id in order
                    and order[review.target_agent] < order[artifact.agent_id]
                    and owner[0] == review.target_agent.value
                    and request.get("owner_artifact_id") in state.approved_artifact_ids
                    and any(issue.code == "HOT_FROZEN_STAGE_REBUILD"
                            and artifact.artifact_id in issue.evidence_refs
                            and request.get("candidate_id") in issue.evidence_refs
                            for issue in review.issues)
                )
            if not (
                hot_handoff or (state.task_type == "design_to_geometry"
                and (a7_handoff or (review.target_agent in order
                and artifact.agent_id in order
                and order[review.target_agent] < order[artifact.agent_id])))
            ):
                raise HarnessValidationError("REVISE requires producer or an upstream design Agent")


def validate_tool_call(
    state: DesignState,
    call: ToolCall,
    tool_registry: ToolRegistry,
) -> None:
    validate_state_invariants(state)
    if state.status not in {TaskStatus.RUNNING, TaskStatus.REVISING}:
        raise HarnessValidationError("tool call requires running or revising state")
    if state.current_agent is None or call.agent_id is not state.current_agent:
        raise HarnessValidationError("tool caller does not match current Agent")
    if call.task_id != state.task_id:
        raise HarnessValidationError("tool call task_id does not match state")
    if not set(call.input_artifact_ids).issubset(state.approved_artifact_ids):
        raise HarnessValidationError("tool inputs must be approved artifacts")
    manifest = tool_registry.get(call.tool_id)
    if manifest.category is ToolCategory.SYSTEM or call.agent_id not in manifest.agents:
        raise HarnessValidationError(
            f"Agent {call.agent_id.value} is not assigned tool {call.tool_id!r}"
        )


def _require_unique(values: Sequence[str], field_name: str) -> None:
    if len(values) != len(set(values)):
        raise HarnessValidationError(f"DesignState.{field_name} values must be unique")


def _require_prefix(previous: Sequence[str], current: Sequence[str], field_name: str) -> None:
    if list(previous) != list(current[: len(previous)]):
        raise HarnessValidationError(f"DesignState.{field_name} must be append-only")


__all__ = [
    "HarnessValidationError",
    "validate_artifact_submission",
    "validate_registry_alignment",
    "validate_review_result",
    "validate_routing_decision",
    "validate_snapshot_ids",
    "validate_state_invariants",
    "validate_state_snapshots",
    "validate_state_transition",
    "validate_tool_call",
]
