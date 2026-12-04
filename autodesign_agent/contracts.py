"""Core data contracts shared by the orchestrator, prompt roles, and tools.

This module is the single source of truth for the framework's transport data.
JSON Schemas used in prompts or external validation are generated from these
Pydantic models instead of being maintained by hand.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)


Identifier = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=200),
]
CONTRACT_SCHEMA_VERSION = "0.1"
SchemaVersion = Literal["0.1"]
Text = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000),
]


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc)


class AgentId(str, Enum):
    """All prompt roles that may participate in a task."""

    MAIN = "MAIN"
    A1 = "A1"
    A2 = "A2"
    A3 = "A3"
    A4 = "A4"
    A5 = "A5"
    A6 = "A6"
    A7 = "A7"
    A8 = "A8"


class ResultStatus(str, Enum):
    """Shared status vocabulary for Agent and tool results."""

    OK = "ok"
    WARNING = "warning"
    INVALID = "invalid"
    ERROR = "error"


class TaskStatus(str, Enum):
    """Lifecycle of an AutoDesign task."""

    PENDING = "pending"
    RUNNING = "running"
    WAITING_REVIEW = "waiting_review"
    REVISING = "revising"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"


class RoutingAction(str, Enum):
    """Actions the main-brain router is allowed to request."""

    CALL_AGENT = "CALL_AGENT"
    ASK_USER = "ASK_USER"
    FINISH = "FINISH"
    STOP = "STOP"


class ReviewDecision(str, Enum):
    """Read-only decisions produced by the main-brain reviewer."""

    APPROVE = "APPROVE"
    REVISE = "REVISE"
    REJECT = "REJECT"
    STOP = "STOP"


class IssueSeverity(str, Enum):
    """Severity of a review or validation issue."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class ToolCategory(str, Enum):
    """How a registered tool is exposed by the lightweight Harness."""

    SYSTEM = "system"
    SHARED = "shared"
    PROFESSIONAL = "professional"


class ContractModel(BaseModel):
    """Strict base class for every framework contract."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )


class ImmutableContractModel(ContractModel):
    """Append-only event or artifact that must never be edited in place."""

    model_config = ConfigDict(frozen=True)


class ReviewIssue(ImmutableContractModel):
    """One actionable problem found during review."""

    code: Identifier
    message: Text
    severity: IssueSeverity = IssueSeverity.ERROR
    field_path: Identifier | None = None
    evidence_refs: list[Identifier] = Field(default_factory=list)


def review_issue_blocks_approval(issue: ReviewIssue) -> bool:
    """Reject an approval that contradicts its own blocking findings."""
    return issue.severity is IssueSeverity.ERROR or issue.code in {
        "REFERENCE_DOES_NOT_SUPPORT_FORMULA",
        "KB_CITATION_NOT_FORMULA_SUPPORT",
        "USER_INPUT_REQUIRED",
    }


class TaskNode(ImmutableContractModel):
    """One verifiable node in the task plan produced by A1."""

    node_id: Identifier
    goal: Text
    candidate_agent: AgentId
    input_refs: list[Identifier] = Field(default_factory=list)
    dependencies: list[Identifier] = Field(default_factory=list)
    tool_ids: list[Identifier] = Field(default_factory=list)
    preconditions: list[Text] = Field(default_factory=list)
    acceptance: list[Text] = Field(min_length=1)
    evidence_requirements: list[Text] = Field(default_factory=list)
    failure_strategy: Text

    @model_validator(mode="after")
    def validate_candidate_agent(self) -> TaskNode:
        if self.candidate_agent is AgentId.MAIN:
            raise ValueError("TaskNode.candidate_agent must be A1 through A8")
        if self.node_id in self.dependencies:
            raise ValueError("a task node cannot depend on itself")
        return self


class TaskPlan(ImmutableContractModel):
    """A dependency-correct, verifiable task graph produced by A1."""

    schema_version: SchemaVersion = "0.1"
    plan_id: Identifier
    task_id: Identifier
    summary: Text
    nodes: list[TaskNode] = Field(min_length=1)
    assumptions: list[Text] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_graph(self) -> TaskPlan:
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("TaskPlan node_id values must be unique")

        known = set(node_ids)
        for node in self.nodes:
            unknown = set(node.dependencies) - known
            if unknown:
                names = ", ".join(sorted(unknown))
                raise ValueError(
                    f"node {node.node_id!r} has unknown dependencies: {names}"
                )

        dependencies = {
            node.node_id: tuple(node.dependencies) for node in self.nodes
        }
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visited:
                return
            if node_id in visiting:
                raise ValueError("TaskPlan dependencies must form an acyclic graph")
            visiting.add(node_id)
            for dependency in dependencies[node_id]:
                visit(dependency)
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in node_ids:
            visit(node_id)
        return self


class AgentArtifact(ImmutableContractModel):
    """Versioned candidate output submitted by one prompt role."""

    schema_version: SchemaVersion = "0.1"
    artifact_id: Identifier
    task_id: Identifier
    agent_id: AgentId
    artifact_type: Identifier
    version: int = Field(default=1, ge=1)
    status: ResultStatus
    data: dict[str, JsonValue] = Field(default_factory=dict)
    source_artifact_ids: list[Identifier] = Field(default_factory=list)
    tool_run_ids: list[Identifier] = Field(default_factory=list)
    evidence_refs: list[Identifier] = Field(default_factory=list)
    warnings: list[Text] = Field(default_factory=list)
    errors: list[Text] = Field(default_factory=list)
    content_hash: Identifier | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_status_messages(self) -> AgentArtifact:
        if self.agent_id is AgentId.MAIN:
            raise ValueError("AgentArtifact must be produced by A1 through A8")
        if self.status is ResultStatus.ERROR and not self.errors:
            raise ValueError("error artifacts must include at least one error")
        if self.status is ResultStatus.INVALID and not (self.errors or self.warnings):
            raise ValueError("invalid artifacts must explain the failed constraint")
        if self.status is ResultStatus.OK and self.errors:
            raise ValueError("ok artifacts cannot contain errors")
        return self


class RoutingDecision(ImmutableContractModel):
    """Structured next-step decision produced by the main-brain router."""

    schema_version: SchemaVersion = "0.1"
    route_id: Identifier
    task_id: Identifier
    action: RoutingAction
    next_agent: AgentId | None = None
    reason: Text
    input_artifact_ids: list[Identifier] = Field(default_factory=list)
    requested_capability: Identifier | None = None
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_route(self) -> RoutingDecision:
        if self.action is RoutingAction.CALL_AGENT:
            if self.next_agent is None or self.next_agent is AgentId.MAIN:
                raise ValueError("CALL_AGENT requires next_agent A1 through A8")
        elif self.next_agent is not None:
            raise ValueError("next_agent is only allowed for CALL_AGENT")
        return self


class ReviewResult(ImmutableContractModel):
    """Read-only review of one Agent artifact."""

    schema_version: SchemaVersion = "0.1"
    review_id: Identifier
    task_id: Identifier
    artifact_id: Identifier
    reviewer: AgentId = AgentId.MAIN
    decision: ReviewDecision
    deterministic_status: ResultStatus
    target_agent: AgentId | None = None
    summary: Text
    issues: list[ReviewIssue] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_review(self) -> ReviewResult:
        if self.reviewer is not AgentId.MAIN:
            raise ValueError("ReviewResult.reviewer must be MAIN")
        if self.decision is ReviewDecision.APPROVE:
            if self.deterministic_status in {
                ResultStatus.INVALID,
                ResultStatus.ERROR,
            }:
                raise ValueError("invalid or error artifacts cannot be approved")
            if self.target_agent is not None:
                raise ValueError("APPROVE must not specify target_agent")
            if any(review_issue_blocks_approval(issue) for issue in self.issues):
                raise ValueError("APPROVE contradicts a blocking review issue")
        if self.decision is ReviewDecision.REVISE:
            if self.target_agent is None or self.target_agent is AgentId.MAIN:
                raise ValueError("REVISE requires target_agent A1 through A8")
            if not self.issues:
                raise ValueError("REVISE requires at least one actionable issue")
        elif self.target_agent is not None:
            raise ValueError("target_agent is only allowed for REVISE")
        return self


class ToolManifest(ImmutableContractModel):
    """Versioned registry metadata for one Harness-callable tool."""

    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {
                        "properties": {"category": {"const": "system"}},
                        "required": ["category"],
                    },
                    "then": {"properties": {"agents": {"maxItems": 0}}},
                },
                {
                    "if": {
                        "properties": {
                            "category": {
                                "enum": ["shared", "professional"]
                            }
                        },
                        "required": ["category"],
                    },
                    "then": {
                        "properties": {"agents": {"minItems": 1}},
                        "required": ["agents"],
                    },
                },
                {
                    "if": {
                        "properties": {"category": {"const": "professional"}},
                        "required": ["category"],
                    },
                    "then": {
                        "properties": {
                            "agents": {
                                "not": {"contains": {"const": "MAIN"}}
                            }
                        }
                    },
                },
            ]
        }
    )

    schema_version: SchemaVersion = CONTRACT_SCHEMA_VERSION
    tool_id: Identifier
    tool_version: Identifier
    description: Text
    category: ToolCategory
    agents: list[AgentId] = Field(
        default_factory=list,
        json_schema_extra={"uniqueItems": True},
    )
    input_schema: Identifier
    output_schema: Identifier
    deterministic: bool
    implementation: Identifier

    @model_validator(mode="after")
    def validate_agent_assignment(self) -> ToolManifest:
        if len(self.agents) != len(set(self.agents)):
            raise ValueError("ToolManifest agents must be unique")
        if self.category is ToolCategory.SYSTEM:
            if self.agents:
                raise ValueError("system tools are Harness-internal and cannot list Agents")
            return self
        if not self.agents:
            raise ValueError("shared and professional tools must list at least one Agent")
        if (
            self.category is ToolCategory.PROFESSIONAL
            and AgentId.MAIN in self.agents
        ):
            raise ValueError("professional tools cannot be assigned to MAIN")
        return self


class ToolCall(ImmutableContractModel):
    """A validated request from an Agent to a registered tool."""

    schema_version: SchemaVersion = "0.1"
    tool_call_id: Identifier
    task_id: Identifier
    agent_id: AgentId
    tool_id: Identifier
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    input_artifact_ids: list[Identifier] = Field(default_factory=list)
    timeout_seconds: int | None = Field(default=None, gt=0)
    requested_at: datetime = Field(default_factory=utc_now)


class ToolResult(ImmutableContractModel):
    """Recorded result from one deterministic tool execution."""

    schema_version: SchemaVersion = "0.1"
    tool_call_id: Identifier
    task_id: Identifier
    tool_id: Identifier
    tool_version: Identifier
    status: ResultStatus
    output: dict[str, JsonValue] = Field(default_factory=dict)
    output_artifact_ids: list[Identifier] = Field(default_factory=list)
    warnings: list[Text] = Field(default_factory=list)
    errors: list[Text] = Field(default_factory=list)
    input_hash: Identifier | None = None
    duration_ms: int = Field(ge=0)
    finished_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_result(self) -> ToolResult:
        if self.status is ResultStatus.ERROR and not self.errors:
            raise ValueError("error tool results must include at least one error")
        if self.status is ResultStatus.INVALID and not (self.errors or self.warnings):
            raise ValueError("invalid tool results must explain the failed constraint")
        if self.status is ResultStatus.OK and self.errors:
            raise ValueError("ok tool results cannot contain errors")
        return self


class DesignState(ContractModel):
    """Authoritative lightweight state for one AutoDesign task."""

    schema_version: SchemaVersion = "0.1"
    task_id: Identifier
    task_type: Identifier
    user_goal: dict[str, JsonValue]
    status: TaskStatus = TaskStatus.PENDING
    current_agent: AgentId | None = None
    available_artifact_ids: list[Identifier] = Field(default_factory=list)
    approved_artifact_ids: list[Identifier] = Field(default_factory=list)
    candidate_artifact_id: Identifier | None = None
    routing_history_ids: list[Identifier] = Field(default_factory=list)
    review_history_ids: list[Identifier] = Field(default_factory=list)
    tool_run_ids: list[Identifier] = Field(default_factory=list)
    warnings: list[Text] = Field(default_factory=list)
    errors: list[Text] = Field(default_factory=list)
    iteration_count: int = Field(default=0, ge=0)
    model_id: Identifier = "Qwen3.8-27B"
    prompt_snapshot_id: Identifier | None = None
    database_snapshot_id: Identifier | None = None
    memory_snapshot_id: Identifier | None = None
    toolset_snapshot_id: Identifier | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_state(self) -> DesignState:
        if (
            self.candidate_artifact_id is not None
            and self.candidate_artifact_id in self.approved_artifact_ids
        ):
            raise ValueError("candidate artifact cannot already be approved")
        if self.status is TaskStatus.COMPLETED:
            if self.candidate_artifact_id:
                raise ValueError("completed tasks cannot retain a candidate artifact")
            if self.current_agent is not None:
                raise ValueError("completed tasks cannot retain current_agent")
        if self.status is TaskStatus.FAILED and not self.errors:
            raise ValueError("failed tasks must include at least one error")
        return self


CORE_CONTRACTS: dict[str, type[BaseModel]] = {
    "task_plan": TaskPlan,
    "agent_artifact": AgentArtifact,
    "routing_decision": RoutingDecision,
    "review_result": ReviewResult,
    "tool_manifest": ToolManifest,
    "tool_call": ToolCall,
    "tool_result": ToolResult,
    "design_state": DesignState,
}


def export_json_schemas(output_dir: str | Path) -> list[Path]:
    """Export all core contracts as deterministic JSON Schema files."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, contract in CORE_CONTRACTS.items():
        path = destination / f"{name}.schema.json"
        schema: dict[str, Any] = contract.model_json_schema()
        schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
        schema["$id"] = (
            f"urn:combustor-autodesign:schema:{CONTRACT_SCHEMA_VERSION}:{name}"
        )
        path.write_text(
            json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written


__all__ = [
    "CORE_CONTRACTS",
    "CONTRACT_SCHEMA_VERSION",
    "AgentArtifact",
    "AgentId",
    "DesignState",
    "IssueSeverity",
    "ResultStatus",
    "ReviewDecision",
    "ReviewIssue",
    "ReviewResult",
    "RoutingAction",
    "RoutingDecision",
    "TaskNode",
    "TaskPlan",
    "TaskStatus",
    "ToolCategory",
    "ToolCall",
    "ToolManifest",
    "ToolResult",
    "export_json_schemas",
]
