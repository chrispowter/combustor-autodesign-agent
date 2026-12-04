"""Case memories remain observations and hypotheses, never engineering truth."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..contracts import AgentId


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MemoryScope(Contract):
    collection: str = Field(default="default", min_length=1)
    configuration: str = Field(min_length=1)
    fuel: str = Field(min_length=1)
    operating_condition: str = Field(min_length=1)
    regime: Literal["cold", "hot", "unspecified"] = "unspecified"
    source_ids: list[str] = Field(default_factory=list)
    operating_point: str = "unspecified"
    inputs: dict[str, JsonValue] = Field(default_factory=dict)
    knowledge_settings_id: str = "none"


class EvidenceFact(Contract):
    ref: str = Field(min_length=1)
    role: AgentId
    kind: str = Field(min_length=1)
    summary: str
    status: str
    approved: bool = False
    values: dict[str, JsonValue] = Field(default_factory=dict)


class EvidenceBundle(Contract):
    project_id: str = Field(min_length=1)
    source_revision: str = Field(min_length=1)
    project_status: str
    scope: MemoryScope
    facts: list[EvidenceFact]
    source_runtime: str
    model_config_snapshot_id: str | None = None


class ExperienceDraft(Contract):
    title: str = Field(min_length=1, max_length=180)
    roles: list[AgentId] = Field(min_length=1, max_length=9)
    outcome: Literal["success", "failure", "mixed", "inconclusive"]
    observation: str = Field(min_length=1, max_length=2500)
    action: str = Field(min_length=1, max_length=1500)
    applicability: str = Field(min_length=1, max_length=1500)
    limitations: list[str] = Field(min_length=1, max_length=10)
    evidence_refs: list[str] = Field(min_length=1, max_length=30)
    hypotheses: list[str] = Field(default_factory=list, max_length=10)


class ExperienceDrafts(Contract):
    summary: str = Field(min_length=1, max_length=3000)
    experiences: list[ExperienceDraft] = Field(default_factory=list, max_length=12)


class ExperienceRecord(Contract):
    record_id: str
    project_id: str
    source_runtime: str
    source_revision: str
    summary_task_id: str
    approved_artifact_id: str
    review_id: str
    scope: MemoryScope
    lesson: ExperienceDraft
    evidence: list[EvidenceFact]
    status: Literal["active", "withdrawn"] = "active"
    withdrawal_reason: str | None = None
    epistemic_status: Literal["reviewed_case_experience"] = "reviewed_case_experience"
    requires_current_validation: Literal[True] = True
