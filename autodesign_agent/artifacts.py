"""Append-only candidate artifacts and independent approval records."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from ._persistence import (
    DuplicateRecordError,
    IntegrityError,
    RecordNotFoundError,
    append_json_line,
    read_json_lines,
    sha256_json,
    task_log_path,
)
from .contracts import AgentArtifact, Identifier, ImmutableContractModel, utc_now


ARTIFACT_STORE_VERSION = "0.1"
ArtifactStoreVersion = Literal["0.1"]


class ArtifactRecord(ImmutableContractModel):
    """One immutable candidate artifact in an append-only hash chain."""

    schema_version: ArtifactStoreVersion = ARTIFACT_STORE_VERSION
    sequence: int = Field(ge=0)
    task_id: Identifier
    artifact: AgentArtifact
    previous_record_hash: Identifier | None = None
    record_hash: Identifier
    recorded_at: datetime = Field(default_factory=utc_now)


class ArtifactApproval(ImmutableContractModel):
    """Independent evidence that a reviewer approved an immutable artifact."""

    schema_version: ArtifactStoreVersion = ARTIFACT_STORE_VERSION
    approval_id: Identifier
    task_id: Identifier
    artifact_id: Identifier
    review_id: Identifier
    approved_at: datetime = Field(default_factory=utc_now)


class ApprovalRecord(ImmutableContractModel):
    """One immutable approval in a separate append-only hash chain."""

    schema_version: ArtifactStoreVersion = ARTIFACT_STORE_VERSION
    sequence: int = Field(ge=0)
    task_id: Identifier
    approval: ArtifactApproval
    previous_record_hash: Identifier | None = None
    record_hash: Identifier
    recorded_at: datetime = Field(default_factory=utc_now)


class ArtifactStore:
    """Store candidates without allowing review decisions to overwrite them."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def add(self, artifact: AgentArtifact) -> ArtifactRecord:
        records = self.records(artifact.task_id)
        if any(item.artifact.artifact_id == artifact.artifact_id for item in records):
            raise DuplicateRecordError(f"artifact_id {artifact.artifact_id!r} is already recorded")
        previous_hash = records[-1].record_hash if records else None
        record = _build_artifact_record(
            artifact,
            sequence=len(records),
            previous_record_hash=previous_hash,
        )
        append_json_line(
            self._artifact_path(artifact.task_id),
            record.model_dump(mode="json"),
        )
        return record

    def get(self, task_id: str, artifact_id: str) -> AgentArtifact:
        for record in self.records(task_id):
            if record.artifact.artifact_id == artifact_id:
                return record.artifact
        raise RecordNotFoundError(f"artifact {artifact_id!r} is not recorded")

    def records(self, task_id: str) -> tuple[ArtifactRecord, ...]:
        payloads = read_json_lines(self._artifact_path(task_id))
        records = tuple(ArtifactRecord.model_validate(payload) for payload in payloads)
        _verify_chain(records, task_id, "artifact")
        return records

    def approve(self, approval: ArtifactApproval) -> ApprovalRecord:
        artifact = self.get(approval.task_id, approval.artifact_id)
        if artifact.task_id != approval.task_id:
            raise IntegrityError("approval task_id does not match artifact task_id")
        records = self.approval_records(approval.task_id)
        if any(item.approval.approval_id == approval.approval_id for item in records):
            raise DuplicateRecordError(f"approval_id {approval.approval_id!r} is already recorded")
        if any(item.approval.artifact_id == approval.artifact_id for item in records):
            raise DuplicateRecordError(f"artifact {approval.artifact_id!r} is already approved")
        previous_hash = records[-1].record_hash if records else None
        record = _build_approval_record(
            approval,
            sequence=len(records),
            previous_record_hash=previous_hash,
        )
        append_json_line(
            self._approval_path(approval.task_id),
            record.model_dump(mode="json"),
        )
        return record

    def approval_records(self, task_id: str) -> tuple[ApprovalRecord, ...]:
        payloads = read_json_lines(self._approval_path(task_id))
        records = tuple(ApprovalRecord.model_validate(payload) for payload in payloads)
        _verify_chain(records, task_id, "approval")
        return records

    def is_approved(self, task_id: str, artifact_id: str) -> bool:
        return any(
            record.approval.artifact_id == artifact_id for record in self.approval_records(task_id)
        )

    def _artifact_path(self, task_id: str) -> Path:
        return task_log_path(self.root, task_id, "artifacts")

    def _approval_path(self, task_id: str) -> Path:
        return task_log_path(self.root, task_id, "approvals")


def _build_artifact_record(
    artifact: AgentArtifact,
    *,
    sequence: int,
    previous_record_hash: str | None,
) -> ArtifactRecord:
    recorded_at = utc_now()
    payload = {
        "schema_version": ARTIFACT_STORE_VERSION,
        "sequence": sequence,
        "task_id": artifact.task_id,
        "artifact": artifact.model_dump(mode="json"),
        "previous_record_hash": previous_record_hash,
        "recorded_at": recorded_at.isoformat().replace("+00:00", "Z"),
    }
    return ArtifactRecord(**payload, record_hash=sha256_json(payload))


def _build_approval_record(
    approval: ArtifactApproval,
    *,
    sequence: int,
    previous_record_hash: str | None,
) -> ApprovalRecord:
    recorded_at = utc_now()
    payload = {
        "schema_version": ARTIFACT_STORE_VERSION,
        "sequence": sequence,
        "task_id": approval.task_id,
        "approval": approval.model_dump(mode="json"),
        "previous_record_hash": previous_record_hash,
        "recorded_at": recorded_at.isoformat().replace("+00:00", "Z"),
    }
    return ApprovalRecord(**payload, record_hash=sha256_json(payload))


def _verify_chain(
    records: tuple[ArtifactRecord, ...] | tuple[ApprovalRecord, ...],
    task_id: str,
    label: str,
) -> None:
    previous_hash: str | None = None
    for sequence, record in enumerate(records):
        if record.sequence != sequence:
            raise IntegrityError(f"{label} sequence mismatch at {sequence}")
        if record.task_id != task_id:
            raise IntegrityError(f"{label} task_id mismatch for {task_id!r}")
        if record.previous_record_hash != previous_hash:
            raise IntegrityError(f"broken {label} hash chain at sequence {sequence}")
        expected_hash = sha256_json(record.model_dump(mode="json", exclude={"record_hash"}))
        if record.record_hash != expected_hash:
            raise IntegrityError(f"{label} record hash mismatch at sequence {sequence}")
        previous_hash = record.record_hash


__all__ = [
    "ARTIFACT_STORE_VERSION",
    "ApprovalRecord",
    "ArtifactApproval",
    "ArtifactRecord",
    "ArtifactStore",
]
