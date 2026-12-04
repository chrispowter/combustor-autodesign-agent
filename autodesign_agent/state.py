"""Append-only persistence for authoritative DesignState snapshots."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ._persistence import (
    ConcurrentWriteError,
    DuplicateRecordError,
    IntegrityError,
    RecordNotFoundError,
    append_json_line,
    read_json_lines,
    sha256_json,
    task_log_path,
)
from .contracts import DesignState, Identifier, ImmutableContractModel, utc_now


STATE_RECORD_VERSION = "0.1"
StateRecordVersion = Literal["0.1"]


class StateRecord(ImmutableContractModel):
    """One immutable snapshot in a task's state hash chain."""

    schema_version: StateRecordVersion = STATE_RECORD_VERSION
    sequence: int = Field(ge=0)
    task_id: Identifier
    state: DesignState
    previous_record_hash: Identifier | None = None
    record_hash: Identifier
    recorded_at: datetime = Field(default_factory=utc_now)


class StateStore:
    """Single-process JSONL state store with optimistic sequence checks."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def initialize(self, state: DesignState) -> StateRecord:
        path = self._path(state.task_id)
        if path.exists():
            raise DuplicateRecordError(f"state log already exists for {state.task_id!r}")
        record = _build_record(state, sequence=0, previous_record_hash=None)
        append_json_line(path, record.model_dump(mode="json"))
        return record

    def append(self, state: DesignState, *, expected_sequence: int) -> StateRecord:
        records = self.history(state.task_id)
        if not records:
            raise RecordNotFoundError(f"state log does not exist for {state.task_id!r}")
        latest = records[-1]
        if latest.sequence != expected_sequence:
            raise ConcurrentWriteError(
                f"stale state append for {state.task_id!r}: "
                f"expected sequence {expected_sequence}, actual {latest.sequence}"
            )
        if state.created_at != latest.state.created_at:
            raise IntegrityError("DesignState.created_at cannot change between snapshots")
        if state.updated_at < latest.state.updated_at:
            raise IntegrityError("DesignState.updated_at cannot move backwards")
        record = _build_record(
            state,
            sequence=latest.sequence + 1,
            previous_record_hash=latest.record_hash,
        )
        append_json_line(self._path(state.task_id), record.model_dump(mode="json"))
        return record

    def latest(self, task_id: str) -> StateRecord:
        records = self.history(task_id)
        if not records:
            raise RecordNotFoundError(f"state log does not exist for {task_id!r}")
        return records[-1]

    def history(self, task_id: str) -> tuple[StateRecord, ...]:
        payloads = read_json_lines(self._path(task_id))
        records = tuple(StateRecord.model_validate(payload) for payload in payloads)
        _verify_state_chain(records, task_id)
        return records

    def _path(self, task_id: str) -> Path:
        return task_log_path(self.root, task_id, "state")


def evolve_state(state: DesignState, **changes: Any) -> DesignState:
    """Create a validated state snapshot without mutating the previous one."""

    payload = state.model_dump(mode="python")
    payload.update(changes)
    if "updated_at" not in changes:
        payload["updated_at"] = utc_now()
    return DesignState.model_validate(payload)


def _build_record(
    state: DesignState,
    *,
    sequence: int,
    previous_record_hash: str | None,
) -> StateRecord:
    recorded_at = utc_now()
    payload = {
        "schema_version": STATE_RECORD_VERSION,
        "sequence": sequence,
        "task_id": state.task_id,
        "state": state.model_dump(mode="json"),
        "previous_record_hash": previous_record_hash,
        "recorded_at": recorded_at.isoformat().replace("+00:00", "Z"),
    }
    return StateRecord(
        **payload,
        record_hash=sha256_json(payload),
    )


def _verify_state_chain(records: tuple[StateRecord, ...], task_id: str) -> None:
    previous_hash: str | None = None
    for sequence, record in enumerate(records):
        if record.sequence != sequence:
            raise IntegrityError(
                f"state sequence mismatch for {task_id!r}: "
                f"expected {sequence}, got {record.sequence}"
            )
        if record.task_id != task_id or record.state.task_id != task_id:
            raise IntegrityError(f"state task_id mismatch for {task_id!r}")
        if record.previous_record_hash != previous_hash:
            raise IntegrityError(f"broken state hash chain at sequence {sequence}")
        expected_hash = sha256_json(record.model_dump(mode="json", exclude={"record_hash"}))
        if record.record_hash != expected_hash:
            raise IntegrityError(f"state record hash mismatch at sequence {sequence}")
        previous_hash = record.record_hash


__all__ = ["STATE_RECORD_VERSION", "StateRecord", "StateStore", "evolve_state"]
