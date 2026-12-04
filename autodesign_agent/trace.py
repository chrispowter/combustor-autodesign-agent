"""Append-only Harness event trace and deterministic state replay."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable, Literal

from pydantic import ConfigDict, Field, JsonValue

from ._persistence import (
    IntegrityError,
    RecordNotFoundError,
    append_json_line,
    read_json_lines,
    sha256_json,
    task_log_path,
)
from .contracts import DesignState, Identifier, ImmutableContractModel, utc_now


TRACE_VERSION = "0.1"
TraceVersion = Literal["0.1"]


class TraceEventType(str, Enum):
    TASK_CREATED = "task_created"
    MODEL_RECORDED = "model_recorded"
    ROUTING_RECORDED = "routing_recorded"
    AGENT_CALLED = "agent_called"
    ARTIFACT_RECORDED = "artifact_recorded"
    REVIEW_RECORDED = "review_recorded"
    CAD_REVIEW_RECORDED = "cad_review_recorded"
    TOOL_RECORDED = "tool_recorded"
    TOOL_REQUESTED = "tool_requested"
    EXECUTION_WAITING = "execution_waiting"
    STATE_CHANGED = "state_changed"
    ERROR_RECORDED = "error_recorded"
    TASK_FINISHED = "task_finished"
    TASK_STOPPED = "task_stopped"
    KNOWLEDGE_BOUND = "knowledge_bound"
    KNOWLEDGE_RETRIEVED = "knowledge_retrieved"
    CALCULATION_STAGE = "calculation_stage"
    USER_INPUT_RECORDED = "user_input_recorded"


class TraceEvent(ImmutableContractModel):
    """One immutable event in a task-specific hash chain."""

    # Evidence is byte-sensitive text; the generic contract's whitespace stripping
    # must not normalize strings nested inside trace payloads.
    model_config = ConfigDict(frozen=True, str_strip_whitespace=False)

    schema_version: TraceVersion = TRACE_VERSION
    event_id: Identifier
    task_id: Identifier
    sequence: int = Field(ge=0)
    event_type: TraceEventType
    payload: dict[str, JsonValue] = Field(default_factory=dict)
    previous_event_hash: Identifier | None = None
    event_hash: Identifier
    recorded_at: datetime = Field(default_factory=utc_now)


TraceListener = Callable[[TraceEvent], None]


class TraceStore:
    """Persist and verify the event stream used for audit and replay."""

    def __init__(
        self,
        root: str | Path,
        *,
        listener: TraceListener | None = None,
    ) -> None:
        self.root = Path(root)
        self.listener = listener

    def append(
        self,
        task_id: str,
        event_type: TraceEventType,
        payload: dict[str, JsonValue] | None = None,
    ) -> TraceEvent:
        events = self.read(task_id)
        sequence = len(events)
        previous_hash = events[-1].event_hash if events else None
        recorded_at = utc_now()
        event_id = f"{task_id}:trace:{sequence:06d}"
        event_payload = {
            "schema_version": TRACE_VERSION,
            "event_id": event_id,
            "task_id": task_id,
            "sequence": sequence,
            "event_type": event_type.value,
            "payload": payload or {},
            "previous_event_hash": previous_hash,
            "recorded_at": recorded_at.isoformat().replace("+00:00", "Z"),
        }
        event = TraceEvent(**event_payload, event_hash="pending")
        event = event.model_copy(
            update={
                "event_hash": sha256_json(event.model_dump(mode="json", exclude={"event_hash"}))
            }
        )
        append_json_line(self._path(task_id), event.model_dump(mode="json"))
        if self.listener is not None:
            self.listener(event)
        return event

    def append_state(self, state: DesignState) -> TraceEvent:
        return self.append(
            state.task_id,
            TraceEventType.STATE_CHANGED,
            {"state": state.model_dump(mode="json")},
        )

    def read(self, task_id: str) -> tuple[TraceEvent, ...]:
        payloads = read_json_lines(self._path(task_id))
        events = tuple(TraceEvent.model_validate(payload) for payload in payloads)
        _verify_trace(events, task_id)
        return events

    def replay_states(self, task_id: str) -> tuple[DesignState, ...]:
        states: list[DesignState] = []
        for event in self.read(task_id):
            if event.event_type is not TraceEventType.STATE_CHANGED:
                continue
            payload = event.payload.get("state")
            if not isinstance(payload, dict):
                raise IntegrityError(f"state_changed event {event.event_id!r} has no state object")
            states.append(DesignState.model_validate(payload))
        if not states:
            raise RecordNotFoundError(f"trace has no state snapshots for {task_id!r}")
        return tuple(states)

    def replay_latest_state(self, task_id: str) -> DesignState:
        return self.replay_states(task_id)[-1]

    def _path(self, task_id: str) -> Path:
        return task_log_path(self.root, task_id, "trace")


def _verify_trace(events: tuple[TraceEvent, ...], task_id: str) -> None:
    previous_hash: str | None = None
    for sequence, event in enumerate(events):
        if event.sequence != sequence:
            raise IntegrityError(f"trace sequence mismatch at {sequence}")
        if event.task_id != task_id:
            raise IntegrityError(f"trace task_id mismatch for {task_id!r}")
        if event.previous_event_hash != previous_hash:
            raise IntegrityError(f"broken trace hash chain at sequence {sequence}")
        expected_hash = sha256_json(event.model_dump(mode="json", exclude={"event_hash"}))
        if event.event_hash != expected_hash:
            raise IntegrityError(f"trace event hash mismatch at sequence {sequence}")
        previous_hash = event.event_hash


__all__ = [
    "TRACE_VERSION",
    "TraceEvent",
    "TraceEventType",
    "TraceListener",
    "TraceStore",
]
