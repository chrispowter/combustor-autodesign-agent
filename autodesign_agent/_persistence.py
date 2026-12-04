"""Internal JSONL persistence helpers for the single-process Harness."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_SAFE_FILE_ID = re.compile(r"[A-Za-z0-9._-]+")


class PersistenceError(RuntimeError):
    """Base class for append-only storage failures."""


class RecordNotFoundError(PersistenceError):
    """Raised when a requested task or artifact has not been recorded."""


class DuplicateRecordError(PersistenceError):
    """Raised when an immutable record identifier is reused."""


class ConcurrentWriteError(PersistenceError):
    """Raised when an append is based on a stale sequence number."""


class IntegrityError(PersistenceError):
    """Raised when JSONL content or a record hash chain is invalid."""


def canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_json(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def task_log_path(root: str | Path, task_id: str, suffix: str) -> Path:
    base = Path(root)
    file_id = (
        task_id
        if _SAFE_FILE_ID.fullmatch(task_id)
        else hashlib.sha256(task_id.encode("utf-8")).hexdigest()
    )
    return base / f"{file_id}.{suffix}.jsonl"


def append_json_line(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(canonical_json(payload) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                raise IntegrityError(f"blank JSONL record at {path}:{line_number}")
            try:
                payload = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise IntegrityError(
                    f"invalid JSONL record at {path}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(payload, dict):
                raise IntegrityError(f"JSONL record at {path}:{line_number} must be an object")
            records.append(payload)
    return records


__all__ = [
    "ConcurrentWriteError",
    "DuplicateRecordError",
    "IntegrityError",
    "PersistenceError",
    "RecordNotFoundError",
    "append_json_line",
    "canonical_json",
    "read_json_lines",
    "sha256_json",
    "task_log_path",
]
