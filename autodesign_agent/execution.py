"""Local execution checkpoints: paths, process observations and reusable stage results."""

import inspect
import json
import os
from pathlib import Path
import subprocess
import time


class ExecutionPending(RuntimeError):
    """A specific execution is live or cannot currently be observed; do not restart it."""


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Windows readers can briefly deny rename/delete sharing. Keep the old JSON
    # intact and retry the atomic replacement; permanent ACL failures still raise.
    for delay in (0.05, 0.1, 0.2, 0.4, None):
        try:
            temporary.replace(path)
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32} or delay is None:
                raise
            time.sleep(delay)


def process_alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            if ctypes.get_last_error() == 87:
                return False
            raise ExecutionPending(f"Cannot observe host process {pid}")
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise ExecutionPending(f"Cannot observe host process {pid}")
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError as exc:
        raise ExecutionPending(f"Cannot observe host process {pid}") from exc


def container_running(name):
    try:
        result = subprocess.run(["docker", "inspect", "--format", "{{.State.Running}}", name],
                                capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExecutionPending(f"Container observation unavailable: {name}") from exc
    if result.returncode:
        if "no such" in result.stderr.lower():
            return False
        raise ExecutionPending(f"Container observation unavailable: {name}: {result.stderr[-400:]}")
    if result.stdout.strip() not in {"true", "false"}:
        raise ExecutionPending(f"Container observation unavailable: {name}")
    return result.stdout.strip() == "true"


def call_saved(factory, *args, output, summary="summary.json", resuming=False, **kwargs):
    """Reuse a finished subworkflow, or invoke its explicit continuation entry point."""
    output = Path(output)
    if (output / summary).is_file():
        return read_json(output / summary)
    if resuming and output.exists():
        if "resume" not in inspect.signature(factory).parameters:
            raise RuntimeError(f"Continuation is not supported by {factory}; saved run: {output}")
        kwargs["resume"] = True
    return factory(*args, output, **kwargs)


class StageRun:
    """One task/Agent/iteration retains its output directory across process restarts."""

    def __init__(self, root, state, agent, sources):
        self.name = f"{agent.value.lower()}-{getattr(state, 'iteration_count', 0):04d}"
        self.root = Path(root) / state.task_id
        self.path = self.root / "invocations" / (self.name + ".json")
        self.output = self.root / self.name
        self.sources = sources

    def run(self, callback):
        from .contracts import AgentArtifact
        previous = read_json(self.path) if self.path.exists() else None
        if previous and previous["source_artifact_ids"] != self.sources:
            raise ValueError("STAGE_SOURCE_CHANGED_WITHOUT_NEW_ITERATION")
        artifact_file = self.root / "invocations" / (self.name + "-artifact.json")
        if artifact_file.exists():
            return AgentArtifact.model_validate(read_json(artifact_file))
        if previous and previous["status"] == "running" and process_alive(previous["host_pid"]):
            raise ExecutionPending(f"Host process {previous['host_pid']} is running {self.name}")
        record = {"stage": self.name, "output": str(self.output.resolve()),
                  "source_artifact_ids": self.sources, "host_pid": os.getpid(),
                  "status": "running", "updated_at_unix": time.time(),
                  "continuations": previous.get("continuations", 0) + 1 if previous else 0}
        save_json(self.path, record)
        try:
            artifact = callback(self.output, previous is not None)
            save_json(artifact_file, artifact.model_dump(mode="json"))
        except BaseException as exc:
            record.update(status="waiting" if isinstance(exc, ExecutionPending) else "interrupted",
                          reason=f"{type(exc).__name__}: {exc}", updated_at_unix=time.time())
            save_json(self.path, record)
            raise
        record.update(status="completed", updated_at_unix=time.time())
        save_json(self.path, record)
        return artifact
