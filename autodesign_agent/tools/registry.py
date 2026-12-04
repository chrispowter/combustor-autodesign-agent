"""Versioned Tool Registry with schema and Agent-assignment checks."""

from __future__ import annotations

import hashlib
import importlib
import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from time import perf_counter
from typing import Literal, cast

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaValidationError
from pydantic import Field, JsonValue, model_validator

from autodesign_agent.contracts import (
    AgentId,
    ImmutableContractModel,
    ResultStatus,
    ToolCall,
    ToolCategory,
    ToolManifest,
    ToolResult,
)

from .base import (
    ToolExecution,
    ToolImplementation,
    ToolPermissionError,
    UnknownToolError,
)


TOOL_REGISTRY_VERSION = "0.1"
ToolRegistryVersion = Literal["0.1"]


class ToolRegistryConfig(ImmutableContractModel):
    """Versioned set of tool manifests used by one Harness snapshot."""

    schema_version: ToolRegistryVersion = TOOL_REGISTRY_VERSION
    tools: list[ToolManifest] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_tools(self) -> ToolRegistryConfig:
        tool_ids = [tool.tool_id for tool in self.tools]
        if len(tool_ids) != len(set(tool_ids)):
            raise ValueError("Tool registry contains duplicate tool_id values")
        return self


class ToolRegistry:
    """Resolve, authorize, validate, invoke, and record deterministic tools."""

    def __init__(
        self,
        config: ToolRegistryConfig,
        *,
        project_root: str | Path | None = None,
        implementations: dict[str, ToolImplementation] | None = None,
        flow_domain: Literal["cold", "hot"] = "cold",
    ) -> None:
        from ..flow_domain import require_domain, service_domain

        self.flow_domain = flow_domain
        for manifest in config.tools:
            hot = manifest.tool_id.startswith("hot_") or any(
                part in manifest.implementation
                for part in (".hot_design.", ".simulation.hot.")
            )
            require_domain("hot" if hot else "cold", flow_domain)
        for implementation in (implementations or {}).values():
            require_domain(service_domain(implementation), flow_domain)
        self._config = config
        self._manifests = {manifest.tool_id: manifest for manifest in config.tools}
        self._project_root = (
            Path(project_root).resolve() if project_root else default_project_root()
        )
        self._implementations = dict(implementations or {})

    @classmethod
    def from_file(
        cls,
        path: str | Path | None = None,
        *,
        project_root: str | Path | None = None,
        implementations: dict[str, ToolImplementation] | None = None,
    ) -> ToolRegistry:
        config_path = Path(path) if path else default_tool_config_path()
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        return cls(
            ToolRegistryConfig.model_validate(payload),
            project_root=project_root,
            implementations=implementations,
        )

    @property
    def schema_version(self) -> str:
        return self._config.schema_version

    @property
    def snapshot_id(self) -> str:
        payload: dict[str, JsonValue] = self._config.model_dump(mode="json")
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return f"tools-{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"

    def get(self, tool_id: str) -> ToolManifest:
        try:
            return self._manifests[tool_id]
        except KeyError as exc:
            raise UnknownToolError(f"tool {tool_id!r} is not registered") from exc

    def all(self) -> tuple[ToolManifest, ...]:
        return tuple(self._config.tools)

    def for_agent(self, agent_id: AgentId) -> tuple[ToolManifest, ...]:
        return tuple(manifest for manifest in self._config.tools if agent_id in manifest.agents)

    def input_schema_for(self, tool_id: str) -> dict[str, JsonValue]:
        """Load the registered input schema after enforcing project-root containment."""

        manifest = self.get(tool_id)
        return self._load_schema(manifest.input_schema)

    def openai_tools_for(self, agent_id: AgentId) -> list[dict[str, JsonValue]]:
        """Expose only one Agent's registered tools in OpenAI function format."""

        return [
            {
                "type": "function",
                "function": {
                    "name": manifest.tool_id,
                    "description": manifest.description,
                    "parameters": self._load_schema(manifest.input_schema),
                },
            }
            for manifest in self.for_agent(agent_id)
        ]

    def execute(self, call: ToolCall) -> ToolResult:
        manifest = self.get(call.tool_id)
        self._authorize(call.agent_id, manifest)
        validation_error = self._validate_json(call.arguments, manifest.input_schema)
        if validation_error:
            return self._error_result(
                call,
                manifest,
                ResultStatus.INVALID,
                f"input schema validation failed: {validation_error}",
                duration_ms=0,
            )

        started = perf_counter()
        try:
            implementation = self._resolve_implementation(manifest.implementation)
            from ..flow_domain import require_domain, service_domain
            require_domain(service_domain(implementation), self.flow_domain)
            execution = self._invoke(implementation, call)
        except FutureTimeoutError:
            duration_ms = round((perf_counter() - started) * 1000)
            return self._error_result(
                call,
                manifest,
                ResultStatus.ERROR,
                f"tool execution exceeded timeout_seconds={call.timeout_seconds}",
                duration_ms=duration_ms,
            )
        except Exception as exc:  # noqa: BLE001 - errors must become recorded results
            from ..execution import ExecutionPending
            if isinstance(exc, ExecutionPending):
                raise
            duration_ms = round((perf_counter() - started) * 1000)
            return self._error_result(
                call,
                manifest,
                ResultStatus.ERROR,
                f"tool implementation raised {type(exc).__name__}: {exc}",
                duration_ms=duration_ms,
            )

        duration_ms = round((perf_counter() - started) * 1000)
        result = ToolResult(
            tool_call_id=call.tool_call_id,
            task_id=call.task_id,
            tool_id=manifest.tool_id,
            tool_version=manifest.tool_version,
            status=execution.status,
            output=execution.output,
            output_artifact_ids=execution.output_artifact_ids,
            warnings=execution.warnings,
            errors=execution.errors,
            input_hash=_input_hash(call.arguments),
            duration_ms=duration_ms,
        )
        validation_error = self._validate_json(
            result.model_dump(mode="json"),
            manifest.output_schema,
        )
        if validation_error:
            return self._error_result(
                call,
                manifest,
                ResultStatus.ERROR,
                f"output schema validation failed: {validation_error}",
                duration_ms=duration_ms,
            )
        return result

    @staticmethod
    def _authorize(agent_id: AgentId, manifest: ToolManifest) -> None:
        if manifest.category is ToolCategory.SYSTEM:
            raise ToolPermissionError(f"system tool {manifest.tool_id!r} is Harness-internal")
        if agent_id not in manifest.agents:
            raise ToolPermissionError(
                f"Agent {agent_id.value} is not assigned tool {manifest.tool_id!r}"
            )

    def _resolve_implementation(self, import_path: str) -> ToolImplementation:
        injected = self._implementations.get(import_path)
        if injected is not None:
            return injected
        module_name, separator, attribute_name = import_path.rpartition(".")
        if not separator:
            raise ValueError(f"tool implementation {import_path!r} must be a dotted import path")
        module = importlib.import_module(module_name)
        implementation = getattr(module, attribute_name)
        if not callable(implementation):
            raise TypeError(f"tool implementation {import_path!r} is not callable")
        return cast(ToolImplementation, implementation)

    @staticmethod
    def _invoke(
        implementation: ToolImplementation,
        call: ToolCall,
    ) -> ToolExecution:
        if call.timeout_seconds is None:
            return implementation(call.arguments)
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(implementation, call.arguments)
        try:
            return future.result(timeout=call.timeout_seconds)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _validate_json(
        self,
        instance: object,
        schema_ref: str,
    ) -> str | None:
        schema = self._load_schema(schema_ref)
        validator = Draft202012Validator(schema)
        try:
            validator.validate(instance)
        except JsonSchemaValidationError as exc:
            location = ".".join(str(part) for part in exc.absolute_path)
            return f"{location or '<root>'}: {exc.message}"
        return None

    def _load_schema(self, schema_ref: str) -> dict[str, JsonValue]:
        schema_path = (self._project_root / schema_ref).resolve()
        try:
            schema_path.relative_to(self._project_root)
        except ValueError as exc:
            raise ValueError(f"schema path escapes project root: {schema_ref!r}") from exc
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        if not isinstance(schema, dict):
            raise ValueError(f"schema {schema_ref!r} must contain a JSON object")
        return schema

    @staticmethod
    def _error_result(
        call: ToolCall,
        manifest: ToolManifest,
        status: ResultStatus,
        message: str,
        *,
        duration_ms: int,
    ) -> ToolResult:
        return ToolResult(
            tool_call_id=call.tool_call_id,
            task_id=call.task_id,
            tool_id=manifest.tool_id,
            tool_version=manifest.tool_version,
            status=status,
            errors=[message],
            input_hash=_input_hash(call.arguments),
            duration_ms=duration_ms,
        )


def _input_hash(arguments: dict[str, JsonValue]) -> str:
    canonical = json.dumps(
        arguments,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_tool_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "tools.json"


__all__ = [
    "TOOL_REGISTRY_VERSION",
    "ToolRegistry",
    "ToolRegistryConfig",
    "default_project_root",
    "default_tool_config_path",
]
