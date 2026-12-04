"""Small internal types shared by deterministic tool adapters."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from pydantic import Field, JsonValue, model_validator

from autodesign_agent.contracts import (
    ImmutableContractModel,
    ResultStatus,
    Text,
)


class ToolExecution(ImmutableContractModel):
    """Implementation result before registry metadata is attached."""

    status: ResultStatus
    output: dict[str, JsonValue] = Field(default_factory=dict)
    output_artifact_ids: list[str] = Field(default_factory=list)
    warnings: list[Text] = Field(default_factory=list)
    errors: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status_messages(self) -> ToolExecution:
        if self.status is ResultStatus.ERROR and not self.errors:
            raise ValueError("error executions must include at least one error")
        if self.status is ResultStatus.INVALID and not (self.errors or self.warnings):
            raise ValueError("invalid executions must explain the failed constraint")
        if self.status is ResultStatus.OK and self.errors:
            raise ValueError("ok executions cannot contain errors")
        return self


ToolImplementation = Callable[[Mapping[str, JsonValue]], ToolExecution]


class ToolRegistryError(RuntimeError):
    """Base class for registration and lookup failures."""


class UnknownToolError(ToolRegistryError):
    """Raised before execution when a tool ID is not registered."""


class ToolPermissionError(ToolRegistryError):
    """Raised before execution when an Agent is not assigned a tool."""


__all__ = [
    "ToolExecution",
    "ToolImplementation",
    "ToolPermissionError",
    "ToolRegistryError",
    "UnknownToolError",
]
