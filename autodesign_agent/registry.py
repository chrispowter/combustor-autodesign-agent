"""Versioned Agent capability registry for the lightweight Harness."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from .contracts import AgentId, Identifier, ImmutableContractModel, Text, ToolManifest


AGENT_REGISTRY_VERSION = "0.1"
AgentRegistryVersion = Literal["0.1"]


class AgentSpec(ImmutableContractModel):
    """One logical prompt role and the interfaces it is allowed to use."""

    agent_id: AgentId
    description: Text
    capabilities: list[Identifier] = Field(min_length=1)
    prompt_refs: list[Identifier] = Field(min_length=1)
    input_schemas: list[Identifier] = Field(min_length=1)
    output_schemas: list[Identifier] = Field(min_length=1)
    default_tool_ids: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_lists(self) -> AgentSpec:
        for field_name in (
            "capabilities",
            "prompt_refs",
            "input_schemas",
            "output_schemas",
            "default_tool_ids",
        ):
            values = getattr(self, field_name)
            if len(values) != len(set(values)):
                raise ValueError(f"AgentSpec.{field_name} values must be unique")
        return self


class AgentRegistryConfig(ImmutableContractModel):
    """Complete, versioned set of logical roles used by one Harness snapshot."""

    schema_version: AgentRegistryVersion = AGENT_REGISTRY_VERSION
    agents: list[AgentSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_complete_registry(self) -> AgentRegistryConfig:
        agent_ids = [agent.agent_id for agent in self.agents]
        if len(agent_ids) != len(set(agent_ids)):
            raise ValueError("Agent registry contains duplicate agent_id values")
        missing = set(AgentId) - set(agent_ids)
        extra = set(agent_ids) - set(AgentId)
        if missing or extra:
            missing_names = ", ".join(sorted(item.value for item in missing)) or "none"
            extra_names = ", ".join(sorted(item.value for item in extra)) or "none"
            raise ValueError(
                "Agent registry must contain MAIN and A1 through A8 exactly once; "
                f"missing={missing_names}; extra={extra_names}"
            )
        return self


class AgentRegistry:
    """Read-only lookup for Agent capabilities, schemas, prompts, and tools."""

    def __init__(self, config: AgentRegistryConfig) -> None:
        self._config = config
        self._agents = {spec.agent_id: spec for spec in config.agents}

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> AgentRegistry:
        config_path = Path(path) if path else default_agent_config_path()
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        return cls(AgentRegistryConfig.model_validate(payload))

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
        return f"agents-{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"

    def get(self, agent_id: AgentId) -> AgentSpec:
        return self._agents[agent_id]

    def all(self) -> tuple[AgentSpec, ...]:
        return tuple(self._agents[agent_id] for agent_id in AgentId)

    def tools_for(self, agent_id: AgentId) -> tuple[str, ...]:
        return tuple(self.get(agent_id).default_tool_ids)

    def validate_tool_manifests(self, manifests: Iterable[ToolManifest]) -> None:
        """Reject drift between Agent defaults and ToolManifest assignments."""

        manifest_by_id = {manifest.tool_id: manifest for manifest in manifests}
        for spec in self.all():
            for tool_id in spec.default_tool_ids:
                manifest = manifest_by_id.get(tool_id)
                if manifest is None:
                    raise ValueError(
                        f"Agent {spec.agent_id.value} references unknown tool {tool_id!r}"
                    )
                if spec.agent_id not in manifest.agents:
                    raise ValueError(
                        f"Agent {spec.agent_id.value} lists {tool_id!r}, but the tool "
                        "manifest does not assign that Agent"
                    )

        for manifest in manifests:
            for agent_id in manifest.agents:
                if manifest.tool_id not in self.get(agent_id).default_tool_ids:
                    raise ValueError(
                        f"Tool {manifest.tool_id!r} assigns {agent_id.value}, but that "
                        "Agent does not list the tool as a default"
                    )


def default_agent_config_path() -> Path:
    return Path(__file__).resolve().parent / "configs" / "agents.json"


__all__ = [
    "AGENT_REGISTRY_VERSION",
    "AgentRegistry",
    "AgentRegistryConfig",
    "AgentSpec",
    "default_agent_config_path",
]
