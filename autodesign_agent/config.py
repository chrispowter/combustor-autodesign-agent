"""Validated, versioned configuration for the OpenAI-compatible model services."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, JsonValue, model_validator

from .contracts import Identifier, ImmutableContractModel


MODEL_CONFIG_VERSION = "0.1"
ModelConfigVersion = Literal["0.1"]


class RetryConfig(ImmutableContractModel):
    """Finite retry policy for transient transport and server failures."""

    max_attempts: int = Field(default=2, ge=1, le=3)
    initial_backoff_seconds: float = Field(default=0.5, ge=0, le=10)
    max_backoff_seconds: float = Field(default=2.0, ge=0, le=30)

    @model_validator(mode="after")
    def validate_backoff(self) -> RetryConfig:
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise ValueError("max_backoff_seconds must not be smaller than initial_backoff_seconds")
        return self


class SamplingConfig(ImmutableContractModel):
    """Default generation settings shared by all logical prompt roles."""

    temperature: float | None = Field(default=0.0, ge=0, le=2)
    top_p: float | None = Field(default=1.0, gt=0, le=1)
    max_tokens: int = Field(default=2048, ge=1, le=8192)
    seed: int | None = None
    enable_thinking: bool = False

    def request_parameters(self) -> dict[str, JsonValue]:
        parameters: dict[str, JsonValue] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        parameters = {key: value for key, value in parameters.items() if value is not None}
        if self.seed is not None:
            parameters["seed"] = self.seed
        return parameters


class ModelServiceConfig(ImmutableContractModel):
    """Frozen interface contract for the configurable inference-only service."""

    schema_version: ModelConfigVersion = MODEL_CONFIG_VERSION
    provider: Literal["openai_compatible"] = "openai_compatible"
    deployment_role: Literal["llm_service_only"] = "llm_service_only"
    endpoint_scope: Literal["ssh_tunnel_loopback", "https_api"] = "ssh_tunnel_loopback"
    base_url: str
    health_url: str | None = None
    model_id: Identifier
    checkpoint_id: Identifier | None = None
    quantization: Identifier | None = None
    kv_cache_dtype: Identifier | None = None
    context_length: int = Field(ge=1)
    max_concurrency: int = Field(default=1, ge=1, le=1)
    api_key_env: Identifier | None = None
    block_external_knowledge_egress: bool = False
    timeout_seconds: float = Field(default=180.0, gt=0, le=1800)
    structured_output: Literal["json_schema", "json_object"] = "json_schema"
    thinking_parameter: Literal["none", "chat_template_kwargs", "thinking"] = "none"
    token_limit_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    extra_body: dict[str, JsonValue] = Field(default_factory=dict)
    retry: RetryConfig = Field(default_factory=RetryConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)

    @model_validator(mode="after")
    def validate_endpoints(self) -> ModelServiceConfig:
        base = _validated_url(self.base_url, "base_url")
        if self.endpoint_scope == "ssh_tunnel_loopback":
            _validated_loopback_url(self.base_url, "base_url")
        elif base.scheme != "https" or not self.api_key_env:
            raise ValueError("external API requires HTTPS and api_key_env")
        if self.health_url is not None:
            health = _validated_url(self.health_url, "health_url")
            if (base.scheme, base.netloc) != (health.scheme, health.netloc):
                raise ValueError("base_url and health_url must use the same endpoint")
        reserved = {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "response_format",
            "stream",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "seed",
            "thinking",
            "chat_template_kwargs",
            "api_key",
            "authorization",
            "headers",
        }
        if reserved.intersection(key.lower() for key in self.extra_body):
            raise ValueError("extra_body cannot override protected request fields or credentials")
        return self

    @property
    def models_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/models"

    @property
    def chat_completions_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    @property
    def snapshot_id(self) -> str:
        payload: dict[str, JsonValue] = self.model_dump(mode="json")
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"model-{digest}"

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> ModelServiceConfig:
        selected = path or os.environ.get("AUTODESIGN_MODEL_CONFIG")
        config_path = Path(selected) if selected else default_model_config_path()
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        return cls.model_validate(payload)


def _validated_url(value: str, field_name: str):
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{field_name} must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f"{field_name} must not contain credentials, query, or fragment")

    return parsed


def _validated_loopback_url(value: str, field_name: str):
    parsed = _validated_url(value, field_name)
    hostname = parsed.hostname
    is_loopback = hostname == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            is_loopback = False
    if not is_loopback:
        raise ValueError(f"{field_name} must use a loopback host through the SSH tunnel")
    return parsed


def default_model_config_path() -> Path:
    return Path(__file__).resolve().parent / "configs" / "model.json"


__all__ = [
    "MODEL_CONFIG_VERSION",
    "ModelServiceConfig",
    "RetryConfig",
    "SamplingConfig",
    "default_model_config_path",
]
