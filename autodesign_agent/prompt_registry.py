"""Versioned prompt manifest, content verification, and stable snapshots."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .contracts import AgentId, Identifier, ImmutableContractModel


PROMPT_MANIFEST_VERSION = "0.1"
PromptManifestVersion = Literal["0.1"]
PromptOwner = AgentId | Literal["SHARED"]
PromptPurpose = Literal[
    "shared_rules",
    "interpret_input",
    "route_task",
    "review_artifact",
    "plan_task",
    "preliminary_design",
    "parameterized_geometry",
]


class PromptDriftError(ValueError):
    """A prompt file or aggregate snapshot differs from its declaration."""


class PromptSpec(ImmutableContractModel):
    """One immutable prompt document declared in the first prompt set."""

    prompt_id: Identifier
    prompt_version: Identifier
    owner: PromptOwner
    purpose: PromptPurpose
    path: Identifier
    output_schema: Identifier | None = None
    content_sha256: Identifier

    @model_validator(mode="after")
    def validate_role_contract(self) -> PromptSpec:
        if self.owner == "SHARED":
            if self.purpose != "shared_rules" or self.output_schema is not None:
                raise ValueError("SHARED prompt must contain rules and no output schema")
        elif self.output_schema is None:
            raise ValueError("role prompts must declare an output schema")
        if not self.path.startswith("prompts/") or not self.path.endswith(".md"):
            raise ValueError("prompt path must be a prompts/*.md package-relative path")
        prompt_path = Path(self.path)
        if prompt_path.is_absolute() or ".." in prompt_path.parts:
            raise ValueError("prompt path must not be absolute or contain parent traversal")
        if self.output_schema is not None:
            schema_path = Path(self.output_schema)
            if (
                not self.output_schema.startswith("schemas/")
                or not self.output_schema.endswith(".schema.json")
                or schema_path.is_absolute()
                or ".." in schema_path.parts
            ):
                raise ValueError("output_schema must be a schemas/*.schema.json path")
        if len(self.content_sha256) != 71 or not self.content_sha256.startswith("sha256:"):
            raise ValueError("content_sha256 must be sha256 followed by 64 lowercase hex digits")
        digest = self.content_sha256.removeprefix("sha256:")
        if any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("content_sha256 must use lowercase hexadecimal")
        return self


class PromptManifest(ImmutableContractModel):
    """Complete first-round prompt set and its aggregate snapshot."""

    schema_version: PromptManifestVersion = PROMPT_MANIFEST_VERSION
    snapshot_id: Identifier
    prompts: list[PromptSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_prompts(self) -> PromptManifest:
        for field_name in ("prompt_id", "path"):
            values = [getattr(prompt, field_name) for prompt in self.prompts]
            if len(values) != len(set(values)):
                raise ValueError(f"prompt manifest contains duplicate {field_name}")
        return self


class PromptRegistry:
    """Read-only prompt lookup that rejects undeclared content drift."""

    def __init__(self, manifest: PromptManifest, package_root: Path) -> None:
        self._manifest = manifest
        self._package_root = package_root.resolve()
        self._prompts = {prompt.prompt_id: prompt for prompt in manifest.prompts}
        self._contents: dict[str, str] = {}
        self._verify()

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> PromptRegistry:
        manifest_path = Path(path) if path else default_prompt_manifest_path()
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = PromptManifest.model_validate(payload)
        return cls(manifest, manifest_path.resolve().parent.parent)

    @property
    def schema_version(self) -> str:
        return self._manifest.schema_version

    @property
    def snapshot_id(self) -> str:
        return self._manifest.snapshot_id

    def get(self, prompt_id: str) -> PromptSpec:
        return self._prompts[prompt_id]

    def read(self, prompt_id: str) -> str:
        return self._contents[prompt_id]

    def all(self) -> tuple[PromptSpec, ...]:
        return tuple(self._manifest.prompts)

    def _verify(self) -> None:
        expected_snapshot = prompt_manifest_snapshot_id(self._manifest.prompts)
        if self._manifest.snapshot_id != expected_snapshot:
            raise PromptDriftError(
                "prompt manifest snapshot mismatch: "
                f"declared={self._manifest.snapshot_id}, actual={expected_snapshot}"
            )

        for prompt in self._manifest.prompts:
            path = (self._package_root / prompt.path).resolve()
            if not path.is_relative_to(self._package_root):
                raise PromptDriftError(f"prompt path escapes package root: {prompt.path}")
            if not path.is_file():
                raise PromptDriftError(f"prompt file is missing: {prompt.path}")
            content = _normalized_prompt_text(path.read_text(encoding="utf-8"))
            actual_hash = prompt_content_hash(content)
            if actual_hash != prompt.content_sha256:
                raise PromptDriftError(
                    f"prompt content drift for {prompt.prompt_id}: "
                    f"declared={prompt.content_sha256}, actual={actual_hash}"
                )
            self._contents[prompt.prompt_id] = content
            if prompt.output_schema is not None:
                schema_path = (self._package_root / prompt.output_schema).resolve()
                if not schema_path.is_relative_to(self._package_root) or not schema_path.is_file():
                    raise PromptDriftError(
                        f"prompt output schema is missing: {prompt.output_schema}"
                    )


def prompt_content_hash(content: str) -> str:
    normalized = _normalized_prompt_text(content)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def prompt_manifest_snapshot_id(prompts: list[PromptSpec]) -> str:
    payload = [
        prompt.model_dump(mode="json")
        for prompt in sorted(prompts, key=lambda item: item.prompt_id)
    ]
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"prompts-{digest}"


def _normalized_prompt_text(content: str) -> str:
    return content.replace("\r\n", "\n").replace("\r", "\n")


def default_prompt_manifest_path() -> Path:
    return Path(__file__).resolve().parent / "prompts" / "manifest.json"


__all__ = [
    "PROMPT_MANIFEST_VERSION",
    "PromptDriftError",
    "PromptManifest",
    "PromptRegistry",
    "PromptSpec",
    "default_prompt_manifest_path",
    "prompt_content_hash",
    "prompt_manifest_snapshot_id",
]
