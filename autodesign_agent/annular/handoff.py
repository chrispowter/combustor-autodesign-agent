"""Bind every annular geometry number to a validated, executed A2 output."""

import math
from typing import Literal

from pydantic import Field, model_validator

from .._persistence import sha256_json
from ..contracts import Identifier, ImmutableContractModel
from .contracts import AnnularStudy, Digest, Name
from .preflight import inspect_study


def numeric_geometry(study):
    """Return canonical numeric leaf paths with exact SI units and integer flags."""
    result = {}

    def walk(value, path):
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, [*path, key])
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, [*path, str(index)])
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            field = path[-1]
            unit = "m" if field.endswith("_m") else "deg" if field.endswith("_deg") else "1"
            result[".".join(path)] = (unit, isinstance(value, int))

    walk(study.design.model_dump(mode="json"), ["design"])
    return result


class AnnularTarget(ImmutableContractModel):
    schema_version: Literal["annular-target-v1"] = "annular-target-v1"
    # Nominal numbers make a structurally valid blueprint. Every geometry number
    # MUST be replaced, never used as a fallback if a calculation output is absent.
    blueprint: AnnularStudy
    output_bindings: dict[str, Name] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def complete_mapping(self):
        expected = numeric_geometry(self.blueprint)
        if set(self.output_bindings) != set(expected):
            missing = sorted(set(expected) - set(self.output_bindings))
            extra = sorted(set(self.output_bindings) - set(expected))
            raise ValueError(f"ANNULAR_MAPPING_INCOMPLETE: missing={missing}, extra={extra}")
        return self

    def bindings(self):
        expected = numeric_geometry(self.blueprint)
        return {path: (name, expected[path][0]) for path, name in self.output_bindings.items()}


class AnnularHandoff(ImmutableContractModel):
    schema_version: Literal["a2-a3-annular-v1"] = "a2-a3-annular-v1"
    source_tool_call_id: Identifier
    source_sha256: Digest
    geometry_spec: AnnularStudy
    spec_sha256: Digest
    output_bindings: dict[str, Name]

    @model_validator(mode="after")
    def verify_hash(self):
        if self.spec_sha256 != sha256_json(self.geometry_spec.model_dump(mode="json")):
            raise ValueError("ANNULAR_SPEC_HASH_MISMATCH")
        return self


def build_annular_handoff(target, metrics, *, call_id, source_hash):
    target = AnnularTarget.model_validate(target.model_dump(mode="json"))
    study = target.blueprint.model_dump(mode="json")
    types = numeric_geometry(target.blueprint)
    for path, (name, unit) in target.bindings().items():
        quantity = metrics.get(name)
        if not isinstance(quantity, dict) or quantity.get("unit") != unit:
            raise ValueError(f"ANNULAR_OUTPUT_UNIT_OR_FIELD: {name} requires {unit}")
        value = quantity.get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
        ):
            raise ValueError(f"ANNULAR_OUTPUT_NOT_FINITE: {name}")
        if types[path][1]:
            if not float(value).is_integer():
                raise ValueError(f"ANNULAR_OUTPUT_NOT_INTEGER: {name}")
            value = int(value)
        parts = path.split(".")
        container = study
        for part in parts[:-1]:
            container = container[int(part)] if isinstance(container, list) else container[part]
        container[parts[-1]] = value
    spec = AnnularStudy.model_validate(study)
    preflight = inspect_study(spec)
    if preflight["status"] != "contract_valid":
        codes = [issue["code"] for issue in preflight["blockers"]]
        raise ValueError(f"ANNULAR_BASELINE_BLOCKED: {codes}")
    return AnnularHandoff(
        source_tool_call_id=call_id,
        source_sha256=source_hash,
        geometry_spec=spec,
        spec_sha256=sha256_json(spec.model_dump(mode="json")),
        output_bindings=target.output_bindings,
    )
