"""Versioned A2 -> A3 contract; numeric values come only from executed outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..contracts import Identifier, ImmutableContractModel
from .contracts import GeometrySpec, spec_sha256


class HoleRowBindings(ImmutableContractModel):
    row_id: Identifier
    kind: Literal["primary", "dilution", "cooling"]
    axial_position: Identifier
    hole_diameter: Identifier
    count: Identifier
    phase: Identifier


class GeometryTarget(ImmutableContractModel):
    """Output names, not numbers: A2 must calculate every referenced quantity."""

    schema_version: Literal["geometry-target-v1"] = "geometry-target-v1"
    template: Literal["cylindrical_liner"]
    length: Identifier
    inner_diameter: Identifier
    wall_thickness: Identifier
    hole_rows: list[HoleRowBindings] = Field(default_factory=list, max_length=16)

    def bindings(self) -> dict[str, tuple[str, str]]:
        result = {
            "length_mm": (self.length, "mm"),
            "inner_diameter_mm": (self.inner_diameter, "mm"),
            "wall_thickness_mm": (self.wall_thickness, "mm"),
        }
        for index, row in enumerate(self.hole_rows):
            for field, output, unit in (
                ("axial_position_mm", row.axial_position, "mm"),
                ("hole_diameter_mm", row.hole_diameter, "mm"),
                ("count", row.count, "1"),
                ("phase_deg", row.phase, "deg"),
            ):
                result[f"hole_rows.{index}.{field}"] = (output, unit)
        return result


class GeometryHandoff(ImmutableContractModel):
    schema_version: Literal["a2-a3-geometry-v1"] = "a2-a3-geometry-v1"
    source_tool_call_id: Identifier
    source_sha256: Identifier
    geometry_spec: GeometrySpec
    spec_sha256: Identifier
    output_bindings: dict[str, str]


def build_handoff(target: GeometryTarget, metrics: dict, *, call_id: str, source_hash: str):
    values = {}
    for path, (name, unit) in target.bindings().items():
        quantity = metrics.get(name)
        if not isinstance(quantity, dict) or quantity.get("unit") != unit:
            raise ValueError(f"GEOMETRY_OUTPUT_UNIT_OR_FIELD: {name} requires {unit}")
        value = quantity.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"GEOMETRY_OUTPUT_NOT_NUMERIC: {name}")
        if path.endswith(".count"):
            if not float(value).is_integer():
                raise ValueError(f"GEOMETRY_HOLE_COUNT_NOT_INTEGER: {name}")
            value = int(value)
        values[path] = value
    rows = []
    for index, row in enumerate(target.hole_rows):
        prefix = f"hole_rows.{index}."
        rows.append(
            {"row_id": row.row_id, "kind": row.kind}
            | {
                path.removeprefix(prefix): value
                for path, value in values.items()
                if path.startswith(prefix)
            }
        )
    spec = GeometrySpec.model_validate(
        {
            "template": target.template,
            "units": "mm",
            "source_description": f"A2 executed tool {call_id}; source SHA-256 {source_hash}",
            "hole_rows": rows,
            **{key: value for key, value in values.items() if not key.startswith("hole_rows.")},
        }
    )
    return GeometryHandoff(
        source_tool_call_id=call_id,
        source_sha256=source_hash,
        geometry_spec=spec,
        spec_sha256=spec_sha256(spec),
        output_bindings={path: name for path, (name, _) in target.bindings().items()},
    )
