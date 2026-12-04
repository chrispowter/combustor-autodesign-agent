"""Explicit inputs and bounded feature plan for the first A3 CAD template."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from ..contracts import Identifier, ImmutableContractModel, Text


class HoleRow(ImmutableContractModel):
    row_id: Identifier
    kind: Literal["primary", "dilution", "cooling"]
    axial_position_mm: float = Field(gt=0, allow_inf_nan=False)
    hole_diameter_mm: float = Field(gt=0, allow_inf_nan=False)
    count: int = Field(ge=1, le=128)
    phase_deg: float = Field(default=0, ge=0, lt=360, allow_inf_nan=False)


class GeometrySpec(ImmutableContractModel):
    """All dimensions are explicit millimetres; no A2 air split is converted to size."""

    template: Literal["cylindrical_liner"]
    units: Literal["mm"]
    length_mm: float = Field(gt=0, allow_inf_nan=False)
    inner_diameter_mm: float = Field(gt=0, allow_inf_nan=False)
    wall_thickness_mm: float = Field(gt=0, allow_inf_nan=False)
    hole_rows: list[HoleRow] = Field(default_factory=list, max_length=16)
    source_description: Text

    @model_validator(mode="after")
    def validate_geometry(self) -> GeometrySpec:
        if self.wall_thickness_mm >= self.inner_diameter_mm / 2:
            raise ValueError("wall thickness is implausible relative to inner radius")
        if len({row.row_id for row in self.hole_rows}) != len(self.hole_rows):
            raise ValueError("hole row IDs must be unique")
        if sum(row.count for row in self.hole_rows) > 256:
            raise ValueError("first A3 template supports at most 256 holes")
        outer_radius = self.inner_diameter_mm / 2 + self.wall_thickness_mm
        holes: list[tuple[float, float, float, str]] = []
        for row in self.hole_rows:
            edge = row.hole_diameter_mm / 2
            if not edge < row.axial_position_mm < self.length_mm - edge:
                raise ValueError(f"row {row.row_id} intersects a liner end")
            if row.hole_diameter_mm >= self.inner_diameter_mm:
                raise ValueError(f"row {row.row_id} hole is too large for the liner")
            for index in range(row.count):
                angle = math.radians(row.phase_deg + index * 360 / row.count)
                holes.append((row.axial_position_mm, angle, row.hole_diameter_mm, row.row_id))
        for index, (z1, a1, d1, row1) in enumerate(holes):
            for z2, a2, d2, row2 in holes[index + 1 :]:
                chord = 2 * outer_radius * abs(math.sin((a1 - a2) / 2))
                if math.hypot(z1 - z2, chord) <= (d1 + d2) / 2:
                    raise ValueError(f"holes from {row1} and {row2} overlap")
        return self


class GeometryPlan(ImmutableContractModel):
    """Model-authored feature order, constrained to the exact approved spec."""

    template: Literal["cylindrical_liner"]
    spec_sha256: Identifier
    row_order: list[Identifier]
    construction_note: Text


class GeometryToolRequest(ImmutableContractModel):
    spec: GeometrySpec
    plan: GeometryPlan


def spec_sha256(spec: GeometrySpec) -> str:
    payload = json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_plan(spec: GeometrySpec, plan: GeometryPlan) -> None:
    if plan.template != spec.template or plan.spec_sha256 != spec_sha256(spec):
        raise ValueError("A3 plan changed or mismatched the geometry spec")
    row_ids = [row.row_id for row in spec.hole_rows]
    if len(plan.row_order) != len(row_ids) or set(plan.row_order) != set(row_ids):
        raise ValueError("A3 plan must include each hole row exactly once")


def export_geometry_plan_schema(output_dir: str | Path) -> Path:
    path = Path(output_dir) / "geometry_plan_draft.schema.json"
    schema = GeometryPlan.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def export_geometry_tool_schema(output_dir: str | Path) -> Path:
    path = Path(output_dir) / "geometry_tool_request.schema.json"
    schema = GeometryToolRequest.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    path.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
