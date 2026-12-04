"""Host requirements and model drafts for generated calculations (v1)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from ..geometry.handoff import GeometryTarget
from ..annular.handoff import AnnularTarget


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Quantity(Contract):
    value: float
    unit: str = Field(min_length=1, max_length=40)


class OutputSpec(Contract):
    unit: str = Field(min_length=1, max_length=40)
    minimum: float
    maximum: float

    @model_validator(mode="after")
    def ordered(self):
        if self.minimum > self.maximum:
            raise ValueError("invalid output bounds")
        return self


class Balance(Contract):
    name: str
    # References are input:name or output:name. All terms have the stated unit.
    terms: dict[str, float] = Field(min_length=2)
    unit: str
    target: float = 0
    absolute_tolerance: float = Field(gt=0)


class ColdTarget(Contract):
    """An explicitly requested cold measurement and bounds, without guessed targets."""

    metric: str = Field(min_length=1, max_length=100,
                        description="Requested measurement on the computational domain; sector flow rates require explicit conversion of full-annulus targets. Static pressure is not total-pressure loss. Unsupported metrics remain unmeasured.")
    unit: str = Field(min_length=1, max_length=40)
    minimum: float | None = None
    maximum: float | None = None

    @model_validator(mode="after")
    def bounds(self):
        if self.minimum is None and self.maximum is None:
            raise ValueError("cold target needs at least one bound")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("invalid cold target bounds")
        return self


class ColdEvaluation(Contract):
    """Optional criteria at a named cold operating point; only listed outputs may be revised."""

    operating_point: Literal["cold_standard", "cold_low_re", "tay75_cold_400K"]
    targets: list[ColdTarget] = Field(min_length=1, max_length=20)
    adjustable_outputs: list[str] = Field(default_factory=list, max_length=30)
    max_revisions: int = Field(default=1, ge=0, le=3)

    @model_validator(mode="after")
    def unique_names(self):
        for names in ([t.metric for t in self.targets], self.adjustable_outputs):
            if len(names) != len(set(names)):
                raise ValueError("duplicate cold target or adjustable output")
        return self


class DesignRequirements(Contract):
    schema_version: Literal["calculation-v1"] = "calculation-v1"
    objective: str = Field(min_length=1, max_length=2000)
    fuel: str = Field(min_length=1)
    configuration: str = Field(min_length=1)
    operating_condition: str = Field(min_length=1)
    assumptions: list[str] = Field(default_factory=list, max_length=30)
    inputs: dict[str, Quantity] = Field(min_length=1, max_length=100)
    outputs: dict[str, OutputSpec] = Field(min_length=1, max_length=100)
    balances: list[Balance] = Field(default_factory=list, max_length=30)
    geometry_target: GeometryTarget | None = None
    annular_target: AnnularTarget | None = None
    cold_evaluation: ColdEvaluation | None = None

    @model_validator(mode="after")
    def references(self):
        if self.cold_evaluation and not set(self.cold_evaluation.adjustable_outputs) <= set(self.outputs):
            raise ValueError("cold adjustable outputs must exist in calculation outputs")
        if self.geometry_target is not None and self.annular_target is not None:
            raise ValueError("choose exactly one geometry target type")
        if self.annular_target is not None:
            for name, unit in self.annular_target.bindings().values():
                if name not in self.outputs or self.outputs[name].unit != unit:
                    raise ValueError(f"annular target requires output {name} in {unit}")
        if self.geometry_target is not None:
            rows = self.geometry_target.hole_rows
            if len({row.row_id for row in rows}) != len(rows):
                raise ValueError("geometry row IDs must be unique")
            for name, unit in self.geometry_target.bindings().values():
                if name not in self.outputs or self.outputs[name].unit != unit:
                    raise ValueError(f"geometry target requires output {name} in {unit}")
        for name in [*self.inputs, *self.outputs]:
            if not name.isidentifier() or name.startswith("_"):
                raise ValueError("quantity names must be public identifiers")
        for balance in self.balances:
            if not any(v != 0 for v in balance.terms.values()):
                raise ValueError("empty balance")
            for ref in balance.terms:
                group, _, name = ref.partition(":")
                catalog = {"input": self.inputs, "output": self.outputs}.get(group, {})
                if name not in catalog or catalog[name].unit != balance.unit:
                    raise ValueError("balance references must exist and have identical units")
        return self


class QueryPlan(Contract):
    queries: list[str] = Field(min_length=1, max_length=3)


class Formula(Contract):
    expression: str = Field(min_length=1)
    applicability: str = Field(min_length=1)
    reference_ids: list[str] = Field(min_length=1)


class GeneratedScript(Contract):
    method: str = Field(min_length=1)
    assumptions: list[str]
    # Permit one cited formula per supported output in a geometry handoff.
    formulas: list[Formula] = Field(min_length=1, max_length=100)
    source: str = Field(min_length=1, max_length=40000)


class ScriptResponse(GeneratedScript):
    """Wire schema only: preserve JSON escapes in the deployed grammar backend.

    Source length remains enforced by GeneratedScript before archival/execution.
    The deployed endpoint lost newlines with minLength/maxLength on this field.
    """

    source: str


def validate_outputs(requirements, raw):
    """Independent host checks; generated code cannot supply or edit checks."""
    if not isinstance(raw, dict) or set(raw) != set(requirements.outputs):
        raise ValueError("OUTPUT_FIELDS_MISMATCH")
    values = {name: Quantity.model_validate(value) for name, value in raw.items()}
    checks = []
    for name, spec in requirements.outputs.items():
        value = values[name]
        checks.append(
            {
                "name": name,
                "passed": value.unit == spec.unit and spec.minimum <= value.value <= spec.maximum,
            }
        )
    for balance in requirements.balances:
        total = 0.0
        for ref, coefficient in balance.terms.items():
            group, name = ref.split(":", 1)
            total += coefficient * (requirements.inputs if group == "input" else values)[name].value
        checks.append(
            {
                "name": balance.name,
                "passed": abs(total - balance.target) <= balance.absolute_tolerance,
                "residual": total - balance.target,
            }
        )
    return checks
