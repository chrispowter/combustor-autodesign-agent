"""Strict engineering inputs for A7; performance values are host-owned."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..calculation.contracts import Quantity, ColdTarget


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Variable(Contract):
    unit: str = Field(min_length=1)
    minimum: float
    maximum: float
    integer: bool = False

    @model_validator(mode="after")
    def ordered(self):
        if self.minimum >= self.maximum:
            raise ValueError("A7_VARIABLE_REQUIRES_NONZERO_ORDERED_RANGE")
        if self.integer and (not self.minimum.is_integer() or not self.maximum.is_integer()):
            raise ValueError("A7_INTEGER_BOUNDS_REQUIRED")
        return self


class Objective(Contract):
    metric: str = Field(min_length=1)
    unit: str = Field(min_length=1)
    direction: Literal["minimize", "maximize"] = "minimize"
    scale: float = Field(gt=0, description="Explicit normalization, in the metric's unit")
    weight: float = Field(default=1, gt=0)


class SearchOptions(Contract):
    strategy: Literal["coordinate_poll"] = "coordinate_poll"
    step_fraction: float = Field(default=0.1, gt=0, le=1)
    minimum_step_fraction: float = Field(default=0.0125, gt=0, le=1)
    integer_outputs: list[str] = Field(default_factory=list)
    objectives: list[Objective] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def valid(self):
        if self.minimum_step_fraction > self.step_fraction:
            raise ValueError("A7_MINIMUM_STEP_EXCEEDS_INITIAL_STEP")
        for values in (self.integer_outputs, [o.metric for o in self.objectives]):
            if len(values) != len(set(values)):
                raise ValueError("A7_DUPLICATE_SEARCH_SETTING")
        return self


class Observation(Contract):
    artifact_id: str = Field(min_length=1)
    context_id: str = Field(min_length=1)
    parameters: dict[str, Quantity] = Field(min_length=1)
    metrics: dict[str, Quantity] = Field(default_factory=dict)
    numerically_valid: bool
    reason: str = ""


class SearchRequest(Contract):
    scope: Literal["cold", "hot"] = "cold"
    context_id: str = Field(min_length=1)
    current: Observation
    variables: dict[str, Variable]
    targets: list[ColdTarget] = Field(min_length=1)
    history: list[Observation] = Field(default_factory=list)
    attempted_parameters: list[dict[str, Quantity]] = Field(default_factory=list)
    remaining_candidates: int = Field(ge=0)
    options: SearchOptions = Field(default_factory=SearchOptions)

    @model_validator(mode="after")
    def references(self):
        if self.current.context_id != self.context_id:
            raise ValueError("A7_CURRENT_CONTEXT_MISMATCH")
        if len({t.metric for t in self.targets}) != len(self.targets):
            raise ValueError("A7_DUPLICATE_TARGET")
        identities = {}
        for item in [*self.history, self.current]:
            if item.artifact_id in identities and identities[item.artifact_id] != item:
                raise ValueError("A7_CONFLICTING_OBSERVATION_ID")
            identities[item.artifact_id] = item
        if not set(self.options.integer_outputs) <= set(self.variables):
            raise ValueError("A7_UNKNOWN_INTEGER_VARIABLE")
        target_units = {t.metric: t.unit for t in self.targets}
        for objective in self.options.objectives:
            if target_units.get(objective.metric) != objective.unit:
                raise ValueError("A7_OBJECTIVE_REQUIRES_DECLARED_MEASUREMENT_AND_UNIT")
        for name, variable in self.variables.items():
            value = self.current.parameters.get(name)
            if value is None or value.unit != variable.unit:
                raise ValueError("A7_VARIABLE_UNIT_OR_REFERENCE_MISMATCH")
            if not variable.minimum <= value.value <= variable.maximum:
                raise ValueError("A7_CURRENT_PARAMETER_OUTSIDE_BOUNDS")
            if (variable.integer or name in self.options.integer_outputs) and not value.value.is_integer():
                raise ValueError("A7_INTEGER_VARIABLE_HAS_FRACTIONAL_VALUE")
        return self


class CandidateChoice(Contract):
    candidate_id: str = Field(min_length=1)
    rationale: str = Field(min_length=1, max_length=2500)
    expected_effect: str = Field(min_length=1, max_length=1500,
                                 description="A hypothesis to test, never a fabricated measured improvement")
