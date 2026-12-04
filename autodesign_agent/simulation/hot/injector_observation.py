"""Native injection-cell observations; absent legacy data stay unavailable."""

from typing import Literal

from pydantic import Field

from .contracts import HotModel, Name, Nonnegative, Positive, Vector


class InjectionEnvironment(HotModel):
    pressure_Pa: Positive
    temperature_K: Positive
    position_m: Vector
    cell_centre_m: Vector
    sampling: Literal["containing_cell_value_at_injection_position"]


class InjectionEnvironmentFrame(HotModel):
    time_s: Nonnegative
    cloud_active: bool
    injectors: dict[Name, InjectionEnvironment] = Field(min_length=1)


class InjectionMassFrame(HotModel):
    time_s: Nonnegative
    cumulative_mass_kg: dict[Name, Nonnegative] = Field(min_length=1)


def collect_injection_mass(req, records):
    """Use global native bin counters once, never multiply them by MPI ranks."""
    expected = {
        f"{i.injector_id}_bin{j}": i.injector_id
        for i in req.injectors
        for j, fraction in enumerate(i.distribution.fractions)
        if fraction > 0
    }
    result = []
    for record in records:
        row = record["row"]
        if set(row["injection"]) != set(expected):
            raise ValueError("HOT_INJECTION_MASS_BIN_COVERAGE_INCOMPLETE")
        masses = dict.fromkeys(expected.values(), 0.0)
        for name, key in expected.items():
            masses[key] += row["injection"][name]["global_mass_kg"]
        result.append(InjectionMassFrame(time_s=row["time_s"], cumulative_mass_kg=masses))
    return result


def collect_injector_environment(req, records):
    # Zero-fraction bins are omitted by the native injection dictionary. The
    # same rule applies to number and mass fractions; no geometry rebuild here.
    expected = {
        f"{i.injector_id}_bin{j}": i.injector_id
        for i in req.injectors
        for j, fraction in enumerate(i.distribution.fractions)
        if fraction > 0
    }
    frames = []
    for record in records:
        row = record["row"]
        raw = row["injection"]
        if not any("environment" in v for v in raw.values()):
            continue  # Legacy evidence, never fill from the declared inlet.
        if set(raw) != set(expected) or any("environment" not in v for v in raw.values()):
            raise ValueError("HOT_INJECTOR_ENVIRONMENT_BIN_COVERAGE_INCOMPLETE")
        injectors = {}
        for name, key in expected.items():
            observation = InjectionEnvironment.model_validate(raw[name]["environment"])
            if key in injectors and injectors[key] != observation:
                raise ValueError("HOT_INJECTOR_ENVIRONMENT_BINS_DISAGREE")
            injectors[key] = observation
        frames.append(
            InjectionEnvironmentFrame(
                time_s=row["time_s"], cloud_active=row["cloud_active"], injectors=injectors
            )
        )
    return frames
