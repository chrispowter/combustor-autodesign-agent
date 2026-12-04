"""Saved hot face histories and physical-window evaluation; no cold field conventions."""

import math
from typing import Literal

from pydantic import Field, model_validator

from .contracts import HotModel, MetricResult, Name, Nonnegative, Positive, Vector
from .monitoring import summarize_blocks, time_mean
from .postprocess import nasa7_stagnation, surface_mean, time_mean_otdf


class NASARange(HotModel):
    low_K: Positive
    high_K: Positive
    a: tuple[float, float, float, float, float, float, float]

    @model_validator(mode="after")
    def ordered(self):
        if self.low_K >= self.high_K:
            raise ValueError("NASA_RANGE_ORDER")
        return self


class SpeciesThermo(HotModel):
    molecular_weight_kg_kmol: Positive
    ranges: list[NASARange] = Field(min_length=1)

    @model_validator(mode="after")
    def contiguous(self):
        if any(a.high_K != b.low_K for a, b in zip(self.ranges, self.ranges[1:])):
            raise ValueError("NASA_RANGES_MUST_BE_CONTIGUOUS_AND_ORDERED")
        return self


class MeasurementSurface(HotModel):
    surface_id: Name
    role: Literal["inlet", "outlet", "branch"]
    positive_direction: Literal["into_domain", "out_of_domain", "into_liner"]
    face_ids: list[int] = Field(min_length=1)
    centres_m: list[Vector] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self):
        if len(self.face_ids) != len(self.centres_m) or len(set(self.face_ids)) != len(
            self.face_ids
        ):
            raise ValueError("SURFACE_FACE_IDENTITY_INVALID")
        expected = {"inlet": "into_domain", "outlet": "out_of_domain", "branch": "into_liner"}
        if self.positive_direction != expected[self.role]:
            raise ValueError("SURFACE_FLUX_ORIENTATION_MISMATCH")
        return self


class FaceFields(HotModel):
    temperature_K: list[Positive]
    pressure_Pa: list[Positive]
    velocity_m_s: list[Vector]
    mass_fractions: list[dict[str, Nonnegative]]
    signed_mass_flux_kg_s: list[float]


class FuelInventory(HotModel):
    injected_cumulative_kg: Nonnegative
    evaporated_cumulative_kg: Nonnegative
    liquid_escape_net_cumulative_kg: float
    gas_parent_escape_net_cumulative_kg: float
    parent_consumed_cumulative_kg: float
    suspended_liquid_kg: Nonnegative
    deposited_liquid_kg: Nonnegative
    gas_parent_kg: Nonnegative
    chemical_energy_inventory_J: float | None = None
    chemical_energy_out_net_cumulative_J: float | None = None
    chemical_energy_input_cumulative_J: float | None = None
    chemical_energy_reference_id: Name | None = None


class SurfaceFrame(HotModel):
    time_s: Nonnegative
    surfaces: dict[str, FaceFields]
    fuel: FuelInventory | None = None


class HotSurfaceHistory(HotModel):
    schema_version: Literal["hot-surface-history-v1"] = "hot-surface-history-v1"
    flow_domain: Literal["hot"] = "hot"
    evidence_kind: Literal["native", "synthetic"]
    candidate_id: Name
    preparation_id: Name
    mesh_revision: Name
    thermo_source_file: Name
    phi_dimensions: tuple[int, int, int, int, int, int, int]
    species: dict[str, SpeciesThermo] = Field(min_length=1)
    surfaces: list[MeasurementSurface] = Field(min_length=2)
    frames: list[SurfaceFrame] = Field(min_length=2)

    @model_validator(mode="after")
    def consistent(self):
        if self.phi_dimensions != (1, 0, -1, 0, 0, 0, 0):
            raise ValueError("HOT_SURFACE_PHI_MUST_BE_MASS_FLUX")
        ids = {s.surface_id for s in self.surfaces}
        if len(ids) != len(self.surfaces):
            raise ValueError("DUPLICATE_MEASUREMENT_SURFACE")
        if any(sum(s.role == role for s in self.surfaces) != 1 for role in ("inlet", "outlet")):
            raise ValueError("ONE_INLET_AND_OUTLET_MEASUREMENT_REQUIRED")
        if any(b.time_s <= a.time_s for a, b in zip(self.frames, self.frames[1:])):
            raise ValueError("NONMONOTONIC_SURFACE_HISTORY")
        for frame in self.frames:
            if set(frame.surfaces) != ids:
                raise ValueError("CHANGING_MEASUREMENT_SURFACES")
            for surface in self.surfaces:
                fields = frame.surfaces[surface.surface_id]
                if any(len(v) != len(surface.face_ids) for v in fields.model_dump().values()):
                    raise ValueError("CHANGING_SURFACE_TOPOLOGY")
                for composition in fields.mass_fractions:
                    if (
                        set(composition) != set(self.species)
                        or abs(sum(composition.values()) - 1) > 1e-8
                    ):
                        raise ValueError("SURFACE_SPECIES_NOT_CLOSED_OR_NOT_IN_THERMO")
        return self


def converted_surfaces(history):
    """Use the supplied solver thermochemistry export at each face and physical time."""
    result = {
        s.surface_id: {k: [] for k in ("Tt_K", "Pt_Pa", "ht_J_kg", "mdot")}
        for s in history.surfaces
    }
    species = {name: s.model_dump(mode="json") for name, s in history.species.items()}
    for frame in history.frames:
        for name, fields in frame.surfaces.items():
            states = [
                nasa7_stagnation(t, p, u, [species[k] | {"Y": y} for k, y in composition.items()])
                for t, p, u, composition in zip(
                    fields.temperature_K,
                    fields.pressure_Pa,
                    fields.velocity_m_s,
                    fields.mass_fractions,
                )
            ]
            for key in ("Tt_K", "Pt_Pa", "ht_J_kg"):
                result[name][key].append([s[key] for s in states])
            result[name]["mdot"].append(fields.signed_mass_flux_kg_s)
    return result


def evaluate_window(history, converted, start, end):
    times = [f.time_s for f in history.frames]
    means, forward, reverse = {}, {}, {}
    for name, series in converted.items():
        n = len(series["mdot"][0])
        weights = [
            time_mean(times, [max(0, row[i]) for row in series["mdot"]], start, end)
            for i in range(n)
        ]
        forward[name] = sum(weights)
        reverse[name] = time_mean(
            times, [-sum(min(0, x) for x in row) for row in series["mdot"]], start, end
        )
        means[name] = {}
        if next(s.role for s in history.surfaces if s.surface_id == name) == "branch":
            continue
        for key in ("Tt_K", "Pt_Pa"):
            face_values = [
                time_mean(times, [row[i] for row in series[key]], start, end) for i in range(n)
            ]
            means[name][key], _ = surface_mean(face_values, weights)
        # Advected enthalpy includes instantaneous correlation with mass flux.
        advected = [
            sum(max(0, m) * h for m, h in zip(ms, hs))
            for ms, hs in zip(series["mdot"], series["ht_J_kg"])
        ]
        means[name]["ht_J_kg"] = time_mean(times, advected, start, end) / forward[name]
    inlet = next(s.surface_id for s in history.surfaces if s.role == "inlet")
    outlet = next(s.surface_id for s in history.surfaces if s.role == "outlet")
    if forward[inlet] - reverse[inlet] <= 0:
        raise ValueError("NO_NET_INLET_AIR_FLOW")
    # Use one common spatial/time definition for inlet and outlet mean total temperature.
    otdf = time_mean_otdf(
        times,
        converted[outlet]["Tt_K"],
        converted[outlet]["mdot"],
        [means[inlet]["Tt_K"]] * len(times),
        start,
        end,
    )
    values = otdf | {
        "Tt_in": means[inlet]["Tt_K"],
        "Pt_in": means[inlet]["Pt_Pa"],
        "Pt_out": means[outlet]["Pt_Pa"],
        "total_pressure_loss": (means[inlet]["Pt_Pa"] - means[outlet]["Pt_Pa"])
        / means[inlet]["Pt_Pa"],
        "ht_out": means[outlet]["ht_J_kg"],
        "outlet_forward_mass_flow": forward[outlet],
        "inlet_reverse_mass_flow": reverse[inlet],
    }
    for surface in history.surfaces:
        if surface.role == "branch":
            name = surface.surface_id
            values[f"branch.{name}.forward_kg_s"] = forward[name]
            values[f"branch.{name}.reverse_kg_s"] = reverse[name]
            values[f"branch.{name}.net_fraction"] = (forward[name] - reverse[name]) / (
                forward[inlet] - reverse[inlet]
            )
    return values


def metric_metadata(name):
    if name in {"Tt_out", "Tt_in", "max_timeMean_Tt", "timeMean_max_Tt"}:
        return (
            "K",
            "Frozen-composition NASA7 total temperature; physical time mean field, positive mean mass-flux weights; max/timeMean order is explicit in metric name",
        )
    if name in {"Pt_in", "Pt_out"}:
        return (
            "Pa",
            "Absolute frozen-composition isentropic total pressure; time mean face field weighted by mean positive mass flux",
        )
    if name == "ht_out":
        return (
            "J/kg",
            "Time integral of forward advected total enthalpy divided by forward mass throughput",
        )
    if name == "total_pressure_loss":
        return "1", "(Pt_in-Pt_out)/Pt_in using declared positive mass-flux mean total pressures"
    if name == "OTDF_mean":
        return (
            "1",
            "(max(timeMean(Tt_out))-massMean(timeMean(Tt_out)))/(massMean(timeMean(Tt_out))-massMean(timeMean(Tt_in)))",
        )
    if name.endswith("net_fraction"):
        return (
            "1",
            "Mean signed branch mass flux / mean net inlet air mass flux; reverse flow reported separately",
        )
    return "kg/s", "Physical-time mean mass flow; forward and reverse signs kept separate"


def surface_statistics(history, plan, *, candidate_id, preparation_id, mesh_revision):
    if (history.candidate_id, history.preparation_id, history.mesh_revision) != (
        candidate_id,
        preparation_id,
        mesh_revision,
    ):
        raise ValueError("HOT_SURFACE_SOURCE_MISMATCH")
    start = plan.development_end_s
    n = math.floor(
        (min(plan.end_time_s, history.frames[-1].time_s) - start + 1e-12) / plan.block_duration_s
    )
    if n < plan.min_blocks:
        raise ValueError("INSUFFICIENT_SURFACE_BLOCKS")
    end = start + n * plan.block_duration_s
    if end - start < plan.minimum_sample_duration_s - 1e-12:
        raise ValueError("INSUFFICIENT_SURFACE_DURATION")
    return surface_window_statistics(
        history, (start, end), block_duration=plan.block_duration_s, min_blocks=plan.min_blocks,
        maximum_gap=1.5 * plan.sample_interval_s, metric_tolerances=plan.metric_tolerances,
    )


def surface_window_statistics(history, window, *, block_duration, min_blocks, maximum_gap,
                              metric_tolerances):
    """Same A6 estimators on an explicit complete endpoint window, without changing a run plan."""
    start, end = window
    count = (end - start) / block_duration
    n = round(count)
    if n < min_blocks or not math.isclose(count, n, abs_tol=1e-10):
        raise ValueError("INSUFFICIENT_OR_PARTIAL_SURFACE_BLOCKS")
    if history.frames[0].time_s > start or history.frames[-1].time_s < end:
        raise ValueError("SURFACE_WINDOW_OUTSIDE_HISTORY")
    if any(
        b.time_s - a.time_s > maximum_gap * (1 + 1e-10)
        for a, b in zip(history.frames, history.frames[1:])
        if b.time_s > start and a.time_s < end
    ):
        raise ValueError("SURFACE_SAMPLING_GAP_TOO_LARGE")
    converted = converted_surfaces(history)
    values = evaluate_window(history, converted, start, end)
    blocks = [
        evaluate_window(
            history,
            converted,
            start + i * block_duration,
            start + (i + 1) * block_duration,
        )
        for i in range(n)
    ]
    metrics, diagnostics, issues = {}, {}, []
    for name, value in values.items():
        stats = summarize_blocks([b[name] for b in blocks])
        # Nonlinear estimators (notably max) need not equal their mean block estimate.
        # Retain that discrepancy in the reported uncertainty instead of hiding it.
        uncertainty = max(stats["uncertainty"], abs(value - stats["mean"]))
        unit, definition = metric_metadata(name)
        metrics[name] = MetricResult(
            value=value,
            unit=unit,
            uncertainty=uncertainty,
            definition=definition,
            availability="available",
        )
        diagnostics[name] = stats | {"full_window_estimate": value, "uncertainty": uncertainty}
        tolerance = metric_tolerances.get(name)
        if tolerance:
            if tolerance.unit != unit:
                issues.append(f"METRIC_UNIT_MISMATCH:{name}")
            if uncertainty > tolerance.absolute_uncertainty:
                issues.append(f"STATISTICAL_UNCERTAINTY:{name}")
            if stats["drift"] > tolerance.absolute_drift:
                issues.append(f"STATISTICAL_DRIFT:{name}")
    return {
        "metrics": metrics,
        "issues": issues,
        "window_s": (start, end),
        "diagnostics": diagnostics,
        "converted": converted,
    }


FUEL_METRICS = ("evaporated_fraction", "parent_fuel_consumption_fraction", "combustion_efficiency")


def fuel_metric_definition(name):
    if name not in FUEL_METRICS:
        raise ValueError("UNKNOWN_FUEL_METRIC")
    return ("1 - (net chemical energy out + chemical energy inventory change)/chemical energy in, complete gas and liquid phases on one reference"
            if name == "combustion_efficiency" else "Window cumulative " + name.removesuffix("_fraction")
            + " / injected liquid mass; inventory change retained; not combustion efficiency")


def unavailable_fuel(reason):
    return {
        name: MetricResult(
            value=None,
            unit="1",
            uncertainty=None,
            definition=name,
            availability="unavailable",
            reason=reason,
        )
        for name in FUEL_METRICS
    }


class FuelFateBalanceError(ValueError):
    """Retain the rejected window and both residuals for diagnostic reporting."""

    def __init__(self, diagnostics):
        super().__init__("FUEL_FATE_BALANCE_UNCLOSED")
        self.diagnostics = diagnostics


def fuel_window(history, start, end, tolerance):
    """Two-phase parent-fuel fate, keeping inventories and signed boundary transport."""
    if any(f.fuel is None for f in history.frames):
        return {}, {}, "Fuel inventory/cumulative transport history is incomplete"
    times = [f.time_s for f in history.frames]

    def at(t):
        if not times[0] <= t <= times[-1]:
            raise ValueError("FUEL_WINDOW_OUTSIDE_HISTORY")
        i = next(i for i, (a, b) in enumerate(zip(times, times[1:])) if a <= t <= b)
        ratio = (t - times[i]) / (times[i + 1] - times[i])
        a, b = history.frames[i].fuel.model_dump(), history.frames[i + 1].fuel.model_dump()
        return {
            key: a[key] + (b[key] - a[key]) * ratio
            if isinstance(a[key], (int, float)) and isinstance(b[key], (int, float))
            else a[key]
            for key in a
        }

    first, last = at(start), at(end)
    delta = {
        key: last[key] - first[key]
        for key in first
        if isinstance(first[key], (int, float)) and isinstance(last[key], (int, float))
    }
    injected = delta["injected_cumulative_kg"]
    if injected < 0:
        raise ValueError("FUEL_INJECTION_COUNTER_DECREASED")
    if injected <= 0:
        return {}, delta, "No fuel injected in the measurement window"
    liquid_error = (
        injected
        - delta["evaporated_cumulative_kg"]
        - delta["liquid_escape_net_cumulative_kg"]
        - delta["suspended_liquid_kg"]
        - delta["deposited_liquid_kg"]
    )
    gas_error = (
        delta["evaporated_cumulative_kg"]
        - delta["gas_parent_escape_net_cumulative_kg"]
        - delta["parent_consumed_cumulative_kg"]
        - delta["gas_parent_kg"]
    )
    if max(abs(liquid_error), abs(gas_error)) / injected > tolerance:
        raise FuelFateBalanceError(delta | {
            "window_s": [start, end], "liquid_balance_error_kg": liquid_error,
            "parent_gas_balance_error_kg": gas_error,
            "maximum_relative_balance_error": max(abs(liquid_error), abs(gas_error)) / injected,
            "relative_tolerance": tolerance,
        })
    if delta["evaporated_cumulative_kg"] < 0:
        raise ValueError("FUEL_EVAPORATION_COUNTER_DECREASED")
    values = {
        "evaporated_fraction": delta["evaporated_cumulative_kg"] / injected,
        "parent_fuel_consumption_fraction": delta["parent_consumed_cumulative_kg"] / injected,
    }
    energy_keys = {
        "chemical_energy_inventory_J",
        "chemical_energy_out_net_cumulative_J",
        "chemical_energy_input_cumulative_J",
    }
    energy_ready = (
        energy_keys <= delta.keys()
        and bool(first["chemical_energy_reference_id"])
        and all(
            f.fuel.chemical_energy_reference_id == first["chemical_energy_reference_id"]
            and all(getattr(f.fuel, key) is not None for key in energy_keys)
            for f in history.frames
        )
    )
    reason = "Complete gas/liquid chemical-energy transport and inventory on one reference are required; evaporation and parent consumption are not combustion efficiency"
    if energy_ready and delta["chemical_energy_input_cumulative_J"] > 0:
        efficiency = (
            delta["chemical_energy_input_cumulative_J"]
            - delta["chemical_energy_out_net_cumulative_J"]
            - delta["chemical_energy_inventory_J"]
        ) / delta["chemical_energy_input_cumulative_J"]
        # A finite window can consume stored chemical energy: its release/input
        # ratio may exceed one without violating conservation. Retain that ratio,
        # but do not relabel it as a bounded combustor efficiency or clip it.
        delta["chemical_energy_release_over_input"] = efficiency
        if 0 <= efficiency <= 1:
            values["combustion_efficiency"] = efficiency
            reason = ""
        else:
            reason = "Finite-window chemical release/input lies outside [0,1]; inspect storage and transport. It is not an available bounded combustion efficiency."
    return (
        values,
        delta | {"liquid_balance_error_kg": liquid_error, "parent_gas_balance_error_kg": gas_error},
        reason,
    )


def fuel_statistics(history, plan, window):
    return fuel_window_statistics(history, window, block_duration=plan.block_duration_s,
                                  mass_relative_tolerance=plan.mass_relative_tolerance,
                                  metric_tolerances=plan.metric_tolerances)


def fuel_window_statistics(history, window, *, block_duration, mass_relative_tolerance, metric_tolerances):
    start, end = window
    values, budget, reason = fuel_window(history, start, end, mass_relative_tolerance)
    metrics = unavailable_fuel(reason or "Metric not yet evaluated")
    if not values:
        return metrics, {"availability_reason": reason}, []
    for a, b in zip(history.frames, history.frames[1:]):
        if b.time_s > start and a.time_s < end:
            # Cumulative ledgers are linear between saved frames. Check the
            # complete measured interval that overlaps the window, including
            # its boundaries. Clipping it to a few floating-point ulps creates
            # cancellation-dominated mass differences and false relative errors.
            # No interval is skipped and the physical tolerance is unchanged.
            fuel_window(
                history, a.time_s, b.time_s, mass_relative_tolerance
            )
    n = int(round((end - start) / block_duration))
    blocks = [
        fuel_window(
            history,
            start + i * block_duration,
            start + (i + 1) * block_duration,
            mass_relative_tolerance,
        )[0]
        for i in range(n)
    ]
    issues, diagnostics = [], {}
    for name, value in values.items():
        if any(name not in b for b in blocks):
            metrics[name] = unavailable_fuel("Metric unavailable in at least one declared physical block; do not drop blocks or clip ratios")[name]
            continue
        stats = summarize_blocks([b[name] for b in blocks])
        uncertainty = max(stats["uncertainty"], abs(value - stats["mean"]))
        diagnostics[name] = stats | {"full_window_estimate": value, "uncertainty": uncertainty}
        definition = fuel_metric_definition(name)
        metrics[name] = MetricResult(
            value=value,
            uncertainty=uncertainty,
            unit="1",
            definition=definition,
            availability="available",
        )
        tolerance = metric_tolerances.get(name)
        if tolerance:
            if tolerance.unit != "1":
                issues.append(f"METRIC_UNIT_MISMATCH:{name}")
            if uncertainty > tolerance.absolute_uncertainty:
                issues.append(f"STATISTICAL_UNCERTAINTY:{name}")
            if stats["drift"] > tolerance.absolute_drift:
                issues.append(f"STATISTICAL_DRIFT:{name}")
    return metrics, budget | {"statistics": diagnostics}, issues
