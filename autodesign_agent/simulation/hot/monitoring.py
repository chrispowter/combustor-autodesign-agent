"""Physical-time telemetry and conservative statistics, independent of SIMPLE iterations."""

import math
import re
from statistics import mean, variance

from pydantic import Field, model_serializer, model_validator

from .contracts import HotModel, MetricResult, Name, Nonnegative, Positive
from .injector_observation import InjectionEnvironmentFrame, InjectionMassFrame
from .spray_observation import SprayInventory
from .parcel_energy import LiquidWallTransfer
from .interval_series import INTERVAL_BASIS, INTERVAL_METRICS, interval_mean

LEGACY_SCALAR_METRIC_DEFINITION = "physical-time trapezoidal block mean; correlation-inflated 95% interval"
SCALAR_METRIC_DEFINITION = "physical-time trapezoidal block mean; correlation-inflated t-based screening bound, confidence uncalibrated"
INTERVAL_METRIC_DEFINITION = INTERVAL_BASIS + "; correlation-inflated t-based screening bound, confidence uncalibrated"


class HotSample(HotModel):
    time_s: Nonnegative
    step: int = Field(ge=0)
    delta_t_s: Positive
    courant: Nonnegative
    pressure_min_Pa: Positive
    pressure_max_Pa: Positive | None = None
    temperature_min_K: Positive
    temperature_max_K: Positive
    density_min_kg_m3: Positive
    species_min: float
    species_sum_error_max: Nonnegative
    droplets_valid: bool
    turbulence_valid: bool
    lost_parcels: int = Field(ge=0)
    ignition_power_W: Nonnegative
    reaction_heat_release_W: float = Field(description="Integrated solver source for the interval ending at time_s; not instantaneous heat release.")
    fuel_conversion_rate_kg_s: float = Field(description="Integrated solver source for the interval ending at time_s; not instantaneous consumption.")
    mass_inventory_kg: Nonnegative
    mass_net_external_cumulative_kg: float
    mass_throughput_cumulative_kg: Nonnegative
    element_inventory_kg: dict[str, Nonnegative]
    element_net_external_cumulative_kg: dict[str, float]
    element_throughput_cumulative_kg: dict[str, Nonnegative]
    energy_inventory_J: float
    energy_net_external_cumulative_J: float
    energy_throughput_cumulative_J: Nonnegative
    metrics: dict[str, float]
    spray_inventory: SprayInventory | None = None
    liquid_wall_transfer_cumulative: LiquidWallTransfer | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_sample(self, handler):
        data = handler(self)
        if self.pressure_max_Pa is None:
            data.pop("pressure_max_Pa", None)
        if self.spray_inventory is None:
            data.pop("spray_inventory", None)
        if self.liquid_wall_transfer_cumulative is None:
            data.pop("liquid_wall_transfer_cumulative", None)
        return data

    @model_validator(mode="after")
    def pressure_extrema(self):
        if self.pressure_max_Pa is not None and self.pressure_max_Pa < self.pressure_min_Pa:
            raise ValueError("PRESSURE_EXTREMA_REVERSED")
        return self


class HotTelemetry(HotModel):
    schema_version: str = "hot-telemetry-v1"
    flow_domain: str = "hot"
    candidate_id: Name
    preparation_id: Name
    energy_basis: str
    phi_dimensions: tuple[int, int, int, int, int, int, int]
    metric_units: dict[str, str]
    samples: list[HotSample] = Field(min_length=2)
    wall_seconds: Nonnegative
    scope_checks: dict[str, bool]
    saved_time_s: Nonnegative
    checkpoint_files: list[str]
    native_checkpoint_file: str | None = None
    injector_environment: list[InjectionEnvironmentFrame] = Field(default_factory=list)
    injection_mass: list[InjectionMassFrame] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def preserve_legacy_injection(self, handler):
        data = handler(self)
        if not self.injection_mass:
            data.pop("injection_mass", None)
        return data

    @model_validator(mode="after")
    def ordered(self):
        if self.schema_version != "hot-telemetry-v1" or self.flow_domain != "hot":
            raise ValueError("HOT_TELEMETRY_SCHEMA_REQUIRED")
        for a, b in zip(self.samples, self.samples[1:]):
            if a.time_s >= b.time_s or a.step >= b.step:
                raise ValueError("NONMONOTONIC_PHYSICAL_HISTORY")
            if a.mass_throughput_cumulative_kg > b.mass_throughput_cumulative_kg:
                raise ValueError("MASS_THROUGHPUT_NOT_MONOTONIC")
            if a.energy_throughput_cumulative_J > b.energy_throughput_cumulative_J:
                raise ValueError("ENERGY_THROUGHPUT_NOT_MONOTONIC")
        return self


def parse_physical_times(log: str) -> list[float]:
    """Accept decimal/exponent physical times, not integer-iteration coercion."""
    return [float(v) for v in re.findall(r"^Time\s*=\s*([+\-\d.eE]+)\s*$", log, re.M)]


def time_mean(times, values, start, end):
    """Exact trapezoidal integral of the piecewise-linear sampled signal."""
    if len(times) != len(values) or len(times) < 2 or not start < end:
        raise ValueError("INVALID_TIME_SERIES")
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("NONMONOTONIC_PHYSICAL_HISTORY")
    if start < times[0] - 1e-12 or end > times[-1] + 1e-12:
        raise ValueError("WINDOW_OUTSIDE_HISTORY")
    area = 0.0
    for t0, t1, y0, y1 in zip(times, times[1:], values, values[1:]):
        a, b = max(t0, start), min(t1, end)
        if b <= a:
            continue
        ya = y0 + (y1 - y0) * (a - t0) / (t1 - t0)
        yb = y0 + (y1 - y0) * (b - t0) / (t1 - t0)
        area += (ya + yb) * 0.5 * (b - a)
    return area / (end - start)


def block_statistics(times, values, *, start, end, block_duration, min_blocks, interval_average=False):
    n = math.floor((end - start + 1e-12) / block_duration)
    if n < min_blocks:
        raise ValueError("INSUFFICIENT_PHYSICAL_BLOCKS")
    # Use complete blocks only; publish the exact retained end.
    integrate = interval_mean if interval_average else time_mean
    means = [
        integrate(times, values, start + i * block_duration, start + (i + 1) * block_duration)
        for i in range(n)
    ]
    return summarize_blocks(means) | {"end_s": start + n * block_duration}


def block_uncertainty_components(means):
    """Expose the existing gate's terms; no independence or stationarity claim."""
    n = len(means)
    if n < 4 or not all(math.isfinite(v) for v in means):
        raise ValueError("INSUFFICIENT_OR_INVALID_BLOCK_ESTIMATES")
    average = mean(means)
    drift = abs(mean(means[: n // 2]) - mean(means[n // 2 :]))
    ss = sum((v - average) ** 2 for v in means)
    lag1 = sum((a - average) * (b - average) for a, b in zip(means, means[1:])) / ss if ss else 0
    correlation_factor = (1 + max(0, lag1)) / max(0.05, 1 - max(0, lag1))
    # Retained nominal t multipliers (df n-1). Serial correlation and the drift
    # maximum mean this screening bound has no calibrated confidence coverage.
    critical = {4: 3.183, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.307, 10: 2.263}.get(
        n, 2.263 if n < 30 else 2.05
    )
    scatter = critical * math.sqrt(variance(means) / n * correlation_factor)
    return {"mean": average, "drift": drift, "lag1": lag1,
            "sample_standard_deviation": math.sqrt(variance(means)),
            "critical_multiplier": critical, "correlation_factor": correlation_factor,
            "scatter_term": scatter, "half_drift_term": drift / 2}


def summarize_blocks(means):
    """Uncertainty of physical block estimates, including nonlinear field metrics."""
    terms = block_uncertainty_components(means)
    return {
        "mean": terms["mean"],
        "uncertainty": max(terms["half_drift_term"], terms["scatter_term"]),
        "drift": terms["drift"],
        "block_means": means,
        "lag1": terms["lag1"],
    }


def assess_statistics(telemetry, plan, *, skip_metrics=()):
    times = [s.time_s for s in telemetry.samples]
    metrics, issues = {}, []
    start, end = plan.development_end_s, min(times[-1], plan.end_time_s)
    if end - start < plan.minimum_sample_duration_s - 1e-12:
        return {}, ["INSUFFICIENT_SAMPLE_DURATION"], None
    relevant = [(a, b) for a, b in zip(times, times[1:]) if b > start and a < end]
    if any(b - a > plan.sample_interval_s * 1.5 for a, b in relevant):
        return {}, ["SAMPLING_GAP_TOO_LARGE"], None
    for name, tolerance in plan.metric_tolerances.items():
        if name in skip_metrics:
            continue
        if name == "OTDF_mean":
            issues.append("OTDF_REQUIRES_SAVED_FACE_HISTORY")
            continue
        if telemetry.metric_units.get(name) != tolerance.unit:
            issues.append(f"METRIC_UNIT_MISMATCH:{name}")
            continue
        try:
            stats = block_statistics(
                times,
                [s.metrics[name] for s in telemetry.samples],
                start=start,
                end=end,
                block_duration=plan.block_duration_s,
                min_blocks=plan.min_blocks,
                interval_average=name in INTERVAL_METRICS,
            )
        except (ValueError, KeyError) as exc:
            issues.append(f"STATISTICS_UNAVAILABLE:{name}:{exc}")
            continue
        if stats["uncertainty"] > tolerance.absolute_uncertainty:
            issues.append(f"STATISTICAL_UNCERTAINTY:{name}")
        if stats["drift"] > tolerance.absolute_drift:
            issues.append(f"STATISTICAL_DRIFT:{name}")
        metrics[name] = MetricResult(
            value=stats["mean"],
            uncertainty=stats["uncertainty"],
            unit=tolerance.unit,
            definition=INTERVAL_METRIC_DEFINITION if name in INTERVAL_METRICS else SCALAR_METRIC_DEFINITION,
            availability="available",
        )
    window_end = (
        start + math.floor((end - start + 1e-12) / plan.block_duration_s) * plan.block_duration_s
    )
    return metrics, issues, (start, window_end)
