"""Parcel-weighted volume observations, separate from physical energy acceptance."""

import math
from typing import Literal

from pydantic import Field, model_serializer, model_validator

from .contracts import HotModel, Name, Nonnegative, Positive, Vector


class LiquidVolumePeak(HotModel):
    global_cell_id: int = Field(ge=0)
    centre_m: Vector
    cell_volume_m3: Positive
    liquid_volume_m3: Positive

    @property
    def fraction(self):
        return self.liquid_volume_m3 / self.cell_volume_m3


class SprayInventory(HotModel):
    basis: Literal["parcel_weighted_volume_over_full_cell_v1"] = "parcel_weighted_volume_over_full_cell_v1"
    gas_control_volume_m3: Positive
    liquid_volume_m3: Nonnegative
    liquid_kinetic_J: Nonnegative
    liquid_pV_J: Nonnegative
    maximum_cell_fraction: Nonnegative
    maximum_cell: LiquidVolumePeak | None = None

    @model_serializer(mode="wrap")
    def omit_empty_peak(self, handler):
        data = handler(self)
        if self.maximum_cell is None:
            data.pop("maximum_cell", None)
        return data

    @model_validator(mode="after")
    def consistent(self):
        if self.liquid_volume_m3 == 0:
            if self.maximum_cell is not None or any((self.maximum_cell_fraction, self.liquid_kinetic_J, self.liquid_pV_J)):
                raise ValueError("EMPTY_SPRAY_INVENTORY_HAS_NONZERO_OBSERVATIONS")
        elif self.maximum_cell is None:
            raise ValueError("NONEMPTY_SPRAY_REQUIRES_PEAK_CELL")
        else:
            peak = self.maximum_cell
            if not math.isclose(self.maximum_cell_fraction, peak.fraction, rel_tol=1e-12, abs_tol=0):
                raise ValueError("SPRAY_PEAK_VOLUME_RATIO_DIFFERS")
            if (peak.cell_volume_m3 > self.gas_control_volume_m3*(1+1e-12)
                    or peak.liquid_volume_m3 > self.liquid_volume_m3*(1+1e-12)
                    or self.liquid_volume_m3/self.gas_control_volume_m3 > self.maximum_cell_fraction*(1+1e-12)):
                raise ValueError("SPRAY_VOLUME_AGGREGATION_INCONSISTENT")
        # Values above one are retained as observations of an unsuitable parcel
        # representation, never clipped or rejected before capability reporting.
        return self


class DiluteSprayEnvelope(HotModel):
    maximum_local_liquid_volume_fraction: float = Field(gt=0, lt=1)
    basis: Literal["parcel_weighted_volume_over_full_cell_v1"] = "parcel_weighted_volume_over_full_cell_v1"
    applicability_evidence: list[Name] = Field(min_length=1)


def aggregate_spray_inventory(observations):
    values = [SprayInventory.model_validate(o) for o in observations]
    peaks = [o.maximum_cell for o in values if o.maximum_cell is not None]
    peak = max(peaks, key=lambda p: (p.fraction, -p.global_cell_id)) if peaks else None
    return SprayInventory(
        **{key: math.fsum(getattr(v, key) for v in values) for key in
           ("gas_control_volume_m3", "liquid_volume_m3", "liquid_kinetic_J", "liquid_pV_J")},
        maximum_cell_fraction=peak.fraction if peak else 0,
        maximum_cell=peak,
    )


def spray_scope_report(samples=None, envelope=None):
    """Check an explicitly supplied limit; no universal dilution cutoff is inferred."""
    samples = list(samples) if samples is not None else None
    observed = [s for s in samples or [] if s.spray_inventory is not None]
    missing = [s.time_s for s in samples or [] if s.spray_inventory is None]
    peak = max(observed, key=lambda s: s.spray_inventory.maximum_cell_fraction) if observed else None
    data = None
    if peak:
        inventory = peak.spray_inventory
        data = dict(
            sample_count=len(observed), expected_sample_count=len(samples), missing_times_s=missing,
            time_range_s=[observed[0].time_s, observed[-1].time_s],
            maximum_local_liquid_volume_fraction=inventory.maximum_cell_fraction,
            maximum_time_s=peak.time_s,
            maximum_cell=inventory.maximum_cell.model_dump(mode="json") if inventory.maximum_cell else None,
            maximum_domain_average_liquid_volume_fraction=max(
                s.spray_inventory.liquid_volume_m3/s.spray_inventory.gas_control_volume_m3 for s in observed),
            maximum_liquid_pV_J=max(s.spray_inventory.liquid_pV_J for s in observed),
        )
    complete = bool(samples) and len(observed) == len(samples)
    if envelope is None:
        status, reason = "unknown", "DILUTE_SPRAY_ENVELOPE_NOT_DECLARED"
    elif samples is None:
        status, reason = "not_observed", "SPRAY_VOLUME_RUNTIME_OBSERVATION_REQUIRED"
    elif data and data["maximum_local_liquid_volume_fraction"] > envelope.maximum_local_liquid_volume_fraction:
        status, reason = "outside", "LOCAL_LIQUID_VOLUME_FRACTION_OUTSIDE_DECLARED_ENVELOPE"
    elif not complete:
        status, reason = "unknown", "SPRAY_VOLUME_HISTORY_INCOMPLETE"
    else:
        status, reason = "within_declared_envelope", None
    return dict(
        status=status, reason=reason, observed=data,
        declared_envelope=envelope.model_dump(mode="json") if envelope else None,
        runtime_scope_checked=envelope is not None and complete,
        liquid_volume_displacement_in_gas_equations=False,
        physical_energy_inventory="gas_internal_with_formation + gas_K + liquid_H - liquid_pV + liquid_K",
        diagnostic_model_inventory="gas_internal_with_formation + gas_K + liquid_H + liquid_K",
        diagnostic_model_used_for_acceptance=False,
        scope="Computed parcel-volume representation, not a measured liquid volume fraction. Within a supplied envelope is not independent physical validation or A6 acceptance.",
    )
