"""Explicit native source route and measured liquid-wall energy transfer."""

from typing import Literal

from pydantic import Field

from .contracts import HotModel

NATIVE = "native_v2312"
FINITE = "finite_enthalpy_impulse"


class LiquidWallTransfer(HotModel):
    energy_out_J: float
    collisions: int = Field(ge=0, strict=True)


class ParcelEnergyStep(HotModel):
    scheme: Literal["finite_enthalpy_impulse"]
    wall_energy_out_J: float
    wall_collisions: int = Field(ge=0, strict=True)


def transfer_scheme(models):
    return getattr(models, "parcel_energy_transfer", NATIVE)


def recorded_transfer(row):
    return row.get("parcel_energy", {}).get("scheme", NATIVE)
