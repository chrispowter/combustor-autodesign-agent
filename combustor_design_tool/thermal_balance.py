"""Steady wall heat balance with explicit convection and radiation models.

This solves a declared low-order thermal circuit. It does not predict the
heat-transfer coefficients, radiative exchange factors or material life.
"""

from math import expm1
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Text = Annotated[str, Field(min_length=1)]
# NIST CODATA, rounded SI value. Temperatures below are absolute kelvin.
STEFAN_BOLTZMANN_W_M2_K4 = 5.670374419e-8


class ThermalInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class WallLayer(ThermalInput):
    material: Text
    thickness_m: Positive
    conductivity_W_m_K: Positive
    evidence: Text
    property_temperature_range_K: tuple[Positive, Positive] | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.property_temperature_range_K and (
            self.property_temperature_range_K[0] >= self.property_temperature_range_K[1]
        ):
            raise ValueError("THERMAL_PROPERTY_RANGE_REVERSED")
        return self


class GasRadiation(ThermalInput):
    """Effective flame radiation, NASA TM X-2711 Eq. 3 (PDF p. 9).

    Emissivity is a supplied measurement/model input, not a soot prediction.
    Absorptivity = min(1, emissivity * (T_gas/T_wall)**1.5).
    This empirical relation is distinct from a gray-reservoir exchange factor.
    """
    model: Literal["emissivity_absorptivity_1p5"] = "emissivity_absorptivity_1p5"
    flame_emissivity: Fraction
    wall_emissivity: Fraction
    evidence: Text


class SurfaceBoundary(ThermalInput):
    fluid_temperature_K: Positive
    convection_W_m2_K: Nonnegative
    radiation_temperature_K: Positive
    radiation_exchange_factor: Fraction
    evidence: Text
    gas_radiation: GasRadiation | None = Field(default=None,
        description="Optional gas emissivity/absorptivity relation; replaces the gray model, so radiation_exchange_factor must be zero.")

    @model_validator(mode="after")
    def single_radiation_model(self):
        if self.gas_radiation is not None and self.radiation_exchange_factor != 0:
            raise ValueError("GAS_RADIATION_REPLACES_GRAY_EXCHANGE_FACTOR")
        return self


class CoolantModel(ThermalInput):
    """Measured/declared h(m) and plug flow past an isothermal cold surface.

    The exponent and range are inputs, not universal combustor correlations.
    No wall radiation is counted as heat added to this coolant stream.
    """
    reference_flow_kg_s: Positive
    reference_h_W_m2_K: Positive
    flow_exponent: Fraction
    valid_flow_range_kg_s: tuple[Positive, Positive]
    cp_J_kg_K: Positive
    evidence: Text

    @model_validator(mode="after")
    def ordered(self):
        low, high = self.valid_flow_range_kg_s
        if not low < high or not low <= self.reference_flow_kg_s <= high:
            raise ValueError("COOLANT_MODEL_FLOW_RANGE_INVALID")
        return self


class WallBalanceInput(ThermalInput):
    schema_version: Literal["plane-wall-balance-v1"] = "plane-wall-balance-v1"
    area_m2: Positive
    layers: list[WallLayer] = Field(default_factory=list,
        description="At least one layer is required for layered_conduction. Missing layers in isothermal mode do not establish material-property validity.")
    through_thickness_model: Literal["layered_conduction", "isothermal"] = Field(default="layered_conduction",
        description="Isothermal means equal surface temperatures and zero applied through-thickness resistance; its evidence must be supplied explicitly.")
    isothermal_evidence: Text | None = Field(default=None,
        description="Required for isothermal mode; explain the source or assumption supporting the equal-temperature approximation.")
    hot: SurfaceBoundary
    cold: SurfaceBoundary
    coolant: CoolantModel | None = None
    coolant_flow_kg_s: Positive | None = None
    assumptions: list[Text] = Field(min_length=1)

    @model_validator(mode="after")
    def defined(self):
        if self.through_thickness_model == "layered_conduction" and not self.layers:
            raise ValueError("LAYERED_CONDUCTION_REQUIRES_WALL_LAYERS")
        if self.through_thickness_model == "isothermal" and not self.isothermal_evidence:
            raise ValueError("ISOTHERMAL_WALL_REQUIRES_EXPLICIT_EVIDENCE")
        if (self.coolant is None) != (self.coolant_flow_kg_s is None):
            raise ValueError("COOLANT_MODEL_AND_FLOW_MUST_BE_SUPPLIED_TOGETHER")
        if self.coolant is not None:
            if self.cold.convection_W_m2_K != 0:
                raise ValueError("COOLANT_H_MODEL_REPLACES_COLD_CONVECTION_COEFFICIENT")
            low, high = self.coolant.valid_flow_range_kg_s
            if not low <= self.coolant_flow_kg_s <= high:
                raise ValueError("COOLANT_FLOW_OUTSIDE_MODEL_RANGE")
        if not any((self.hot.convection_W_m2_K, self.hot.radiation_exchange_factor,
                    self.cold.convection_W_m2_K, self.cold.radiation_exchange_factor,
                    self.coolant is not None,
                    self.hot.gas_radiation and self.hot.gas_radiation.flame_emissivity,
                    self.cold.gas_radiation and self.cold.gas_radiation.flame_emissivity)):
            raise ValueError("THERMAL_CIRCUIT_UNDERDETERMINED")
        return self


def radiation_into_wall(boundary, wall_temperature_K):
    """Signed radiative heat flux into the wall; model choice is explicit."""
    gas = boundary.gas_radiation
    if gas is None:
        return boundary.radiation_exchange_factor * STEFAN_BOLTZMANN_W_M2_K4 * (
            boundary.radiation_temperature_K**4 - wall_temperature_K**4)
    absorptivity = min(1., gas.flame_emissivity * (
        boundary.radiation_temperature_K / wall_temperature_K)**1.5)
    return STEFAN_BOLTZMANN_W_M2_K4 * (1 + gas.wall_emissivity) / 2 * (
        gas.flame_emissivity * boundary.radiation_temperature_K**4 - absorptivity * wall_temperature_K**4)


def _root(function, low, high):
    """Monotone decreasing residual bracket, with no temperature extrapolation."""
    fl, fh = function(low), function(high)
    if fl < -1e-7 or fh > 1e-7:
        raise ValueError("THERMAL_ROOT_NOT_BRACKETED")
    if low == high:
        return low
    for _ in range(75):
        mid = (low + high) / 2
        if function(mid) > 0:
            low = mid
        else:
            high = mid
        if high - low <= 1e-10 * max(1, abs(mid)):
            break
    return (low + high) / 2


def solve_wall(inputs):
    """Return surface/interface temperatures and signed heat-flow closure.

    Positive heat flows from the named hot boundary to the named cold boundary.
    Reverse heat transfer is retained; absolute values do not conceal it.
    """
    spec = WallBalanceInput.model_validate(inputs)
    return _solve_wall_equations(spec)


def _solve_wall_equations(spec):
    """Evaluate the thermal equations for an already checked model.

    The pressure network also uses this for positive finite numerical trial
    flows, which can leave the correlation interval before convergence. Such
    trials are not qualified predictions: its final state must pass solve_wall
    with the original declared range before the network can return a result.
    """
    declared_resistance = sum(layer.thickness_m / layer.conductivity_W_m_K for layer in spec.layers)
    isothermal = spec.through_thickness_model == "isothermal"
    resistance = 0. if isothermal else declared_resistance
    h_cold = spec.cold.convection_W_m2_K
    local_h = h_cold
    capacity = None
    if spec.coolant:
        model = spec.coolant
        local_h = model.reference_h_W_m2_K * (
            spec.coolant_flow_kg_s / model.reference_flow_kg_s) ** model.flow_exponent
        capacity = spec.coolant_flow_kg_s * model.cp_J_kg_K
        h_cold = capacity / spec.area_m2 * -expm1(-local_h * spec.area_m2 / capacity)

    def hot_terms(temp):
        return (spec.hot.convection_W_m2_K * (spec.hot.fluid_temperature_K - temp),
                radiation_into_wall(spec.hot, temp))

    def cold_terms(temp):
        return (h_cold * (temp - spec.cold.fluid_temperature_K),
                -radiation_into_wall(spec.cold, temp))

    temperatures = [spec.hot.fluid_temperature_K, spec.hot.radiation_temperature_K,
                    spec.cold.fluid_temperature_K, spec.cold.radiation_temperature_K]
    low, high = min(temperatures), max(temperatures)

    def cold_surface(hot_temp):
        return _root(lambda t: (hot_temp - t) / resistance - sum(cold_terms(t)), low, high)

    if isothermal:
        hot_temp = _root(lambda t: sum(hot_terms(t)) - sum(cold_terms(t)), low, high)
        cold_temp = hot_temp
        heat_flux = sum(hot_terms(hot_temp))
    else:
        hot_temp = _root(lambda t: sum(hot_terms(t)) - (t - cold_surface(t)) / resistance, low, high)
        cold_temp = cold_surface(hot_temp)
        heat_flux = (hot_temp - cold_temp) / resistance
    hot_conv, hot_rad = hot_terms(hot_temp)
    cold_conv, cold_rad = cold_terms(cold_temp)
    interfaces = [hot_temp]
    layer_checks = []
    for layer in spec.layers:
        next_temp = hot_temp if isothermal else interfaces[-1] - heat_flux * layer.thickness_m / layer.conductivity_W_m_K
        valid_range = layer.property_temperature_range_K
        within = (min(interfaces[-1], next_temp) >= valid_range[0]
                  and max(interfaces[-1], next_temp) <= valid_range[1]) if valid_range else None
        layer_checks.append({"material": layer.material, "temperature_range_K": sorted([interfaces[-1], next_temp]),
                             "within_property_range": within, "evidence": layer.evidence})
        interfaces.append(next_temp)
    residuals = {"hot_surface": hot_conv + hot_rad - heat_flux,
                 "cold_surface": heat_flux - cold_conv - cold_rad}
    scale = max(1.0, abs(heat_flux), abs(hot_conv), abs(hot_rad), abs(cold_conv), abs(cold_rad))
    if max(map(abs, residuals.values())) / scale > 1e-6:
        raise ValueError("THERMAL_ENERGY_BALANCE_NOT_CLOSED")
    coolant_heat = cold_conv * spec.area_m2
    coolant_outlet = spec.cold.fluid_temperature_K + coolant_heat / capacity if capacity else None
    return {"schema_version": "plane-wall-balance-result-v1", "availability": "available",
            "hot_surface_temperature_K": hot_temp, "cold_surface_temperature_K": cold_temp,
            "interface_temperatures_K": interfaces, "heat_flux_W_m2": heat_flux,
            "heat_rate_W": heat_flux * spec.area_m2,
            "hot_convection_W_m2": hot_conv, "hot_radiation_W_m2": hot_rad,
            "cold_convection_W_m2": cold_conv, "cold_radiation_W_m2": cold_rad,
            "energy_residual_W_m2": residuals, "cold_local_h_W_m2_K": local_h,
            "cold_effective_h_W_m2_K": h_cold, "coolant_heat_rate_W": coolant_heat if capacity else None,
            "coolant_outlet_temperature_K": coolant_outlet, "layers": layer_checks,
            "property_ranges_satisfied": bool(layer_checks) and all(x["within_property_range"] is True for x in layer_checks),
            "through_thickness_model": spec.through_thickness_model,
            "applied_wall_resistance_m2_K_W": resistance,
            "declared_layer_resistance_m2_K_W": declared_resistance if spec.layers else None,
            "isothermal_evidence": spec.isothermal_evidence,
            "radiation_models": {side: getattr(spec, side).gas_radiation.model if getattr(spec, side).gas_radiation else "gray_reservoir"
                                 for side in ("hot", "cold")},
            "scope": "Steady one-dimensional wall with explicit layered conduction or equal surface temperatures, specified convection, and declared radiation models. Optional coolant is plug flow over an isothermal cold surface. No reacting-flow, lateral conduction, contact resistance, stress or life prediction. Equal surface temperatures do not establish that an actual wall has negligible thermal resistance.",
            "assumptions": spec.assumptions, "engineering_release_ready": False}


def cooling_requirement(inputs, maximum_hot_surface_temperature_K):
    """Minimum flow within the declared h(m) range; never silently extrapolate."""
    from math import isfinite
    spec = WallBalanceInput.model_validate(inputs)
    target = maximum_hot_surface_temperature_K
    if not isfinite(target) or target <= 0:
        raise ValueError("THERMAL_TARGET_REQUIRES_POSITIVE_KELVIN")
    if spec.coolant is None:
        return {"availability": "unavailable", "reason": "Explicit coolant h(m), cp and validity range required"}
    if target <= spec.cold.fluid_temperature_K:
        return {"availability": "unavailable", "reason": "Cooling-flow inversion requires target above coolant inlet temperature"}

    def at(flow):
        return solve_wall(spec.model_dump(mode="json") | {"coolant_flow_kg_s": flow})

    low, high = spec.coolant.valid_flow_range_kg_s
    at_low, at_high = at(low), at(high)
    common = {"availability": "available", "target_hot_surface_temperature_K": target,
              "declared_flow_range_kg_s": [low, high], "engineering_release_ready": False}
    if at_low["hot_surface_temperature_K"] <= target:
        return common | {"status": "satisfied_at_lower_range_bound", "required_flow_kg_s": low,
                         "wall": at_low, "scope": "Smaller flows were not evaluated outside the declared range"}
    if at_high["hot_surface_temperature_K"] > target:
        return common | {"status": "not_satisfied_within_range", "required_flow_kg_s": None,
                         "wall_at_maximum_flow": at_high}
    for _ in range(60):
        mid = (low + high) / 2
        if at(mid)["hot_surface_temperature_K"] > target:
            low = mid
        else:
            high = mid
        if high - low <= 1e-8 * high:
            break
    return common | {"status": "required_flow_found", "required_flow_kg_s": high,
                     "wall": at(high), "scope": "Heat-balance target within declared correlation; not material-life acceptance"}
