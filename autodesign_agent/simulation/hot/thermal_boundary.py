"""Thin steady conduction layers coupled to a prescribed external coolant.

This is a local thermal resistance model, not a solid-region CHT calculation,
coolant flow solution, material allowable, or lifetime prediction.
"""

import math
from typing import Literal

from pydantic import Field, model_validator

from .contracts import HotModel, Name, Positive


class ThermalLayer(HotModel):
    material_id: Name
    thickness_m: Positive
    conductivity_W_m_K: Positive
    conductivity_temperature_range_K: tuple[Positive, Positive]
    property_evidence: Name

    @model_validator(mode="after")
    def ordered(self):
        if self.conductivity_temperature_range_K[0] >= self.conductivity_temperature_range_K[1]:
            raise ValueError("HOT_WALL_CONDUCTIVITY_RANGE_NOT_ORDERED")
        return self


class ExternalConvectionLayers(HotModel):
    schema_version: Literal["hot-external-convection-layers-v1"] = "hot-external-convection-layers-v1"
    patch: Literal["wetted_walls"] = "wetted_walls"
    coolant_temperature_K: Positive
    external_h_W_m2_K: Positive
    cooling_basis: Literal["measurement", "correlation", "design_assumption"]
    cooling_evidence: Name
    layers_gas_to_coolant: list[ThermalLayer] = Field(min_length=1, max_length=10)
    geometry_evidence: Name

    @property
    def solid_resistance_m2_K_W(self):
        return math.fsum(layer.thickness_m / layer.conductivity_W_m_K for layer in self.layers_gas_to_coolant)

    @property
    def overall_h_W_m2_K(self):
        return 1 / (1 / self.external_h_W_m2_K + self.solid_resistance_m2_K_W)


def temperature_boundary(req):
    spec = req.thermal_boundary
    if req.models.wall == "adiabatic":
        if spec is not None:
            raise ValueError("HOT_ADIABATIC_WALL_HAS_THERMAL_BOUNDARY")
        return "type zeroGradient;"
    if req.models.wall != "external_convection_layers" or spec is None:
        raise ValueError("HOT_WALL_THERMAL_BOUNDARY_REQUIRED")
    thickness = " ".join(f"{layer.thickness_m:.16g}" for layer in spec.layers_gas_to_coolant)
    conductivity = " ".join(f"{layer.conductivity_W_m_K:.16g}" for layer in spec.layers_gas_to_coolant)
    return ("type externalWallHeatFluxTemperature; mode coefficient;\n"
            f"Ta constant {spec.coolant_temperature_K:.16g}; h constant {spec.external_h_W_m2_K:.16g};\n"
            f"thicknessLayers ({thickness}); kappaLayers ({conductivity});\n"
            f"kappaMethod fluidThermo; emissivity 0; qr {'qr' if req.radiation_model else 'none'}; relaxation 1;\n"
            f"value uniform {req.operating_point.inlet_total_temperature_K:.16g};")


def thermal_report(req, records):
    """Actual native wall heat stays in the gas ledger; never add it a second time."""
    spec = req.thermal_boundary
    if req.models.wall == "adiabatic":
        return {"required": False, "scope_valid": True}
    result = {"required": True, "scope_valid": False, "engineering_release_ready": False,
              "boundary_flux_error_limit": 1e-3,
              "boundary_flux_error_definition": "abs(q_energy-q_Robin)/(1 W/m2+abs(q_energy)+abs(q_Robin))",
              "scope": "Steady local resistance layers, no in-plane/solid storage/coolant-flow solution; property ranges are not material allowables. Heat includes declared gas radiation when enabled."}
    if spec is None:
        return result | {"issues": ["HOT_WALL_THERMAL_BOUNDARY_REQUIRED"]}
    rows = [r["row"] for r in records if not r["row"]["initial"]]
    if not rows or any("wall_thermal" not in row for row in rows):
        return result | {"issues": ["HOT_NATIVE_WALL_THERMAL_EVIDENCE_MISSING"]}
    walls = [row["wall_thermal"] for row in rows]
    if any(w["face_count"] <= 0 or w["area_m2"] <= 0 for w in walls):
        return result | {"issues": ["HOT_NATIVE_WALL_THERMAL_COVERAGE_MISSING"]}
    lo, hi = min(w["T_min_K"] for w in walls), max(w["T_max_K"] for w in walls)
    if not 0 < lo <= hi:
        return result | {"issues": ["HOT_NATIVE_WALL_TEMPERATURE_INVALID"]}
    total = 1 / spec.overall_h_W_m2_K
    remaining = total
    layers, issues = [], []
    gas_lo, gas_hi = req.fuel.temperature_range_K
    if not gas_lo <= lo <= hi <= gas_hi:
        issues.append("HOT_WALL_GAS_THERMO_RANGE_EXCEEDED")
    for layer in spec.layers_gas_to_coolant:
        before = remaining
        remaining -= layer.thickness_m / layer.conductivity_W_m_K
        temperatures = [spec.coolant_temperature_K + (t - spec.coolant_temperature_K) * resistance / total
                        for t in (lo, hi) for resistance in (before, remaining)]
        lower, upper = layer.conductivity_temperature_range_K
        passed = lower <= min(temperatures) <= max(temperatures) <= upper
        layers.append({"material_id": layer.material_id, "temperature_envelope_K": [min(temperatures), max(temperatures)],
                       "conductivity_temperature_range_K": [lower, upper], "property_range_passed": passed})
        if not passed:
            issues.append("HOT_WALL_PROPERTY_RANGE_EXCEEDED:" + layer.material_id)
    mismatch = max(w["flux_error_normalized_max"] for w in walls)
    if mismatch > result["boundary_flux_error_limit"]:
        issues.append("HOT_WALL_BOUNDARY_ENERGY_FLUX_MISMATCH")
    energy = math.fsum(row["wall_thermal"]["heat_out_W"] * row["delta_t_s"] for row in rows)
    return result | {"scope_valid": not issues, "issues": issues, "specification": spec.model_dump(mode="json"),
                     "sample_count": len(rows), "wall_temperature_envelope_K": [lo, hi], "layers": layers,
                     "maximum_boundary_flux_error": mismatch, "wall_heat_out_integral_J": energy,
                     "wall_heat_out_W_range": [min(w["heat_out_W"] for w in walls), max(w["heat_out_W"] for w in walls)],
                     "heat_accounting": "Already included in gas_energy_out_W; diagnostic partition only, not an extra source/sink."}
