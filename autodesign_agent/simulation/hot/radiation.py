"""Declared grey P1 gas radiation; no spectral/soot or experimental qualification."""

import math
from typing import Literal

from pydantic import Field, model_validator

from .contracts import HotModel, Name, Positive


class GreyP1(HotModel):
    schema_version: Literal["hot-grey-p1-v1"] = "hot-grey-p1-v1"
    absorption_m_inv: Positive
    temperature_range_K: tuple[Positive, Positive]
    pressure_range_Pa: tuple[Positive, Positive]
    coefficient_basis: Literal["measurement", "correlation", "design_assumption"]
    coefficient_evidence: Name
    wall_emissivity: float = Field(gt=0, le=1)
    wall_emissivity_evidence: Name
    inlet_radiation_temperature_K: Positive
    outlet_radiation_temperature_K: Positive
    boundary_evidence: Name

    @model_validator(mode="after")
    def ordered(self):
        if any(lo >= hi for lo, hi in (self.temperature_range_K, self.pressure_range_Pa)):
            raise ValueError("HOT_RADIATION_PROPERTY_RANGE_NOT_ORDERED")
        return self


def radiation_dictionary(req):
    if req.models.radiation == "none":
        return "radiationModel none;\n"
    r = req.radiation_model
    if r is None:
        raise ValueError("HOT_RADIATION_SPECIFICATION_REQUIRED")
    return ("radiation on; radiationModel P1; P1Coeffs {}; solverFreq 1;\n"
            "absorptionEmissionModel constantAbsorptionEmission;\n"
            "constantAbsorptionEmissionCoeffs {\n"
            f"absorptivity absorptivity [0 -1 0 0 0 0 0] {r.absorption_m_inv:.16g};\n"
            f"emissivity emissivity [0 -1 0 0 0 0 0] {r.absorption_m_inv:.16g};\n"
            "E E [1 -1 -3 0 0 0 0] 0;\n}\nscatterModel none; sootModel none;\n")


def boundary_radiation_dictionary(req):
    r = req.radiation_model
    return "\n".join(f"{p} {{ type lookup; emissivity {eps:.16g}; absorptivity {eps:.16g}; transmissivity 0; }}"
                     for p, eps in (("air_entry", 1), ("exit_plane", 1), ("wetted_walls", r.wall_emissivity)))


def radiation_fields(req, periodic):
    from .case import field_file
    r = req.radiation_model
    if r is None:
        return {}
    g = {"air_entry": f"type MarshakRadiationFixedTemperature; Trad uniform {r.inlet_radiation_temperature_K:.16g}; value uniform 0;",
         "exit_plane": f"type MarshakRadiationFixedTemperature; Trad uniform {r.outlet_radiation_temperature_K:.16g}; value uniform 0;",
         "wetted_walls": "type MarshakRadiation; T T; value uniform 0;", **periodic}
    qr = {p: "type calculated; value uniform 0;" for p in ("air_entry", "exit_plane", "wetted_walls")}
    qr.update(periodic)
    return {"G": field_file("G", (1, 0, -3, 0, 0, 0, 0), 0, g),
            "qr": field_file("qr", (1, 0, -3, 0, 0, 0, 0), 0, qr)}


def radiation_report(req, records):
    if req.models.radiation == "none":
        return {"required": False, "scope_valid": True}
    result = {"required": True, "scope_valid": False, "engineering_release_ready": False,
              "source_boundary_closure_limit": 1e-5,
              "scope": "Grey, nonscattering P1 diffusion with constant equal emission/absorption coefficients. Prescribed black radiation reservoirs at inlet/outlet, diffuse wall. No spectral/soot accuracy or independent physical validation is implied."}
    spec = req.radiation_model
    rows = [r["row"] for r in records if not r["row"]["initial"]]
    if spec is None or not rows or any("radiation" not in row for row in rows):
        return result | {"issues": ["HOT_RADIATION_EVIDENCE_MISSING"]}
    issues = []
    closure = max(abs(r["radiation"]["gas_source_W"]+r["radiation"]["boundary_heat_out_W"])
                  / (1+abs(r["radiation"]["gas_source_W"])+abs(r["radiation"]["boundary_heat_out_W"])) for r in rows)
    if closure > result["source_boundary_closure_limit"]:
        issues.append("HOT_RADIATION_SOURCE_BOUNDARY_MISMATCH")
    if min(r["radiation"]["G_min_W_m2"] for r in rows) < 0:
        issues.append("HOT_RADIATION_NEGATIVE_INCIDENT_FIELD")
    for label, declared, lo_key, hi_key in (
        ("TEMPERATURE", spec.temperature_range_K, "temperature_min_K", "temperature_max_K"),
        ("PRESSURE", spec.pressure_range_Pa, "pressure_min_Pa", "pressure_max_Pa")):
        if not declared[0] <= min(r[lo_key] for r in rows) <= max(r[hi_key] for r in rows) <= declared[1]:
            issues.append("HOT_RADIATION_"+label+"_RANGE_EXCEEDED")
    return result | {"issues": issues, "scope_valid": not issues, "maximum_source_boundary_closure": closure,
                     "specification": spec.model_dump(mode="json"), "steps": len(rows),
                     "boundary_heat_out_integral_J": math.fsum(r["radiation"]["boundary_heat_out_W"]*r["delta_t_s"] for r in rows),
                     "wall_heat_out_integral_J": math.fsum(r["radiation"]["wall_heat_out_W"]*r["delta_t_s"] for r in rows),
                     "heat_accounting": "Radiative boundary heat is already included once in gas_energy_out_W and in total wall_thermal heat. The gas radiation source is a closure diagnostic, not an additional ledger sink/source."}
