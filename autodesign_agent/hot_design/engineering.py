"""Hot A1/A2 engineering budgets. Estimates are not CFD or model validation."""

import json
from math import pi
from typing import Annotated, Literal

from pydantic import Field, model_validator, model_serializer

from combustor_design_tool.thermal_balance import WallBalanceInput, solve_wall, cooling_requirement
from combustor_design_tool.air_network import AirNetwork, solve_network, allocation_cut

from ..simulation.hot.contracts import HotModel, Name, Nonnegative, Positive

Fraction = Annotated[float, Field(ge=0, le=1)]


class BasisEvidence(HotModel):
    kind: Literal["source", "assumption", "derived"]
    reference: Name
    note: Name


class TargetBasis(HotModel):
    evidence: BasisEvidence
    applicability: Literal["model_comparison_only", "diagnostic_only", "unsupported"]
    reason: Name


class MaterialTemperatureCondition(HotModel):
    range_K: tuple[Positive, Positive]
    definition: Name
    evidence: BasisEvidence

    @model_validator(mode="after")
    def ordered(self):
        if self.range_K[0] > self.range_K[1]:
            raise ValueError("MATERIAL_TEMPERATURE_RANGE_REVERSED")
        return self


class MaterialStressCondition(HotModel):
    value_Pa: float
    definition: Name  # Signed normal stress and equivalent stress are not interchangeable.
    evidence: BasisEvidence


class MaterialTimeCondition(HotModel):
    duration_s: Nonnegative
    history: Name  # Duration alone does not describe load cycles or dwell history.
    evidence: BasisEvidence


class MaterialManufacturingCondition(HotModel):
    condition: Name
    evidence: BasisEvidence


class MaterialServiceConditions(HotModel):
    """Declared conditions and source links, not independent or joint allowables."""

    layer_index: int = Field(ge=0)
    material: Name
    temperature: MaterialTemperatureCondition | None = None
    stress: MaterialStressCondition | None = None
    time: MaterialTimeCondition | None = None
    manufacturing: MaterialManufacturingCondition | None = None


class WallDesignRequirement(HotModel):
    balance: WallBalanceInput
    model_extent: Literal["full_annulus", "periodic_sector"]
    coolant_air_branch: Name | None = None
    coolant_fraction_of_branch: Annotated[float, Field(gt=0, le=1)] | None = None
    coolant_network_edge: Name | None = None
    maximum_hot_surface_temperature_K: Positive
    temperature_limit_evidence: BasisEvidence
    material_conditions: list[MaterialServiceConditions] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def preserve_without_material_conditions(self, handler):
        data = handler(self)
        if not self.material_conditions:
            data.pop("material_conditions", None)
        return data

    @model_validator(mode="after")
    def flow_source(self):
        if (self.coolant_air_branch or self.coolant_network_edge) and self.balance.coolant is None:
            raise ValueError("WALL_COOLANT_BRANCH_REQUIRES_FLOW_DEPENDENT_MODEL")
        if self.coolant_air_branch and self.coolant_network_edge:
            raise ValueError("WALL_COOLANT_FLOW_SOURCE_MUST_BE_UNIQUE")
        if (self.coolant_air_branch is None) != (self.coolant_fraction_of_branch is None):
            raise ValueError("WALL_BRANCH_REQUIRES_EXPLICIT_FLOW_FRACTION")
        indices = [item.layer_index for item in self.material_conditions]
        if len(indices) != len(set(indices)):
            raise ValueError("DUPLICATE_MATERIAL_CONDITION_LAYER")
        for item in self.material_conditions:
            if (item.layer_index >= len(self.balance.layers)
                    or item.material != self.balance.layers[item.layer_index].material):
                raise ValueError("MATERIAL_CONDITION_LAYER_MISMATCH")
        return self


class NetworkDesignRequirement(HotModel):
    network: AirNetwork
    model_extent: Literal["full_annulus", "periodic_sector"]
    inlet_node: Name
    air_branches: dict[str, list[Name]] = Field(min_length=1)
    maximum_supply_relative_error: Annotated[float, Field(gt=0, lt=1)]
    maximum_branch_fraction_error: Annotated[float, Field(gt=0, lt=1)]
    hole_diameter_parameters: dict[str, Name] = Field(default_factory=dict)
    hole_counts: dict[str, Annotated[int, Field(ge=1)]] = Field(default_factory=dict)
    feedback_surface_ids: dict[str, list[Name]] = Field(default_factory=dict)
    maximum_feedback_reverse_fraction: Fraction | None = None
    constraint_evidence: BasisEvidence

    @model_validator(mode="after")
    def bindings(self):
        edges = {e.edge_id for e in self.network.edges}
        if self.hole_counts.keys() != self.hole_diameter_parameters.keys() or not self.hole_counts.keys() <= edges:
            raise ValueError("NETWORK_HOLE_PARAMETER_BINDINGS_INVALID")
        if self.feedback_surface_ids:
            surfaces = [s for group in self.feedback_surface_ids.values() for s in group]
            if (self.feedback_surface_ids.keys() != self.air_branches.keys()
                    or any(not v for v in self.feedback_surface_ids.values()) or len(surfaces) != len(set(surfaces))
                    or self.maximum_feedback_reverse_fraction is None):
                raise ValueError("NETWORK_FEEDBACK_REQUIRES_UNIQUE_COMPLETE_SURFACES_AND_REVERSE_LIMIT")
        return self

    @model_serializer(mode="wrap")
    def preserve_without_feedback(self, handler):
        data = handler(self)
        if not self.feedback_surface_ids:
            data.pop("feedback_surface_ids", None)
            data.pop("maximum_feedback_reverse_fraction", None)
        return data


class ZoneBudget(HotModel):
    allocation: Literal["reference", "model"]
    entrainment: dict[str, Fraction] = Field(min_length=1)
    fuel_fraction: Fraction
    evidence: BasisEvidence


class HeatBudget(HotModel):
    reference_temperature_K: Positive
    air_cp_J_kg_K: Positive
    liquid_cp_J_kg_K: Positive
    product_cp_range_J_kg_K: tuple[Positive, Positive]
    assumed_efficiency: Fraction
    wall_loss_fraction_of_fuel_power: Fraction
    evidence: BasisEvidence

    @model_validator(mode="after")
    def ordered(self):
        if self.product_cp_range_J_kg_K[0] > self.product_cp_range_J_kg_K[1]:
            raise ValueError("HEAT_BUDGET_CP_RANGE_REVERSED")
        if self.wall_loss_fraction_of_fuel_power > self.assumed_efficiency:
            raise ValueError("HEAT_BUDGET_LOSS_EXCEEDS_RELEASE")
        return self


class FlowScale(HotModel):
    area_full_m2: Positive
    length_m: Positive
    length_parameter: Name | None = None
    evidence: BasisEvidence


class EngineeringBasis(HotModel):
    schema_version: Literal["hot-engineering-basis-v1"] = "hot-engineering-basis-v1"
    flow_domain: Literal["hot"] = "hot"
    purpose: Literal["harness_exercise", "model_comparison", "reference_comparison"]
    inlet_station: Name
    outlet_station: Name
    provenance: dict[str, BasisEvidence] = Field(min_length=1)
    target_basis: dict[str, TargetBasis] = Field(min_length=1)
    reference_air_fractions: dict[str, Fraction] = Field(default_factory=dict)
    model_air_fractions: dict[str, Fraction] = Field(min_length=1)
    air_allocation_evidence: BasisEvidence
    zones: dict[str, ZoneBudget] = Field(default_factory=dict)
    heat_budget: HeatBudget | None = None
    flow_scale: FlowScale | None = None
    pressure_loss_budget: dict[str, Fraction] = Field(default_factory=dict)
    pressure_budget_evidence: BasisEvidence | None = None
    wall_design: WallDesignRequirement | None = None
    network_design: NetworkDesignRequirement | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_basis(self, handler):
        data = handler(self)
        if self.wall_design is None:
            data.pop("wall_design", None)
        elif self.wall_design.coolant_network_edge is None:
            data["wall_design"].pop("coolant_network_edge", None)
        if self.network_design is None:
            data.pop("network_design", None)
        return data

    @model_validator(mode="after")
    def closed(self):
        required = {"operating_point", "fuel", "injectors", "geometry", "models", "run_plan"}
        if not required <= self.provenance.keys():
            raise ValueError("ENGINEERING_INPUT_PROVENANCE_INCOMPLETE")
        for fractions in (self.reference_air_fractions, self.model_air_fractions):
            if fractions and abs(sum(fractions.values()) - 1) > 1e-8:
                raise ValueError("ENGINEERING_AIR_ALLOCATION_NOT_CLOSED")
        for zone in self.zones.values():
            fractions = getattr(self, zone.allocation + "_air_fractions")
            if not zone.entrainment.keys() <= fractions.keys():
                raise ValueError("ENGINEERING_ZONE_UNKNOWN_AIR_BRANCH")
        if self.pressure_loss_budget and self.pressure_budget_evidence is None:
            raise ValueError("ENGINEERING_PRESSURE_BUDGET_EVIDENCE_REQUIRED")
        if (self.wall_design and self.wall_design.coolant_air_branch
                and self.wall_design.coolant_air_branch not in self.model_air_fractions):
            raise ValueError("WALL_COOLANT_BRANCH_NOT_IN_MODEL_AIR_ALLOCATION")
        if self.network_design and self.network_design.air_branches.keys() != self.model_air_fractions.keys():
            raise ValueError("NETWORK_BRANCHES_MUST_MATCH_MODEL_AIR_ALLOCATION")
        if self.wall_design and self.wall_design.coolant_network_edge:
            network = self.network_design
            if (network is None or network.model_extent != self.wall_design.model_extent
                    or self.wall_design.coolant_network_edge not in {e.edge_id for e in network.network.edges}):
                raise ValueError("WALL_NETWORK_LINK_OR_EXTENT_INVALID")
        return self


def task_basis(req):
    from .capabilities import capability_report
    basis = req.engineering_basis
    result = {
        "status": "declared" if basis else "unspecified_legacy_input",
        "basis": basis.model_dump(mode="json") if basis else None,
        "boundary_semantics": {"inlet": "air mass flow and total temperature",
                               "outlet": "absolute static pressure; inlet total pressure is an output"},
        "target_applicability": {name: {
            "target": target.model_dump(mode="json"),
            "basis": basis.target_basis[name].model_dump(mode="json") if basis else None,
            "performance_verdict": "not_evaluated",
        } for name, target in req.targets.items()},
        "warnings": [] if basis else ["Engineering basis not supplied; missing budgets remain unavailable."],
        "engineering_release_ready": False,
    }
    if req.injector_calibrations:
        from .injector_basis import calibration_preflight
        result["injector_calibration"] = calibration_preflight(req)
    result["model_capability"] = capability_report(req)
    if req.runtime_path:
        path_control = (
            "Same-fuel positive-flow redistribution at constant total fuel flow. "
            if req.runtime_path.purpose == "same_fuel_staging"
            else "Same-fuel complete fuel shutdown and restart to the initial total fuel flow. "
        )
        pulse_scope = "Prescribed gas thermal reignition pulses. " if req.runtime_path.reignition else ""
        result["runtime_path"] = {
            "definition": req.runtime_path.model_dump(mode="json"),
            "acceptance": "not_evaluated",
            "scope": (path_control + "Annular sector; fixed air flow, spray velocity and size. "
                      + pulse_scope + "No crossfire or dual-fuel validation."),
        }
    return result


def unavailable(reason):
    return {"availability": "unavailable", "reason": reason}


def material_condition_report(requirement, wall=None):
    """Keep links and missing conditions visible even when the thermal solve fails.

    Comparing temperatures only describes overlap with a declared condition.
    It neither validates a reference nor combines stress/time/process evidence
    into a material damage or life model.
    """
    bindings = {item.layer_index: item for item in requirement.material_conditions}
    aspects = ("temperature", "stress", "time", "manufacturing")
    rows = []
    for index, layer in enumerate(requirement.balance.layers):
        binding = bindings.get(index)
        conditions = {name: (getattr(binding, name).model_dump(mode="json")
                             if binding and getattr(binding, name) is not None else None)
                      for name in aspects}
        predicted = wall["layers"][index]["temperature_range_K"] if wall else None
        declared = binding.temperature.range_K if binding and binding.temperature else None
        contained = (declared[0] <= predicted[0] <= predicted[1] <= declared[1]
                     if predicted is not None and declared is not None else None)
        rows.append({"layer_index": index, "material": layer.material, "conditions": conditions,
                     "missing_conditions": [name for name in aspects if conditions[name] is None],
                     "predicted_temperature_range_K": predicted,
                     "prediction_within_declared_temperature_range": contained})
    return {"schema_version": "hot-material-condition-links-v1", "layers": rows,
            "all_conditions_linked": bool(rows) and all(not row["missing_conditions"] for row in rows),
            "life_assessed": False, "engineering_release_ready": False,
            "scope": "Declared temperature, stress, exposure history and manufacturing evidence per wall layer. "
                     "Links are not verified source applicability or joint material approval. Temperature overlap "
                     "does not establish allowables or life. Conductivity ranges and heat-design targets remain separate."}


def wall_preflight(requirement, air_full_kg_s, air_fractions, sector_count, network_wall_input=None):
    """Declared low-order wall model; budget flow is not measured CFD flow."""
    data = requirement.balance.model_dump(mode="json")
    branch = requirement.coolant_air_branch
    divisor = sector_count if requirement.model_extent == "periodic_sector" else 1
    flow = (air_full_kg_s * air_fractions[branch] * requirement.coolant_fraction_of_branch / divisor
            if branch else data["coolant_flow_kg_s"])
    if branch:
        data["coolant_flow_kg_s"] = flow
    if requirement.coolant_network_edge:
        if network_wall_input is None:
            return unavailable("Coupled pressure-network wall result unavailable") | {
                "design_constraint": "unknown", "material_conditions": material_condition_report(requirement)}
        data = network_wall_input
        flow = data["coolant_flow_kg_s"]
    common = {"coolant_air_branch": branch, "coolant_flow_model_kg_s": flow,
              "model_extent": requirement.model_extent, "sector_count": sector_count,
              "coolant_fraction_of_branch": requirement.coolant_fraction_of_branch,
              "flow_basis": "declared model air allocation" if branch else "explicit wall input",
              "maximum_hot_surface_temperature_K": requirement.maximum_hot_surface_temperature_K,
              "temperature_limit_evidence": requirement.temperature_limit_evidence.model_dump(mode="json"),
              "material_conditions": material_condition_report(requirement),
              "engineering_release_ready": False}
    if requirement.coolant_network_edge:
        common.update(flow_basis="coupled pressure-network coolant path", coolant_network_edge=requirement.coolant_network_edge)
    try:
        wall = solve_wall(data)
        demand = cooling_requirement(data, requirement.maximum_hot_surface_temperature_K)
    except ValueError as exc:
        return common | unavailable(str(exc)) | {"design_constraint": "unknown"}
    if not wall["property_ranges_satisfied"]:
        verdict = "unknown"
        reason = "Material conductivity range missing or exceeded; temperature is diagnostic only"
    elif wall["hot_surface_temperature_K"] > requirement.maximum_hot_surface_temperature_K:
        verdict = "fail"
        reason = "Declared hot-surface temperature limit exceeded"
    else:
        verdict = "pass"
        reason = "Declared low-order temperature and property-range checks satisfied; not physical validation"
    return common | {"availability": "available", "wall": wall, "cooling_demand": demand,
                     "design_constraint": verdict, "reason": reason,
                     "material_conditions": material_condition_report(requirement, wall)}


def bind_network_holes(design, parameters, variables):
    """Resolve declared hole groups identically for A2 and shared-hardware checks."""
    model = design.network.model_dump(mode="json")
    for edge in model["edges"]:
        key = edge["edge_id"]
        if key in design.hole_diameter_parameters:
            if edge.get("area_basis", "geometric") != "geometric":
                raise ValueError("NETWORK_HOLE_BINDING_REQUIRES_GEOMETRIC_AREA:" + key)
            name = design.hole_diameter_parameters[key]
            diameter = parameters.get(name)
            if diameter is None or diameter <= 0:
                raise ValueError("NETWORK_HOLE_DIAMETER_PARAMETER_MISSING_OR_NONPOSITIVE:" + name)
            variable = variables.get(name)
            if variable and variable.unit != "m":
                raise ValueError("NETWORK_HOLE_DIAMETER_PARAMETER_REQUIRES_METRES:" + name)
            edge.update(total_area_m2=design.hole_counts[key]*pi*diameter**2/4, hydraulic_diameter_m=diameter)
    return model


def network_preflight(req, parameters):
    basis, point = req.engineering_basis, req.operating_point
    design = basis.network_design
    try:
        model = bind_network_holes(design, parameters, req.variables)
        nodes = {n["node_id"]: n for n in model["nodes"]}
        inlet = nodes.get(design.inlet_node)
        if inlet is None or inlet["pressure_Pa"] is None:
            raise ValueError("NETWORK_INLET_MUST_BE_FIXED_RESERVOIR")
        if abs(inlet["temperature_K"] / point.inlet_total_temperature_K - 1) > 1e-8:
            raise ValueError("NETWORK_INLET_TEMPERATURE_DIFFERS_FROM_OPERATING_POINT")
        for key, node in nodes.items():
            if key != design.inlet_node and node["pressure_Pa"] is not None:
                if abs(node["pressure_Pa"] / point.outlet_static_pressure_Pa - 1) > 1e-8:
                    raise ValueError("NETWORK_OUTLET_PRESSURE_DIFFERS_FROM_OPERATING_POINT")
        wall = basis.wall_design
        coupled = wall is not None and wall.coolant_network_edge is not None
        result = solve_network(model, wall_balance=wall.balance if coupled else None,
                               wall_coolant_edge=wall.coolant_network_edge if coupled else None)
        branches = allocation_cut(model, result, design.inlet_node, design.air_branches)
    except ValueError as exc:
        return unavailable(str(exc)) | {"design_constraint": "unknown", "engineering_release_ready": False}
    divisor = point.sector_count if design.model_extent == "periodic_sector" else 1
    target = point.air_mass_flow_full_kg_s / divisor
    supply = result["boundary_supply_kg_s"][design.inlet_node]
    supply_error = (supply - target) / target
    allocation_error = {k: row["fraction_of_supply"] - basis.model_air_fractions[k] for k, row in branches.items()}
    exceeds = abs(supply_error) > design.maximum_supply_relative_error or any(
        abs(value) > design.maximum_branch_fraction_error for value in allocation_error.values())
    verdict = "unknown" if not result["model_applicable"] else "fail" if exceeds else "pass"
    return {"availability": "available", "design_constraint": verdict, "result": result,
            "model_extent": design.model_extent, "sector_count": point.sector_count,
            "branches": branches, "target_supply_model_kg_s": target, "supply_relative_error": supply_error,
            "branch_fraction_errors": allocation_error,
            "maximum_supply_relative_error": design.maximum_supply_relative_error,
            "maximum_branch_fraction_error": design.maximum_branch_fraction_error,
            "scope": "Pressure-network prediction versus declared supply/allocation; not CFD-measured flow.",
            "engineering_release_ready": False}


def engineering_preflight(req, parameters=None):
    """CHON oxygen demand, explicit air budgets and constant-cp sizing only."""
    point, fuel, basis = req.operating_point, req.fuel, req.engineering_basis
    result = {"schema_version": "hot-engineering-preflight-v1", "flow_domain": "hot",
              "scope": "Engineering sizing and declared assumptions; no CFD, ignition, stability or target acceptance.",
              "acceptance": False, "starts_solver": False, "warnings": []}
    if point is None or fuel is None:
        return result | {"availability": "unavailable", "reason": "Operating point and fuel required"}
    air, oil = point.air_mass_flow_full_kg_s, point.fuel_mass_flow_full_kg_s
    power = oil * fuel.lower_heating_value_J_kg
    result["supply"] = {"air_full_kg_s": air, "fuel_full_kg_s": oil,
                        "air_sector_kg_s": point.air_sector, "fuel_sector_kg_s": point.fuel_sector,
                        "fuel_air_ratio": oil / air, "fuel_power_full_W": power,
                        "fuel_power_sector_W": power / point.sector_count}
    elements = fuel.elemental_mass_fractions
    oxidizer_species = {"O2", "N2", "Ar", "CO2", "H2O"}
    demand = (2 * 15.999 / 12.011 * elements.get("C", 0)
              + 15.999 / (2 * 1.008) * elements.get("H", 0) - elements.get("O", 0))
    oxygen = point.air_mass_fractions.get("O2", 0)
    phi = None
    if not elements.keys() <= {"C", "H", "O", "N"} or not point.air_mass_fractions.keys() <= oxidizer_species:
        result["stoichiometry"] = unavailable("CHON fuel and O2/N2/Ar/CO2/H2O oxidizer screen only")
    elif oxygen <= 0 or demand <= 0:
        result["stoichiometry"] = unavailable("Positive O2 supply and oxygen-demanding fuel required")
    else:
        stoich_fa = oxygen / demand
        phi = oil / air / stoich_fa
        result["stoichiometry"] = {"availability": "available", "oxygen_demand_kg_per_kg_fuel": demand,
                                   "stoichiometric_fuel_air_ratio": stoich_fa,
                                   "global_equivalence_ratio": phi, "excess_air_ratio": 1 / phi,
                                   "scope": "Complete C->CO2, H->H2O; fuel oxygen deducted, nitrogen treated inert. No flammability prediction."}
    result["air_budgets"] = {}
    result["zone_budgets"] = {}
    if basis:
        for label in ("reference", "model"):
            fractions = getattr(basis, label + "_air_fractions")
            result["air_budgets"][label] = {
                key: {"fraction": f, "full_kg_s": air * f, "sector_kg_s": point.air_sector * f}
                for key, f in fractions.items()}
        for name, zone in basis.zones.items():
            fractions = getattr(basis, zone.allocation + "_air_fractions")
            fraction = sum(fractions[key] * value for key, value in zone.entrainment.items())
            result["zone_budgets"][name] = {
                "allocation": zone.allocation, "air_fraction": fraction,
                "fuel_fraction": zone.fuel_fraction, "air_full_kg_s": air * fraction,
                "equivalence_ratio_budget": phi * zone.fuel_fraction / fraction if phi is not None and fraction > 0 else None,
                "scope": "Entrainment assumption, not a local CFD mixture or proven primary-zone equivalence ratio."}
        if basis.reference_air_fractions != basis.model_air_fractions:
            result["warnings"].append("Reference and computational air allocations differ; reference zone budgets do not describe the simulated flow.")
    else:
        result["warnings"].append("Engineering basis absent; no air allocation, heat or flow-scale defaults were inserted.")

    heat = basis.heat_budget if basis else None
    if heat and req.injectors:
        ref = heat.reference_temperature_K
        fuel_temperature = sum(i.mass_fraction * i.temperature_K for i in req.injectors)
        air_sensible = air * heat.air_cp_J_kg_K * (point.inlet_total_temperature_K - ref)
        fuel_sensible = oil * heat.liquid_cp_J_kg_K * (fuel_temperature - ref)
        release = power * heat.assumed_efficiency
        loss = power * heat.wall_loss_fraction_of_fuel_power
        net = air_sensible + fuel_sensible + release - loss
        estimates = sorted(ref + net / ((air + oil) * cp) for cp in heat.product_cp_range_J_kg_K)
        result["heat_balance"] = {
            "availability": "available", "air_sensible_input_W": air_sensible,
            "liquid_sensible_input_W": fuel_sensible, "assumed_chemical_release_W": release,
            "assumed_wall_loss_W": loss, "outlet_temperature_range_K": estimates,
            "temperature_rise_range_K": [v - point.inlet_total_temperature_K for v in estimates],
            "scope": "Steady constant-cp sensible-enthalpy estimate on stated reference, liquid-fuel LHV basis. No extra latent-heat subtraction. Excludes dissociation, spatial mixing, inventory changes and kinetic-energy corrections; not equilibrium flame temperature or CFD acceptance."}
    else:
        result["heat_balance"] = unavailable("Explicit heat-budget assumptions and injector temperatures required")
    flow = basis.flow_scale if basis else None
    molecular_weights = {"O2": 31.998, "N2": 28.014, "Ar": 39.948, "AR": 39.948, "CO2": 44.009, "H2O": 18.015}
    if flow and point.air_mass_fractions.keys() <= molecular_weights.keys():
        parameters = parameters if parameters is not None else req.geometry.parameter_values if req.geometry else {}
        length = parameters[flow.length_parameter] if flow.length_parameter else flow.length_m
        r_air = 8314.46261815324 * sum(y / molecular_weights[k] for k, y in point.air_mass_fractions.items())
        rho = point.outlet_static_pressure_Pa / (r_air * point.inlet_total_temperature_K)
        velocity = air / (rho * flow.area_full_m2)
        tau = length / velocity
        result["flow_scale"] = {"availability": "available", "reference_density_kg_m3": rho,
                                "reference_velocity_m_s": velocity, "length_m": length,
                                "space_time_s": tau,
                                "scope": "Full-ring area and candidate length; ideal gas using outlet static pressure and inlet total temperature as reference proxies. Not actual hot density, recirculation residence time or RTD."}
        if req.run_plan:
            from ..simulation.hot.reignition import source_removal_time

            p = req.run_plan
            result["flow_scale"]["post_ignition_development_space_times"] = (p.development_end_s - source_removal_time(req)) / tau
            result["flow_scale"]["statistics_space_times"] = (p.end_time_s - p.development_end_s) / tau
    else:
        result["flow_scale"] = unavailable("Explicit flow scale and known oxidizer molecular weights required")
    result["pressure_budget"] = ({"fractions_of_inlet_total_pressure": basis.pressure_loss_budget,
                                  "total_fraction": sum(basis.pressure_loss_budget.values()),
                                  "scope": "Allocated design allowance; not predicted loss. Outlet static pressure is not inlet total pressure."}
                                 if basis and basis.pressure_loss_budget else unavailable("No pressure-loss allocation supplied"))
    if req.run_plan:
        result["reaction_screen"] = {"minimum_heat_release_W": req.run_plan.minimum_heat_release_W,
                                     "fraction_of_sector_fuel_power": req.run_plan.minimum_heat_release_W / (power / point.sector_count),
                                     "scope": "Persistent reaction screen only; not combustion efficiency, ignition reliability or blowoff margin."}
    task_report = task_basis(req)
    from .capabilities import capability_report
    result["model_capability"] = capability_report(req, parameters)
    result["metric_applicability"] = task_report["target_applicability"]
    if "runtime_path" in task_report:
        result["runtime_path"] = task_report["runtime_path"]
    if "injector_calibration" in task_report:
        result["injector_calibration"] = task_report["injector_calibration"]
    network = None
    if basis and basis.network_design:
        parameters = parameters if parameters is not None else req.geometry.parameter_values if req.geometry else {}
        network = network_preflight(req, parameters)
        result["air_network"] = network
    if basis and basis.wall_design:
        wall_input = network.get("result", {}).get("wall_input") if network else None
        result["wall_design"] = wall_preflight(basis.wall_design, air, basis.model_air_fractions, point.sector_count, wall_input)
    return result


def write_preflight(req, output):
    from pathlib import Path
    from ..execution import save_json

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {"flow_domain": "hot", "starts_solver": False, "acceptance": False,
              "a1": task_basis(req), "a2": engineering_preflight(req)}
    save_json(output / "requirements.json", req.model_dump(mode="json"))
    save_json(output / "engineering.json", report)
    lines = ["# 热态工程依据与初算", "", "本报告不执行 CAD/CFD，不构成阶段或性能验收。", "",
             "## A1 目标适用性", "", "| 指标 | 适用性 | 原因 |", "| --- | --- | --- |"]
    for name, row in report["a1"]["target_applicability"].items():
        basis = row["basis"] or {}
        lines.append(f"| {name} | {basis.get('applicability', 'unspecified')} | {basis.get('reason', '依据缺失')} |")
    lines += ["", "## A2 确定性初算", "", "数值、公式适用范围及全部假设见 engineering.json 和 requirements.json。", "",
              "```json", json.dumps(report["a2"], ensure_ascii=False, indent=2), "```", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report
