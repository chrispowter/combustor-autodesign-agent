"""Calorically perfect gas in low-velocity plenums joined by orifice groups.

Plenum pressure approximates both stagnation and static pressure at a node.
No duct momentum, reacting chemistry, swirl or empirical Cd is inferred here.
"""

from math import exp, expm1, isfinite, log, sqrt
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from .thermal_balance import WallBalanceInput, _solve_wall_equations, solve_wall

Positive = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Text = Annotated[str, Field(min_length=1)]


class NetworkInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class NetworkGas(NetworkInput):
    gas_constant_J_kg_K: Positive
    gamma: Annotated[float, Field(gt=1, le=1.67)]
    dynamic_viscosity_Pa_s: Positive
    temperature_range_K: tuple[Positive, Positive]
    evidence: Text

    @model_validator(mode="after")
    def ordered(self):
        if self.temperature_range_K[0] >= self.temperature_range_K[1]:
            raise ValueError("NETWORK_GAS_RANGE_REVERSED")
        return self

    @property
    def cp(self):
        return self.gamma * self.gas_constant_J_kg_K / (self.gamma - 1)


class Plenum(NetworkInput):
    node_id: Text
    pressure_Pa: Positive | None = None
    temperature_K: Positive | None = None
    heat_rate_W: float = 0
    evidence: Text

    @model_validator(mode="after")
    def boundary_pair(self):
        if (self.pressure_Pa is None) != (self.temperature_K is None):
            raise ValueError("NETWORK_BOUNDARY_REQUIRES_PRESSURE_AND_TEMPERATURE")
        if self.pressure_Pa is not None and self.heat_rate_W != 0:
            raise ValueError("NETWORK_FIXED_RESERVOIR_CANNOT_HAVE_NODE_HEAT")
        return self


class DischargeCoefficient(NetworkInput):
    value: Annotated[float, Field(gt=0, le=1)]
    pressure_ratio_range: tuple[Fraction, Fraction]
    reynolds_range: tuple[Annotated[float, Field(ge=0)], Positive]
    bidirectional: bool
    evidence: Text

    @model_validator(mode="after")
    def ordered(self):
        for bounds in (self.pressure_ratio_range, self.reynolds_range):
            if bounds[0] >= bounds[1]:
                raise ValueError("NETWORK_CD_RANGE_REVERSED")
        return self


class OrificeGroup(NetworkInput):
    edge_id: Text
    from_node: Text
    to_node: Text
    total_area_m2: Positive = Field(description="Geometric flow area, or CdA when area_basis is effective_cd_area.")
    area_basis: Literal["geometric", "effective_cd_area"] = "geometric"
    hydraulic_diameter_m: Positive | None = Field(default=None,
        description="Required for geometric area. CdA alone cannot determine Reynolds even if Dh is supplied.")
    discharge: DischargeCoefficient
    geometry_evidence: Text

    @model_validator(mode="after")
    def area_definition(self):
        if self.area_basis == "geometric" and self.hydraulic_diameter_m is None:
            raise ValueError("GEOMETRIC_AREA_REQUIRES_HYDRAULIC_DIAMETER")
        if self.area_basis == "effective_cd_area" and self.discharge.value != 1:
            raise ValueError("EFFECTIVE_AREA_REQUIRES_UNIT_CD")
        return self

    @model_serializer(mode="wrap")
    def preserve_geometric_shape(self, handler):
        data = handler(self)
        if self.area_basis == "geometric":
            data.pop("area_basis", None)
        return data


class AirNetwork(NetworkInput):
    schema_version: Literal["plenum-orifice-network-v1"] = "plenum-orifice-network-v1"
    gas: NetworkGas
    nodes: list[Plenum] = Field(min_length=2, max_length=40)
    edges: list[OrificeGroup] = Field(min_length=1, max_length=100)
    assumptions: list[Text] = Field(min_length=1)

    @model_validator(mode="after")
    def topology(self):
        nodes = {n.node_id: n for n in self.nodes}
        if len(nodes) != len(self.nodes) or len({e.edge_id for e in self.edges}) != len(self.edges):
            raise ValueError("NETWORK_DUPLICATE_NODE_OR_EDGE")
        adjacency = {n: set() for n in nodes}
        for edge in self.edges:
            if edge.from_node == edge.to_node or not {edge.from_node, edge.to_node} <= nodes.keys():
                raise ValueError("NETWORK_EDGE_ENDPOINT_INVALID")
            adjacency[edge.from_node].add(edge.to_node)
            adjacency[edge.to_node].add(edge.from_node)
        visited, queue = set(), [self.nodes[0].node_id]
        while queue:
            node = queue.pop()
            if node not in visited:
                visited.add(node)
                queue.extend(adjacency[node] - visited)
        if visited != nodes.keys():
            raise ValueError("NETWORK_DISCONNECTED")
        pressures = [n.pressure_Pa for n in self.nodes if n.pressure_Pa is not None]
        if len(pressures) < 2 or min(pressures) == max(pressures):
            raise ValueError("NETWORK_REQUIRES_DISTINCT_PRESSURE_RESERVOIRS")
        return self


def orifice_flow(edge, gas, pressure_a, pressure_b, temperature_a, temperature_b):
    """Signed Cd times ideal-nozzle flow, with explicit choking and validity.

    At high-node low velocity, its plenum pressure/temperature are total values;
    the lower plenum pressure is the downstream back pressure, not throat p.
    """
    if min(pressure_a, pressure_b, temperature_a, temperature_b) <= 0 or not all(
        isfinite(x) for x in (pressure_a, pressure_b, temperature_a, temperature_b)
    ):
        raise ValueError("NETWORK_NONPHYSICAL_STATE")
    forward = pressure_a >= pressure_b
    upstream, downstream = (pressure_a, pressure_b) if forward else (pressure_b, pressure_a)
    temperature = temperature_a if forward else temperature_b
    ratio = downstream / upstream
    gamma, gas_r = gas.gamma, gas.gas_constant_J_kg_K
    critical = (2 / (gamma + 1)) ** (gamma / (gamma - 1))
    effective = max(ratio, critical)
    # Stable at almost equal pressures: r^(2/g) * (1-r^((g-1)/g)).
    shape = 2 * gamma / (gamma - 1) * exp(2 / gamma * log(effective)) * -expm1(
        (gamma - 1) / gamma * log(effective))
    mass = edge.discharge.value * edge.total_area_m2 * upstream / sqrt(gas_r * temperature) * sqrt(max(0, shape))
    # CdA does not identify bare A or Cd. Even a supplied Dh cannot recover Re.
    reynolds = (mass * edge.hydraulic_diameter_m / (edge.total_area_m2 * gas.dynamic_viscosity_Pa_s)
                if edge.area_basis == "geometric" else None)
    issues = []
    if reynolds is None:
        issues.append("EFFECTIVE_AREA_REYNOLDS_UNAVAILABLE")
    if not edge.discharge.pressure_ratio_range[0] <= ratio <= edge.discharge.pressure_ratio_range[1]:
        issues.append("CD_PRESSURE_RATIO_OUTSIDE_RANGE")
    if reynolds is not None and mass and not edge.discharge.reynolds_range[0] <= reynolds <= edge.discharge.reynolds_range[1]:
        issues.append("CD_REYNOLDS_OUTSIDE_RANGE")
    if not forward and not edge.discharge.bidirectional:
        issues.append("CD_REVERSE_DIRECTION_NOT_CALIBRATED")
    if not gas.temperature_range_K[0] <= temperature <= gas.temperature_range_K[1]:
        issues.append("GAS_PROPERTY_TEMPERATURE_OUTSIDE_RANGE")
    result = {"mass_flow_kg_s": mass if forward else -mass, "pressure_ratio": ratio,
              "choked": ratio <= critical, "critical_pressure_ratio": critical,
              "reynolds": reynolds, "upstream_temperature_K": temperature, "issues": issues}
    if edge.area_basis == "effective_cd_area":
        result.update(area_basis=edge.area_basis, effective_flow_area_m2=edge.total_area_m2)
    return result


def solve_network(inputs, *, wall_balance=None, wall_coolant_edge=None):
    """Solve node mass/enthalpy balance, optionally with one heated coolant path.

    The wall's incoming edge must feed a degree-two, otherwise adiabatic internal
    node. All coolant traverses that wall; its cold-side radiation stays separate.
    Nonconvergence raises rather than returning a plausible-looking solution.
    """
    spec = AirNetwork.model_validate(inputs)
    nodes = {n.node_id: n for n in spec.nodes}
    edges = {e.edge_id: e for e in spec.edges}
    internal = [n.node_id for n in spec.nodes if n.pressure_Pa is None]
    boundary = [n for n in spec.nodes if n.pressure_Pa is not None]
    adjacent = {key: [e for e in spec.edges if key in (e.from_node, e.to_node)] for key in nodes}
    low, high = min(n.pressure_Pa for n in boundary), max(n.pressure_Pa for n in boundary)
    pressure = {n.node_id: n.pressure_Pa or (low + high) / 2 for n in spec.nodes}
    initial_t = sum(n.temperature_K for n in boundary) / len(boundary)
    temperature = {n.node_id: n.temperature_K or initial_t for n in spec.nodes}
    base_heat = {n.node_id: n.heat_rate_W for n in spec.nodes}
    wall_spec, wall_edge, heat_node = None, None, None
    if (wall_balance is None) != (wall_coolant_edge is None):
        raise ValueError("NETWORK_WALL_AND_COOLANT_EDGE_REQUIRED_TOGETHER")
    if wall_balance is not None:
        wall_spec = WallBalanceInput.model_validate(wall_balance)
        wall_edge = edges.get(wall_coolant_edge)
        if wall_edge is None or wall_spec.coolant is None:
            raise ValueError("NETWORK_WALL_REQUIRES_COOLANT_MODEL_AND_KNOWN_EDGE")
        heat_node = wall_edge.to_node
        if (heat_node not in internal or len(adjacent[heat_node]) != 2
                or base_heat[heat_node] != 0):
            raise ValueError("NETWORK_WALL_REQUIRES_UNMIXED_ADIABATIC_INTERNAL_NODE")
        if abs(wall_spec.coolant.cp_J_kg_K / spec.gas.cp - 1) > 1e-8:
            raise ValueError("NETWORK_WALL_CP_MISMATCH")

    def flow(edge):
        return orifice_flow(edge, spec.gas, pressure[edge.from_node], pressure[edge.to_node],
                            temperature[edge.from_node], temperature[edge.to_node])["mass_flow_kg_s"]

    def node_mass(key):
        return sum(flow(e) * (1 if e.to_node == key else -1) for e in adjacent[key])

    def wall_iteration(mass_flow, inlet_temperature):
        if not isfinite(mass_flow) or mass_flow <= 0:
            raise ValueError("NETWORK_WALL_COOLANT_DIRECTION_INVALID")
        if not isfinite(inlet_temperature) or inlet_temperature <= 0:
            raise ValueError("NETWORK_NONPHYSICAL_NODE_TEMPERATURE")
        # Only the two solved state values change; the input model, reference
        # coefficient and declared flow interval remain exactly as validated.
        trial = wall_spec.model_copy(update={
            "coolant_flow_kg_s": mass_flow,
            "cold": wall_spec.cold.model_copy(update={"fluid_temperature_K": inlet_temperature}),
        })
        return trial.model_dump(mode="json"), _solve_wall_equations(trial)

    wall_result, wall_input = None, None
    for iteration in range(1, 151):
        # Each pressure residual is monotonically decreasing with local pressure.
        for _ in range(800):
            for key in internal:
                left, right = low, high
                for _ in range(60):
                    pressure[key] = (left + right) / 2
                    if node_mass(key) > 0:
                        left = pressure[key]
                    else:
                        right = pressure[key]
                pressure[key] = (left + right) / 2
            mass = {e.edge_id: flow(e) for e in spec.edges}
            scale = max(abs(x) for x in mass.values())
            if scale == 0:
                raise ValueError("NETWORK_NO_THROUGHFLOW")
            if max((abs(node_mass(k)) for k in internal), default=0) / scale < 1e-9:
                break
        else:
            raise ValueError("NETWORK_PRESSURE_BALANCE_NOT_CONVERGED")

        heat = dict(base_heat)
        updated = dict(temperature)
        # A passive pressure-drop network is acyclic when oriented by actual flow.
        for key in sorted(internal, key=pressure.get, reverse=True):
            incoming = []
            for edge in adjacent[key]:
                signed = mass[edge.edge_id] * (1 if edge.to_node == key else -1)
                if signed > 0:
                    other = edge.from_node if key == edge.to_node else edge.to_node
                    incoming.append((signed, updated[other]))
            total_in = sum(m for m, _ in incoming)
            if total_in <= 0:
                raise ValueError(f"NETWORK_NODE_WITHOUT_THROUGHFLOW:{key}")
            if key == heat_node:
                m = mass[wall_edge.edge_id]
                if m <= 0 or len(incoming) != 1:
                    raise ValueError("NETWORK_WALL_COOLANT_DIRECTION_INVALID")
                wall_input, wall_result = wall_iteration(m, updated[wall_edge.from_node])
                heat[key] = wall_result["coolant_heat_rate_W"]
            value = (sum(m * t for m, t in incoming) + heat[key] / spec.gas.cp) / total_in
            if not isfinite(value) or value <= 0:
                raise ValueError("NETWORK_NONPHYSICAL_NODE_TEMPERATURE")
            updated[key] = value
        temperature = {key: (temperature[key] + updated[key]) / 2 for key in nodes}
        mass = {e.edge_id: flow(e) for e in spec.edges}
        if wall_spec is not None:
            wall_input, wall_result = wall_iteration(mass[wall_edge.edge_id], temperature[wall_edge.from_node])
            heat[heat_node] = wall_result["coolant_heat_rate_W"]
        residuals = {}
        converged = True
        for key in internal:
            mass_in = energy_in = mass_out = 0.0
            for edge in adjacent[key]:
                m = mass[edge.edge_id] * (1 if edge.to_node == key else -1)
                other = edge.from_node if key == edge.to_node else edge.to_node
                if m > 0:
                    mass_in += m
                    energy_in += m * spec.gas.cp * temperature[other]
                else:
                    mass_out -= m
            energy_out = mass_out * spec.gas.cp * temperature[key]
            mass_residual = mass_in - mass_out
            energy_residual = energy_in + heat[key] - energy_out
            residuals[key] = {"mass_kg_s": mass_residual, "energy_W": energy_residual}
            if (abs(mass_residual) > 1e-8 * max(mass_in, mass_out)
                    or abs(energy_residual) > 1e-8 * max(abs(energy_in), abs(energy_out), abs(heat[key]), 1e-30)):
                converged = False
        if converged:
            break
    else:
        raise ValueError("NETWORK_MASS_ENERGY_COUPLING_NOT_CONVERGED")

    if wall_spec is not None:
        # Apply the original strict correlation range to the actual converged
        # flow. Numerical trial extrapolation must never qualify a final state.
        wall_result = solve_wall(wall_input)

    rows = {}
    for edge in spec.edges:
        row = orifice_flow(edge, spec.gas, pressure[edge.from_node], pressure[edge.to_node],
                           temperature[edge.from_node], temperature[edge.to_node])
        upstream = edge.from_node if row["mass_flow_kg_s"] >= 0 else edge.to_node
        outgoing = sum(abs(mass[e.edge_id]) for e in adjacent[upstream]
                       if (mass[e.edge_id] > 0 and e.from_node == upstream)
                       or (mass[e.edge_id] < 0 and e.to_node == upstream))
        rows[edge.edge_id] = row | {"from_node": edge.from_node, "to_node": edge.to_node,
                                  "fraction_of_upstream_node_outflow": abs(mass[edge.edge_id]) / outgoing if outgoing else None,
                                  "fraction_denominator_kg_s": outgoing, "fraction_denominator_node": upstream,
                                  "coefficient_evidence": edge.discharge.evidence}
    issues = [f"{key}:{issue}" for key, row in rows.items() for issue in row["issues"]]
    for key in nodes:
        if not spec.gas.temperature_range_K[0] <= temperature[key] <= spec.gas.temperature_range_K[1]:
            issues.append(f"{key}:GAS_PROPERTY_TEMPERATURE_OUTSIDE_RANGE")
    # Wall heat changes coolant density and flow, so its material validity
    # applies to the coupled network as well as to the wall-temperature result.
    if wall_result is not None and not wall_result["property_ranges_satisfied"]:
        issues.append(f"{heat_node}:WALL_MATERIAL_PROPERTY_RANGE_MISSING_OR_EXCEEDED")
    boundary_energy = {}
    for node in boundary:
        supply_energy = 0.0
        for edge in adjacent[node.node_id]:
            m = mass[edge.edge_id] * (1 if edge.from_node == node.node_id else -1)
            upstream = edge.from_node if mass[edge.edge_id] >= 0 else edge.to_node
            supply_energy += m * spec.gas.cp * temperature[upstream]
        boundary_energy[node.node_id] = supply_energy
    global_energy = sum(boundary_energy.values()) + sum(heat[key] for key in internal)
    if abs(global_energy) > 1e-7 * max(sum(abs(x) for x in boundary_energy.values()), 1e-30):
        raise ValueError("NETWORK_GLOBAL_ENERGY_NOT_CLOSED")
    return {"schema_version": "plenum-orifice-result-v1", "availability": "available",
            "model_applicable": not issues, "issues": issues, "iterations": iteration,
            "nodes": {key: {"pressure_Pa": pressure[key], "temperature_K": temperature[key],
                            "heat_rate_W": heat[key]} for key in nodes}, "edges": rows,
            "node_residuals": residuals,
            "boundary_supply_kg_s": {n.node_id: -node_mass(n.node_id) for n in boundary},
            "boundary_energy_supply_W": boundary_energy, "global_energy_residual_W": global_energy,
            "wall": wall_result, "wall_input": wall_input,
            "scope": "Low-velocity ideal-gas plenums, prescribed constant properties and Cd, quasi-steady orifices. No duct momentum, combustion, swirl or CFD validation.",
            "engineering_release_ready": False, "assumptions": spec.assumptions}


def allocation_cut(spec, result, inlet_node, branches):
    """Check a single separating cut; serial edges cannot double-count supply."""
    spec = AirNetwork.model_validate(spec)
    edges = {e.edge_id: e for e in spec.edges}
    cut = [edge for group in branches.values() for edge in group]
    if not cut or any(not group for group in branches.values()) or len(cut) != len(set(cut)) or not set(cut) <= edges.keys():
        raise ValueError("NETWORK_ALLOCATION_CUT_INVALID")
    if inlet_node not in result["boundary_supply_kg_s"]:
        raise ValueError("NETWORK_INLET_MUST_BE_BOUNDARY")
    visited, queue = set(), [inlet_node]
    while queue:
        key = queue.pop()
        if key in visited:
            continue
        visited.add(key)
        for edge in spec.edges:
            if edge.edge_id not in cut and key in (edge.from_node, edge.to_node):
                queue.append(edge.to_node if key == edge.from_node else edge.from_node)
    others = set(result["boundary_supply_kg_s"]) - {inlet_node}
    if visited & others or any(edges[key].from_node not in visited or edges[key].to_node in visited for key in cut):
        raise ValueError("NETWORK_ALLOCATION_NOT_SINGLE_SUPPLY_CUT")
    supply = result["boundary_supply_kg_s"][inlet_node]
    if supply <= 0 or any(result["boundary_supply_kg_s"][key] > 1e-10 * supply for key in others):
        raise ValueError("NETWORK_ALLOCATION_REQUIRES_SINGLE_INLET")
    flows = {branch: sum(result["edges"][key]["mass_flow_kg_s"] for key in group) for branch, group in branches.items()}
    if any(result["edges"][key]["mass_flow_kg_s"] < 0 for key in cut) or abs(sum(flows.values()) - supply) / supply > 1e-7:
        raise ValueError("NETWORK_ALLOCATION_CUT_NOT_CLOSED")
    return {key: {"mass_flow_kg_s": value, "fraction_of_supply": value / supply,
                  "denominator_node": inlet_node, "denominator_kg_s": supply} for key, value in flows.items()}
