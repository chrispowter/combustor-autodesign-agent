"""Explicit assembly geometry and boundary intent; no CAD or CFD operations."""

import math

from .._persistence import sha256_json


def _same(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-10)


def _stations(walls, low, high):
    return sorted(
        {low, high} | {s.z_m for wall in walls for s in wall.sections if low <= s.z_m <= high}
    )


def validate_assembly(study):
    """Check declared connections only, not solid topology or actual flow paths."""
    design, domain = study.design, study.domain
    assembly, interfaces = design.assembly, domain.assembly_interfaces
    if assembly is None and interfaces is None:
        return
    if assembly is None or interfaces is None:
        raise ValueError("ANNULAR_ASSEMBLY_AND_INTERFACES_REQUIRED_TOGETHER")
    roles = {wall.role: wall for wall in design.walls}
    injector = design.injector
    dome = injector.dome_z_m
    dome_end = dome + design.dome_thickness_m
    seal_start = assembly.outlet_z_m - assembly.rear_seal_thickness_m
    stage_start = min(dome - stage.axial_length_m for stage in injector.stages)
    if not (
        assembly.inlet_z_m
        < assembly.nozzle_upstream_z_m
        <= stage_start
        < dome
        < dome_end
        < seal_start
        < assembly.outlet_z_m
    ):
        raise ValueError("ANNULAR_ASSEMBLY_AXIAL_ORDER")
    for role, wall in roles.items():
        start = dome if role.endswith("liner") else assembly.inlet_z_m
        if not (
            _same(wall.sections[0].z_m, start) and _same(wall.sections[-1].z_m, assembly.outlet_z_m)
        ):
            raise ValueError(f"ANNULAR_ASSEMBLY_WALL_EXTENT: {role}")
    mounts = {mount.stage_id: mount for mount in assembly.stage_mounts}
    if set(mounts) != {stage.stage_id for stage in injector.stages}:
        raise ValueError("ANNULAR_ASSEMBLY_STAGE_COVERAGE")
    previous = injector.nozzle_radius_m
    for stage in injector.stages:
        thickness = mounts[stage.stage_id].sleeve_thickness_m
        if stage.hub_radius_m - thickness <= previous:
            raise ValueError("ANNULAR_ASSEMBLY_SLEEVE_OVERLAP")
        previous = stage.tip_radius_m + thickness
    envelope = previous
    if study.basis.injector_count_full > 1:
        spacing = 2 * injector.pitch_radius_m * math.sin(math.pi / study.basis.injector_count_full)
        if 2 * envelope >= spacing:
            raise ValueError("ANNULAR_ASSEMBLY_ADJACENT_INJECTORS_OVERLAP")
    casings = [roles["inner_casing"], roles["outer_casing"]]
    for z in _stations(casings, assembly.inlet_z_m, assembly.outlet_z_m):
        if casings[0].radii_at(z)[1] >= casings[1].radii_at(z)[0]:
            raise ValueError("ANNULAR_ASSEMBLY_PLENUM_CLOSED")
    for z in _stations(casings, assembly.nozzle_upstream_z_m, dome_end):
        if (
            injector.pitch_radius_m - envelope <= casings[0].radii_at(z)[1]
            or injector.pitch_radius_m + envelope >= casings[1].radii_at(z)[0]
        ):
            raise ValueError("ANNULAR_ASSEMBLY_HEAD_CASING_COLLISION")
    liners = [roles["inner_liner"], roles["outer_liner"]]
    # The explicitly selected flat plate meets cylindrical liner lips.
    for wall in liners:
        reference = wall.radii_at(dome)
        for z in _stations([wall], dome, dome_end):
            radii = wall.radii_at(z)
            if not all(_same(a, b) for a, b in zip(reference, radii)):
                raise ValueError("ANNULAR_ASSEMBLY_FLAT_DOME_REQUIRES_CYLINDRICAL_LIPS")
    if (
        injector.pitch_radius_m - envelope <= liners[0].radii_at(dome)[1]
        or injector.pitch_radius_m + envelope >= liners[1].radii_at(dome)[0]
    ):
        raise ValueError("ANNULAR_ASSEMBLY_HEAD_LINER_COLLISION")
    lookup = {wall.component_id: wall for wall in design.walls}
    for pattern in design.hole_patterns:
        inner, outer = lookup[pattern.wall_id].radii_at(pattern.axial_position_m)
        margin = pattern.diameter_m / 2
        if pattern.tangent_direction != "circumferential":
            # Conservative axial bounds of the existing cylindrical-span cutter,
            # including its extension beyond the wall. No cap/plate may meet it.
            margin += (
                (outer - inner + 2 * pattern.diameter_m)
                / 2
                * math.tan(math.radians(pattern.tilt_from_inward_normal_deg))
            )
        if not (
            dome_end < pattern.axial_position_m - margin
            and pattern.axial_position_m + margin < seal_start
        ):
            raise ValueError("ANNULAR_ASSEMBLY_HOLE_INTERSECTS_CLOSURE")
    binding = {item.surface_id: item.selector for item in interfaces.boundary_bindings}
    required = {"total_air_inlet", "combustor_outlet", "all_wetted_walls"}
    if study.basis.sector_count > 1:
        required |= {"periodic_low", "periodic_high"}
    if set(binding) != set(domain.boundary_surfaces) or set(binding.values()) != required:
        raise ValueError("ANNULAR_ASSEMBLY_BOUNDARY_COVERAGE")
    kinds = {
        "total_air_inlet": "air_inlet",
        "combustor_outlet": "outlet",
        "all_wetted_walls": "wall",
        "periodic_low": "periodic",
        "periodic_high": "periodic",
    }
    for boundary in domain.boundaries:
        if kinds[binding[boundary.surface_id]] != boundary.kind:
            raise ValueError("ANNULAR_ASSEMBLY_BOUNDARY_KIND")
    by_name = {boundary.name: binding[boundary.surface_id] for boundary in domain.boundaries}
    for pair in domain.periodic_pairs:
        if by_name[pair.first] != "periodic_low" or by_name[pair.second] != "periodic_high":
            raise ValueError("ANNULAR_ASSEMBLY_PERIODIC_ORIENTATION")
    branches = {branch.branch_name: branch for branch in interfaces.flow_branches}
    if set(branches) != set(domain.flow_measurement_surfaces):
        raise ValueError("ANNULAR_ASSEMBLY_BRANCH_COVERAGE")
    holes = [name for branch in branches.values() for name in branch.hole_pattern_ids]
    stages = [name for branch in branches.values() for name in branch.swirler_stage_ids]
    if (
        len(holes) != len(set(holes))
        or set(holes) != {p.feature_id for p in design.hole_patterns}
        or len(stages) != len(set(stages))
        or set(stages) != set(mounts)
    ):
        raise ValueError("ANNULAR_ASSEMBLY_FLOW_FEATURE_COVERAGE")


def assembly_layout(study):
    """Derive an SI construction intent from A2 numbers, not geometry faces."""
    from .contracts import AnnularStudy

    study = AnnularStudy.model_validate(study.model_dump(mode="json"))
    design, domain = study.design, study.domain
    assembly = design.assembly
    if assembly is None:
        return None
    roles = {wall.role: wall for wall in design.walls}
    injector = design.injector
    dome, end = injector.dome_z_m, injector.dome_z_m + design.dome_thickness_m
    mounts = {mount.stage_id: mount for mount in assembly.stage_mounts}
    stages = []
    for stage in injector.stages:
        mount = mounts[stage.stage_id]
        stages.append(
            {
                "stage_id": stage.stage_id,
                "axis_offset_radius_m": injector.pitch_radius_m,
                "vane_z_interval_m": [dome - stage.axial_length_m, dome],
                "passage_z_interval_m": [dome - stage.axial_length_m, end],
                "passage_r_interval_m": [stage.hub_radius_m, stage.tip_radius_m],
                "hub_sleeve_r_interval_m": [
                    stage.hub_radius_m - mount.sleeve_thickness_m,
                    stage.hub_radius_m,
                ],
                "tip_sleeve_r_interval_m": [
                    stage.tip_radius_m,
                    stage.tip_radius_m + mount.sleeve_thickness_m,
                ],
                "blade_phase_deg": mount.blade_phase_deg,
                "signed_blade_angle_deg": stage.blade_angle_deg
                * (-1 if stage.rotation == "clockwise" else 1),
                "blade_count": stage.blade_count,
                "blade_thickness_m": stage.blade_thickness_m,
            }
        )
    casings = [roles["inner_casing"], roles["outer_casing"]]
    fluid_envelope = [
        {
            "z_m": z,
            "inner_radius_m": casings[0].radii_at(z)[1],
            "outer_radius_m": casings[1].radii_at(z)[0],
        }
        for z in _stations(casings, assembly.inlet_z_m, assembly.outlet_z_m)
    ]
    seal_start = assembly.outlet_z_m - assembly.rear_seal_thickness_m
    seals = []
    for side in ("inner", "outer"):
        casing, liner = roles[side + "_casing"], roles[side + "_liner"]
        profiles = []
        for z in _stations([casing, liner], seal_start, assembly.outlet_z_m):
            inner, outer = (casing, liner) if side == "inner" else (liner, casing)
            profiles.append(
                {
                    "z_m": z,
                    "inner_radius_m": inner.radii_at(z)[0],
                    "outer_radius_m": outer.radii_at(z)[1],
                }
            )
        seals.append({"side": side, "profile": profiles})
    selectors = {
        "total_air_inlet": {
            "z_m": assembly.inlet_z_m,
            "outward_normal": [0, 0, -1],
            "inner_radius_m": casings[0].radii_at(assembly.inlet_z_m)[1],
            "outer_radius_m": casings[1].radii_at(assembly.inlet_z_m)[0],
        },
        "combustor_outlet": {
            "z_m": assembly.outlet_z_m,
            "outward_normal": [0, 0, 1],
            "inner_radius_m": roles["inner_liner"].radii_at(assembly.outlet_z_m)[1],
            "outer_radius_m": roles["outer_liner"].radii_at(assembly.outlet_z_m)[0],
        },
        "all_wetted_walls": {"rule": "fluid_solid_interfaces_excluding_inlet_outlet_periodic"},
        "periodic_low": {"angle_deg": 0.0},
        "periodic_high": {"angle_deg": 360 / study.basis.sector_count},
    }
    return {
        "schema_version": "annular-assembly-layout-v1",
        "study_sha256": sha256_json(study.model_dump(mode="json")),
        "status": "construction_intent_only",
        "length_unit": "m",
        "template": assembly.model_dump(mode="json"),
        "dome": {
            "z_interval_m": [dome, end],
            "inner_radius_m": roles["inner_liner"].radii_at(dome)[0],
            "outer_radius_m": roles["outer_liner"].radii_at(dome)[1],
        },
        "injector_pattern": {
            "count_full": study.basis.injector_count_full,
            "phase_deg": injector.phase_deg,
            "pitch_radius_m": injector.pitch_radius_m,
        },
        "nozzle": {
            "radius_m": injector.nozzle_radius_m,
            "z_interval_m": [assembly.nozzle_upstream_z_m, end],
            "fuel_port": False,
        },
        "swirler_stages": stages,
        "rear_seals": seals,
        "fluid_envelope_profile": fluid_envelope,
        "fluid_boolean_intent": "casing_interior_minus_liners_dome_nozzles_sleeves_vanes_rear_seals",
        "boundaries": [
            {
                "surface_id": item.surface_id,
                "selector": item.selector,
                "geometry_intent": selectors[item.selector],
            }
            for item in domain.assembly_interfaces.boundary_bindings
        ],
        "flow_measurements": [
            {
                **branch.model_dump(mode="json"),
                "surface_id": domain.flow_measurement_surfaces[branch.branch_name],
                "section_rule": "swirler_exit_at_dome_downstream_face"
                if branch.swirler_stage_ids
                else "bore_midwall_normal_to_axis",
                "positive_direction": "into_combustor",
            }
            for branch in domain.assembly_interfaces.flow_branches
        ],
        "cad_geometry_built": False,
        "face_ids_resolved": False,
        "fluid_connectivity_checked": False,
        "cfd_ready": False,
        "engineering_release_ready": False,
    }
