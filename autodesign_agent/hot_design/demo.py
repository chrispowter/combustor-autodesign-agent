"""Opt-in synthetic role demo. Never invoked by the native run/resume entry points."""

from pathlib import Path

from ..execution import read_json, save_json
from ..simulation.hot.assessment import assess
from ..simulation.hot.contracts import HotPreparationArtifact
from ..simulation.hot.monitoring import HotSample, HotTelemetry
from .contracts import HotDesignRequirements
from .workflow import build_hot_design_workflow


SCOPE = "synthetic software demo; no CAD, CFD, real model call or physical validation"


class DemoServices:
    flow_domain = "hot"

    def execution_context(self):
        return {
            "flow_domain": "hot",
            "implementation": "synthetic-demo-v1",
            "evidence_scope": SCOPE,
        }

    def geometry(self, req, candidate, output, *, resume=False):
        return req.geometry.model_copy(
            update={
                "revision": candidate["candidate_id"],
                "parameter_values": candidate["parameters"],
            }
        )

    def prepare(self, req, candidate, geometry, output, *, resume=False):
        Path(output).mkdir(parents=True, exist_ok=True)
        return HotPreparationArtifact(
            candidate_id=candidate["candidate_id"],
            geometry_revision=geometry.revision,
            case_path=str(output),
            mesh_revision=geometry.revision + "-synthetic",
            injector_cell_ids={"nozzle1": 0},
            boundary_patches={"inlet": "air", "outlet": "exit"},
            measurement_sets=["exit"],
            ranks=1,
            checks=dict.fromkeys(
                (
                    "current_geometry",
                    "mesh_quality",
                    "boundary_fields",
                    "injection_location",
                    "periodic_gas",
                    "periodic_parcels",
                    "measurements",
                    "model_compatibility",
                ),
                True,
            ),
            evidence_files=[],
            model_recipe_id=req.models.model_recipe_id,
            ready=True,
        )

    def solve(self, req, prep, prep_id, output, *, resume=False):
        root = Path(output)
        root.mkdir(parents=True, exist_ok=True)
        # Analytic zero-imbalance histories exercise independent assessment and a bounded
        # two-candidate feedback path; these values do not predict geometry performance.
        temperature = 1200 if prep.candidate_id == "candidate-0" else 1000
        samples = []
        for index in range(101):
            t = index / 10
            samples.append(
                HotSample(
                    time_s=t,
                    step=index,
                    delta_t_s=0.001,
                    courant=0.2,
                    pressure_min_Pa=100000,
                    temperature_min_K=300,
                    temperature_max_K=1500,
                    density_min_kg_m3=0.1,
                    species_min=0,
                    species_sum_error_max=0,
                    droplets_valid=True,
                    turbulence_valid=True,
                    lost_parcels=0,
                    ignition_power_W=10 if 2 < t <= 3 else 0,
                    reaction_heat_release_W=100,
                    fuel_conversion_rate_kg_s=0.01,
                    mass_inventory_kg=1,
                    mass_net_external_cumulative_kg=0,
                    mass_throughput_cumulative_kg=t,
                    element_inventory_kg=dict.fromkeys("CHON", 0.25),
                    element_net_external_cumulative_kg=dict.fromkeys("CHON", 0),
                    element_throughput_cumulative_kg=dict.fromkeys("CHON", t / 4),
                    energy_inventory_J=1000,
                    energy_net_external_cumulative_J=0,
                    energy_throughput_cumulative_J=t * 1000,
                    metrics={"Tt_out": temperature},
                )
            )
        checkpoint = []
        for category in ("gas", "parcels", "statistics", "budgets"):
            relative = f"{category}/synthetic.txt"
            path = root / relative
            path.parent.mkdir(exist_ok=True)
            path.write_text(SCOPE, encoding="utf-8")
            checkpoint.append(relative)
        data = HotTelemetry(
            candidate_id=prep.candidate_id,
            preparation_id=prep_id,
            energy_basis="total_with_formation",
            phi_dimensions=(1, 0, -1, 0, 0, 0, 0),
            metric_units={"Tt_out": "K"},
            samples=samples,
            wall_seconds=1,
            scope_checks=dict.fromkeys(
                ("thermo_ranges", "spray_model", "periodic_parcels", "mesh_resolution"), True
            ),
            saved_time_s=10,
            checkpoint_files=checkpoint,
        )
        save_json(root / "synthetic-telemetry.json", data.model_dump(mode="json"))
        return assess(data, req, prep, prep_id, case_root=root)


def run_demo(runtime, task_id, *, resume=False):
    inputs = Path(runtime).resolve() / "hot/demo-inputs" / task_id
    inputs.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).parents[1] / "configs/hot/demo_requirements.json"
    data = read_json(template)
    for key in ("chemistry_file", "thermo_file", "transport_file", "liquid_properties_file"):
        path = inputs / data["fuel"][key]
        path.write_text(SCOPE, encoding="utf-8")
        data["fuel"][key] = str(path)
    geometry = inputs / "geometry.synthetic"
    geometry.write_text(SCOPE, encoding="utf-8")
    data["geometry"]["geometry_file"] = str(geometry)
    flow = build_hot_design_workflow(runtime_dir=runtime, provider=DemoServices())
    if resume:
        flow.resume(task_id)
    else:
        flow.start(task_id=task_id, requirements=HotDesignRequirements.model_validate(data))
    result = flow.result(task_id) | {"evidence_scope": SCOPE, "synthetic": True}
    save_json(inputs / "demo-result.json", result)
    return result
