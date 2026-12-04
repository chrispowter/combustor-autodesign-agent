"""Independent acceptance from saved hot evidence. Completion is not acceptance."""

from pathlib import Path
import math

from .contracts import HotSolverArtifact
from .monitoring import assess_statistics
from .acceptance import reaction_evidence, acceptance_evidence


def conservation_errors(first, last, elements):
    result = {}

    def relative(name, inventory_a, inventory_b, net_a, net_b, throughput):
        if throughput < 0:
            result[name] = None
            return
        change, external = inventory_b - inventory_a, net_b - net_a
        scale = max(abs(inventory_a), abs(inventory_b), abs(net_a), abs(net_b), 1e-30)
        # The existing inventory roundoff allowance must also apply when a
        # nominally closed boundary has a tiny nonzero numerical flux. Otherwise
        # an arbitrarily small flux changes an accepted ULP-sized residual into
        # an unbounded relative error. Keep raw inventories/transfers unchanged.
        if math.isclose(change, external, rel_tol=1e-12, abs_tol=1e-12 * scale):
            result[name] = 0.0
        elif throughput == 0:
            result[name] = None
        else:
            result[name] = abs(change - external) / throughput

    relative(
        "mass",
        first.mass_inventory_kg,
        last.mass_inventory_kg,
        first.mass_net_external_cumulative_kg,
        last.mass_net_external_cumulative_kg,
        last.mass_throughput_cumulative_kg - first.mass_throughput_cumulative_kg,
    )
    relative(
        "energy",
        first.energy_inventory_J,
        last.energy_inventory_J,
        first.energy_net_external_cumulative_J,
        last.energy_net_external_cumulative_J,
        last.energy_throughput_cumulative_J - first.energy_throughput_cumulative_J,
    )
    for element in elements:
        try:
            relative(
                element,
                first.element_inventory_kg[element],
                last.element_inventory_kg[element],
                first.element_net_external_cumulative_kg[element],
                last.element_net_external_cumulative_kg[element],
                last.element_throughput_cumulative_kg[element]
                - first.element_throughput_cumulative_kg[element],
            )
        except KeyError:
            result[element] = None
    return result


def numerical_checks(samples, plan, elements):
    """Same per-step field and interval budgets for phase stops and final acceptance."""
    issues, maxima = [], {}
    for s in samples:
        if s.delta_t_s > plan.max_delta_t_s * (1 + 1e-10):
            issues.append(f"TIMESTEP_MAX_EXCEEDED:time_s={s.time_s:.12g};observed={s.delta_t_s:.12g};limit={plan.max_delta_t_s:.12g}")
        if s.courant > plan.max_courant:
            issues.append(
                f"COURANT_LIMIT_EXCEEDED:time_s={s.time_s:.12g};observed={s.courant:.12g};limit={plan.max_courant:.12g}"
            )
        # Match the upper-bound roundoff allowance when an end-time adjustment
        # subtracts nearby floating-point times at the declared lower bound.
        if (s.delta_t_s < plan.min_delta_t_s * (1 - 1e-10) or s.courant > plan.max_courant
                or s.species_min < -1e-8 or s.species_sum_error_max > 1e-6
                or not s.droplets_valid or not s.turbulence_valid or s.lost_parcels):
            issues.append("FIELD_OR_TIMESTEP_INVALID")
            break
    # A final cancellation must not conceal an intermediate budget excursion.
    for first, last in zip(samples, samples[1:]):
        for name, error in conservation_errors(first, last, elements).items():
            tolerance = {"mass": plan.mass_relative_tolerance,
                         "energy": plan.energy_relative_tolerance}.get(name, plan.element_relative_tolerance)
            old = maxima.get(name, 0.0)
            maxima[name] = None if old is None or error is None else max(old, error)
            if error is None or error > tolerance:
                issues.append(f"BALANCE_UNCLOSED:{name}")
    return sorted(set(issues)), maxima


def assess(
    telemetry,
    requirements,
    preparation,
    preparation_id,
    *,
    case_root,
    stop_reason="statistics_complete",
    surface_history_file=None,
):
    plan, fuel, models = requirements.run_plan, requirements.fuel, requirements.models
    if requirements.missing_inputs():
        raise ValueError("HOT_REQUIREMENTS_INCOMPLETE")
    issues, numeric = [], []
    if stop_reason in {"numerical_failure", "ignition_failed", "missing_evidence", "interrupted", "operator_stop", "cost_pilot"}:
        numeric.append(f"NATIVE_EXECUTION_NOT_ACCEPTABLE:{stop_reason}")
    if (
        telemetry.candidate_id != preparation.candidate_id
        or telemetry.preparation_id != preparation_id
    ):
        raise ValueError("HOT_SOLVER_SOURCE_MISMATCH")
    if telemetry.energy_basis != models.energy_basis:
        numeric.append("ENERGY_BASIS_MISMATCH")
    if telemetry.phi_dimensions != (1, 0, -1, 0, 0, 0, 0):
        numeric.append("HOT_PHI_MUST_BE_MASS_FLUX")
    lo, hi = fuel.temperature_range_K
    plo, phi = fuel.pressure_range_Pa
    # Actual scope checks also cover maximum pressure and all liquid/gas thermodynamic ranges.
    scope = (
        preparation.ready
        and (models.wall == "adiabatic" or telemetry.scope_checks.get("wall_thermal", False))
        and (models.radiation == "none" or telemetry.scope_checks.get("gas_radiation", False))
        and all(
            telemetry.scope_checks.get(k, False)
            for k in ("thermo_ranges", "spray_model", "periodic_parcels", "mesh_resolution")
        )
        and all(
            lo <= s.temperature_min_K <= s.temperature_max_K <= hi
            and plo <= s.pressure_min_Pa <= phi
            for s in telemetry.samples
        )
    )
    elements = set(fuel.elemental_mass_fractions) | {"O", "N"}
    interval_issues, balance_maxima = numerical_checks(telemetry.samples, plan, elements)
    numeric.extend(interval_issues)
    surface_metrics, surface_issues, surface_window = {}, [], None
    surface_diagnostics = {}
    fuel_budget = None
    history = None
    if surface_history_file is not None:
        from ...execution import read_json
        from .surfaces import (
            FuelFateBalanceError, HotSurfaceHistory, surface_statistics, fuel_statistics, unavailable_fuel,
        )

        root = Path(case_root).resolve()
        surface_path = (root / surface_history_file).resolve()
        if not surface_path.is_relative_to(root):
            raise ValueError("HOT_SURFACE_HISTORY_OUTSIDE_CASE")
        history = HotSurfaceHistory.model_validate(read_json(surface_path))
        if (history.candidate_id, history.preparation_id, history.mesh_revision) != (
            preparation.candidate_id,
            preparation_id,
            preparation.mesh_revision,
        ):
            raise ValueError("HOT_SURFACE_SOURCE_MISMATCH")
        try:
            analysis = surface_statistics(
                history,
                plan,
                candidate_id=preparation.candidate_id,
                preparation_id=preparation_id,
                mesh_revision=preparation.mesh_revision,
            )
            for name, diagnostic in analysis["diagnostics"].items():
                tolerance = plan.metric_tolerances.get(name)
                surface_diagnostics[name] = diagnostic | {
                    "unit": analysis["metrics"][name].unit,
                    "absolute_uncertainty_limit": (
                        tolerance.absolute_uncertainty if tolerance else None
                    ),
                    "absolute_drift_limit": tolerance.absolute_drift if tolerance else None,
                }
            # Surface transport and fuel-fate ledgers have distinct evidence.
            # Preserve computed face metrics even if a later fuel interval fails.
            surface_metrics = analysis["metrics"]
            surface_issues = analysis["issues"]
            surface_window = analysis["window_s"]
            fuel_metrics, fuel_budget, fuel_issues = fuel_statistics(history, plan, surface_window)
            surface_metrics = surface_metrics | fuel_metrics
            surface_issues.extend(fuel_issues)
        except ValueError as exc:
            if surface_window is not None:
                surface_metrics = surface_metrics | unavailable_fuel(str(exc))
                fuel_budget = {"status": "fail", "availability_reason": str(exc),
                               "scope": "Rejected fuel diagnostic; not an accepted full-window budget."}
                if isinstance(exc, FuelFateBalanceError):
                    fuel_budget.update(exc.diagnostics)
            # A bounded stop before enough samples is an unavailable result, not a
            # failed tool invocation that should restart the native solver.
            surface_issues.append(f"SURFACE_STATISTICS_UNAVAILABLE:{exc}")
            if str(exc) not in {
                "INSUFFICIENT_SURFACE_BLOCKS",
                "INSUFFICIENT_SURFACE_DURATION",
                "SURFACE_SAMPLING_GAP_TOO_LARGE",
            }:
                numeric.append(f"SURFACE_OR_FUEL_INVALID:{exc}")
    metrics, stat_issues, window = assess_statistics(telemetry, plan, skip_metrics=surface_metrics)
    metrics.update(surface_metrics)
    stat_issues.extend(surface_issues)
    if surface_window is not None and window != surface_window:
        stat_issues.append("HOT_SURFACE_AND_TELEMETRY_WINDOWS_DIFFER")
    for name in plan.metric_tolerances:
        if name in surface_metrics and surface_metrics[name].availability != "available":
            stat_issues.append(f"REQUIRED_METRIC_UNAVAILABLE:{name}")
    times = [s.time_s for s in telemetry.samples]
    reaction = reaction_evidence(telemetry, requirements, window)
    sustained = reaction["screen_passed"]
    root = Path(case_root).resolve()
    saved_files = []
    for name in telemetry.checkpoint_files:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            issues.append(f"CHECKPOINT_FILE_MISSING:{name}")
        else:
            saved_files.append(name)
    # Require explicit gas, particle and cumulative-accounting data; empty cloud is still saved.
    required_groups = ("gas", "parcels", "statistics", "budgets")
    checkpoint = (
        bool(saved_files)
        and not issues
        and all(any(Path(p).parts[0] == g for p in saved_files) for g in required_groups)
        and abs(telemetry.saved_time_s - times[-1]) <= 1e-10
    )
    if telemetry.native_checkpoint_file:
        from ...execution import read_json
        from .checkpoint import inspect_checkpoint

        path = (root / telemetry.native_checkpoint_file).resolve()
        checkpoint = False
        try:
            if not path.is_relative_to(root) or telemetry.native_checkpoint_file not in saved_files:
                raise ValueError("NATIVE_CHECKPOINT_MANIFEST_OUTSIDE_SAVED_EVIDENCE")
            manifest = read_json(path)
            if (manifest["candidate_id"], manifest["preparation_id"], manifest["ranks"]) != (
                preparation.candidate_id,
                preparation_id,
                preparation.ranks,
            ):
                raise ValueError("NATIVE_CHECKPOINT_SOURCE_MISMATCH")
            native = inspect_checkpoint(
                root,
                manifest["final_row"],
                read_json(root / "hot-case.json")["fields"],
                fuel.liquid_species,
            )
            required = (
                native["gas_files"]
                + native["parcel_files"]
                + [manifest["statistics_file"], manifest["budgets_file"]]
            )
            checkpoint = (
                not issues
                and all(p in saved_files for p in required)
                and abs(native["time_s"] - times[-1]) <= 1e-10
                and abs(telemetry.saved_time_s - times[-1]) <= 1e-10
            )
        except (KeyError, OSError, ValueError) as exc:
            issues.append(f"NATIVE_CHECKPOINT_INVALID:{exc}")
    if not checkpoint:
        issues.append("FINAL_CHECKPOINT_INCOMPLETE")
    calibration = None
    from ...hot_design.capabilities import capability_report
    capability = capability_report(requirements, telemetry=telemetry)
    if capability["design_constraint"] != "pass":
        scope = False
        issues.append("MODEL_CAPABILITY_OR_VALIDATION_NOT_SATISFIED")
        issues.extend(capability["issues"])
    if requirements.injector_calibrations:
        from ...hot_design.injector_basis import calibration_runtime_check
        calibration = calibration_runtime_check(requirements, telemetry)
        if not calibration["runtime_local_state_validated"]:
            scope = False
            issues.append("INJECTOR_CALIBRATION_SCOPE_OR_BOUNDARY_NOT_SATISFIED")
            issues.extend(calibration["runtime_issues"])
    if not scope:
        issues.append("MODEL_SCOPE_UNVERIFIED")
    if not sustained:
        issues.append("SELF_SUSTAINED_REACTION_NOT_ESTABLISHED")
    issues.extend(sorted(set(numeric)))
    issues.extend(stat_issues)
    if times[-1] > plan.end_time_s + plan.max_delta_t_s:
        issues.append("PHYSICAL_BUDGET_EXCEEDED")
    if telemetry.wall_seconds > plan.max_wall_seconds:
        issues.append("WALL_BUDGET_EXCEEDED")
        stop_reason = "wall_budget"
    if telemetry.samples[-1].step > plan.max_steps:
        issues.append("STEP_BUDGET_EXCEEDED")
        stop_reason = "step_budget"
    from .path_assessment import assess_path
    path = assess_path(requirements, telemetry, surface_history=history, mesh_revision=preparation.mesh_revision)
    if path is not None and not path["passed"]:
        issues.extend(path["issues"])
    evidence = acceptance_evidence(requirements, telemetry, numeric, balance_maxima,
        stat_issues, reaction, checkpoint, scope, issues) | {"fuel_budget": fuel_budget, "model_capability": capability}
    if path is not None:
        evidence["runtime_path"] = path
        evidence["gates"]["runtime_path"] = {"passed": path["passed"], "issues": path["issues"]}
    if calibration is not None:
        evidence["injector_calibration"] = calibration
    return HotSolverArtifact(
        candidate_id=preparation.candidate_id,
        preparation_id=preparation_id,
        case_path=str(root),
        stop_reason=stop_reason,
        final_time_s=times[-1],
        statistical_window_s=window,
        numerics_valid=not numeric,
        statistics_valid=not stat_issues,
        self_sustained=sustained,
        checkpoint_complete=checkpoint,
        model_scope_valid=scope,
        a6_ready=not issues,
        issues=issues,
        metrics=metrics,
        evidence_files=telemetry.checkpoint_files
        + ([str(surface_path)] if surface_history_file else []),
        surface_history_file=str(surface_path) if surface_history_file else None,
        mesh_revision=preparation.mesh_revision,
        surface_statistics_diagnostics=surface_diagnostics,
        acceptance_evidence=evidence,
    )
