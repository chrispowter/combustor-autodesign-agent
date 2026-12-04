"""Bounded coordinate polling over scientifically comparable hot observations."""

import math

from .contracts import HotDesignRequirements, HotPerformanceArtifact


def comparison_context(req: HotDesignRequirements, service_context=None):
    data = req.model_dump(mode="json")
    # Geometry values may change; physics, model and numerical recipe may not.
    return (
        {
            k: data[k]
            for k in (
                "operating_point",
                "fuel",
                "injectors",
                "models",
                "run_plan",
                "targets",
                "variables",
            )
        }
        | {"geometry_baseline": data["geometry"]}
        | ({"engineering_basis": data["engineering_basis"]} if "engineering_basis" in data else {})
        | ({"preparation_basis": data["preparation_basis"]} if "preparation_basis" in data else {})
        | ({"injector_calibrations": data["injector_calibrations"]} if "injector_calibrations" in data else {})
        | ({"model_capability": data["model_capability"]} if "model_capability" in data else {})
        | ({"runtime_path": data["runtime_path"]} if "runtime_path" in data else {})
        | ({"thermal_boundary": data["thermal_boundary"]} if "thermal_boundary" in data else {})
        | ({"radiation_model": data["radiation_model"]} if "radiation_model" in data else {})
        | ({"service_context": service_context} if service_context is not None else {})
    )


def compare(a, b, targets):
    """Compare constraint progress, retaining interval overlap and opposing changes."""
    improved, worse, uncertain = False, False, False
    for name, target in targets.items():
        x, y = a.metrics.get(name), b.metrics.get(name)
        if x is None or y is None or x.availability != "available" or y.availability != "available":
            return "unavailable"
        if x.unit != target.unit or y.unit != target.unit:
            return "unavailable"
        if x.definition != y.definition:
            return "unavailable"
        if target.minimum is not None and target.maximum is not None:
            xlo, xhi = violation_interval(x, target)
            ylo, yhi = violation_interval(y, target)
            improved |= xhi < ylo
            worse |= xlo > yhi
            uncertain |= not (xhi < ylo or xlo > yhi or (xhi == yhi == 0))
            continue
        if x.value == y.value and x.uncertainty == y.uncertainty:
            continue
        direction = 1 if target.maximum is not None else -1
        difference = direction * (x.value - y.value)
        uncertainty = x.uncertainty + y.uncertainty
        if difference > uncertainty:
            worse = True
        elif difference < -uncertainty:
            improved = True
        else:
            uncertain = True
    if improved and worse:
        return "tradeoff"
    if worse:
        return "worse"
    return "better" if improved and not uncertain else "indistinguishable"


def violation_interval(metric, target):
    """Distance to the admissible interval; no objective invented inside a bounded target."""
    low, high = metric.value - metric.uncertainty, metric.value + metric.uncertainty

    def distance(value):
        return max(
            0,
            target.minimum - value if target.minimum is not None else 0,
            value - target.maximum if target.maximum is not None else 0,
        )

    upper = max(distance(low), distance(high))
    overlap = (target.minimum is None or high >= target.minimum) and (
        target.maximum is None or low <= target.maximum
    )
    lower = 0 if overlap else min(distance(low), distance(high))
    scale = max(abs(v) for v in (target.minimum, target.maximum) if v is not None) or 1
    return lower / scale, upper / scale


def rank_observations(req, observations, current, *, service_context=None, require_source=False, allow_empty=False):
    """Choose a polling centre from approved, comparable measurements; no predicted optimum."""
    from ..simulation.hot.postprocess import target_verdict

    reference = HotPerformanceArtifact.model_validate(current["performance"])
    rows, eligible = [], []
    for item in observations:
        row = {"artifact_id": item["artifact_id"], "eligible": False}
        try:
            if item["context"] != comparison_context(req, service_context):
                raise ValueError("different_context")
            if require_source and not item.get("source_eligibility", {}).get("approved_a5_a6"):
                raise ValueError("unapproved_or_mismatched_a5_a6")
            validate_parameters(req, item["parameters"])
            result = HotPerformanceArtifact.model_validate(item["performance"])
            for name, target in req.targets.items():
                if req.engineering_basis and req.engineering_basis.target_basis[name].applicability != "model_comparison_only":
                    raise ValueError(f"target_physics_not_supported:{name}")
                if result.target_verdicts.get(name) == "unavailable":
                    raise ValueError(f"target_assessment_unavailable:{name}")
                metric = result.metrics.get(name)
                if (
                    metric is None
                    or metric.availability != "available"
                    or metric.unit != target.unit
                ):
                    raise ValueError("missing_measurement_or_unit_mismatch")
                if (
                    name not in reference.metrics
                    or metric.definition != reference.metrics[name].definition
                ):
                    raise ValueError("different_metric_definition")
                if metric.uncertainty > req.run_plan.metric_tolerances[name].absolute_uncertainty:
                    raise ValueError("insufficient_statistical_precision")
                if result.target_verdicts.get(name) != target_verdict(metric, target):
                    raise ValueError("target_verdict_does_not_match_measurement")
            intervals = [
                violation_interval(result.metrics[name], target)
                for name, target in req.targets.items()
            ]
            lower, upper = sum(v[0] for v in intervals), sum(v[1] for v in intervals)
            row.update(
                eligible=True,
                candidate_id=result.candidate_id,
                targets_met=result.design_targets_met,
                normalized_violation_interval=[lower, upper],
                comparison_to_current=compare(result, reference, req.targets),
            )
            # This ranking is a bounded search heuristic, not a statistical superiority claim.
            eligible.append(((not result.design_targets_met, upper, lower, len(eligible)), item))
        except (ValueError, KeyError) as exc:
            row["reason"] = str(exc)
        rows.append(row)
    if not eligible:
        if allow_empty:
            return None, rows
        raise ValueError("HOT_NO_COMPARABLE_OBSERVATION")
    eligible.sort(key=lambda pair: pair[0])
    return eligible[0][1], rows


def candidates(req, parameters, attempted):
    """Measured evidence proposes candidates; it never predicts their performance."""
    output = []
    for fraction in (0.1, 0.05, 0.025, 0.0125):
        for name, bounds in req.variables.items():
            step = (bounds.maximum - bounds.minimum) * fraction
            if bounds.integer:
                step = max(1, round(step))
            for sign in (1, -1):
                value = parameters[name] + sign * step
                value = round(value) if bounds.integer else value
                if not bounds.minimum <= value <= bounds.maximum:
                    continue
                candidate = dict(parameters, **{name: value})
                if candidate in attempted or candidate == parameters:
                    continue
                if any(c["parameters"] == candidate for c in output):
                    continue
                output.append(
                    {
                        "candidate_id": f"poll-{len(output) + 1}",
                        "parameters": candidate,
                        "changed_parameter": name,
                        "step_fraction": fraction,
                        "performance_prediction": None,
                        "requires_a2_validation": True,
                    }
                )
        if output:
            break
    return output


def validate_parameters(req, parameters):
    original = req.geometry.parameter_values
    if set(parameters) != set(original):
        raise ValueError("HOT_PARAMETER_NAMES_CHANGED")
    for name, value in parameters.items():
        if not math.isfinite(value):
            raise ValueError(f"HOT_PARAMETER_NOT_FINITE:{name}")
        bounds = req.variables.get(name)
        if bounds is None:
            if value != original[name]:
                raise ValueError(f"HOT_FIXED_PARAMETER_CHANGED:{name}")
        elif (
            not bounds.minimum <= value <= bounds.maximum or bounds.integer and value != int(value)
        ):
            raise ValueError(f"HOT_PARAMETER_OUT_OF_RANGE:{name}")
    return dict(parameters)
