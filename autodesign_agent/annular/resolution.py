"""Check explicit course-report decisions without selecting any replacement value.

Passing these checks establishes consistency, not engineering truth or user
authorization. The design workflow separately records exact user confirmation.
"""

import math

from .._persistence import sha256_json
from .reference import audit_reference, load_reference


def context_sha256(study):
    context = study.model_dump(mode="json", exclude={"reference_resolution"})

    def topology(value):
        if isinstance(value, dict):
            return {key: topology(child) for key, child in value.items()}
        if isinstance(value, list):
            return [topology(child) for child in value]
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            return "A2_GEOMETRY_OUTPUT"
        return value

    # Freeze operating conditions, domain, mesh, evidence and geometry topology.
    # A2 may compute geometry numbers; the adopted disputed values are explicitly
    # checked against those outputs below instead of freezing all nominal numbers.
    context["design"] = topology(context["design"])
    return sha256_json(context)


def resolution_requirements(study):
    reference = load_reference()
    audit = audit_reference(reference)
    return {
        "source_id": reference.source_id,
        "source_sha256": reference.source_sha256,
        "audit_sha256": sha256_json(audit),
        "context_sha256": context_sha256(study),
        "scope": "geometry_and_cold_flow",
        "issues": audit["issues"],
        "required_dispositions": {
            issue["issue_id"]: (
                "adopt"
                if issue["code"] != "REFERENCE_INFORMATION_MISSING"
                else "defer_out_of_scope"
                if issue["issue_id"] in {"missing_04", "missing_05", "missing_06"}
                else "supply"
            )
            for issue in audit["issues"]
        },
        "instructions": "逐项填写理由和证据，明确采用值。此清单不是已完成决议；禁止自动选择候选或归一化。",
    }


def validate_resolution(study):
    resolution = study.reference_resolution
    if resolution is None:
        raise ValueError("REFERENCE_RESOLUTION_REQUIRED")
    expected = resolution_requirements(study)
    for field in ("source_id", "source_sha256", "audit_sha256", "context_sha256"):
        if getattr(resolution, field) != expected[field]:
            raise ValueError(f"REFERENCE_RESOLUTION_STALE: {field}")
    evidence = [*study.basis.evidence, *study.design.evidence]
    matching = [
        e
        for e in evidence
        if e.source_id == resolution.source_id or e.source_sha256 == resolution.source_sha256
    ]
    if not matching or any(
        e.source_id != resolution.source_id or e.source_sha256 != resolution.source_sha256
        for e in matching
    ):
        raise ValueError("REFERENCE_RESOLUTION_SOURCE_MISMATCH")
    decisions = {d.issue_id: d for d in resolution.decisions}
    if set(decisions) != set(expected["required_dispositions"]):
        raise ValueError("REFERENCE_RESOLUTION_COVERAGE")
    for identity, disposition in expected["required_dispositions"].items():
        if decisions[identity].disposition != disposition:
            raise ValueError(f"REFERENCE_RESOLUTION_SCOPE: {identity} requires {disposition}")
        if any(e.source_sha256 == "0" * 64 for e in decisions[identity].evidence):
            raise ValueError("REFERENCE_DECISION_EVIDENCE_PLACEHOLDER")
    adopted = resolution.adopted

    def equal(actual, value, label):
        if not math.isclose(actual, value, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"REFERENCE_ADOPTED_VALUE_MISMATCH: {label}")

    actual_split = study.basis.target_air_split
    if set(actual_split) != set(adopted.target_air_split) or "primary" not in actual_split:
        raise ValueError("REFERENCE_ADOPTED_AIR_BRANCHES_MISMATCH")
    for name, fraction in actual_split.items():
        equal(fraction, adopted.target_air_split[name], name)
    equal(actual_split["primary"], adopted.primary_air_fraction, "primary fraction")
    for wall in study.design.walls:
        if wall.role in {"inner_liner", "outer_liner"}:
            equal(wall.sections[-1].z_m - wall.sections[0].z_m, adopted.liner_length_m, wall.role)
    if len(study.design.injector.stages) < 2:
        raise ValueError("REFERENCE_REQUIRES_SECOND_SWIRLER")
    equal(
        study.design.injector.stages[1].blade_angle_deg,
        adopted.second_swirl_angle_deg,
        "second swirler",
    )
    boundary = "full_annulus" if study.basis.sector_count == 1 else "periodic"
    if adopted.sector_boundary != boundary:
        raise ValueError("REFERENCE_ADOPTED_BOUNDARY_MISMATCH")
    return {
        "status": "consistent_for_declared_scope",
        "scope": resolution.scope,
        "resolution_sha256": sha256_json(resolution.model_dump(mode="json")),
        "deferred_issue_ids": [
            d.issue_id for d in resolution.decisions if d.disposition == "defer_out_of_scope"
        ],
        "semantic_evidence_verified": False,
        "engineering_release_ready": False,
    }
