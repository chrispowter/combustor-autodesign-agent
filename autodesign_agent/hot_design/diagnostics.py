"""Bounded rebuilding of an evidenced current stage; numerical failure alone is not ownership."""

from pathlib import Path
from typing import Literal

from ..contracts import AgentId
from ..execution import read_json
from ..simulation.hot.contracts import HotModel, Name

CHECK_OWNERS = {
    "parameter_validation": ("A2", ("passed",)),
    "geometry_connectivity": ("A3", ("fluid_connectivity_checked",)),
    "mesh_quality": ("A4", ("declared_quality_passed",)),
    "injection_location": ("A4", ("all_inside",)),
    "periodic_gas": ("A4", ("ami", "passed")),
    "periodic_parcels": ("A4", ("periodic_parcels", "passed")),
    "parallel_parcels": ("A4", ("parallel_parcels", "passed")),
    "boundary_fields": ("A4", ("boundary_fields", "passed")),
    "passage_topology": ("A4", ("internal_control_surface_topology_validated",)),
    "passage_areas": ("A4", ("projected_aperture_areas_passed",)),
    "passage_resolution": ("A4", ("passed",)),
    "passage_control_volumes": ("A4", ("passed",)),
    "hot_region_resolution": ("A4", ("passed",)),
}


class HotRepairRequest(HotModel):
    candidate_id: Name
    owner_artifact_id: Name | None = None
    failed_check: Literal[
        "parameter_validation",
        "geometry_connectivity",
        "mesh_quality",
        "injection_location",
        "periodic_gas",
        "periodic_parcels",
        "parallel_parcels",
        "boundary_fields",
        "passage_topology",
        "passage_areas",
        "passage_resolution",
        "passage_control_volumes",
        "hot_region_resolution",
    ]
    evidence_file: Name
    action: Literal["rebuild_with_frozen_inputs"] = "rebuild_with_frozen_inputs"
    reason: Name
    retryable_with_same_inputs: bool = True


class HotStageFailure(ValueError):
    """Only deterministic hot services may emit this checked, task-bound proposal."""

    def __init__(self, request):
        self.request = HotRepairRequest.model_validate(request)
        super().__init__(
            f"HOT_STAGE_CHECK_FAILED:{self.request.failed_check}:{self.request.reason}"
        )


def verified_repair(state, artifact, store, traces, req):
    raw = artifact.data.get("repair_request")
    if raw is None or traces is None:
        return None
    request = HotRepairRequest.model_validate(raw)
    if request.owner_artifact_id is None:
        raise ValueError("HOT_REPAIR_OWNER_NOT_BOUND")
    owner_role, check_path = CHECK_OWNERS[request.failed_check]
    owner = (
        artifact
        if request.owner_artifact_id == artifact.artifact_id
        else store.get(state.task_id, request.owner_artifact_id)
    )
    if owner.agent_id.value != owner_role:
        raise ValueError("HOT_REPAIR_WRONG_OWNER_STAGE")
    if owner != artifact:
        latest = next(
            (
                store.get(state.task_id, i)
                for i in reversed(state.approved_artifact_ids)
                if store.get(state.task_id, i).agent_id.value == owner_role
            ),
            None,
        )
        if latest is None or latest.artifact_id != owner.artifact_id:
            raise ValueError("HOT_REPAIR_OWNER_IS_NOT_CURRENT")
    current = next(
        (
            store.get(state.task_id, i)
            for i in reversed(state.approved_artifact_ids)
            if store.get(state.task_id, i).agent_id == AgentId.A2
        ),
        None,
    )
    if not current or request.candidate_id != current.data["candidate_id"]:
        raise ValueError("HOT_REPAIR_CANDIDATE_NOT_CURRENT")
    root = Path(owner.data["execution_directory"]).resolve()
    evidence = Path(request.evidence_file).resolve()
    if not evidence.is_relative_to(root):
        raise ValueError("HOT_REPAIR_EVIDENCE_OUTSIDE_OWNER_OUTPUT")
    value = read_json(evidence)
    for key in check_path:
        value = value[key]
    if value is not False:
        raise ValueError("HOT_REPAIR_CHECK_DID_NOT_FAIL")
    if not request.retryable_with_same_inputs:
        return None
    used = 0
    for event in traces.read(state.task_id):
        if event.event_type.value == "review_recorded":
            review = event.payload["review"]
            used += review["decision"] == "REVISE" and any(
                issue["code"] == "HOT_FROZEN_STAGE_REBUILD"
                and request.candidate_id in issue["evidence_refs"]
                for issue in review["issues"]
            )
    if used >= req.max_stage_repairs_per_candidate:
        return None
    return {
        "target_agent": AgentId(owner_role),
        "request": request,
        "repairs_used": used,
        "budget": req.max_stage_repairs_per_candidate,
    }
