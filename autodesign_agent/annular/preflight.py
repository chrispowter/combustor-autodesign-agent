"""Offline input preflight. No model, CAD kernel, mesh generator or solver calls."""

import json
from pathlib import Path

from .._persistence import sha256_json
from .contracts import AnnularStudy
from .reference import audit_reference, load_reference
from .resolution import validate_resolution
from .assembly import assembly_layout


def inspect_study(payload):
    # Revalidate even pre-existing model instances: nested containers are mutable.
    raw = payload.model_dump(mode="json") if isinstance(payload, AnnularStudy) else payload
    study = AnnularStudy.model_validate(raw)
    blockers = [
        {"code": "UNRESOLVED_DESIGN_INPUT", "message": question}
        for question in [*study.basis.unresolved_questions, *study.design.unresolved_geometry]
    ]
    reference = load_reference()
    uses_reference = any(
        e.source_id == reference.source_id or e.source_sha256 == reference.source_sha256
        for e in [*study.basis.evidence, *study.design.evidence]
    )
    resolution_report = None
    if uses_reference or study.reference_resolution is not None:
        try:
            resolution_report = validate_resolution(study)
        except ValueError as exc:
            blockers.append(
                {
                    "code": "REFERENCE_BASELINE_NOT_RESOLVED",
                    "message": str(exc),
                    "audit": audit_reference(reference),
                }
            )
    data = study.model_dump(mode="json")
    return {
        "schema_version": "annular-preflight-v1",
        "study_sha256": sha256_json(data),
        "status": "blocked" if blockers else "contract_valid",
        "purpose": study.basis.purpose,
        "sector_operating_point": study.basis.sector_operating_point(),
        "target_branch_mass_flow_kg_s": {
            name: fraction * study.basis.air_mass_flow_full_kg_s / study.basis.sector_count
            for name, fraction in study.basis.target_air_split.items()
        },
        "blockers": blockers,
        "reference_resolution_check": resolution_report,
        "assembly_contract": "defined" if study.design.assembly else "not_supplied_wall_only",
        "checks": {"input_contract": True, "cad_geometry": False, "mesh": False, "cfd": False},
        "execution_ready": False,
        "engineering_release_ready": False,
        "limitations": [
            "目标支路流量仅用于比较，不能替代 CFD 测得的实际支路流量。",
            "只声明边界表面标识；实际几何面映射、流体连通性和孔间干涉尚未验证。",
            "当前只支持流体绝热研究合同，不支持金属壁温或共轭传热结论。",
            "本离线预检不包含 MAIN 确认和 A2 执行来源链，不能单独作为获准 A3 输入。",
        ],
    }


def prepare_study(payload, output_dir):
    study = AnnularStudy.model_validate(payload)
    report = inspect_study(study)
    content = {
        "study": study.model_dump(mode="json"),
        "preflight": report,
        "assembly_layout": assembly_layout(study),
    }
    # Include both contract and checker output in identity so changed checks cannot
    # accidentally reuse a previous package with the same design inputs.
    identity = sha256_json(content)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / ("annular-input-" + identity)
    if destination.is_symlink():
        raise ValueError("input package directory cannot be a symbolic link")
    destination.mkdir(exist_ok=True)
    path = destination / "input-package.json"
    text = json.dumps(content, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.read_text(encoding="utf-8") != text:
            raise ValueError("existing input package changed; refusing overwrite")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    return report | {"package_path": str(path), "package_sha256": identity}
