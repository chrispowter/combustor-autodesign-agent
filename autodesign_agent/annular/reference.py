"""Read-only audit of curated report observations. Never selects a design value."""

import hashlib
import math
from collections import defaultdict
from pathlib import Path

from pydantic import Field

from ..contracts import ImmutableContractModel, Text
from .contracts import Digest, Finite, Name, Positive


class Observation(ImmutableContractModel):
    quantity: Name
    value: Finite | Text
    unit: Text
    pdf_page: int = Field(ge=1, strict=True)
    location: Text


class ReferenceRecord(ImmutableContractModel):
    source_id: Name
    title: Text
    source_sha256: Digest
    page_numbering: Text
    observations: list[Observation] = Field(min_length=1)
    air_split_percent: dict[Name, Positive] = Field(min_length=1)
    air_split_pdf_page: int = Field(ge=1, strict=True)
    missing_information: list[Text]


def load_reference():
    path = Path(__file__).resolve().parents[1] / "configs/annular.reference.json"
    return ReferenceRecord.model_validate_json(path.read_text(encoding="utf-8"))


def audit_reference(reference=None, source_path=None):
    reference = load_reference() if reference is None else ReferenceRecord.model_validate(reference)
    issues = []
    groups = defaultdict(list)
    for item in reference.observations:
        groups[item.quantity].append(item)
    for quantity, observations in groups.items():
        if len({(item.value, item.unit) for item in observations}) > 1:
            issues.append(
                {
                    "code": "REFERENCE_CONFLICT",
                    "issue_id": "conflict_" + quantity,
                    "quantity": quantity,
                    "candidates": [item.model_dump(mode="json") for item in observations],
                    "action": "核对原始依据并由用户确定设计基准，不自动选择候选值。",
                }
            )
    total = sum(reference.air_split_percent.values())
    if not math.isclose(total, 100, abs_tol=1e-8, rel_tol=0):
        issues.append(
            {
                "code": "AIR_SPLIT_NOT_CONSERVED",
                "issue_id": "air_split_conservation",
                "sum_percent": total,
                "pdf_page": reference.air_split_pdf_page,
                "action": "重新核算空气分配；禁止自动归一化。",
            }
        )
    issues.extend(
        {
            "code": "REFERENCE_INFORMATION_MISSING",
            "issue_id": f"missing_{index:02d}",
            "question": item,
        }
        for index, item in enumerate(reference.missing_information, start=1)
    )
    verified = False
    if source_path is not None:
        with Path(source_path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        verified = digest == reference.source_sha256
        if not verified:
            issues.append(
                {
                    "code": "REFERENCE_SOURCE_CHANGED",
                    "issue_id": "source_changed",
                    "actual_sha256": digest,
                }
            )
    return {
        "source_id": reference.source_id,
        "source_sha256": reference.source_sha256,
        "source_file_verified": verified,
        "status": "blocked" if issues else "audit_complete",
        "issues": issues,
        "air_split_percent": reference.air_split_percent,
        "air_split_sum_percent": total,
        "engineering_release_ready": False,
    }
