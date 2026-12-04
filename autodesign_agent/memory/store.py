"""Small local case store with idempotent publication and exact applicability filters."""

import json
from pathlib import Path
import re
import uuid

from .contracts import EvidenceBundle, ExperienceDrafts, ExperienceRecord, MemoryScope


def safe_key(value):
    # Stable filesystem identity, not an audit or source-content hash.
    return uuid.uuid5(uuid.NAMESPACE_URL, value).hex


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_drafts(drafts: ExperienceDrafts, bundle: EvidenceBundle):
    facts = {fact.ref: fact for fact in bundle.facts}
    for lesson in drafts.experiences:
        if len(lesson.evidence_refs) != len(set(lesson.evidence_refs)):
            raise ValueError("A8_DUPLICATE_EVIDENCE_REFERENCE")
        if not set(lesson.evidence_refs) <= set(facts):
            raise ValueError("A8_UNKNOWN_EVIDENCE_REFERENCE")
        cited = [facts[ref] for ref in lesson.evidence_refs]
        if lesson.outcome == "success" and not any(f.approved for f in cited):
            raise ValueError("A8_SUCCESS_REQUIRES_APPROVED_OBSERVATION")
        if lesson.outcome == "failure" and not any(f.status in {"invalid", "error", "failed", "STOP", "REJECT"} for f in cited):
            raise ValueError("A8_FAILURE_REQUIRES_RECORDED_FAILURE")


class CaseMemory:
    def __init__(self, root):
        self.root = Path(root)

    def publish(self, bundle, drafts, *, summary_task_id, artifact_id, review_id):
        """Called only after Harness approval; recovery repeats the same publication."""
        validate_drafts(drafts, bundle)
        facts = {fact.ref: fact for fact in bundle.facts}
        records = []
        for index, lesson in enumerate(drafts.experiences):
            record_id = safe_key(f"{bundle.source_runtime}:{bundle.project_id}:{bundle.source_revision}:{artifact_id}:{index}")
            record = ExperienceRecord(
                record_id=record_id, project_id=bundle.project_id,
                source_runtime=bundle.source_runtime,
                source_revision=bundle.source_revision, summary_task_id=summary_task_id,
                approved_artifact_id=artifact_id, review_id=review_id,
                scope=bundle.scope, lesson=lesson,
                evidence=[facts[ref] for ref in lesson.evidence_refs],
            )
            path = self.root / "cases" / (record_id + ".json")
            if path.exists():
                previous = ExperienceRecord.model_validate_json(path.read_text(encoding="utf-8"))
                # Withdrawal is not undone by recovering the original publishing task.
                if previous.model_copy(update={"status": "active", "withdrawal_reason": None}) != record:
                    raise ValueError("A8_RECORD_ID_CONFLICT")
                record = previous
            else:
                write_json(path, record.model_dump(mode="json"))
            records.append(record)
        return records

    def search(self, scope: MemoryScope, *, role=None, query="", exclude_project=None, limit=5):
        if not 1 <= limit <= 20:
            raise ValueError("MEMORY_SEARCH_LIMIT_MUST_BE_1_TO_20")
        matches = []
        words = set(re.findall(r"[\w]+", query.casefold()))
        for path in sorted((self.root / "cases").glob("*.json")):
            record = ExperienceRecord.model_validate_json(path.read_text(encoding="utf-8"))
            if record.status != "active" or record.project_id == exclude_project:
                continue
            fields = ("collection", "configuration", "fuel", "operating_condition", "regime",
                      "operating_point", "inputs", "knowledge_settings_id")
            if any(getattr(record.scope, key) != getattr(scope, key) for key in fields):
                continue
            if not set(record.scope.source_ids) <= set(scope.source_ids):
                continue
            if role is not None and role not in record.lesson.roles:
                continue
            text = (record.lesson.title + " " + record.lesson.observation).casefold()
            score = sum(word in text for word in words)
            if words and not score:
                continue
            matches.append((score, record.record_id, record))
        matches.sort(key=lambda item: (-item[0], item[1]))
        return [row[2] for row in matches[:limit]]

    def withdraw(self, record_id, reason):
        if not re.fullmatch(r"[a-f0-9]{32}", record_id) or not reason.strip():
            raise ValueError("MEMORY_WITHDRAW_REQUIRES_ID_AND_REASON")
        path = self.root / "cases" / (record_id + ".json")
        record = ExperienceRecord.model_validate_json(path.read_text(encoding="utf-8"))
        record = record.model_copy(update={"status": "withdrawn", "withdrawal_reason": reason})
        write_json(path, record.model_dump(mode="json"))
        return record
