"""Join review inputs and persist explicitly submitted human decisions."""

import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from .dataset_quality import privacy_categories
from .dataset_review import CHECKS, read_objects, validate_review

DECISIONS = ("accept", "edit", "reject", "quarantine")
SUGGESTION_FIELDS = {
    "id", "human_review_required", "notes", "privacy_categories", "review_flags",
    "review_status", "source_en", "target_hi", "suggested_corrected_target_hi", "suggested_decision",
}
INPUT_NAMES = (
    "review_queue.jsonl", "decisions.template.jsonl", "bpcc_smoke_ai_suggestions.jsonl",
)


def _index(rows: list[dict], label: str) -> dict[str, dict]:
    indexed = {}
    for number, row in enumerate(rows, 1):
        key = row.get("id")
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"{label} row {number} has an invalid or duplicate ID.")
        indexed[key] = row
    return indexed


def match_inputs(queue, template, suggestions, expected_count: int = 100) -> dict[str, dict]:
    entries = _index(queue, "Queue")
    blanks = _index(template, "Template")
    advice = _index(suggestions, "AI suggestions") if suggestions is not None else None
    if (len(entries) != expected_count or entries.keys() != blanks.keys()
            or advice is not None and entries.keys() != advice.keys()):
        raise ValueError(f"Queue, template and AI suggestions must cover the same {expected_count} IDs.")
    records = {}
    for number, (key, row) in enumerate(entries.items(), 1):
        blank = blanks[key]
        expected = {
            "id": key, "reviewer": None, "decision": None, "error_categories": [],
            "checks": dict.fromkeys(CHECKS), "notes": None, "corrected_target_hi": None,
        }
        if blank != expected:
            raise ValueError(f"Template row matched to queue item {number} must be blank and use the human schema.")
        source, target = row.get("source_en"), row.get("target_hi")
        suggestion = advice[key] if advice is not None else {
            **row, "source_en": source, "target_hi": target,
            "suggested_decision": row.get("required_decision"), "notes": "",
            "suggested_corrected_target_hi": None,
        }
        decision = suggestion.get("suggested_decision")
        correction = suggestion.get("suggested_corrected_target_hi")
        notes = suggestion.get("notes")
        if advice is not None and (suggestion.keys() != SUGGESTION_FIELDS or decision not in DECISIONS
                or suggestion.get("human_review_required") is not True
                or suggestion.get("review_status") != "ai_suggestion_only" or not isinstance(notes, str)
                or (decision == "edit" and (not isinstance(correction, str) or not correction.strip()))
                or (decision != "edit" and correction is not None)):
            raise ValueError(f"Invalid AI suggestion for queue item {number}.")
        if any(key not in row for key in ("required_decision", "privacy_categories", "review_flags")):
            raise ValueError(f"Incomplete queue item {number}.")
        flags, privacy = row["review_flags"], row["privacy_categories"]
        if (not isinstance(flags, list) or not isinstance(privacy, list)
                or not all(isinstance(value, str) for value in flags + privacy)
                or flags != suggestion.get("review_flags") or privacy != suggestion.get("privacy_categories")):
            raise ValueError(f"Review metadata mismatch for queue item {number}.")
        required = row["required_decision"]
        if (source, target) != (suggestion.get("source_en"), suggestion.get("target_hi")):
            raise ValueError(f"Source pair mismatch for queue item {number}.")
        if required == "quarantine":
            if not privacy or decision != "quarantine" or source is not None or target is not None:
                raise ValueError(f"Invalid mandatory quarantine for queue item {number}.")
            # Preserve the quarantine without exposing source text or AI free text.
            notes = "Source and translation withheld by the privacy gate."
        elif (required is not None or privacy or not isinstance(source, str)
              or not source.strip() or not isinstance(target, str) or not target.strip()
              or privacy_categories(source, target)):
            raise ValueError(f"Invalid or privacy-flagged visible pair for queue item {number}.")
        if privacy_categories(notes, correction or ""):
            notes, correction = "AI text withheld by the privacy screen.", None
        audit_original = row.get("ai_audit_original_hi")
        if required is None and audit_original:
            if not isinstance(audit_original, str) or privacy_categories(audit_original, ""):
                raise ValueError(f"Invalid original Hindi for audit item {number}.")
            notes += ("\n\n" if notes else "") + "Original draft before AI review\n" + audit_original
            notes += "\n\nHuman audit reasons\n" + ", ".join(row["review_reasons"])
        records[key] = {
            "id": key, "source_en": source, "target_hi": target,
            "required_decision": required, "review_flags": flags, "privacy_categories": privacy,
            "suggested_decision": decision, "suggested_corrected_target_hi": correction, "ai_notes": notes,
            "is_ai_audit": required is None and bool(audit_original),
            **{field: row[field] for field in ("mode", "domain", "required_facts") if field in row},
        }
    return records


class ReviewSession:
    def __init__(self, directory: Path, suggestions_path: Path | None = None) -> None:
        self.directory = directory
        manifest = json.loads((directory / "manifest.json").read_bytes())
        self.review_scope = manifest.get("review_scope")
        inputs = {name: (directory / name).read_bytes() for name in INPUT_NAMES[:2]}
        if suggestions_path is None and (directory / INPUT_NAMES[2]).is_file():
            suggestions_path = directory / INPUT_NAMES[2]
        if suggestions_path is not None:
            inputs[INPUT_NAMES[2]] = suggestions_path.read_bytes()
        self.input_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()}
        if any(self.input_hashes[name] != manifest["output_sha256"][name] for name in INPUT_NAMES[:2]):
            raise ValueError("The original queue or template does not match the review manifest.")
        queue, template = [read_objects(inputs[name], name) for name in INPUT_NAMES[:2]]
        suggestions = read_objects(inputs[INPUT_NAMES[2]], "AI suggestions") if suggestions_path else None
        self.records = match_inputs(queue, template, suggestions, manifest.get("candidate_count", 100))
        self.progress_path = directory / "decisions.progress.json"
        self.output_path = directory / "decisions.completed.jsonl"
        self._saved_bytes = self.progress_path.read_bytes() if self.progress_path.exists() else None
        self.decisions: dict[str, dict] = {}
        self.history: list[dict] = []
        if self._saved_bytes is not None:
            saved = json.loads(self._saved_bytes)
            if saved.get("schema_version") != 1 or saved.get("inputs") != self.input_hashes:
                raise ValueError("Saved progress belongs to a different version of the review inputs.")
            decisions = _index(saved["decisions"], "Saved progress")
            for decision in decisions.values():
                self._validate(decision)
            self.decisions = decisions
            self.history = saved.get("history", [])

    def _validate(self, decision: dict) -> None:
        key = decision["id"]
        if key not in self.records:
            raise ValueError("Decision ID is missing from the review queue.")
        record = self.records[key]
        if record["required_decision"] == "quarantine" and decision["decision"] != "quarantine":
            raise ValueError("This record requires a human quarantine decision.")
        candidate = {
            "id": key, "source_en": record["source_en"] or "", "target_hi": record["target_hi"] or "",
            "review_flags": record["review_flags"],
        }
        validate_review([candidate], [decision])
        if privacy_categories(decision.get("notes") or "", ""):
            raise ValueError("Remove sensitive details from the human notes.")

    def _assert_current(self) -> None:
        on_disk = self.progress_path.read_bytes() if self.progress_path.exists() else None
        if on_disk != self._saved_bytes:
            raise ValueError("Review progress changed on disk. Reopen the reviewer before continuing.")

    def save(self, decision: dict) -> None:
        if self.output_path.exists():
            raise ValueError("Completed decisions were already exported. This queue is read-only.")
        self._validate(decision)
        self._persist([decision])

    def unresolved_conflicts(self) -> set[str]:
        pending = set()
        for event in self.history:
            key = event["decision"]["id"]
            if "legacy_conflict" in event:
                pending.add(key)
            else:
                pending.discard(key)
        return pending

    def import_verified(self, decisions: list[dict], evidence: dict) -> tuple[int, int]:
        """Carry forward identical candidates' existing human decisions with provenance."""
        additions = []
        conflicts = []
        recorded = {event["decision"]["id"] for event in self.history if "legacy_conflict" in event}
        for decision in decisions:
            self._validate(decision)
            existing = self.decisions.get(decision["id"])
            if existing is None:
                additions.append(decision)
            elif existing != decision and decision["id"] not in recorded and not self.output_path.exists():
                conflicts.append({
                    "saved_at_utc": datetime.now(timezone.utc).isoformat(), "decision": existing,
                    "legacy_conflict": decision, "reconciled_from": evidence,
                })
        if additions or conflicts:
            self._persist(additions, evidence=evidence, conflicts=conflicts)
        return len(additions), len(conflicts)

    def _persist(self, decisions: list[dict], *, evidence: dict | None = None,
                 conflicts: tuple | list = ()) -> None:
        self._assert_current()
        updated = {**self.decisions, **{decision["id"]: decision for decision in decisions}}
        history = [*self.history, *conflicts, *({
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "previous": self.decisions.get(decision["id"]),
            "decision": decision,
            **({"reconciled_from": evidence} if evidence is not None else {}),
        } for decision in decisions)]
        data = (json.dumps({
            "schema_version": 1, "inputs": self.input_hashes, "decisions": list(updated.values()),
            "history": history,
        }, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        with NamedTemporaryFile(dir=self.directory, prefix=".review-", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            temporary.write_bytes(data)
            self._assert_current()
            os.replace(temporary, self.progress_path)
        finally:
            temporary.unlink(missing_ok=True)
        self._saved_bytes = data
        self.decisions = updated
        self.history = history

    def counts(self) -> Counter:
        counts = Counter(row["decision"] for row in self.decisions.values())
        counts["pending"] = len(self.records) - len(self.decisions)
        return counts

    def filtered_ids(self, selected_filter: str, mode="", domain="") -> list[str]:
        conflicts = self.unresolved_conflicts()
        return [key for key, row in self.records.items()
                if (not mode or row.get("mode") == mode) and (not domain or row.get("domain") == domain) and (
            selected_filter == "All records"
            or selected_filter == "Pending" and (key not in self.decisions or key in conflicts)
            or selected_filter == "Reconciliation holds" and key in conflicts
            or selected_filter == "Completed" and key in self.decisions
            or selected_filter == "Suggested edits" and row["suggested_decision"] == "edit"
            or selected_filter == "Rejected" and self.decisions.get(key, {}).get("decision") == "reject"
            or selected_filter == "Quality flags" and row["review_flags"]
        )]

    def export(self) -> Path:
        self._assert_current()
        if self.unresolved_conflicts():
            raise ValueError("Re-review the reconciliation holds before exporting decisions.")
        if self.counts()["pending"]:
            raise ValueError("A saved human decision is required for every candidate before export.")
        if self.review_scope in {"training_risk_priority", "training_risk_sample"}:
            from .training_risk import finding

            for key, decision in self.decisions.items():
                try:
                    finding(decision, strict=True)
                except ValueError as exc:
                    raise ValueError(f"{key}: {exc}") from exc
        data = "".join(
            json.dumps(self.decisions[key], ensure_ascii=False) + "\n" for key in self.records
        ).encode("utf-8")
        # Exclusive creation preserves any prior completed human decisions.
        with self.output_path.open("xb") as stream:
            stream.write(data)
        return self.output_path
