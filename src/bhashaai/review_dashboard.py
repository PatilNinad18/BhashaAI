"""Scope-specific progress and evidence checks for the staged review batches."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .dataset_build import APPROVED_SHA256, bundle_rows
from .dataset_quality import privacy_categories
from .dataset_review import load_review_bundle, read_objects, validate_review
from .review_session import ReviewSession

ROOTS = {
    "training": "phase2b2-training-v1",
    "validation": "phase2b2-validation-v1",
    "test": "phase2b2-heldout-test-v1",
}
SCOPES = {
    "training": {"training_candidates", "secondary_assessment"},
    "validation": {"validation_references"},
    "test": {"test_references"},
}
TARGETS = {
    "training": {"translate": 1800, "simplify": 400, "explain": 300},
    "validation": {"translate": 180, "simplify": 40, "explain": 30},
    "test": {"translate": 30, "simplify": 30, "explain": 30},
}
COHORT_TARGETS = {"everyday": 1000, "domain_notice": 500, "factual_challenge": 300}
TRACK_ORDER = ("bpcc", "translate", "simplify", "explain", "secondary_assessment")


def content_hash(row: dict) -> str:
    fields = (
        "id", "mode", "domain", "source_en", "target_hi", "source_id", "source_family_id",
        "required_facts", "provenance", "authoring_method", "translation_cohort",
    )
    text = json.dumps({key: row.get(key) for key in fields}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def completed_decisions(session: ReviewSession) -> tuple[list[dict], str]:
    data = session.output_path.read_bytes()
    rows = read_objects(data, "Completed decisions")
    indexed = {row["id"]: row for row in rows}
    if (len(rows) != len(indexed) or indexed != session.decisions or indexed.keys() != session.records.keys()
            or session.unresolved_conflicts()):
        raise ValueError("Completed export differs from saved human decisions or lacks full coverage.")
    return rows, hashlib.sha256(data).hexdigest()


@dataclass
class Batch:
    path: Path
    scope: str
    candidates: dict
    manifest: dict
    session: ReviewSession
    approved: dict
    exported: bool
    validated: bool

    @property
    def pending(self) -> int:
        return len(self.candidates) - len(self.session.decisions) + len(self.session.unresolved_conflicts())

    @property
    def status(self) -> str:
        if self.pending:
            return "In progress" if self.session.decisions else "Pending"
        if self.validated:
            return "Validated"
        return "Awaiting validation" if self.exported else "Ready to export"


def validated_approvals(directory: Path, candidates: dict, manifest: dict,
                        decisions: list[dict], decisions_hash: str) -> dict[str, dict]:
    approved, output, _ = bundle_rows(directory, "human_approved_candidates.jsonl")
    audit, _, _ = bundle_rows(directory, "decision_audit.jsonl")
    expected, expected_audit = validate_review(list(candidates.values()), decisions)
    expected_by_id = {row["id"]: row for row in expected}
    actual = {row["id"]: row for row in approved}
    if (len(actual) != len(approved) or len(audit) != len(expected_audit)
            or output.get("status") != "review_decisions_validated"
            or output.get("input_candidates_sha256") != manifest["output_sha256"]["candidates.jsonl"]
            or output.get("decisions_sha256") != decisions_hash
            or output.get("review_scope") != manifest.get("review_scope", "training_candidates")
            or output.get("human_approved_count") != len(actual)
            or actual.keys() != expected_by_id.keys()
            or {row["id"]: row for row in audit} != {row["id"]: row for row in expected_audit}):
        raise ValueError("Validated export does not match the batch and its human decision evidence.")
    for key, row in actual.items():
        other = expected_by_id[key]
        if (content_hash(row) != content_hash(other)
                or any(row.get(field) != other.get(field) for field in (
                    "review_status", "reviewer", "review_decision", "review_error_categories", "provenance",
                ))):
            raise ValueError("Validated candidate content or reviewer evidence differs.")
        if other.get("eligibility_hold"):
            actual[key] = {**row, "eligibility_hold": other["eligibility_hold"]}
    return actual


def load_batch(path: Path, allowed_scopes: set[str]) -> Batch:
    rows, manifest = load_review_bundle(path / "bundle")
    scope = manifest["review_scope"]
    if scope not in allowed_scopes:
        raise ValueError("Batch manifest declares a different review scope.")
    directory = path / "queue"
    queue_manifest = json.loads((directory / "manifest.json").read_bytes())
    linked = {manifest["output_sha256"]["candidates.jsonl"], manifest.get("input_candidates_sha256")}
    if (queue_manifest.get("review_scope") != scope
            or queue_manifest.get("input_candidates_sha256") not in linked - {None}):
        raise ValueError("Queue manifest is not linked to this review scope and candidate bundle.")
    session = ReviewSession(directory)
    candidates = {row["id"]: row for row in rows}
    if session.records.keys() != candidates.keys():
        raise ValueError("Queue IDs do not match its candidate bundle.")
    for key, row in session.records.items():
        candidate = candidates[key]
        private = privacy_categories(candidate["source_en"], candidate["target_hi"])
        fields = ("mode", "domain") if private else ("source_en", "target_hi", "mode", "domain", "required_facts")
        if (row["privacy_categories"] != private or any(row.get(field) != candidate.get(field) for field in fields)
                or private and row.get("required_facts")):
            raise ValueError("Visible queue content differs from its candidate bundle.")
    exported = session.output_path.exists()
    validated = (path / "reviewed").exists()
    approved = {}
    if exported:
        decisions, checksum = completed_decisions(session)
        if validated:
            approved = validated_approvals(path / "reviewed", candidates, manifest, decisions, checksum)
    elif validated:
        raise ValueError("Validated output has no completed decision export.")
    return Batch(path, scope, candidates, manifest, session, approved, exported, validated)


def scan(root: Path, scope: str) -> list[Batch]:
    base = root / "review" / ROOTS[scope]
    paths = sorted((path.parent for path in base.glob("*/*/bundle")), key=lambda path: (
        TRACK_ORDER.index(path.parent.name) if path.parent.name in TRACK_ORDER else len(TRACK_ORDER),
        path.parent.name, path.name,
    ))
    if not paths:
        raise ValueError("No staged batches were found for this review scope.")
    return [load_batch(path, SCOPES[scope]) for path in paths]


def next_batch(batches: list[Batch]) -> Batch | None:
    return next((item for item in batches if item.pending and item.session.decisions),
                next((item for item in batches if item.pending), None))


def legacy_evidence(root: Path):
    old = root / "review" / "phase2b-simplify-batch-001"
    rows, manifest = load_review_bundle(old)
    session = ReviewSession(old.with_name(old.name + "-queue"))
    decisions, sha = completed_decisions(session)
    validate_review(rows, decisions)
    by_id = {row["id"]: row for row in rows}
    reviewed = old.with_name(old.name + "-reviewed")
    validated = validated_approvals(reviewed, by_id, manifest, decisions, sha) if reviewed.exists() else {}
    return by_id, decisions, validated, {
        "candidate_file_sha256": manifest["output_sha256"]["candidates.jsonl"],
        "decisions_sha256": sha,
        "queue": str(session.directory),
    }


def reconcile_legacy(root: Path) -> tuple[int, int]:
    candidates, decisions, _, evidence = legacy_evidence(root)
    by_id = {row["id"]: row for row in decisions}
    matching = []
    total = set()
    for batch in scan(root, "training"):
        if batch.scope != "training_candidates":
            continue
        overlap = by_id.keys() & batch.candidates.keys()
        if any(content_hash(candidates[key]) != content_hash(batch.candidates[key]) for key in overlap):
            raise ValueError("Legacy ID matches a candidate whose content has changed.")
        if overlap & total:
            raise ValueError("A legacy ID appears in multiple expanded training batches.")
        matching.append((batch, [row for key, row in by_id.items() if key in overlap]))
        total.update(overlap)
    if total != by_id.keys():
        raise ValueError("Incomplete legacy review coverage in the expanded training batches.")
    imported = conflicts = 0
    for batch, rows in matching:
        if rows:
            added, held = batch.session.import_verified(rows, evidence)
            imported += added
            conflicts += held
    return imported, conflicts


def translation_cohort(row: dict) -> str:
    if row.get("translation_cohort") == "factual_challenge":
        return "factual_challenge"
    if row.get("authoring_method") == "publisher_parallel_corpus" and row.get("domain") == "everyday":
        return "everyday"
    return "domain_notice"


def progress(root: Path, scope: str, batches: list[Batch]) -> dict:
    approved = {}
    pending_decisions = Counter()
    conflicts = 0
    for batch in batches:
        if batch.scope == "secondary_assessment":
            continue
        for key, row in batch.approved.items():
            if key in approved:
                raise ValueError("Validated batches contain duplicate candidate IDs.")
            approved[key] = row
        pending_decisions.update(batch.session.counts())
        conflicts += len(batch.session.unresolved_conflicts())

    inherited = holds = legacy_verified = 0
    if scope == "training":
        original, _, checksum = bundle_rows(root / "review/bpcc-smoke-reviewed-v2.2", "human_approved_candidates.jsonl")
        staged, _, _ = bundle_rows(root / "candidates/phase2b2-training-v1", "previously_reviewed.jsonl")
        originals = {row["id"]: row for row in original}
        if (checksum != APPROVED_SHA256 or originals.keys() != {row["id"] for row in staged}
                or any(any(row[field] != originals[row["id"]][field]
                           for field in ("mode", "source_en", "target_hi", "provenance", "reviewer", "review_decision", "review_status"))
                       for row in staged)):
            raise ValueError("Inherited approved candidate evidence differs from the verified checkpoint.")
        inherited = len(staged)
        holds = sum(bool(row.get("eligibility_hold")) for row in staged)
        if approved.keys() & originals.keys():
            raise ValueError("An inherited candidate appears in a validated training batch.")
        approved.update((row["id"], row) for row in staged if not row.get("eligibility_hold"))
        legacy, decisions, validated, _ = legacy_evidence(root)
        current = {key: (row, batch.session.decisions.get(key))
                   for batch in batches if batch.scope == "training_candidates"
                   for key, row in batch.candidates.items()}
        for decision in decisions:
            key = decision["id"]
            candidate, saved = current.get(key, (None, None))
            if candidate is None or content_hash(candidate) != content_hash(legacy[key]):
                raise ValueError("Legacy candidate content differs in the current queue.")
            if saved == decision and key in validated:
                if key in approved and content_hash(approved[key]) != content_hash(validated[key]):
                    raise ValueError("Legacy and current validated targets disagree.")
                approved.setdefault(key, validated[key])
                legacy_verified += 1

    holds += sum(bool(row.get("eligibility_hold")) for row in approved.values())
    eligible = [row for row in approved.values() if not row.get("eligibility_hold")]
    by_mode = Counter(row["mode"] for row in eligible)
    cohort = Counter(translation_cohort(row) for row in eligible if row["mode"] == "translate")
    next_item = next_batch(batches)
    return {
        "scope": scope, "batches": len(batches), "inherited_approvals": inherited,
        "eligibility_holds": holds, "validated_legacy_subset": legacy_verified,
        "reconciliation_holds": conflicts,
        "saved_decisions": {key: pending_decisions[key] for key in ("accept", "edit", "reject", "quarantine")},
        "pending_records": pending_decisions["pending"],
        "mode": {mode: {"validated": by_mode[mode], "remaining": max(0, target - by_mode[mode])}
                 for mode, target in TARGETS[scope].items()},
        "translate_cohorts": {key: {"validated": cohort[key], "remaining": max(0, target - cohort[key])}
                              for key, target in COHORT_TARGETS.items()} if scope == "training" else {},
        "next_unfinished": str(next_item.path) if next_item else None,
        "awaiting_validation": [str(item.path) for item in batches if item.exported and not item.validated],
        "secondary_pending": sum(item.pending for item in batches if item.scope == "secondary_assessment"),
    }
