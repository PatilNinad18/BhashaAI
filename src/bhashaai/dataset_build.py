"""Reserve evaluation families and construct Phase 2B review candidates on CPU."""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

from .dataset_quality import (
    SourceIndex, check_cross_split, clean, privacy_categories, quality_issue, review_flags, source_key,
)
from .dataset_review import bilingual_review_rows, measure_tokens, read_in22, read_objects, write_jsonl_bundle
from .prepare_data import REVISION, _protect, _read_protected
from .prompts import Mode

MODES = tuple(mode.value for mode in Mode)
DOMAINS = ("education", "scholarships", "payments", "government", "utilities",
           "employment", "support", "everyday")
CHALLENGES = ("named_entities", "deadlines", "amounts", "negation", "conditions",
              "modality", "missing_information", "long_notice", "natural_hindi", "format_control")
TOPICS = {
    "scholarships": r"scholarship|bursary|fellowship",
    "education": r"school|classroom|student|admission|library|course|exam|tuition",
    "payments": r"bank|pay(?:ment)?|invoice|refund|rupees|deposit",
    "government": r"government|certificate|passport|municipal|permit|council",
    "utilities": r"water supply|electricity|power outage|meter|maintenance",
    "employment": r"employee|interview|salary|resume|leave request|work shift|contract",
    "support": r"customer|delivery|ticket|order|replacement|service desk",
}
ASSISTANT = re.compile(r"\b(?:alexa|playlist|podcast|brightness|alarm|smart plug|tweet|play a song)\b", re.I)
APPROVED_SHA256 = "fe46895500d406a9e0bfb9e4932c0879edde5ba9f6ede139f37c422491447d01"
DISAGREEMENTS = {
    "bpcc-daily-hin-2": "The edit reads the English as a typo for manager. The literal reading names a feeding trough. Confirm intended sense.",
    "bpcc-daily-hin-44": "The English operation is underspecified. The retained Hindi makes division explicit.",
    "bpcc-daily-hin-91": "The English is malformed. The retained question supplies an inferred calendar query while preserving July 2.",
    "bpcc-daily-hin-96": "The retained Hindi preserves the requested action, this song, and the favorites playlist. Phrasing can be checked separately.",
    "bpcc-daily-hin-101": "The retained Hindi preserves the fragment and possessive. The kind of party and intended action remain unspecified.",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bundle_rows(path: Path, name: str) -> tuple[list[dict], dict, str]:
    manifest = json.loads((path / "manifest.json").read_bytes())
    data = (path / name).read_bytes()
    checksum = digest(data)
    if checksum != manifest["output_sha256"][name]:
        raise ValueError(f"Bundle hash mismatch for {name}.")
    rows = read_objects(data, name)
    index(rows)
    return rows, manifest, checksum


def index(rows: list[dict]) -> dict[str, dict]:
    result = {row["id"]: row for row in rows}
    if len(rows) != len(result) or any(not isinstance(key, str) or not key for key in result):
        raise ValueError("Invalid or duplicate record ID.")
    return result


def audit_smoke(reviewed: Path, review_dir: Path) -> tuple[list[dict], list[dict], dict]:
    approved, manifest, checksum = bundle_rows(reviewed, "human_approved_candidates.jsonl")
    audit, _, _ = bundle_rows(reviewed, "decision_audit.jsonl")
    human = (review_dir / "decisions.completed.jsonl").read_bytes()
    ai = (review_dir / "bpcc_smoke_ai_suggestions.jsonl").read_bytes()
    decisions = index(read_objects(human, "completed decisions"))
    suggestions = index(read_objects(ai, "AI suggestions"))
    original_audit = index(audit)
    if (checksum != APPROVED_SHA256 or digest(human) != manifest["decisions_sha256"]
            or (len(approved), len(decisions)) != (99, 100)
            or decisions.keys() != suggestions.keys() or decisions.keys() != original_audit.keys()):
        raise ValueError("Smoke-review evidence does not match the verified checkpoint.")
    expected = {key for key, row in decisions.items() if row["decision"] in ("accept", "edit")}
    if index(approved).keys() != expected:
        raise ValueError("Approved candidate IDs disagree with the decision audit.")
    for key, row in decisions.items():
        if (original_audit[key]["decision"], original_audit[key]["error_categories"]) != (
            row["decision"], row["error_categories"]
        ):
            raise ValueError("Decision audit disagrees with the original human record.")
    for row in approved:
        key = row["id"]
        decision = decisions[key]
        suggested = suggestions[key]
        expected_target = (
            clean(decision["corrected_target_hi"]) if decision["decision"] == "edit" else suggested["target_hi"]
        )
        if (row["review_status"] != "human_approved" or row["review_decision"] != decision["decision"]
                or row["source_en"] != suggested["source_en"] or row["target_hi"] != expected_target
                or quality_issue(row["source_en"], row["target_hi"])):
            raise ValueError("An approved smoke candidate failed provenance or quality verification.")
    differences = [row for row in approved if suggestions[row["id"]]["suggested_decision"] == "reject"]
    if {row["id"] for row in differences} != DISAGREEMENTS.keys():
        raise ValueError("Unexpected set of AI rejection disagreements.")
    secondary = [{"id": row["id"], "human_decision": row["review_decision"], "ai_suggestion": "reject",
                  "secondary_note": DISAGREEMENTS[row["id"]]}
                 for row in differences]
    comparison = Counter(f'{suggestions[key]["suggested_decision"]}->{row["decision"]}'
                         for key, row in decisions.items())
    return approved, secondary, {
        "approved_sha256": checksum, "human_decisions_sha256": digest(human),
        "ai_suggestions_sha256": digest(ai), "decisions": dict(Counter(r["decision"] for r in decisions.values())),
        "ai_vs_human": dict(sorted(comparison.items())), "all_reviewed_ids": sorted(decisions),
    }


def reserve(plan: Path, diagnostics: Path, in22: Path, output: Path) -> None:
    sources, _, _ = _read_protected(diagnostics, [])
    for _, rows in read_in22(in22, REVISION):
        _protect(rows, sources, set())
    groups = defaultdict(list)
    with plan.open(encoding="utf-8-sig", newline="") as stream:
        for row_number, row in enumerate(csv.DictReader(stream, delimiter="\t"), 1):
            kind, domain, challenge = (row[key] for key in ("group", "domain", "challenge"))
            source = clean(row["source_en"])
            if (kind not in ("val_core", "val_extra", "test") or domain not in DOMAINS
                    or challenge not in CHALLENGES or not re.search(r"[A-Za-z]", source)
                    or sources.match(source_key(source))):
                raise ValueError(f"Invalid or overlapping evaluation source at row {row_number}.")
            if privacy_categories(source, ""):
                raise ValueError(f"Privacy issue in evaluation source at row {row_number}.")
            sources.add(source_key(source))
            sequence = len(groups[kind]) + 1
            key = f"eval-{kind}-{sequence:03}"
            modes = MODES if kind == "test" or kind == "val_core" and sequence <= 30 else (
                MODES[:2] if kind == "val_core" else MODES[:1]
            )
            groups[kind].append({
                "id": key, "source_id": key, "source_family_id": key, "source_en": source,
                "domain": domain, "challenge": challenge, "reserved_modes": list(modes),
                "authoring_method": "ai_generated_fictional", "review_status": "source_draft",
            })
    if {key: len(value) for key, value in groups.items()} != {"val_core": 40, "val_extra": 140, "test": 30}:
        raise ValueError("Evaluation plan must contain 40 core validation, 140 extra validation and 30 test sources.")
    validation = groups["val_core"] + groups["val_extra"]
    test = groups["test"]
    check_cross_split({"validation": validation, "test": test})
    files = {"validation_sources.jsonl": validation, "test_sources.jsonl": test}
    write_jsonl_bundle(output, files, {
        "schema_version": 1, "status": "reserved_source_drafts", "plan_sha256": digest(plan.read_bytes()),
        "mode_slots": {name: dict(Counter(mode for row in rows for mode in row["reserved_modes"]))
                       for name, rows in files.items()},
        "challenge_counts": {name: dict(Counter(row["challenge"] for row in rows)) for name, rows in files.items()},
        "domain_counts": {name: dict(Counter(row["domain"] for row in rows)) for name, rows in files.items()},
    })


def extra_flags(source: str, target: str) -> list[str]:
    flags = review_flags(source, target)
    if source.endswith("?") and not target.endswith(("?", "？")):
        flags.append("question_intent_check")
    if re.search(r"\b(?:must|required|optional|may choose|unless|except)\b", source, re.I):
        flags.append("modality_or_exception_check")
    if re.search(r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", source, re.I):
        flags.append("weekday_check")
    if re.search(r"(\S+(?:\s+\S+){0,2})\s+\1\s+\1", target, re.I):
        flags.append("repetition_check")
    return flags


def custom_rows(path: Path) -> list[dict]:
    rows = read_objects(path.read_bytes(), "custom training candidates")
    by_mode = {mode: SourceIndex() for mode in MODES}
    for number, row in enumerate(rows, 1):
        for key in ("id", "source_id", "source_family_id", "source_en", "target_hi"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Custom row {number}: missing {key}.")
        if (row.get("mode") not in MODES or row.get("domain") not in DOMAINS
                or row.get("authoring_method") not in ("ai_generated_fictional", "ai_assisted", "human_authored")
                or row.get("review_status") != "not_reviewed_by_bhashaai"
                or not isinstance(row.get("provenance"), dict) or not row["provenance"]
                or not isinstance(row.get("required_facts"), list) or not row["required_facts"]
                or not all(isinstance(fact, str) and fact.strip() for fact in row["required_facts"])):
            raise ValueError(f"Custom row {number}: invalid domain, review status, facts or provenance.")
        row["source_en"], row["target_hi"] = clean(row["source_en"]), clean(row["target_hi"])
        issue = quality_issue(row["source_en"], row["target_hi"])
        if issue:
            raise ValueError(f"Custom row {number} failed quality validation ({issue}).")
        if privacy_categories(" ".join(row["required_facts"]), ""):
            raise ValueError(f"Custom row {number}: privacy issue in required facts.")
        key = source_key(row["source_en"])
        if by_mode[row["mode"]].match(key):
            raise ValueError(f"Custom row {number}: duplicate source within the same mode.")
        by_mode[row["mode"]].add(key)
        row["quality_flags"] = row["review_flags"] = extra_flags(row["source_en"], row["target_hi"])
    index(rows)
    return rows


def classify(source: str) -> str:
    return next((domain for domain, pattern in TOPICS.items()
                 if re.search(fr"\b(?:{pattern})", source, re.I)), "everyday")


def bpcc_row(row: dict) -> dict:
    source, target = row["source_en"], row["target_hi"]
    flags = list(dict.fromkeys(row["review_flags"] + extra_flags(source, target)))
    return {
        **row, "source_family_id": row["source_id"], "domain": classify(source),
        "required_facts": [],
        "authoring_method": "publisher_parallel_corpus",
        "review_flags": flags, "quality_flags": flags,
    }


def select_bpcc(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """Round-robin the available domains, favor longer messages and cap assistant prompts."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["domain"]].append(row)
    queues = {}
    for domain, pool in buckets.items():
        ordered = sorted(pool, key=lambda row: (
            bool(ASSISTANT.search(row["source_en"])),
            len(row["source_en"].split()) < 12,
            digest(f'{seed}:{row["id"]}'.encode()),
        ))
        queues[domain] = deque(ordered)
    selected, assistant = [], 0
    while len(selected) < limit and any(queues.values()):
        for domain in DOMAINS:
            if len(selected) >= limit:
                break
            queue = queues.get(domain)
            while queue:
                row = queue.popleft()
                is_assistant = bool(ASSISTANT.search(row["source_en"]))
                if is_assistant and assistant >= limit // 20:
                    continue
                assistant += is_assistant
                selected.append(row)
                break
    return selected


def build(args) -> dict:
    validation, _, val_hash = bundle_rows(args.reservation, "validation_sources.jsonl")
    test, _, test_hash = bundle_rows(args.reservation, "test_sources.jsonl")
    if (len(validation), len(test)) != (180, 30):
        raise ValueError("The complete validation and test source reservations are required.")
    sources, targets, protection = _read_protected(
        args.diagnostics, [args.reservation / name for name in ("validation_sources.jsonl", "test_sources.jsonl")]
    )
    for metadata, records in read_in22(args.in22, REVISION):
        protection.append({**metadata, "rows": _protect(records, sources, targets)})
    approved, secondary, audit = audit_smoke(args.reviewed, args.smoke_review)
    pool, pool_manifest, pool_hash = bundle_rows(args.pool, "candidates.jsonl")
    if len(pool) != pool_manifest["selected_for_review"]:
        raise ValueError("Full-pool candidate count does not match its manifest.")
    seen_ids = set(audit["all_reviewed_ids"])
    local_index = SourceIndex()

    def protected(row: dict) -> bool:
        return bool(sources.match(source_key(row["source_en"])) or source_key(row["target_hi"]) in targets)

    existing = []
    for row in approved:
        if not protected(row):
            retained = bpcc_row(row)
            if row["id"] in DISAGREEMENTS:
                retained["eligibility_hold"] = "secondary_human_assessment"
            existing.append(retained)
            local_index.add(source_key(row["source_en"]))
    held = [row["id"] for row in approved if protected(row)]
    custom = custom_rows(args.custom)
    for row in custom:
        if protected(row) or local_index.match(source_key(row["source_en"])):
            raise ValueError("A custom training candidate overlaps reviewed or protected material.")
    for row in custom:
        local_index.add(source_key(row["source_en"]))
    unreviewed = []
    skipped = Counter()
    for row in pool:
        if row["id"] in seen_ids or local_index.match(source_key(row["source_en"])):
            skipped["reviewed_id_or_source"] += 1
        elif protected(row):
            skipped["protected_overlap"] += 1
        elif quality_issue(row["source_en"], row["target_hi"]):
            skipped["quality_recheck"] += 1
        else:
            unreviewed.append(bpcc_row(row))
    bpcc = select_bpcc(unreviewed, args.limit, args.seed)
    combined = existing + bpcc + custom
    index(combined)
    family_by_source = {}
    for row in combined:
        key = source_key(row["source_en"])
        if family_by_source.setdefault(key, row["source_family_id"]) != row["source_family_id"]:
            raise ValueError("One normalized source has more than one training family.")
    check_cross_split({"training_candidates": combined, "validation": validation, "test": test})
    tokenizer = measure_tokens(combined, args.tokenizer_config, 512)
    for row in combined:
        row["token_budgets"] = {str(n): row["qwen_tokens"]["complete"] <= n for n in (256, 512)}
    pending = bpcc + custom
    files = {
        "previously_reviewed.jsonl": existing,
        "candidates.jsonl": pending,
        "bilingual_review.jsonl": bilingual_review_rows(pending),
        "smoke_secondary_audit.jsonl": secondary,
    }
    return write_jsonl_bundle(args.output, files, {
        "schema_version": 1, "status": "candidate_review_pending", "training_eligible": False,
        "pool_sha256": pool_hash, "validation_sources_sha256": val_hash, "test_sources_sha256": test_hash,
        "custom_input_sha256": digest(args.custom.read_bytes()), "smoke_audit": audit,
        "held_reviewed_for_overlap": held, "selected_for_review": len(pending),
        "held_for_secondary_assessment": [row["id"] for row in existing if "eligibility_hold" in row],
        "selection_seed": args.seed, "bpcc_candidate_limit": args.limit, "bpcc_selected": len(bpcc),
        "bpcc_domain_counts": dict(Counter(row["domain"] for row in bpcc)),
        "bpcc_assistant_commands": sum(bool(ASSISTANT.search(row["source_en"])) for row in bpcc),
        "bpcc_longer_12_words": sum(len(row["source_en"].split()) >= 12 for row in bpcc),
        "bpcc_excluded_before_selection": dict(skipped),
        "custom_modes": dict(Counter(row["mode"] for row in custom)),
        "review_status": dict(Counter(row["review_status"] for row in combined)),
        "within_token_budget": {str(n): sum(row["token_budgets"][str(n)] for row in combined)
                                for n in (256, 512)},
        "protected_inputs": protection, "tokenization": tokenizer,
    })


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    hold = commands.add_parser("reserve")
    hold.add_argument("--plan", type=Path, required=True)
    select = commands.add_parser("build")
    for name in ("reservation", "reviewed", "smoke-review", "pool", "custom"):
        select.add_argument(f"--{name}", type=Path, required=True)
    select.add_argument("--limit", type=int, default=2200)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--tokenizer-config", type=Path, default=Path("configs/model.yaml"))
    for command in (hold, select):
        command.add_argument("--diagnostics", type=Path, default=Path("diagnostics/translation_fixtures.json"))
        command.add_argument("--in22", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "reserve":
            reserve(args.plan, args.diagnostics, args.in22, args.output)
            print("Reserved 180 validation and 30 held-out English source families.")
        else:
            if args.limit < 1:
                raise ValueError("Candidate limit must be positive.")
            manifest = build(args)
            print(json.dumps({key: manifest[key] for key in (
                "selected_for_review", "bpcc_selected", "custom_modes", "review_status", "within_token_budget",
            )}, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"BhashaAI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
