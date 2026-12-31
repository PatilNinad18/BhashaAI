"""Record semantic AI review separately from the existing human decision schema."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .dataset_build import bundle_rows, index
from .dataset_quality import privacy_categories, quality_issue, source_key
from .dataset_review import (ERROR_CATEGORIES, load_review_tokenizer, make_review_queue,
                             read_objects, validate_review, write_jsonl_bundle)
from .qlora_smoke import DATA_ROOT, MODEL_CONFIG, encode_example, verify_protected
from .review_dashboard import completed_decisions, content_hash
from .review_session import ReviewSession

STATUSES = ("unreviewed", "automatically_screened", "ai_reviewed", "ai_reviewed_corrected",
            "human_reviewed", "requires_human_review", "rejected", "quarantined")
ACTIONS = {"accept", "edit", "requires_human_review", "reject"}
RISK_SIGNALS = {"ambiguity", "sensitive", "names", "numbers", "dates", "modality", "high_risk"}
ASSESSMENTS = ("semantic_fidelity", "factual_consistency", "mode_assessment")
FIELDS = {"id", "input_content_hash", "reviewer_model", "prompt_version", "decision", "reasoning",
          "uncertainty", "risk_signals", "error_categories", "suggested_target_hi", *ASSESSMENTS}
CHECK_FIELDS = {"target_sha256", "reviewer_model", "prompt_version", "decision", "reasoning",
                "uncertainty", *ASSESSMENTS}
CRITICAL = {"named_entity_substitution", "incorrect_medical_terminology", "factual_error", "omission",
            "question_to_statement", "privacy"}
HIGH_RISK = re.compile(
    r"\b(dose|dosage|tablet|medicine|emergency|unplug|plug|voltage|wet landing|"
    r"fire extinguisher|evacuate|password|legal advice)\b|दवा|आपातकाल|बिजली का झटका", re.I
)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def challenge(row):
    value = row.get("challenge")
    if isinstance(value, dict):
        return value.get("primary") or "unspecified"
    return value or "unspecified"


def cohort(row):
    if row["mode"] == "translate":
        return row.get("translation_cohort") or ("everyday" if row["domain"] == "everyday" else "domain_notice")
    return row["mode"] + "/" + row["domain"]


def _check_text(record, expected, fields):
    if record.keys() != expected:
        raise ValueError("AI review must use its own schema with no human identity or verification fields.")
    if any(not isinstance(record[key], str) or not record[key].strip() or privacy_categories(record[key], "")
           for key in fields):
        raise ValueError("AI review requires substantive, privacy-screened assessment and provenance text.")
    if record["uncertainty"] not in ("low", "medium", "high"):
        raise ValueError("Use qualitative uncertainty labels.")


def adjudicate(candidate, record):
    _check_text(record, FIELDS | ({"cross_check"} if "cross_check" in record else set()),
                ("reviewer_model", "prompt_version", "reasoning", *ASSESSMENTS))
    if record["id"] != candidate["id"] or record["input_content_hash"] != content_hash(candidate):
        raise ValueError("AI review references different candidate content.")
    decision = record["decision"]
    if (decision not in ACTIONS or not isinstance(record["risk_signals"], list)
            or set(record["risk_signals"]) - RISK_SIGNALS or not isinstance(record["error_categories"], list)
            or set(record["error_categories"]) - set(ERROR_CATEGORIES)):
        raise ValueError("Invalid AI decision or categories.")
    original = candidate["target_hi"]
    correction = record["suggested_target_hi"]
    if decision == "edit":
        if not isinstance(correction, str) or not correction.strip() or not record["error_categories"]:
            raise ValueError("An edit requires corrected Hindi and error categories.")
    elif correction is not None:
        raise ValueError("Only an edit may propose corrected Hindi.")
    target = correction or original
    cross = record.get("cross_check")
    if cross is not None:
        _check_text(cross, CHECK_FIELDS, ("reviewer_model", "prompt_version", "reasoning", *ASSESSMENTS))
        if (cross["target_sha256"] != sha(target) or cross["prompt_version"] == record["prompt_version"]
                or cross["decision"] not in ("agree", "disagree", "uncertain")):
            raise ValueError("Cross-check must bind to the reviewed target and use a separate prompt version.")
    holds = set(record["risk_signals"])
    if HIGH_RISK.search(candidate["source_en"] + " " + target):
        holds.add("high_risk")
    if "ambiguous_source" in record["error_categories"]:
        holds.add("ambiguity")
    if record["uncertainty"] != "low":
        holds.add("uncertainty")
    if cross and (cross["decision"] != "agree" or cross["uncertainty"] != "low"):
        holds.add("cross_check_disagreement_or_uncertainty")
    if (decision == "edit" or holds) and cross is None:
        holds.add("cross_check_required")
    if decision == "requires_human_review":
        holds.add("reviewer_escalation")
    if privacy_categories(candidate["source_en"], original + " " + target):
        return "quarantined", ["privacy"], None
    if decision == "reject" and holds == {"ambiguity"} and cross is not None:
        # A confirmed decision to discard an ambiguous source cannot qualify for training.
        return "rejected", ["ambiguous_source_excluded"], None
    if decision in ("accept", "edit") and quality_issue(candidate["source_en"], target):
        holds.add("automated_gate")
    if holds:
        return "requires_human_review", sorted(holds), target
    return {"accept": "ai_reviewed", "edit": "ai_reviewed_corrected", "reject": "rejected"}[decision], [], target


def audit_sample(rows, seed):
    """Take a random sample plus one record from every available stratum."""
    ordered = sorted(rows, key=lambda row: sha(f"{seed}:{row['id']}"))
    sampled = {row["id"] for row in ordered[:max(1, (len(ordered) + 9) // 10)]}
    for key in ("mode", "domain", "status", "challenge", "cohort"):
        seen = set()
        for row in ordered:
            if row[key] not in seen:
                sampled.add(row["id"])
                seen.add(row[key])
    return sampled


def select_batch(candidates, reviewed_ids, seed, size):
    """Select the next bounded semantic batch across modes, domains and challenges."""
    buckets = defaultdict(list)
    for row in sorted(candidates, key=lambda item: sha(f"{seed}:{item['id']}")):
        if (row["id"] in reviewed_ids
                or privacy_categories(row["source_en"], row["target_hi"] + " ".join(row.get("required_facts", [])))):
            continue
        buckets[(row["mode"], row["domain"], challenge(row))].append(row)
    batch = []
    while buckets and len(batch) < size:
        for key in list(buckets):
            row = buckets[key].pop(0)
            batch.append({field: row.get(field) for field in (
                "id", "mode", "domain", "source_en", "target_hi", "required_facts", "review_flags", "challenge",
            )} | {"input_content_hash": content_hash(row)})
            if not buckets[key]:
                del buckets[key]
            if len(batch) == size:
                break
    return batch


def evaluate(candidates, reviews, seed, human, protected, token_gate, *, recheck_ids=()):
    candidates, reviews = index(candidates), index(reviews)
    if reviews.keys() - candidates.keys():
        raise ValueError("AI review IDs must belong to the training candidate pool.")
    states, safe_targets, retained = {}, {}, []
    sources, protected_targets, families = protected

    def overlaps(row):
        return (row["source_family_id"] in families or sources.match(source_key(row["source_en"]))
                or source_key(row["target_hi"]) in protected_targets)

    for key, row in candidates.items():
        base = {"id": key, "mode": row["mode"], "domain": row["domain"], "challenge": challenge(row), "cohort": cohort(row),
                "input_content_hash": content_hash(row)}
        if privacy_categories(row["source_en"], row["target_hi"] + " ".join(row.get("required_facts", []))):
            states[key] = {**base, "status": "quarantined", "hold_reasons": ["privacy"]}
        elif key in reviews:
            record = reviews[key]
            status, holds, target = adjudicate(row, record)
            if status != "quarantined":
                retained.append({**record, "same_reported_reviewer_model": (
                    record["cross_check"]["reviewer_model"] == record["reviewer_model"]
                    if record.get("cross_check") else None),
                    "model_independence_verified": False})
            if target is not None:
                safe_targets[key] = {**row, "target_hi": target}
                for reason, failed in (("protected_overlap", overlaps(safe_targets[key])),
                                       ("token_gate", not token_gate(safe_targets[key]))):
                    if failed:
                        status = "requires_human_review"
                        holds.append(reason)
            states[key] = {**base, "status": status, "hold_reasons": holds}
        else:
            issue = quality_issue(row["source_en"], row["target_hi"])
            states[key] = {**base, "status": "unreviewed" if issue else "automatically_screened",
                           "hold_reasons": ["automated_gate"] if issue else []}

    reviewed = [states[key] for key in safe_targets]
    sampled = audit_sample(reviewed, seed)
    mandatory = {row["id"] for row in reviewed if row["status"] == "requires_human_review"}
    audited = index(human) if human else {}
    if audited.keys() - safe_targets.keys():
        raise ValueError("Human audit decisions must identify available AI-reviewed candidates.")
    rechecks = set(recheck_ids)
    if any(key not in audited or audited[key]["decision"] == "accept"
           or (states[key]["status"] == "rejected" and audited[key]["decision"] == "reject")
           or not CRITICAL.intersection(audited[key]["error_categories"]) for key in rechecks):
        raise ValueError("Rechecks require a disputed completed decision with a critical error category.")
    verified, human_audit = validate_review([safe_targets[key] for key in audited], human)
    human_ok = {row["id"] for row in verified if not row.get("eligibility_hold")
                and not overlaps(row) and token_gate(row)}
    if any(privacy_categories(row["notes"] or "", "") for row in human):
        raise ValueError("Human audit notes contain potentially sensitive content.")
    critical = set()
    errors = 0
    sampled_audits = 0
    for audit in human_audit:
        key = audit["id"]
        was_rejected = states[key]["status"] == "rejected"
        error = (audit["decision"] != "reject" if was_rejected else audit["decision"] != "accept")
        errors += int(error and key in sampled)
        sampled_audits += int(key in sampled)
        if error and CRITICAL.intersection(audit["error_categories"]):
            critical.add(states[key]["cohort"])
    expanded = {key for key in safe_targets if states[key]["cohort"] in critical}
    outstanding = ((sampled | mandatory | expanded) - audited.keys()) | rechecks
    pending_cohorts = {states[key]["cohort"] for key in outstanding}
    audited_cohorts = {states[key]["cohort"] for key in (sampled & audited.keys())}
    for key in safe_targets:
        row = states[key]
        eligible = key in human_ok or row["status"] in ("ai_reviewed", "ai_reviewed_corrected")
        row["provisional_training_eligible"] = bool(
            eligible and key not in outstanding and row["cohort"] in audited_cohorts - critical - pending_cohorts
            and not {"protected_overlap", "token_gate"}.intersection(row["hold_reasons"])
            and (key not in audited or key in human_ok)
        )
        if key in audited:
            row["ai_workflow_status"] = row["status"]
            row["status"] = {"reject": "rejected", "quarantine": "quarantined"}.get(
                audited[key]["decision"], "human_reviewed")

    queue = [safe_targets[key] for key in sorted(outstanding)]
    entries, blanks = make_review_queue(queue)
    for entry in entries:
        entry["review_reasons"] = states[entry["id"]]["hold_reasons"] + (
            ["audit_sample"] if entry["id"] in sampled else []) + (
            ["critical_cohort_expansion"] if entry["id"] in expanded else []) + (
            ["critical_decision_recheck"] if entry["id"] in rechecks else [])
        if not entry["privacy_categories"]:
            entry["ai_audit_original_hi"] = candidates[entry["id"]]["target_hi"]
    entries.sort(key=lambda entry: (
        not bool(entry["privacy_categories"]), entry["id"] not in rechecks,
        entry["id"] not in mandatory, entry["id"] not in expanded,
    ))
    quarantines = [row for row in states.values() if row["status"] == "quarantined"]
    retained = [record for record in retained if states[record["id"]]["status"] != "quarantined"]
    human_targets = {row["id"]: row["target_hi"] for row in verified}
    eligible_targets = [
        {"id": key, "target_hi": human_targets.get(key, safe_targets[key]["target_hi"]),
         "input_content_hash": row["input_content_hash"], "status": row["status"]}
        for key, row in states.items() if row.get("provisional_training_eligible")
    ]
    return {
        "review_status.jsonl": list(states.values()), "ai_reviews.jsonl": retained,
        "eligible_targets.jsonl": eligible_targets,
        "audit_sample.jsonl": [{"id": key} for key in sorted(sampled)],
        "mandatory_review.jsonl": [states[key] for key in sorted(mandatory | expanded) if key in outstanding],
        "quarantines.jsonl": quarantines, "review_queue.jsonl": entries, "decisions.template.jsonl": blanks,
    }, {
        "candidate_count": len(entries), "pool_size": len(states), "ai_reviewed_count": len(retained),
        "statuses": dict(Counter(row["status"] for row in states.values())), "audit_seed": seed,
        "audit_sample_size": len(sampled), "human_audit_completed": len(audited),
        "sampled_audit_completed": sampled_audits, "sampled_audit_errors": errors,
        "observed_sampled_error_rate": errors / sampled_audits if sampled_audits else None,
        "mandatory_pending": len((mandatory | expanded) & outstanding), "critical_cohorts": sorted(critical),
        "recheck_ids": sorted(rechecks),
        "provisional_eligible_count": sum(row.get("provisional_training_eligible", False) for row in states.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--reviews", type=Path, help="AI-only assessments, including previously reviewed IDs")
    parser.add_argument("--next-batch", type=int, help="Export a new bounded batch for semantic review")
    parser.add_argument("--human-audits", type=Path, action="append", default=[],
                        help="Completed AI audit queue directory; repeat to include previous review rounds")
    parser.add_argument("--recheck", action="append", default=[],
                        help="Include a disputed completed critical decision in the next human queue")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.run_name):
        parser.error("Use a simple lowercase run name.")
    rows, manifest, checksum = bundle_rows(args.data_root / "candidates/phase2b2-training-v1", "candidates.jsonl")
    if manifest.get("review_scope", "training_candidates") != "training_candidates":
        raise ValueError("AI eligibility applies to training candidates only.")
    if args.next_batch is not None:
        if not 1 <= args.next_batch <= 100 or args.human_audits or args.recheck:
            parser.error("Select 1–100 records. Import human audits in a separate run.")
        excluded = index(read_objects(args.reviews.read_bytes(), "AI reviews")) if args.reviews else {}
        batch = select_batch(rows, excluded, args.seed, args.next_batch)
        if not batch:
            raise ValueError("No safe unreviewed candidates remain.")
        write_jsonl_bundle(args.data_root / "review" / args.run_name, {"review_input.jsonl": batch}, {
            "review_scope": "training_ai_semantic_batch", "candidate_count": len(batch),
            "input_candidates_sha256": checksum, "seed": args.seed,
        })
        print(f"Prepared {len(batch)} candidates for AI semantic review.")
        return
    if args.reviews is None:
        parser.error("--reviews is required to evaluate AI assessments.")
    reviews = args.reviews.read_bytes()
    ai_hash = hashlib.sha256(reviews).hexdigest()
    review_rows = index(read_objects(reviews, "AI reviews"))
    candidates_by_id = index(rows)
    audits, audit_hashes = {}, []
    superseded = []
    for directory in args.human_audits:
        audit_manifest = json.loads((directory / "manifest.json").read_bytes())
        if (audit_manifest.get("review_scope") != "training_ai_audit"
                or audit_manifest.get("input_candidates_sha256") != checksum
                or audit_manifest.get("audit_seed") != args.seed):
            raise ValueError("Human audit queue belongs to a different candidate pool or sample seed.")
        session = ReviewSession(directory)
        decisions, audit_hash = completed_decisions(session)
        authorized = set(audit_manifest.get("recheck_ids", []))
        for decision in decisions:
            key = decision["id"]
            prior = session.records[key]
            row = candidates_by_id.get(key)
            current = review_rows.get(key)
            if (row is None or current is None or prior["source_en"] != row["source_en"]
                    or prior["target_hi"] != (current["suggested_target_hi"] or row["target_hi"])):
                raise ValueError("A prior human audit reviewed different source or target content.")
            if (key in audits) != (key in authorized):
                raise ValueError("Only a recorded critical recheck can supersede an earlier audit decision.")
            if key in authorized:
                if audits[key]["decision"] == "accept" or not CRITICAL.intersection(audits[key]["error_categories"]):
                    raise ValueError("The earlier audit decision does not have a disputed critical category.")
                superseded.append(key)
            audits[key] = decision
        audit_hashes.append(audit_hash)
    sources, targets, families, evidence = verify_protected(args.data_root)
    tokenizer = load_review_tokenizer(MODEL_CONFIG)

    def token_gate(row):
        try:
            encode_example(tokenizer, row, 512)
        except ValueError:
            return False
        return True

    files, stats = evaluate(rows, list(review_rows.values()), args.seed, list(audits.values()),
                            (sources, targets, families), token_gate, recheck_ids=args.recheck)
    write_jsonl_bundle(args.data_root / "review" / args.run_name, files, {
        **stats, "review_scope": "training_ai_audit", "input_candidates_sha256": checksum,
        "ai_input_sha256": ai_hash, "protected_inputs": evidence, "human_audit_sha256": audit_hashes,
        "superseded_human_audit_ids": superseded,
    })
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
