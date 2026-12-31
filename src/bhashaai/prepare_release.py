"""Export versioned datasets after replaying the applicable review gates."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict, deque
from pathlib import Path

from .config import InputLimits, load_model_settings
from .dataset_build import DISAGREEMENTS, audit_smoke, bundle_rows, index
from .dataset_quality import SourceIndex, check_cross_split, clean, privacy_categories, quality_issue, source_key
from .dataset_review import load_review_tokenizer, read_in22, read_objects, summarize, write_jsonl_bundle
from .prepare_data import PROVENANCE, REVISION, _protect, _read_protected
from .prompts import PROMPT_VERSION, InferenceRequest, build_messages
from .qlora_smoke import DATA_ROOT, IGNORE, MODEL_CONFIG, collate, encode_example, verify_protected
from .review_dashboard import COHORT_TARGETS, TARGETS, content_hash, legacy_evidence, scan, translation_cohort

RESEARCH_POLICY = "bhashaai-local-research-v1"
LOCAL_USE = "BhashaAI-project-authorized-local-research"
LOCAL_TRAINING_COLLECTIONS = {"BhashaAI Phase 2B.2 fictional training expansion", "BhashaAI fictional training pilot"}


def select_training(ready):
    """Apply mode/cohort quotas, rotating domains within each quota."""
    plan = {("translate", key): count for key, count in COHORT_TARGETS.items()}
    plan.update({(mode, mode): TARGETS["training"][mode] for mode in ("simplify", "explain")})
    buckets = defaultdict(lambda: defaultdict(deque))
    for row in sorted(ready, key=lambda item: (len(item["review_flags"]), item["input_content_hash"], item["id"])):
        mode = row["mode"]
        buckets[(mode, row["cohort"])][row["domain"]].append(row)
    selection, rejected = [], []
    seen_sources = defaultdict(SourceIndex)
    seen_targets = defaultdict(set)
    for group, limit in plan.items():
        domains = buckets[group]
        mode = group[0]
        count = 0
        while domains and count < limit:
            for domain in sorted(domains):
                row = domains[domain].popleft()
                if not domains[domain]:
                    del domains[domain]
                source = source_key(row["source_en"])
                target = source_key(row["target_hi"])
                if seen_sources[mode].match(source) or target in seen_targets[mode]:
                    rejected.append({"id": row["id"], "reason": "within_mode_duplicate"})
                    continue
                selection.append(row)
                seen_sources[mode].add(source)
                seen_targets[mode].add(target)
                count += 1
                if count == limit:
                    break
    return selection, rejected


def prepare_row(row, tokenizer, status, *, training=False):
    for field in ("id", "mode", "domain", "source_id", "source_family_id", "source_en", "target_hi"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError("Release row has incomplete schema.")
    if not isinstance(row.get("provenance"), dict) or not row["provenance"]:
        raise ValueError("Release row lacks source provenance.")
    source, target = clean(row["source_en"]), clean(row["target_hi"])
    issue = quality_issue(source, target)
    if issue or privacy_categories(source, " ".join(row.get("required_facts", []))):
        raise ValueError(issue or "sensitive_pattern")
    if target.startswith(("{", "[", "```")):
        raise ValueError("unexpected_response_wrapper")
    request = InferenceRequest(source, row["mode"])
    encoded = encode_example(tokenizer, {**row, "source_en": source, "target_hi": target}, 512)
    prepared = {key: row[key] for key in ("id", "mode", "domain", "source_id", "source_family_id", "provenance")}
    prepared.update(
        source_en=source, target_hi=target, review_status=status,
        messages=[*build_messages(request, InputLimits()), {"role": "assistant", "content": target}],
        complete_tokens=len(encoded["input_ids"]), input_content_hash=content_hash(row),
        review_flags=list(row["review_flags"]),
        cohort=translation_cohort(row) if row["mode"] == "translate" else row["mode"],
    )
    if training:
        prepared.update(encoded)
    return prepared


def stats(rows, scope):
    counts = Counter(row["mode"] for row in rows)
    lengths = [row["complete_tokens"] for row in rows]
    domains = defaultdict(Counter)
    for row in rows:
        domains[row["mode"]][row["domain"]] += 1
    return {
        "count": len(rows), "mode": dict(counts), "domain_by_mode": dict(domains),
        "source_families": len({row["source_family_id"] for row in rows}),
        "review_status": dict(Counter(row["review_status"] for row in rows)),
        "remaining_verified": {mode: target - sum(row["mode"] == mode and row["review_status"] != "reference_draft"
                                                   for row in rows) for mode, target in TARGETS[scope].items()},
        "tokens": {**summarize(lengths), "fit_256": sum(n <= 256 for n in lengths),
                   "fit_512": sum(n <= 512 for n in lengths), "histogram": dict(sorted(Counter(lengths).items()))},
    }


def load_training(root, training_batches, audit_dir):
    original, _, pinned = audit_smoke(root / "review/bpcc-smoke-reviewed-v2.2", root / "review/bpcc-smoke-v2.2")
    candidate_dir = root / "candidates/phase2b2-training-v1"
    earlier, _, earlier_sha = bundle_rows(candidate_dir, "previously_reviewed.jsonl")
    candidates, _, candidate_sha = bundle_rows(candidate_dir, "candidates.jsonl")
    earlier_by_id = index(earlier)
    if earlier_by_id.keys() != index(original).keys() or any(
        any(row.get(key) != earlier_by_id[row["id"]].get(key)
            for key in ("mode", "source_en", "target_hi", "reviewer", "review_decision", "provenance"))
        for row in original
    ):
        raise ValueError("Inherited approval evidence changed.")
    held = [row["id"] for row in earlier if row.get("eligibility_hold") or row["id"] in DISAGREEMENTS]
    rejected = [{"id": key, "reason": "unresolved_inherited_hold"} for key in held]
    humans = {row["id"]: row for row in earlier if row["id"] not in held}
    for batch in training_batches:
        if batch.scope != "training_candidates":
            continue
        if humans.keys() & batch.approved.keys():
            raise ValueError("Repeated validated training candidate.")
        humans.update((key, row) for key, row in batch.approved.items() if not row.get("eligibility_hold"))
    legacy, decisions, validated, _ = legacy_evidence(root)
    old_decisions = index(decisions)
    for batch in training_batches:
        if batch.scope != "training_candidates":
            continue
        for key in validated.keys() & batch.candidates.keys() - batch.session.unresolved_conflicts():
            if (batch.session.decisions.get(key) == old_decisions[key]
                    and content_hash(legacy[key]) == content_hash(batch.candidates[key])
                    and not validated[key].get("eligibility_hold")):
                humans.setdefault(key, validated[key])
    candidate_by_id = index(candidates)
    state_rows, audit, audit_sha = bundle_rows(audit_dir, "review_status.jsonl")
    eligible, _, eligible_sha = bundle_rows(audit_dir, "eligible_targets.jsonl")
    states = index(state_rows)
    if (audit["input_candidates_sha256"] != candidate_sha or states.keys() != candidate_by_id.keys()
            or {key for key, row in states.items() if row.get("provisional_training_eligible")} != index(eligible).keys()
            or len(eligible) != audit["provisional_eligible_count"] or eligible and not audit["human_audit_completed"]):
        raise ValueError("AI eligibility evidence disagrees with the pinned candidate pool or review gate.")
    chosen = {key: (row, "human_reviewed") for key, row in humans.items()}
    for decision in eligible:
        key = decision["id"]
        row = candidate_by_id[key]
        if (decision["input_content_hash"] != content_hash(row) or decision["status"] != states[key]["status"]
                or decision["status"] not in ("ai_reviewed", "ai_reviewed_corrected", "human_reviewed")):
            raise ValueError("AI eligibility row has stale content or an invalid decision.")
        if key not in chosen:
            chosen[key] = ({**row, "target_hi": decision["target_hi"]}, decision["status"])
    rejected.extend({"id": row["id"], "reason": row["status"], "details": row["hold_reasons"]}
                    for row in state_rows if row["status"] in ("rejected", "quarantined", "requires_human_review"))
    return chosen, states, rejected, audit, {
        "original_human_approvals_sha256": pinned["approved_sha256"],
        "staged_human_approvals_sha256": earlier_sha, "training_candidate_sha256": candidate_sha,
        "ai_status_sha256": audit_sha, "ai_eligibility_sha256": eligible_sha,
        "ai_input_sha256": audit["ai_input_sha256"],
    }


def load_references(root, scope, tokenizer, baseline, rejected):
    drafts, manifest, checksum = bundle_rows(root / "benchmarks" /
                                             f"phase2b2-{'test' if scope == 'test' else 'validation'}-drafts-v1",
                                             "candidates.jsonl")
    batches = scan(root, scope)
    approvals = index([row for batch in batches for row in batch.approved.values()])
    excluded = {key: decision["decision"] for batch in batches if batch.validated
                for key, decision in batch.session.decisions.items() if decision["decision"] in ("reject", "quarantine")}
    draft_ids = index(drafts)
    if approvals.keys() - draft_ids.keys():
        raise ValueError("Validated reference has no matching reserved draft.")
    rows = []
    for draft in drafts:
        if draft["id"] in excluded:
            rejected.append({"id": draft["id"], "scope": scope, "reason": excluded[draft["id"]]})
            continue
        row = approvals.get(draft["id"], draft)
        status = "human_reviewed" if draft["id"] in approvals else "reference_draft"
        if row.get("eligibility_hold"):
            status = "reference_draft"
        try:
            prepared = prepare_row(row, tokenizer, status)
            if baseline[0].match(source_key(prepared["source_en"])) or source_key(prepared["target_hi"]) in baseline[1]:
                raise ValueError("diagnostic_or_external_overlap")
        except ValueError as exc:
            rejected.append({"id": row["id"], "scope": scope, "reason": str(exc)})
            continue
        rows.append(prepared)
    return rows, checksum


def research_use_terms(row, scope):
    provenance = row["provenance"]
    bpcc_fields = set(PROVENANCE) - {"modifications"}
    if all(provenance.get(key) == PROVENANCE[key] for key in bpcc_fields) and provenance.get("modifications"):
        return PROVENANCE["license"]
    if not provenance.get("license") and (
            (scope == "training" and provenance.get("collection") in LOCAL_TRAINING_COLLECTIONS)
            or (scope in {"validation", "test"} and provenance.get("split") == scope
                and re.fullmatch(r"[a-f0-9]{64}", provenance.get("reserved_source_sha256", "")))):
        return LOCAL_USE
    raise ValueError(f"Research-use terms unverified for {row['id']}.")


def replay_research(root, ledger, frozen, pinned, audit, checks_path):
    from .training_risk import assessment_report, load_run

    priority = root / "review/phase2b-risk-priority-v1"
    priority_report, _, _ = assessment_report(priority)
    if (not priority_report["passed"] or priority_report["exported_sha256"] != pinned["priority_audit_export_sha256"]
            or hashlib.sha256((priority / "manifest.json").read_bytes()).hexdigest()
            != pinned["priority_manifest_sha256"]):
        raise ValueError("The pinned priority audit is missing, changed, or has open findings.")
    blockers = sorted(set(audit["unresolved"]) | set(audit["systematic_triggers"])
                      | set(audit["requires_repair_or_exclusion"]))
    if blockers:
        raise ValueError(f"Known frozen audit findings require intervention for IDs {blockers}.")
    if hashlib.sha256(ledger.read_bytes()).hexdigest() != pinned["working_ledger_sha256"]:
        raise ValueError("Research release requires the frozen selection's exact working ledger.")
    _, ready, _, _, evidence = load_run(root, ledger)
    if any(evidence[field] != pinned[field] for field in (
            "input_candidates_sha256", "working_ledger_sha256", "protected_inputs")):
        raise ValueError("Research evidence differs from the frozen inputs.")
    changed = sorted(row["id"] for row in frozen if row != ready.get(row["id"]))
    if changed:
        raise ValueError(f"Frozen targets failed exact eligibility replay for IDs {changed}.")
    check_bytes = checks_path.read_bytes()
    checks = json.loads(check_bytes)
    inspected = index(checks["assessments"])
    replacements = {entry["excluded_id"]: entry["replacement_id"] for entry in checks["replacements"]}
    frozen_ids = {row["id"] for row in frozen}
    if (set(replacements) != {key for key, entry in inspected.items() if entry["decision"] == "exclude"}
            or not replacements.keys() <= frozen_ids or set(replacements.values()) & frozen_ids):
        raise ValueError("Research checks must account for exclusions and use replacements outside the frozen selection.")
    for key, entry in inspected.items():
        if (key not in ready or entry["target_sha256"] != ready[key]["target_sha256"]
                or entry["decision"] not in {"retain", "exclude"} or not entry["reason"].strip()
                or entry["uncertainty"] not in {"low", "medium", "high"}):
            raise ValueError(f"Research inspection does not match the reviewed target for {key}.")
    for old, new in replacements.items():
        if (new not in inspected or inspected[new]["decision"] != "retain" or inspected[new]["uncertainty"] != "low"
                or any(ready[old][field] != ready[new][field] for field in ("mode", "cohort"))):
            raise ValueError(f"Research replacement lacks exact evidence or changes the quota for {old}.")
    research_rows = [ready[replacements[row["id"]]] if row["id"] in replacements else row for row in frozen]
    assessments = index(read_objects(ledger.read_bytes(), "Pinned research ledger"))
    review = {}
    fields = ("reviewer_model", "prompt_version", "uncertainty", "decision")
    for row in research_rows:
        key = row["id"]
        review[key] = {"risk_tier": row["risk_tier"], "target_sha256": row["target_sha256"],
                       "original_candidate_hash": row["original_content_sha256"]}
        if row["risk_tier"] in {"A", "B"}:
            record = assessments[key]
            second = record["cross_check"]
            review[key]["ai_review"] = {
                "primary": {field: record[field] for field in fields},
                "secondary": {field: second[field] for field in (*fields, "target_sha256")},
                "same_underlying_model": record["reviewer_model"] == second["reviewer_model"],
                "original_target_error_categories": record["error_categories"],
            }
        if key in inspected:
            review[key]["supplemental_ai_review"] = {**inspected[key], "reviewer_model": checks["reviewer_model"],
                                                     "prompt_version": checks["prompt_version"], "independent": False}
    return research_rows, review, {
        "assessment_sha256": hashlib.sha256(check_bytes).hexdigest(),
        "reviewer_model": checks["reviewer_model"], "prompt_version": checks["prompt_version"],
        "independent": False, "inspected_targets": len(inspected),
        "replacements": [{"excluded": inspected[old], "replacement": inspected[new]} for old, new in replacements.items()],
    }


def verify_research_labels(train, tokenizer):
    for row in train:
        target = tokenizer.encode(row["target_hi"] + tokenizer.eos_token, add_special_tokens=False)
        ids, labels = row["input_ids"], row["labels"]
        prompt_length = len(ids) - len(target)
        if (not 0 < prompt_length < len(ids) <= 512 or ids[prompt_length:] != target
                or labels != [IGNORE] * prompt_length + target or target[-1] != tokenizer.eos_token_id):
            raise ValueError(f"Assistant label validation failed for {row['id']}.")
    padded = 0
    for start in range(0, len(train), 64):
        rows = train[start:start + 64]
        batch = collate(rows, tokenizer.pad_token_id)
        for row, ids, mask, labels in zip(rows, batch["input_ids"], batch["attention_mask"], batch["labels"]):
            size = len(row["input_ids"])
            padding = len(ids) - size
            if (ids != row["input_ids"] + [tokenizer.pad_token_id] * padding
                    or mask != [1] * size + [0] * padding or labels != row["labels"] + [IGNORE] * padding):
                raise ValueError(f"Training padding validation failed for {row['id']}.")
            padded += padding
    return {"checked_training_rows": len(train), "assistant_only_labels": True,
            "supervised_eos": True, "masked_padding_tokens_checked": padded, "truncation": False}


def research_card(summary, audit):
    human = summary["training"]["review_status"].get("human_reviewed", 0)
    ai = summary["training"]["count"] - human
    return f"""# BhashaAI local research dataset

The dataset supports controlled local English-to-Hindi fine-tuning and validation. Public redistribution of the combined bundle and production certification are outside this release's permission.

- Training contains 1,800 Translate, 400 Simplify and 300 Explain pairs. Translate includes 1,000 everyday, 500 domain-notice and 300 factual-preservation examples.
- Training targets include {human:,} individually human-verified rows and {ai:,} AI-reviewed rows. Primary and secondary AI assessments used the same underlying model.
- All 250 validation references and all 90 held-out references received human verification. Held-out references are stored separately and reserved for evaluation. The 2,527 IN22 pairs also remain evaluation-only.
- The 40-record priority audit passed. The full statistical audit is incomplete, with {audit['manual_work_remaining']} outstanding decisions at export. Population-level training quality thresholds have not been established.

The research policy checks exact review evidence, protected overlap, detectable duplicates, source-family isolation, privacy, token budgets and loss labels. Automated checks have limited coverage of paraphrases, privacy risks and semantic errors. Relative performance requires a separate controlled evaluation.

BPCC-H-Daily is attributed to AI4Bharat under CC BY 4.0. Training targets include Hindi corrections. Per-row provenance records the pinned source revision, attribution and changes. BhashaAI project-authored content is authorized for this local experiment, pending public distribution terms. [BPCC dataset card](https://huggingface.co/datasets/ai4bharat/BPCC) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
"""


def export(root, audit_dir, release, risk_audit=None, research_ledger=None, research_checks=None):
    research = research_ledger is not None
    if research and (risk_audit is None or research_checks is None):
        raise ValueError("Research release requires a frozen final audit, its pinned ledger and recorded research checks.")
    destination, custody = root / "processed" / release, root / "processed/heldout" / release
    if destination.exists() or custody.exists():
        raise FileExistsError("Choose a new release name. Existing exports are immutable.")
    training_batches = scan(root, "training")
    chosen, states, rejected, audit, source_evidence = load_training(root, training_batches, audit_dir)
    tokenizer = load_review_tokenizer(MODEL_CONFIG)
    protected, protected_targets, families, protected_metadata = verify_protected(root)
    risk_report = None
    research_review = {}
    if risk_audit is not None:
        from .training_risk import POLICY, assessment_report

        risk_report, frozen, evidence = assessment_report(risk_audit)
        if ((not research and not risk_report["passed"]) or evidence["review_scope"] != "training_risk_sample"
                or evidence["input_candidates_sha256"] != source_evidence["training_candidate_sha256"]
                or evidence["protected_inputs"] != protected_metadata):
            raise ValueError("A passing frozen training audit with matching protected inputs is required.")
        if research:
            from .training_risk import reconcile_validated_training

            frozen, research_review, extra_checks = replay_research(
                root, research_ledger, frozen, evidence, risk_report, research_checks)
            reuse = reconcile_validated_training(root, risk_audit, check_only=True)
            rejected.extend({"id": replacement["excluded"]["id"], "reason": "research_semantic_exclusion",
                             "target_sha256": replacement["excluded"]["target_sha256"]}
                            for replacement in extra_checks["replacements"])
        # Reconstruct the exact frozen choice against the original candidate bundle.
        # The frozen snapshot is evidence for a target change, not authority to change
        # source text, source families, or licensing.
        candidate_dir = root / "candidates/phase2b2-training-v1"
        staged, _, _ = bundle_rows(candidate_dir, "candidates.jsonl")
        inherited, _, _ = bundle_rows(candidate_dir, "previously_reviewed.jsonl")
        originals = index(staged + inherited)
        frozen_by_id = index(frozen)
        chosen = {}
        for key, row in frozen_by_id.items():
            original = originals[key]
            for field in ("source_en", "source_id", "source_family_id", "mode", "domain", "provenance"):
                if row[field] != original[field]:
                    raise ValueError("Frozen audit disagrees with original training source or provenance.")
            if row["original_content_sha256"] != content_hash(original):
                raise ValueError("Frozen candidate identity changed.")
            chosen[key] = ({**original, "target_hi": row["target_hi"]}, row["review_status"])
        source_evidence.update(training_risk_policy=POLICY, training_risk_audit_sha256=risk_report["exported_sha256"],
                               working_ledger_sha256=evidence["working_ledger_sha256"],
                               frozen_targets_sha256=evidence["output_sha256"]["snapshot.jsonl"])
    train = []
    provisional = {"status": "provisional", "training_eligible": False, "model_selection_eligible": False}
    for key, (row, reviewer_status) in chosen.items():
        try:
            ready = prepare_row(row, tokenizer, reviewer_status, training=True)
            if (ready["source_family_id"] in families or protected.match(source_key(ready["source_en"]))
                    or source_key(ready["target_hi"]) in protected_targets):
                raise ValueError("protected_overlap")
        except ValueError as exc:
            rejected.append({"id": key, "reason": str(exc)})
            continue
        train.append(ready)
    train, duplicates = select_training(train)
    rejected.extend(duplicates)
    if risk_report is not None and {row["id"]: row["target_hi"] for row in train} != {
            key: row["target_hi"] for key, row in frozen_by_id.items()}:
        rejected_ids = sorted(frozen_by_id.keys() - {row["id"] for row in train})
        raise ValueError(f"Frozen training revalidation failed for IDs {rejected_ids}.")
    sources, targets, _ = _read_protected(Path("diagnostics/translation_fixtures.json"), [])
    bpcc = json.loads((root / "manifests/bpcc_daily_hindi_source.json").read_bytes())
    in22 = Path(bpcc["local_file"]).parent.parent / "additional/IN22_testset.zip"
    for _, records in read_in22(in22, REVISION):
        _protect(records, sources, targets)
    validation, validation_sha = load_references(root, "validation", tokenizer, (sources, targets), rejected)
    test, test_sha = load_references(root, "test", tokenizer, (sources, targets), rejected)
    splits = {"training": train, "validation": validation, "test": test}
    check_cross_split(splits)
    seen_targets = set()
    for scope, rows in splits.items():
        keys = {source_key(row["target_hi"]) for row in rows}
        if keys & seen_targets:
            raise ValueError(f"Normalized Hindi overlaps an earlier split in {scope}.")
        seen_targets.update(keys)
    summary = {scope: stats(rows, scope) for scope, rows in splits.items()}
    summary["training"]["translation_cohort"] = dict(Counter(row["cohort"] for row in train if row["mode"] == "translate"))
    missing_license = sum(not row["provenance"].get("license") or row["provenance"]["license"].endswith("_pending")
                          for rows in splits.values() for row in rows)
    verified_references = all(
        Counter(row["mode"] for row in splits[scope] if row["review_status"] == "human_reviewed") == TARGETS[scope]
        for scope in ("validation", "test"))
    final = bool(risk_report and verified_references and not missing_license)
    if final:
        provisional = {"status": "accepted", "training_eligible": True, "model_selection_eligible": True}
    model = load_model_settings(MODEL_CONFIG)
    metadata = {**provisional, "model_id": model.model_id, "tokenizer_revision": model.revision,
                "prompt_version": PROMPT_VERSION, "enable_thinking": False,
                "source_evidence": {**source_evidence, "validation_drafts_sha256": validation_sha,
                                    "test_drafts_sha256": test_sha}, "protected_inputs": protected_metadata}
    if research:
        if not verified_references or any(Counter(row["mode"] for row in rows) != TARGETS[scope]
                                          for scope, rows in splits.items()):
            raise ValueError("Research release requires exact split quotas and verified references.")
        for scope, rows in splits.items():
            for row in rows:
                row["use_terms"] = research_use_terms(row, scope)
        if sum(item["rows"] for item in protected_metadata if item.get("dataset_id") in (
                "ai4bharat/IN22-Gen", "ai4bharat/IN22-Conv")) != 2527:
            raise ValueError("Research release requires the 2,527 reserved IN22 evaluation pairs.")
        labels = verify_research_labels(train, tokenizer)
        metadata.update(status="research_accepted", training_eligible=False, model_selection_eligible=False,
                        research_policy=RESEARCH_POLICY, research_training_permitted=True,
                        research_validation_permitted=True, full_statistical_audit_passed=risk_report["passed"],
                        production_certification_available=False, population_quality_thresholds_established=False,
                        deferred_statistical_audit_records=risk_report["manual_work_remaining"],
                        additional_human_statistical_decisions_remaining=reuse["new_human_decisions_remaining"],
                        reuse_ready_audit_ids=reuse["reusable"], selected_target_replacements=extra_checks["replacements"],
                        priority_audit_export_sha256=evidence["priority_audit_export_sha256"],
                        use_terms_by_split={scope: dict(Counter(row["use_terms"] for row in rows))
                                            for scope, rows in splits.items()})
    holdout = write_jsonl_bundle(custody, {"test.jsonl": test}, {
        **metadata, "scope": "heldout_reference_custody", "evaluation_only": True,
        "training_eligible": False, "model_selection_eligible": False, "statistics": summary["test"],
        **({"research_training_permitted": False, "research_validation_permitted": False} if research else {}),
    })
    gates = {
        "acceptance": {"phase_2b": "accepted" if final else "pending",
                       "phase_2c": "accepted" if final else "provisional"},
        "outstanding": (([] if risk_report else ["Frozen risk audit and training quotas"])
                        + ([] if verified_references else ["Verified evaluation references"])
                        + ([] if not missing_license else ["Source license evidence"])),
        "training_risk_audit": risk_report,
        "audit": {key: audit[key] for key in ("candidate_count", "audit_sample_size", "human_audit_completed",
                                             "sampled_audit_completed", "sampled_audit_errors",
                                             "observed_sampled_error_rate", "mandatory_pending", "statuses")},
        "saved_training_decisions": sum(len(batch.session.decisions) for batch in training_batches
                                         if batch.scope == "training_candidates"),
        "rejection_reasons": dict(Counter(row["reason"] for row in rejected)),
        "limitations": ["Lexical overlap detection cannot rule out all paraphrases.",
                        "Draft evaluation records cannot be used for model selection or scoring.",
                        "Publication terms for fictional project-authored examples remain to be recorded."],
    }
    files = {
        "train.jsonl": train, "validation.jsonl": validation, "dataset_statistics.json": [summary],
        "quality_report.json": [gates], "rejection_audit.jsonl": [
            row for row in rejected if row.get("scope") != "test"],
        "review_provenance.jsonl": [
            {"id": row["id"], "review_status": row["review_status"], "input_content_hash": row["input_content_hash"],
             "original_candidate_hash": states.get(row["id"], {}).get("input_content_hash"),
             "provenance": row["provenance"],
             **({"use_terms": row["use_terms"], **research_review.get(row["id"], {})} if research else {})}
            for row in train + validation],
    }
    if research:
        gates.update(acceptance={"phase_2b": "research_accepted", "phase_2c": "research_accepted",
                                 "full_statistical_certification": "incomplete"},
                     outstanding=["Full statistical audit and population-level quality thresholds",
                                  "Public redistribution terms for project-authored content"],
                     research_label_checks=labels, supplemental_ai_review=extra_checks,
                     verified_reference_counts={"validation": 250, "test": 90},
                     limitations=["Same underlying AI reviewed and cross-checked the AI-reviewed targets.",
                                  "Exact and lexical overlap tests do not detect all paraphrases.",
                                  "The pending statistical sample has no measured population error rate."])
    result = write_jsonl_bundle(destination, files, {
        **metadata, "heldout_sha256": holdout["output_sha256"]["test.jsonl"],
        "source_licenses": dict(Counter(row.get("use_terms", row["provenance"].get("license", "project_authored_terms_pending"))
                                        for row in train + validation)),
        "counts": {scope: item["count"] for scope, item in summary.items()},
    }, text_files={"README.md": research_card(summary, risk_report)} if research else None)
    print(json.dumps({"counts": result["counts"], "training_eligible": final and not research,
                      **({"research_training_permitted": True} if research else {}), "sha256": result["output_sha256"],
                      "heldout_sha256": result["heldout_sha256"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--release", default="v1")
    parser.add_argument("--risk-audit", type=Path, help="Completed frozen approved-policy training audit.")
    parser.add_argument("--research-ledger", type=Path, help="Exact frozen ledger for the separate local research policy.")
    parser.add_argument("--research-checks", type=Path, help="Supplemental exact-target research assessments.")
    args = parser.parse_args()
    version = r"research-v[1-9][0-9]*" if args.research_ledger else r"v[1-9][0-9]*(?:-[a-z0-9]+)*"
    if not re.fullmatch(version, args.release):
        parser.error("Use research-v1 for a research release or a version such as v1 or v2-draft.")
    export(args.root, args.audit_dir, args.release, args.risk_audit, args.research_ledger, args.research_checks)


if __name__ == "__main__":
    main()
