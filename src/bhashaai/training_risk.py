"""Approved risk-based acceptance of a frozen training set."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .ai_review import HIGH_RISK, adjudicate, sha
from .dataset_build import bundle_rows, index
from .dataset_quality import SourceIndex, clean, privacy_categories, quality_issue, source_key
from .dataset_review import load_review_tokenizer, make_review_queue, read_objects, write_jsonl_bundle
from .prepare_release import load_training, prepare_row, select_training
from .qlora_smoke import DATA_ROOT, MODEL_CONFIG, verify_protected
from .review_dashboard import COHORT_TARGETS, completed_decisions, content_hash, scan, translation_cohort
from .review_session import ReviewSession

POLICY = "training-risk-1.0-proposal.1"
COUNTS = COHORT_TARGETS | {"simplify": 400, "explain": 300}
TRIAGE_COMPLEX = re.compile(
    r"\d|[.!?].+\w|\b(if|unless|except|before|after|when|until|must|should|required|only|may|can|"
    r"optional|cannot|not|never|or)\b", re.I,
)
SEVERITIES = {"critical", "material", "minor", "style", "equivalent", "ambiguity", "unresolved"}
FINDING = re.compile(r"(?im)^severity:\s*([a-z]+)\s*$")
MECHANISM = re.compile(r"(?im)^mechanism:\s*([a-z][a-z0-9_-]{2,63})\s*$")
AUDIT_SCOPES = {"training_ai_audit", "training_risk_priority", "training_risk_sample"}


def manifest(directory):
    return json.loads((directory / "manifest.json").read_bytes())


def pair_identity(row):
    """Bind a reviewed surface to its training scope and exact, unnormalized text."""
    return (row["id"], row.get("mode"), row.get("domain"), row.get("required_facts"),
            row["required_decision"], sha(row.get("source_en") or ""), sha(row.get("target_hi") or ""))


def sync(source, destination):
    old, new = ReviewSession(source), ReviewSession(destination)
    before, after = manifest(source), manifest(destination)
    for field in ("input_candidates_sha256", "review_scope"):
        if before.get(field) != after.get(field) or not before.get(field):
            raise ValueError("Review scope or candidate snapshot differs.")
    if before["review_scope"] != "training_ai_audit":
        raise ValueError("Synchronization is for the existing training audit queues.")
    if old.output_path.exists():
        completed_decisions(old)
    unmatched, conflicts, pending = [], sorted(old.unresolved_conflicts() | new.unresolved_conflicts()), []
    for key, decision in old.decisions.items():
        if key in conflicts:
            continue
        if key not in new.records or pair_identity(old.records[key]) != pair_identity(new.records[key]):
            unmatched.append(key)
        elif key in new.decisions:
            if new.decisions[key] != decision:
                conflicts.append(key)
        else:
            pending.append(decision)
    if new.output_path.exists():
        completed_decisions(new)
        if pending:
            raise ValueError("Destination is already exported. Both source decisions remain in their histories.")
    evidence = {"source": str(source), "inputs": old.input_hashes,
                "progress_sha256": hashlib.sha256(old._saved_bytes).hexdigest() if old._saved_bytes else None}
    old._assert_current()
    added, _ = new.import_verified(pending, evidence)
    return {"transferred": added, "source_saved": len(old.decisions), "destination_saved": len(new.decisions),
            "unmatched": sorted(unmatched), "conflicts": sorted(conflicts)}


def human_evidence(directories, candidates, candidate_sha, *, inherited=None, excluded=(), archives=None):
    """Replay human decisions with their exact reviewed pairs and authorized supersessions."""
    result, conflicts, history = {}, set(), []
    inherited = inherited or {}
    originals = index([*candidates.values(), *inherited.values()])
    archives = archives or {}
    excluded = set(excluded)
    for directory in directories:
        pinned = manifest(directory)
        scope, snapshot_sha = pinned.get("review_scope"), pinned.get("input_candidates_sha256")
        if scope not in AUDIT_SCOPES or (snapshot_sha != candidate_sha and snapshot_sha not in archives):
            raise ValueError("Human review belongs to another scope or candidate snapshot.")
        current = snapshot_sha == candidate_sha
        recorded = originals if current else archives[snapshot_sha]
        session = ReviewSession(directory)
        if scope == "training_ai_audit":
            if current:
                recorded = candidates
            status = index(bundle_rows(directory, "review_status.jsonl")[0])
            assessed = index(bundle_rows(directory, "ai_reviews.jsonl")[0])
            frozen = {}
            exported_sha = completed_decisions(session)[1] if session.output_path.exists() else None
        else:
            report, rows, _ = assessment_report(directory)
            frozen = index(rows)
            exported_sha = report["exported_sha256"]
        if current:
            conflicts.update(session.unresolved_conflicts() - excluded)
        disposition = Counter()
        for key, decision in session.decisions.items():
            row = recorded.get(key)
            if row is None:
                raise ValueError(f"Saved decision has no candidate record in its pinned snapshot: {key}")
            item = session.records[key]
            original_hash = content_hash(row)
            if scope == "training_ai_audit":
                state = status.get(key, {})
                annotation = assessed.get(key, {})
                if (state.get("input_content_hash") != original_hash
                        or (item["required_decision"] != "quarantine" and (
                            annotation.get("input_content_hash") != original_hash
                            or item["target_hi"] != (annotation.get("suggested_target_hi") or row["target_hi"])))):
                    raise ValueError(f"Saved audit uses a different candidate revision or target: {key}")
            elif frozen.get(key, {}).get("original_content_sha256") != original_hash:
                raise ValueError(f"Frozen audit uses a different original candidate revision: {key}")
            if item["required_decision"] == "quarantine":
                if scope != "training_ai_audit" or state.get("status") != "quarantined":
                    raise ValueError(f"Missing quarantine evidence for withheld candidate: {key}")
                disposition["excluded"] += 1
                continue
            if (item["source_en"], item.get("mode"), item.get("domain"), item.get("required_facts")) != (
                    row["source_en"], row["mode"], row["domain"], row.get("required_facts")):
                raise ValueError(f"Saved decision refers to a different training source or scope: {key}")
            if not current:
                disposition["historical_only"] += 1
                continue
            if key in excluded:
                disposition["excluded"] += 1
                continue
            disposition["inherited" if key in inherited else "staged"] += 1
            evidence = (item, decision)
            prior = result.get(key)
            if prior and (pair_identity(prior[0]), prior[1]) != (pair_identity(item), decision):
                if key not in pinned.get("recheck_ids", ()):
                    conflicts.add(key)
                    continue
                corrected = prior[1]["corrected_target_hi"]
                revised = {**prior[0], "target_hi": clean(corrected)} if corrected else prior[0]
                if pair_identity(prior[0]) != pair_identity(item) and pair_identity(revised) != pair_identity(item):
                    conflicts.add(key)
                    continue
            result[key] = evidence
        history.append({"manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
                        "progress_sha256": (hashlib.sha256(session._saved_bytes).hexdigest()
                                            if session._saved_bytes else None),
                        "exported_sha256": exported_sha, "decisions_by_origin": dict(disposition),
                        "directory": str(directory)})
        session._assert_current()
    return {key: value for key, value in result.items() if key not in conflicts}, conflicts, history


def risk_tier(row, assessment):
    if assessment is None:
        return None, None
    status, _, target = adjudicate(row, assessment)
    if status not in ("ai_reviewed", "ai_reviewed_corrected"):
        return ("C" if status == "requires_human_review" else None), target
    second = assessment.get("cross_check")
    if not second or second["decision"] != "agree" or second["uncertainty"] != "low":
        return "C", target
    source = row["source_en"]
    tags = set(assessment["error_categories"])
    complex_pair = len(source) > 160 or TRIAGE_COMPLEX.search(source) or tags - {"unnatural_hindi"}
    return ("B" if complex_pair else "A"), target


def author_method(row):
    return row.get("authoring_method") or "unknown"


def draw(families, seed, size):
    return set(random.Random(seed).sample(sorted(families), min(size, len(families))))


def sampled_rows(rows, seed):
    random_ids, supplement = set(), set()
    for tier in ("A", "B"):
        items = [row for row in rows if row["risk_tier"] == tier]
        families = draw({row["source_family_id"] for row in items}, f"{seed}:{tier}", 149)
        random_ids.update(row["id"] for row in items if row["source_family_id"] in families)
        ordered = sorted(items, key=lambda row: sha(f"{seed}:{tier}:{row['id']}"))
        coverage = set()
        for row in sorted(ordered, key=lambda item: item["id"] not in random_ids):
            strata = {("mode", row["mode"]), ("cohort", row["cohort"]), ("domain", row["domain"]),
                      ("author_method", author_method(row))}
            if strata - coverage and row["id"] not in random_ids:
                supplement.add(row["id"])
            coverage.update(strata)
    sampled_families = {row["source_family_id"] for row in rows if row["id"] in random_ids}
    supplement.update(row["id"] for row in rows
                      if row["source_family_id"] in sampled_families and row["risk_tier"] in {"A", "B"}
                      and row["id"] not in random_ids)
    return random_ids, supplement


def material_upper(errors, size):
    """Exact one-sided 95% Clopper–Pearson bound, using binomial inversion."""
    if not 0 <= errors <= size or not size:
        raise ValueError("Expected a nonempty binomial sample.")
    if errors == size:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(55):
        mid = (low + high) / 2
        cdf = sum(math.comb(size, k) * mid**k * (1 - mid)**(size - k) for k in range(errors + 1))
        if cdf > 0.05:
            low = mid
        else:
            high = mid
    return high


def finding(decision, *, strict=False):
    """Read the human severity on the original assessed target, independently of Edit."""
    notes = decision.get("notes") or ""
    levels = FINDING.findall(notes)
    mechanisms = MECHANISM.findall(notes)
    tags = set(decision["error_categories"])
    if decision["decision"] == "quarantine" or "privacy" in tags:
        return "critical", "privacy"
    if decision["decision"] == "accept" and not levels:
        if not tags:
            return "clear", None
        if strict:
            raise ValueError("An accepted record with issue categories needs an explicit style or equivalent severity.")
        return "unresolved", None
    if (len(levels) != 1 or levels[0] not in SEVERITIES or len(mechanisms) > 1
            or decision["decision"] == "accept" and levels[0] not in {"style", "equivalent"}):
        if strict:
            raise ValueError("Enter one severity line in Notes that matches the decision.")
        return "unresolved", None
    level = levels[0]
    mechanism = mechanisms[0] if mechanisms else None
    if level in {"critical", "material"} and mechanism is None:
        if strict:
            raise ValueError("Critical and material errors need a mechanism line in Notes.")
        return "unresolved", None
    if decision["decision"] == "reject" and level in {"minor", "style", "equivalent"}:
        if strict:
            raise ValueError("A rejected record cannot be described as equivalent, stylistic or minor.")
        return "unresolved", None
    return level, mechanism


def sample_metrics(rows, decisions, random_ids, supplement, targeted=()):
    by_id = index(rows)
    required = set(random_ids) | set(supplement) | set(targeted)
    decisions = {key: decision for key, decision in decisions.items() if key in required}
    findings = {key: finding(value) for key, value in decisions.items()}
    stats = {}
    for tier in ("A", "B"):
        tier_ids = {row["id"] for row in rows if row["risk_tier"] == tier}
        sample = tier_ids & set(random_ids)
        universe = {by_id[key]["source_family_id"] for key in tier_ids}
        size = len({by_id[key]["source_family_id"] for key in sample})
        critical = {by_id[key]["source_family_id"] for key in sample
                    if findings.get(key, (None,))[0] == "critical"}
        material = {by_id[key]["source_family_id"] for key in sample
                    if findings.get(key, (None,))[0] == "material"}
        census = size == len(universe)
        bound = ((len(material) / size if census else material_upper(len(material), size)) if size else 0)
        stats[tier] = {"families": len(universe), "sampled_families": size, "census": census,
                       "critical_families": len(critical), "material_families": len(material),
                       "material_upper_or_census_rate": bound,
                       "passed": not critical and sample <= decisions.keys() and bound <= 0.05}
    # Supplemental and targeted findings trigger investigation but do not enter the random denominator.
    mechanisms = defaultdict(set)
    for key, (severity, mechanism) in findings.items():
        if severity == "material":
            mechanisms[mechanism].add(by_id[key]["source_family_id"])
    triggers = {key: {"severity": severity, "mechanism": mechanism}
                for key, (severity, mechanism) in findings.items()
                if severity == "critical" or severity == "material" and len(mechanisms[mechanism]) >= 2}
    unresolved = sorted(key for key, (level, _) in findings.items() if level in {"ambiguity", "unresolved"})
    changed = sorted(key for key, decision in decisions.items()
                     if decision["decision"] != "accept" and not (
                         decision["decision"] == "edit" and findings[key][0] in {"style", "equivalent"}))
    pending = sorted(required - decisions.keys())
    return {"tiers": stats, "pending": pending, "unresolved": unresolved, "systematic_triggers": triggers,
            "requires_repair_or_exclusion": changed,
            "passed": not (pending or unresolved or triggers or changed) and all(t["passed"] for t in stats.values())}


def audit_rounds(review, phase):
    directories = [x for x in review.glob(f"phase2b-risk-{phase}-v*" if phase == "priority"
                                         else "phase2b-risk-final-*") if x.is_dir()]
    return sorted(directories, key=lambda path: int(path.name.rsplit("-", 1)[1].lstrip("v")))


def load_run(root, ledger):
    review = root / "review"
    candidate_dir = root / "candidates/phase2b2-training-v1"
    rows, _, candidate_sha = bundle_rows(candidate_dir, "candidates.jsonl")
    candidates = index(rows)
    inherited_rows, _, _ = bundle_rows(candidate_dir, "previously_reviewed.jsonl")
    inherited = index(inherited_rows)
    originals = index(rows + inherited_rows)
    raw = ledger.read_bytes()
    assessments = index(read_objects(raw, "Working bilingual ledger"))
    if assessments.keys() - candidates.keys() or any(
            item["input_content_hash"] != content_hash(candidates[key]) for key, item in assessments.items()):
        raise ValueError("AI ledger has unknown or stale candidate content.")
    quarantined = index(read_objects((review / "phase2b-bulk-manual-quarantine-v1.jsonl").read_bytes(),
                                     "Manual quarantine"))
    if quarantined.keys() - candidates.keys():
        raise ValueError("Manual quarantine has unknown candidates.")
    prior_dirs = [review / f"phase2b-bulk-audit-v{n}" for n in (1, 5, 6)]
    exported = [directory for phase in ("priority", "final") for directory in audit_rounds(review, phase)
                if (directory / "decisions.completed.jsonl").is_file()]
    prior, _, rejections, _, _ = load_training(root, scan(root, "training"), prior_dirs[-1])
    exclusions = set(quarantined) | {row["id"] for row in rejections if row["reason"] == "unresolved_inherited_hold"}
    archives = {}
    for directory in prior_dirs + exported:
        pinned_sha = manifest(directory).get("input_candidates_sha256")
        if pinned_sha == candidate_sha or pinned_sha in archives:
            continue
        for archive in sorted(candidate_dir.parent.glob("phase2b-review-v*")):
            old_rows, _, old_sha = bundle_rows(archive, "candidates.jsonl")
            if old_sha == pinned_sha:
                old_inherited, _, _ = bundle_rows(archive, "previously_reviewed.jsonl")
                archives[old_sha] = index(old_rows + old_inherited)
                break
    evidence, conflicts, histories = human_evidence(
        prior_dirs + exported, candidates, candidate_sha, inherited=inherited, excluded=exclusions, archives=archives)
    ready, pool, holds = {}, {}, Counter()
    tokenizer = load_review_tokenizer(MODEL_CONFIG)
    protected, targets, families, protection = verify_protected(root)
    base = {key: row for key, (row, status) in prior.items() if status == "human_reviewed"}
    if base.keys() - originals.keys():
        raise ValueError("Validated training approvals contain records outside the pinned candidate bundles.")
    for key, row in (candidates | base).items():
        if key in exclusions or key in conflicts or privacy_categories(
                row["source_en"], row["target_hi"] + " " + " ".join(row.get("required_facts", []))):
            holds["quarantine_or_conflict"] += 1
            continue
        assessment = assessments.get(key)
        tier, target = risk_tier(candidates[key], assessment) if assessment else (None, None)
        checked = base.get(key)
        if key in evidence:
            item, decision = evidence[key]
            if decision["decision"] in {"reject", "quarantine"}:
                holds[decision["decision"]] += 1
                continue
            if "ambiguous_source" in decision["error_categories"]:
                holds["unresolved_or_changed_review_target"] += 1
                continue
            if assessment and item["target_hi"] != (assessment["suggested_target_hi"] or candidates[key]["target_hi"]):
                # Evidence imports already bind any authorized correction to its preceding target.
                # Direct acceptances of a different exact surface cannot certify a revised AI target.
                if not any(key in manifest(directory).get("recheck_ids", []) for directory in exported):
                    holds["unresolved_or_changed_review_target"] += 1
                    continue
            checked = {**row, "target_hi": clean(decision["corrected_target_hi"] or item["target_hi"])}
        if checked is not None:
            row, tier, target = checked, "human", checked["target_hi"]
        if tier not in {"A", "B", "human"}:
            holds["tier_c" if tier == "C" else "without_eligible_semantic_evidence"] += 1
            continue
        try:
            prepared = prepare_row({**row, "target_hi": target}, tokenizer, "human_reviewed" if tier == "human" else
                                   ("ai_reviewed_corrected" if assessment["decision"] == "edit" else "ai_reviewed"))
            if (prepared["source_family_id"] in families or protected.match(source_key(prepared["source_en"]))
                    or source_key(prepared["target_hi"]) in targets):
                raise ValueError("protected_overlap")
            if sha(prepared["target_hi"]) != sha(target) or prepared["source_en"] != row["source_en"]:
                raise ValueError("Reviewed exact text requires normalization")
        except ValueError:
            holds["hard_gate"] += 1
            continue
        pool[key] = {**row, "target_hi": target}
        ready[key] = prepared | {
            "risk_tier": tier, "authoring_method": author_method(row), "target_sha256": sha(target),
            "original_content_sha256": content_hash(originals[key]),
            "semantic_evidence": (None if not assessment else {
                "reviewer_model": assessment["reviewer_model"],
                "second_reviewer_model": (assessment.get("cross_check") or {}).get("reviewer_model"),
                "input_content_hash": assessment["input_content_hash"],
                "error_categories": assessment["error_categories"],
                "target_sha256": (assessment.get("cross_check") or {}).get("target_sha256"),
            }),
        }
    return candidates, ready, pool, evidence, {
        "input_candidates_sha256": candidate_sha, "working_ledger_sha256": hashlib.sha256(raw).hexdigest(),
        "protected_inputs": protection, "human_input_evidence": histories, "hold_counts": dict(holds),
    }


def known_groups(ready):
    """Conservative bounds for this project's already recorded failure mechanisms."""
    named, explain = set(), set()
    for key, row in ready.items():
        categories = (row["semantic_evidence"] or {}).get("error_categories", ())
        if row["authoring_method"] == "publisher_parallel_corpus" and (
                "named_entity_check" in row["review_flags"] or "named_entity_substitution" in categories):
            named.add(key)
        if row["mode"] == "explain" and row["authoring_method"] == "ai_generated_fictional":
            explain.add(key)
    return {
        "bpcc_named_entity": {"anchors": ["bpcc-daily-hin-5676"], "members": named},
        "fictional_explain_omissions": {
            "anchors": ["phase2b2-everyday-033-explain", "phase2b2-utilities-024-explain"], "members": explain},
    }


def group_sample(group, rows, seed, size=20):
    families = draw({rows[key]["source_family_id"] for key in group}, seed, size)
    return {key for key in group if rows[key]["source_family_id"] in families}


def queue_bundle(directory, proposed, working_rows, assignments, metadata, evidence):
    if directory.exists():
        raise FileExistsError(f"The frozen queue already exists: {directory}")
    queued = [{**working_rows[key], "review_flags": working_rows[key]["review_flags"]} for key in assignments]
    queue, blanks = make_review_queue(queued)
    for row in queue:
        key = row["id"]
        row["notes"] = ("Review the exact Hindi shown. For a defect use Notes with a line 'severity: critical', "
                        "'severity: material', 'severity: minor', 'severity: style', 'severity: equivalent', "
                        "'severity: ambiguity' or 'severity: unresolved'. For critical or material add a line "
                        "'mechanism: short-label'. A faithful equivalent can be accepted as shown.")
        row["notes"] += "\nAudit requirement: " + ", ".join(assignments[key])
        if row["privacy_categories"]:
            raise ValueError("A frozen audit attempted to expose a quarantined pair.")
    first = {row["id"]: row for row in proposed}
    if set(assignments) - first.keys():
        raise ValueError("An audit refers to rows outside its frozen snapshot.")
    write_jsonl_bundle(directory, {"snapshot.jsonl": proposed, "review_queue.jsonl": queue,
                                   "decisions.template.jsonl": blanks},
                       {**metadata, "policy": POLICY, "candidate_count": len(queue), "assignments": assignments,
                        "recheck_ids": sorted(assignments.keys() & evidence.keys())})
    session = ReviewSession(directory)
    carry = []
    for key in session.records.keys() & evidence.keys():
        prior, decision = evidence[key]
        if decision["decision"] == "accept" and finding(decision)[0] in {"clear", "equivalent", "style"} and (
                pair_identity(prior) == pair_identity(session.records[key])):
            carry.append(decision)
    session.import_verified(carry, {"kind": "exact_training_evidence", "inputs": metadata["human_input_evidence"]})
    return session.counts()


def assessment_report(directory):
    pinned = manifest(directory)
    rows, _, _ = bundle_rows(directory, "snapshot.jsonl")
    by_id = index(rows)
    if pinned.get("policy") != POLICY or pinned.get("review_scope") not in (
            "training_risk_priority", "training_risk_sample"):
        raise ValueError("This is not a frozen approved-policy audit.")
    session = ReviewSession(directory)
    assignments = pinned["assignments"]
    if set(assignments) != session.records.keys() or set(assignments) - by_id.keys():
        raise ValueError("The frozen assignment does not match the review queue.")
    for key, item in session.records.items():
        row = by_id[key]
        if (item["source_en"], item["target_hi"], item["mode"], item["domain"]) != (
                row["source_en"], row["target_hi"], row["mode"], row["domain"]):
            raise ValueError("The editor was given different content than the frozen targets.")
    if any(row["target_sha256"] != sha(row["target_hi"]) for row in rows):
        raise ValueError("Frozen target digest changed.")
    random_ids = {key for key, reasons in assignments.items() if "random" in reasons}
    supplemental = {key for key, reasons in assignments.items() if "coverage" in reasons}
    if pinned["review_scope"] == "training_risk_sample":
        if Counter(row["cohort"] for row in rows) != COUNTS or (random_ids, supplemental) != sampled_rows(rows, pinned["seed"]):
            raise ValueError("Pinned quotas or planned family sample do not match the approved policy.")
    decisions = session.decisions
    if session.output_path.exists():
        _, completed_hash = completed_decisions(session)
    else:
        completed_hash = None
    targeted = {key for key, reasons in assignments.items() if set(reasons) - {"random", "coverage"}}
    result = sample_metrics(rows, decisions, random_ids, supplemental, targeted)
    if pinned["review_scope"] == "training_risk_priority":
        # This is targeted quality investigation only. It certifies no population.
        del result["tiers"]
        result["passed"] = not any(result[name] for name in (
            "pending", "unresolved", "systematic_triggers", "requires_repair_or_exclusion"))
    result.update(exported_sha256=completed_hash, passed=bool(result["passed"] and completed_hash),
                  saved=len(decisions), manual_work_remaining=len(result["pending"]),
                  review_scope=pinned["review_scope"])
    return result, rows, pinned


def reconcile_validated_training(root, directory, *, check_only=False):
    """Carry exact, validated batch accepts into a frozen final audit's progress."""
    report, rows, pinned = assessment_report(directory)
    if pinned["review_scope"] != "training_risk_sample":
        raise ValueError("Validated training carry-forward requires a frozen final audit.")
    session = ReviewSession(directory)
    frozen = index(rows)
    pending = set(report["pending"]) - session.decisions.keys() - session.unresolved_conflicts()
    transferred = 0
    reusable = []
    if pending:
        for batch in scan(root, "training"):
            approvals = pending & batch.approved.keys()
            if batch.scope != "training_candidates" or not batch.validated or not approvals:
                continue
            decisions = []
            for key in sorted(approvals):
                decision = batch.session.decisions[key]
                if (not batch.approved[key].get("eligibility_hold") and decision["decision"] == "accept"
                        and finding(decision)[0] in {"clear", "equivalent", "style"}
                        and content_hash(batch.candidates[key]) == frozen[key]["original_content_sha256"]
                        and sha(batch.approved[key]["target_hi"]) == frozen[key]["target_sha256"]
                        and pair_identity(batch.session.records[key]) == pair_identity(session.records[key])):
                    decisions.append(decision)
            if decisions:
                if check_only:
                    for decision in decisions:
                        session._validate(decision)
                        reusable.append(decision["id"])
                    pending.difference_update(decision["id"] for decision in decisions)
                    continue
                _, decision_hash = completed_decisions(batch.session)
                batch.session._assert_current()
                added, _ = session.import_verified(decisions, {
                    "kind": "exact_validated_training_batch", "batch": str(batch.path),
                    "decisions_sha256": decision_hash,
                    "validated_manifest_sha256": hashlib.sha256(
                        (batch.path / "reviewed/manifest.json").read_bytes()).hexdigest(),
                    "inputs": batch.session.input_hashes,
                })
                transferred += added
                pending.difference_update(decision["id"] for decision in decisions)
    result = {**session.counts(), "transferred": transferred}
    if check_only:
        result.update(reusable=sorted(reusable), new_human_decisions_remaining=len(report["pending"]) - len(reusable))
    return result


def freeze_priority(directory, metadata, ready, working_rows, evidence, previous=None):
    seed = f"{POLICY}:{directory.name}"
    follow, previous_note = followup(previous, list(ready.values()), seed)
    assignments = defaultdict(list, follow)
    groups = known_groups(ready)
    for name, group in groups.items():
        # Exact previously accepted targets count only when drawn into this investigation.
        for key in group_sample(group["members"], ready, f"{seed}:{name}"):
            assignments[key].append(name)
    proposed = [ready[key] for key in sorted(assignments)]
    return queue_bundle(directory, proposed, working_rows, dict(sorted(assignments.items())),
                        {**metadata, "review_scope": "training_risk_priority", "seed": seed,
                         "previous_failed_audit": previous_note,
                         "investigations": {name: {"anchors": group["anchors"], "bounded_rows": len(group["members"]),
                                                   "frozen_members": sorted(group["members"])}
                                            for name, group in groups.items()}}, evidence)


def followup(previous, selected, seed):
    """Expand linked groups and require a fresh draw after a failed frozen audit."""
    if previous is None:
        return {}, None
    result, old, pinned = assessment_report(previous)
    if not result["exported_sha256"] or result["passed"]:
        raise ValueError("A preceding final audit is active or already passed.")
    if seed == pinned["seed"]:
        raise ValueError("A remediation audit must use a new predeclared seed.")
    selected = index(selected)
    before = index(old)
    failed = set(result["systematic_triggers"]) | set(result["requires_repair_or_exclusion"]) | set(result["unresolved"])
    if any(key in selected and selected[key]["target_sha256"] == before[key]["target_sha256"] for key in failed):
        raise ValueError("Repair or exclude each failed exact target before drawing a fresh sample.")
    assign = defaultdict(list)
    triggers = result["systematic_triggers"]
    mechanisms = Counter(item["mechanism"] for item in triggers.values())
    for key, finding_record in triggers.items():
        anchor = before[key]
        pattern = SourceIndex()
        pattern.add(source_key(anchor["source_en"]))
        # In the absence of a verified narrower boundary, include the authoring/mode group.
        linked = {row["id"] for row in selected.values()
                  if row["source_family_id"] == anchor["source_family_id"]
                  or pattern.match(source_key(row["source_en"]))
                  or (row["mode"], author_method(row)) == (anchor["mode"], author_method(anchor))}
        mechanism = finding_record["mechanism"]
        size = len(linked) if mechanisms[mechanism] > 1 else 20
        for member in group_sample(linked, selected, f"{seed}:{key}", size):
            assign[member].append(f"followup:{mechanism}")
    return assign, {"manifest_sha256": hashlib.sha256((previous / "manifest.json").read_bytes()).hexdigest(),
                    "audit_export_sha256": result["exported_sha256"], "findings": triggers}


def freeze_final(directory, metadata, selected, working_rows, evidence, priority, seed):
    if Counter(row["cohort"] for row in selected) != COUNTS:
        raise ValueError("Fill and deduplicate every intended training quota before drawing the final sample.")
    report, _, pin = assessment_report(priority)
    if (not report["passed"] or pin["review_scope"] != "training_risk_priority"
            or pin["input_candidates_sha256"] != metadata["input_candidates_sha256"]):
        raise ValueError("Resolve and export the frozen systematic investigations before final sampling.")
    # New examples may share an existing root-cause group. They still participate in the final draw.
    siblings = [x for x in audit_rounds(directory.parent, "final") if x != directory]
    assignments, previous = followup(siblings[-1] if siblings else None, selected, seed)
    assignments = defaultdict(list, assignments)
    for ids, reason in zip(sampled_rows(selected, seed), ("random", "coverage")):
        for key in ids:
            assignments[key].append(reason)
    by_id = index(selected)
    for name, group in known_groups(by_id).items():
        newly_in_scope = group["members"] - set(pin["investigations"].get(name, {}).get("frozen_members", ()))
        for key in group_sample(newly_in_scope, by_id, f"{seed}:{name}:new"):
            assignments[key].append(f"targeted_new_scope:{name}")
    for row in selected:
        categories = (row["semantic_evidence"] or {}).get("error_categories", ())
        if row["risk_tier"] == "B" and set(categories) & {"named_entity_substitution", "incorrect_medical_terminology"}:
            assignments[row["id"]].append("targeted_high_consequence_correction")
    return queue_bundle(directory, selected, working_rows, dict(sorted(assignments.items())),
                        {**metadata, "review_scope": "training_risk_sample", "seed": seed,
                         "previous_failed_audit": previous, "priority_audit_export_sha256": report["exported_sha256"],
                         "priority_manifest_sha256": hashlib.sha256((priority / "manifest.json").read_bytes()).hexdigest()},
                        evidence)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    move = sub.add_parser("sync")
    move.add_argument("--source", type=Path, required=True)
    move.add_argument("--destination", type=Path, required=True)
    check = sub.add_parser("verify")
    check.add_argument("--directory", type=Path, required=True)
    reconcile = sub.add_parser("reconcile-validated")
    reconcile.add_argument("--directory", type=Path, required=True)
    reconcile.add_argument("--check-only", action="store_true")
    for command in ("plan", "priority", "freeze"):
        item = sub.add_parser(command)
        item.add_argument("--ledger", type=Path, required=True)
        if command == "priority":
            item.add_argument("--round", type=int, default=1)
        elif command == "freeze":
            item.add_argument("--round", type=int, default=1)
            item.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    root = args.root
    review = root / "review"
    priorities = audit_rounds(review, "priority")
    priority = priorities[-1] if priorities else review / "phase2b-risk-priority-v1"
    if args.command == "verify":
        result, _, _ = assessment_report(args.directory)
    elif args.command == "reconcile-validated":
        result = reconcile_validated_training(root, args.directory, check_only=args.check_only)
    elif args.command == "sync":
        result = sync(args.source, args.destination)
    elif args.command == "priority" and (review / f"phase2b-risk-priority-v{args.round}").exists():
        result, _, _ = assessment_report(review / f"phase2b-risk-priority-v{args.round}")
    else:
        _, ready, working_rows, evidence, metadata = load_run(root, args.ledger)
        selected, _ = select_training(list(ready.values()))
        if args.command == "plan":
            counts = Counter(row["cohort"] for row in selected)
            priority_passed = priority.is_dir() and assessment_report(priority)[0]["passed"]
            groups = known_groups(ready)
            pins = manifest(priority)["investigations"] if priority_passed else {}
            unclosed = set().union(*(group["members"] - set(pins.get(name, {}).get("frozen_members", ()))
                                    for name, group in groups.items()))
            individually, _ = select_training([row for row in ready.values()
                                               if row["risk_tier"] == "human" and row["id"] not in unclosed])
            random_preview, coverage_preview = sampled_rows(selected, "workload_estimate")
            result = {"working_ledger_sha256": metadata["working_ledger_sha256"],
                      "holds": metadata["hold_counts"], "individually_verified": dict(Counter(
                          row["cohort"] for row in individually)),
                      "individually_verified_on_investigation_hold": sum(
                          row["risk_tier"] == "human" and row["id"] in unclosed for row in ready.values()),
                      "planning_pool": dict(counts), "shortfalls": {key: quota - counts[key] for key, quota in COUNTS.items()},
                      "tier_rows": dict(Counter(row["risk_tier"] for row in selected)),
                      "tier_families": {tier: len({row["source_family_id"] for row in selected if row["risk_tier"] == tier})
                                        for tier in ("A", "B")},
                      "illustrative_random_rows": len(random_preview),
                      "illustrative_coverage_rows": len(coverage_preview)}
        elif args.command == "priority":
            if args.round != len(priorities) + 1:
                parser.error("Use the next priority audit round only after the prior audit fails.")
            output = review / f"phase2b-risk-priority-v{args.round}"
            result = freeze_priority(output, metadata, ready, working_rows, evidence, priorities[-1] if priorities else None)
        else:
            directory = review / f"phase2b-risk-final-{args.round}"
            rounds = [int(x.name.rsplit("-", 1)[1]) for x in review.glob("phase2b-risk-final-*")
                      if x.is_dir() and x.name.rsplit("-", 1)[1].isdigit()]
            if args.round != max(rounds, default=0) + 1:
                parser.error("Use the next final audit round and preserve earlier frozen audits.")
            freeze_final(directory, metadata, selected, working_rows, evidence, priority, args.seed)
            result = reconcile_validated_training(root, directory)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
