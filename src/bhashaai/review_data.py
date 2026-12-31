"""Prepare a private bilingual review queue or validate completed human decisions."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from .dataset_quality import POLICY_VERSION, source_key
from .dataset_review import (
    ERROR_CATEGORIES, bilingual_review_rows, load_review_bundle, load_review_tokenizer,
    make_review_queue, measure_tokens, read_in22, read_objects, validate_review,
    write_jsonl_bundle,
)
from .prepare_data import REVISION, _protect, _read_protected
from .prompts import Mode
from .review_dashboard import completed_decisions, load_batch

REVIEW_SCOPES = ("training_candidates", "secondary_assessment", "validation_references", "test_references")


def select_batch(candidates: list[dict], mode: str | None, domain: str | None,
                 offset: int, size: int) -> list[dict]:
    if offset < 0 or size < 1:
        raise ValueError("Batch offset must be nonnegative and size must be positive.")
    matching = [row for row in candidates if (mode is None or row["mode"] == mode)
                and (domain is None or row.get("domain") == domain)]
    batch = matching[offset:offset + size]
    if not batch:
        raise ValueError("No candidates match the requested batch selection.")
    return batch


def validate_bundle(args, candidates, bundle_manifest, manifest, tokenizer_cache=None):
    decision_bytes = args.decisions.read_bytes()
    decisions = read_objects(decision_bytes, "Decisions")
    approved, audit = validate_review(candidates, decisions)
    required = bundle_manifest.get("mandatory_protected", [
        record for record in bundle_manifest.get("protected_inputs", [])
        if Path(record.get("file", "")).name in ("validation_sources.jsonl", "test_sources.jsonl")
    ])
    paths = list(dict.fromkeys([*args.protected, *(Path(record["file"]) for record in required)]))
    sources, targets, protection = _read_protected(args.diagnostics, paths)
    hashes = {Path(record["file"]): record["sha256"] for record in protection}
    if any(hashes.get(Path(record["file"])) != record["sha256"] for record in required):
        raise ValueError("A reserved evaluation source changed after candidate selection.")
    for metadata, records in read_in22(args.in22, REVISION):
        protection.append({**metadata, "rows": _protect(records, sources, targets)})
    for row in approved:
        if sources.match(source_key(row["source_en"])) or source_key(row["target_hi"]) in targets:
            raise ValueError("A reviewed pair overlaps a protected source or target.")
    expected = bundle_manifest["tokenization"]
    tokenization = None
    if approved:
        limit = expected["complete_token_budget"]
        if tokenizer_cache is None:
            tokenization = measure_tokens(approved, args.tokenizer_config, limit)
        else:
            if not tokenizer_cache:
                tokenizer_cache.append(load_review_tokenizer(args.tokenizer_config))
            tokenization = measure_tokens(approved, args.tokenizer_config, limit, tokenizer=tokenizer_cache[0])
        if any(tokenization[key] != expected[key] for key in ("revision", "model_id", "prompt_version")):
            raise ValueError("Tokenizer or prompt differs from the source bundle.")
        if any(row["qwen_tokens"]["complete"] > limit for row in approved):
            raise ValueError("A reviewed pair exceeds the Qwen complete sequence budget.")
        for row in approved:
            if "token_budgets" in row:
                row["token_budgets"] = {str(n): row["qwen_tokens"]["complete"] <= n for n in (256, 512)}
    manifest.update(
        status="review_decisions_validated",
        decisions_sha256=hashlib.sha256(decision_bytes).hexdigest(),
        decisions=dict(sorted(Counter(row["decision"] for row in audit).items())),
        human_approved_count=len(approved),
        protected_inputs=protection,
        tokenization=tokenization,
    )
    return {"human_approved_candidates.jsonl": approved, "decision_audit.jsonl": audit}


def review_metadata(candidates: list[dict], bundle_manifest: dict) -> dict:
    return {
        "schema_version": 1,
        "quality_policy": POLICY_VERSION,
        "input_candidates_sha256": bundle_manifest["output_sha256"]["candidates.jsonl"],
        "candidate_count": len(candidates),
        "training_eligible": False,
        "review_scope": bundle_manifest.get("review_scope", "training_candidates"),
    }


def validate_batches(args):
    """Reuse one tokenizer while independently validating each explicitly reviewed batch."""
    tokenizer_cache = []
    results = []
    seen = set()
    for batch in args.batch:
        output = batch / "reviewed"
        if output.exists():
            raise FileExistsError("A selected batch already has a reviewed output.")
        staged = load_batch(batch, {args.scope})
        completed_decisions(staged.session)
        candidates = list(staged.candidates.values())
        manifest = review_metadata(candidates, staged.manifest)
        ids = staged.candidates.keys()
        if ids & seen:
            raise ValueError("Selected batches contain duplicate candidate IDs.")
        seen.update(ids)
        args.decisions = batch / "queue" / "decisions.completed.jsonl"
        files = validate_bundle(args, candidates, staged.manifest, manifest, tokenizer_cache)
        results.append((output, files, manifest))
    for output, files, manifest in results:
        write_jsonl_bundle(output, files, manifest)
    print(json.dumps({
        "batches_validated": len(results),
        "human_approved_count": sum(item[2]["human_approved_count"] for item in results),
        "training_eligible": False,
    }, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser("queue", help="Rescreen candidates and create a blank decisions file")
    batch = commands.add_parser("batch", help="Create a stable review subset before opening the UI")
    validate = commands.add_parser("validate", help="Validate completed decisions from a bilingual reviewer")
    many = commands.add_parser("validate-batches", help="Validate explicit batches with one tokenizer")
    for command in (queue, batch, validate):
        command.add_argument("--bundle", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    batch.add_argument("--mode", choices=[mode.value for mode in Mode])
    batch.add_argument("--domain")
    batch.add_argument("--offset", type=int, default=0)
    batch.add_argument("--size", type=int, default=100)
    validate.add_argument("--decisions", type=Path, required=True)
    many.add_argument("--batch", type=Path, action="append", required=True)
    many.add_argument("--scope", choices=REVIEW_SCOPES, required=True)
    for command in (validate, many):
        command.add_argument("--confirm-human-review", action="store_true", required=True,
                          help="Attest that a bilingual human reviewed the submitted decisions")
        command.add_argument("--in22", type=Path, required=True)
        command.add_argument("--diagnostics", type=Path, default=Path("diagnostics/translation_fixtures.json"))
        command.add_argument("--protected", type=Path, action="append", default=[])
        command.add_argument("--tokenizer-config", type=Path, default=Path("configs/model.yaml"))
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-batches":
            validate_batches(args)
            return 0
        candidates, bundle_manifest = load_review_bundle(args.bundle)
        manifest = review_metadata(candidates, bundle_manifest)
        if args.command == "batch":
            subset = select_batch(candidates, args.mode, args.domain, args.offset, args.size)
            protections = bundle_manifest.get("mandatory_protected", [
                record for record in bundle_manifest.get("protected_inputs", [])
                if Path(record.get("file", "")).name in ("validation_sources.jsonl", "test_sources.jsonl")
            ])
            manifest.update(
                status="candidate_review_pending", selected_for_review=len(subset),
                tokenization=bundle_manifest["tokenization"], mandatory_protected=protections,
                selection={"mode": args.mode, "domain": args.domain, "offset": args.offset, "size": args.size},
            )
            files = {"candidates.jsonl": subset, "bilingual_review.jsonl": bilingual_review_rows(subset)}
        elif args.command == "queue":
            entries, decisions = make_review_queue(candidates)
            manifest.update(
                status="awaiting_bilingual_review",
                privacy_quarantines=sum(bool(row["privacy_categories"]) for row in entries),
                quality_flagged=sum(bool(row["review_flags"]) for row in entries),
                error_categories=list(ERROR_CATEGORIES),
            )
            files = {"review_queue.jsonl": entries, "decisions.template.jsonl": decisions}
        else:
            files = validate_bundle(args, candidates, bundle_manifest, manifest)
        manifest = write_jsonl_bundle(args.output, files, manifest)
        print(json.dumps(manifest, indent=2))
    except (OSError, TypeError, KeyError, ValueError, ImportError) as exc:
        print(f"BhashaAI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
