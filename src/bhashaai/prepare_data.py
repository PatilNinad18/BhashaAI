"""Prepare unreviewed translation candidates from the pinned BPCC daily Hindi TSV."""

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from .dataset_quality import (
    POLICY_VERSION, SourceIndex, clean, privacy_categories, quality_issue, review_flags, source_key,
)
from .dataset_review import bilingual_review_rows, measure_tokens, read_in22, summarize, write_jsonl_bundle
from .prompts import Mode

DATASET = "ai4bharat/BPCC"
REVISION = "5bde309374f21c39e7c3d505f28ae11f58f2a220"
REPOSITORY_FILE = "daily/hin_Deva.tsv"
SIZE = 1526059
SHA256 = "1345a5759899496bc25be87ab5d6a575ec90c838484dfb120ef380f2870f87c7"
HEADER = ("src_lang", "tgt_lang", "src", "tgt")
LANGUAGES = ("eng_Latn", "hin_Deva")
PROVENANCE = {
    "dataset_id": DATASET,
    "revision": REVISION,
    "repository_file": REPOSITORY_FILE,
    "source_language": LANGUAGES[0],
    "target_language": LANGUAGES[1],
    "file_size_bytes": SIZE,
    "sha256": SHA256,
    "license": "CC-BY-4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "attribution": "AI4Bharat, Bharat Parallel Corpus Collection (BPCC-H-Daily)",
    "dataset_card": f"https://huggingface.co/datasets/{DATASET}/blob/{REVISION}/README.md",
    "citation": "https://openreview.net/forum?id=vfT4YuzAYA",
    "modifications": "NFC and whitespace normalization, screening, and deduplication",
}


def _sha256(file) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def read_tsv(stream, max_rows: int):
    """Yield at most max_rows data records from an opened UTF-8 text stream."""
    if max_rows < 1:
        raise ValueError("max_rows must be positive.")
    reader = csv.reader(stream, delimiter="\t", strict=True)
    if tuple(next(reader, ())) != HEADER:
        raise ValueError(f"Unexpected BPCC TSV header. Expected {', '.join(HEADER)}.")
    for row_number, row in enumerate(islice(reader, max_rows), start=1):
        yield row_number, row


def collect_candidates(rows, protected_sources: SourceIndex, protected_targets: set[str]):
    accepted = []
    rejected = []
    by_source = defaultdict(list)
    observed = 0
    for row_number, row in rows:
        observed += 1
        if len(row) != len(HEADER):
            rejected.append({"row": row_number, "reason": "column_count"})
            continue
        if tuple(row[:2]) != LANGUAGES:
            rejected.append({"row": row_number, "reason": "language_pair"})
            continue
        source, target = map(clean, row[2:])
        reason = quality_issue(source, target)
        if reason is None:
            overlap = protected_sources.match(source_key(source))
            if overlap:
                reason = f"protected_source_{overlap}"
            elif source_key(target) in protected_targets:
                reason = "protected_target_exact"
        if reason:
            record = {"row": row_number, "reason": reason}
            if reason == "sensitive_pattern":
                record["privacy_categories"] = privacy_categories(source, target)
            rejected.append(record)
        else:
            by_source[source_key(source)].append((row_number, source, target))

    seen = SourceIndex()
    for key, group in by_source.items():
        if len({source_key(target) for _, _, target in group}) > 1:
            rejected.extend({"row": row, "reason": "conflicting_targets"} for row, _, _ in group)
            continue
        row, source, target = group[0]
        overlap = seen.match(key)
        if overlap:
            rejected.extend({"row": member, "reason": f"duplicate_source_{overlap}"}
                            for member, _, _ in group)
            continue
        seen.add(key)
        rejected.extend({"row": member, "reason": "duplicate_pair"} for member, _, _ in group[1:])
        source_id = hashlib.sha256(key.encode("utf-8")).hexdigest()
        accepted.append({
            "id": f"bpcc-daily-hin-{row}",
            "source_id": source_id,
            "mode": Mode.TRANSLATE.value,
            "source_en": source,
            "target_hi": target,
            "provenance": {**PROVENANCE, "data_row": row},
            "review_status": "not_reviewed_by_bhashaai",
            "review_flags": review_flags(source, target),
        })
    return accepted, sorted(rejected, key=lambda entry: entry["row"]), observed


def _protect(rows, sources: SourceIndex, targets: set[str]) -> int:
    count = 0
    for row in rows:
        source = row["source_en"]
        if not isinstance(source, str) or not source_key(source):
            raise ValueError("Protected records require nonempty English source text.")
        sources.add(source_key(source))
        if row.get("target_hi"):
            targets.add(source_key(row["target_hi"]))
        count += 1
    if not count:
        raise ValueError("Protected input contains no records.")
    return count


def _read_protected(diagnostics: Path, paths: list[Path]):
    sources, targets = SourceIndex(), set()
    manifests = []
    for path in (diagnostics, *paths):
        with path.open("rb") as file:
            digest = _sha256(file)
            file.seek(0)
            with io.TextIOWrapper(file, encoding="utf-8-sig") as stream:
                if path == diagnostics:
                    rows = ({"source_en": row["source"]} for row in json.load(stream))
                else:
                    rows = (json.loads(line) for line in stream if line.strip())
                count = _protect(rows, sources, targets)
        manifests.append({"file": str(path), "sha256": digest, "rows": count})
    return sources, targets, manifests


def _inspect_rows(rows, stats: dict):
    lengths = {"source_characters": [], "target_characters": []}
    for number, row in rows:
        if len(row) == len(HEADER):
            stats["four_column_rows"] += 1
            if tuple(row[:2]) == LANGUAGES:
                stats["english_hindi_rows"] += 1
            lengths["source_characters"].append(len(row[2]))
            lengths["target_characters"].append(len(row[3]))
        yield number, row
    stats.update({key: summarize(values) for key, values in lengths.items()})


def _check_source_manifest(path: Path) -> str:
    with path.open("rb") as file:
        digest = _sha256(file)
        file.seek(0)
        recorded = json.load(file)
    for key in ("dataset_id", "revision", "repository_file", "file_size_bytes", "sha256", "license"):
        if recorded.get(key) != PROVENANCE[key]:
            raise ValueError(f"Source manifest differs from the pinned {key}.")
    if recorded.get("configuration") != "daily" or recorded.get("split") != "hin_Deva":
        raise ValueError("Source manifest must identify the daily hin_Deva split.")
    return digest


def _write_bundle(destination: Path, accepted: list, rejected: list, manifest: dict) -> None:
    result = write_jsonl_bundle(destination, {
        "candidates.jsonl": accepted,
        "rejections.jsonl": rejected,
        "bilingual_review.jsonl": bilingual_review_rows(accepted),
    }, manifest)
    manifest["output_sha256"] = result["output_sha256"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, required=True, help="Existing pinned daily Hindi TSV")
    parser.add_argument("--max-rows", type=int, default=10_000, help="Bound on parsed data rows")
    parser.add_argument("--max-candidates", type=int, help="Cap the screened candidate export in source order")
    parser.add_argument("--source-manifest", type=Path, help="Developer's verified BPCC source manifest")
    parser.add_argument("--diagnostics", type=Path, default=Path("diagnostics/translation_fixtures.json"))
    parser.add_argument("--in22", type=Path, help="Pinned AI4Bharat IN22 archive for overlap checks")
    parser.add_argument("--protected", type=Path, action="append", default=[],
                        help="Additional evaluation JSONL with source_en and optional target_hi")
    parser.add_argument("--output", type=Path, help="New candidate bundle directory on the data drive")
    parser.add_argument("--tokenizer-config", type=Path, help="Local Qwen model configuration for token counts")
    parser.add_argument("--max-tokens", type=int, default=512, help="Complete example token budget for review")
    args = parser.parse_args(argv)
    try:
        if args.max_candidates is not None and args.max_candidates < 1:
            raise ValueError("max_candidates must be positive.")
        if args.max_tokens < 1:
            raise ValueError("max_tokens must be positive.")
        if args.output and not args.in22:
            raise ValueError("Reserve and screen against IN22 with --in22 before exporting candidates.")
        if args.output and not args.tokenizer_config:
            raise ValueError("Provide --tokenizer-config to measure examples before exporting candidates.")
        source_manifest_sha = _check_source_manifest(args.source_manifest) if args.source_manifest else None
        sources, targets, protection = _read_protected(args.diagnostics, args.protected)
        if args.in22:
            for metadata, records in read_in22(args.in22, REVISION):
                protection.append({**metadata, "rows": _protect(records, sources, targets)})
        stats = {"four_column_rows": 0, "english_hindi_rows": 0}
        with args.tsv.open("rb") as file:
            file.seek(0, 2)
            if file.tell() != SIZE:
                raise ValueError(f"Expected {SIZE} bytes for {REPOSITORY_FILE}.")
            file.seek(0)
            if _sha256(file) != SHA256:
                raise ValueError("TSV SHA-256 does not match the inspected pinned file.")
            file.seek(0)
            with io.TextIOWrapper(file, encoding="utf-8-sig", newline="") as stream:
                rows = _inspect_rows(read_tsv(stream, args.max_rows), stats)
                accepted, rejected, observed = collect_candidates(rows, sources, targets)
        screened_rows = len(accepted)
        selected = accepted[:args.max_candidates]
        tokenization = None
        if args.tokenizer_config:
            tokenization = measure_tokens(selected, args.tokenizer_config, args.max_tokens)
            tokenization["counts"] = {
                key: summarize([row["qwen_tokens"][key] for row in selected])
                for key in ("prompt", "target_with_eos", "complete")
            }
        manifest = {
            "schema_version": 1,
            "status": "unreviewed_candidates",
            "quality_policy": POLICY_VERSION,
            "source": PROVENANCE,
            "developer_source_manifest_sha256": source_manifest_sha,
            "max_rows": args.max_rows,
            "rows_read": observed,
            "source_statistics": stats,
            "candidate_rows": screened_rows,
            "selected_for_review": len(selected),
            "omitted_by_candidate_cap": screened_rows - len(selected),
            "max_candidates": args.max_candidates,
            "rejected_rows": len(rejected),
            "rejection_counts": dict(sorted(Counter(row["reason"] for row in rejected).items())),
            "privacy_category_counts": dict(sorted(Counter(
                category for row in rejected for category in row.get("privacy_categories", [])
            ).items())),
            "selected_review_flag_counts": dict(sorted(Counter(
                flag for row in selected for flag in row["review_flags"]
            ).items())),
            "protected_inputs": protection,
            "tokenization": tokenization,
            "training_eligible": False,
        }
        if args.output is not None:
            _write_bundle(args.output, selected, rejected, manifest)
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    except (ImportError, OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        print(f"BhashaAI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
