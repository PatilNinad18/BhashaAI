"""Evaluation reservations, tokenizer measurements and bilingual review records."""

import hashlib
import json
from io import BytesIO
from itertools import zip_longest
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .config import InputLimits, load_model_settings
from .dataset_quality import clean, privacy_categories, quality_issue
from .prompts import PROMPT_VERSION, InferenceRequest, build_messages

IN22_SHA256 = "7b44c37d13028986a4a49889a0e9848732bcab8153edb6eb2daf59fa7a6c6e06"
IN22_SIZE = 3343265
IN22_FILE = "additional/IN22_testset.zip"
IN22_SPLITS = {"gen": 1024, "conv": 1503}
CHECKS = ("meaning", "facts", "names", "numbers", "deadlines", "hindi_fluency", "readability", "privacy")
ERROR_CATEGORIES = (
    "named_entity_substitution", "incorrect_medical_terminology", "question_to_statement",
    "literal_idiom_translation", "repetition", "ambiguous_source", "unnatural_hindi",
    "factual_error", "omission", "privacy", "other",
)


def read_in22(path: Path, revision: str) -> list[tuple[dict, list[dict]]]:
    """Read only the verified English/Hindi members without extracting the archive."""
    with path.open("rb") as stream:
        data = stream.read(IN22_SIZE + 1)
    if len(data) != IN22_SIZE:
        raise ValueError("Unexpected IN22 archive size.")
    if hashlib.sha256(data).hexdigest() != IN22_SHA256:
        raise ValueError("IN22 archive SHA-256 does not match the pinned artifact.")
    reservations = []
    with ZipFile(BytesIO(data)) as archive:
        for split, expected in IN22_SPLITS.items():
            members = [f"IN22_testset/{split}/test.{code}" for code in ("eng_Latn", "hin_Deva")]
            source, target = [archive.read(member).decode("utf-8-sig").splitlines() for member in members]
            rows = []
            for en, hi in zip_longest(source, target):
                if not en or not hi or not en.strip() or not hi.strip():
                    raise ValueError(f"Unaligned or empty IN22-{split} data.")
                rows.append({"source_en": en, "target_hi": hi})
            if len(rows) != expected:
                raise ValueError(f"Unexpected row count for IN22-{split}.")
            reservations.append(({
                "dataset_id": f"ai4bharat/IN22-{split.title()}",
                "artifact_repo": "ai4bharat/BPCC",
                "revision": revision,
                "repository_file": IN22_FILE,
                "archive_sha256": IN22_SHA256,
                "members": members,
                "license": "CC-BY-4.0",
                "use": "evaluation_only",
            }, rows))
    return reservations


def summarize(values: list[int]) -> dict:
    if not values:
        return {"count": 0}
    return {"count": len(values), "min": min(values), "median": median(values), "max": max(values)}


def load_review_tokenizer(config: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        load_model_settings(config).snapshot_path, local_files_only=True, trust_remote_code=False,
    )


def measure_tokens(candidates: list[dict], config: Path, max_tokens: int, *, tokenizer=None) -> dict:
    """Render Qwen's non-thinking prompt and measure prompt and complete examples on CPU."""
    model = load_model_settings(config)
    if tokenizer is None:
        tokenizer = load_review_tokenizer(config)
    if not tokenizer.eos_token:
        raise ValueError("Qwen tokenizer is missing its end token.")
    for row in candidates:
        messages = build_messages(InferenceRequest(row["source_en"], row.get("mode", "translate")), InputLimits())
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
        target_ids = tokenizer.encode(row["target_hi"] + tokenizer.eos_token, add_special_tokens=False)
        full_ids = tokenizer.encode(prefix + row["target_hi"] + tokenizer.eos_token, add_special_tokens=False)
        row["qwen_tokens"] = {
            "prompt": len(prompt_ids),
            "target_with_eos": len(target_ids),
            "complete": len(full_ids),
        }
        if len(full_ids) > max_tokens and "qwen_token_budget" not in row["review_flags"]:
            row["review_flags"].append("qwen_token_budget")
    return {
        "model_id": model.model_id,
        "revision": model.revision,
        "prompt_version": PROMPT_VERSION,
        "thinking": False,
        "complete_token_budget": max_tokens,
    }


def bilingual_review_rows(candidates: list[dict]) -> list[dict]:
    """Create a blank checklist keyed to private candidate IDs."""
    return [{
        "id": row["id"],
        "review_flags": row.get("review_flags", []),
        "review_status": row.get("review_status", "not_reviewed_by_bhashaai"),
        "reviewer": None,
        "decision": None,
        "checks": dict.fromkeys(CHECKS),
        "notes": None,
    } for row in candidates]


def write_jsonl_bundle(destination: Path, files: dict, manifest: dict, *, text_files=None) -> dict:
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bhashaai-", dir=destination.parent) as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        hashes = {}
        for name, rows in files.items():
            digest = hashlib.sha256()
            with (bundle / name).open("wb") as stream:
                for row in rows:
                    line = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                    stream.write(line)
                    digest.update(line)
            hashes[name] = digest.hexdigest()
        for name, content in (text_files or {}).items():
            data = content.encode("utf-8")
            (bundle / name).write_bytes(data)
            hashes[name] = hashlib.sha256(data).hexdigest()
        result = {**manifest, "output_sha256": hashes}
        (bundle / "manifest.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        bundle.rename(destination)
    return result


def read_objects(data: bytes, label: str) -> list[dict]:
    rows = []
    for number, line in enumerate(data.decode("utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f"{label} line {number} is invalid JSON.") from None
        if not isinstance(row, dict):
            raise ValueError(f"{label} line {number} must contain a JSON object.")
        rows.append(row)
    return rows


def load_review_bundle(bundle: Path) -> tuple[list[dict], dict]:
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    inputs = {}
    for name in ("candidates.jsonl", "bilingual_review.jsonl"):
        data = (bundle / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["output_sha256"][name]:
            raise ValueError(f"Input bundle hash mismatch for {name}.")
        inputs[name] = read_objects(data, name)
    candidates = inputs["candidates.jsonl"]
    ids = [row["id"] for row in candidates]
    review_ids = [row["id"] for row in inputs["bilingual_review.jsonl"]]
    if (not ids or len(ids) != manifest["selected_for_review"] or len(set(ids)) != len(ids)
            or sorted(ids) != sorted(review_ids)):
        raise ValueError("Bundle candidate count or review linkage is invalid.")
    return candidates, manifest


def make_review_queue(candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    queue = []
    for row in candidates:
        privacy = privacy_categories(row["source_en"], row["target_hi"])
        entry = {
            "id": row["id"],
            "review_flags": row["review_flags"],
            "privacy_categories": privacy,
            "required_decision": "quarantine" if privacy else None,
        }
        if not privacy:
            entry.update(source_en=row["source_en"], target_hi=row["target_hi"])
        for field in ("mode", "domain", "required_facts"):
            if field in row and (field != "required_facts" or not privacy):
                entry[field] = row[field]
        queue.append(entry)
    queue.sort(key=lambda row: (
        not row["privacy_categories"], not row["review_flags"], -len(row["review_flags"])
    ))
    decisions = [{
        "id": row["id"], "reviewer": None, "decision": None, "error_categories": [],
        "checks": dict.fromkeys(CHECKS), "notes": None, "corrected_target_hi": None,
    } for row in queue]
    return queue, decisions


def validate_review(candidates: list[dict], decisions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Require complete human decisions and revalidate every accepted or edited pair."""
    by_id = {row["id"]: row for row in candidates}
    seen = set()
    approved, audit = [], []
    for number, row in enumerate(decisions, 1):
        def invalid(message: str) -> ValueError:
            return ValueError(f"Decision row {number}: {message}")

        if set(row) != {"id", "reviewer", "decision", "error_categories", "checks", "notes", "corrected_target_hi"}:
            raise invalid("use the decision template fields.")
        record_id = row["id"]
        if not isinstance(record_id, str) or record_id not in by_id or record_id in seen:
            raise invalid("unknown or duplicate candidate ID.")
        seen.add(record_id)
        candidate = by_id[record_id]
        decision, reviewer, categories = row["decision"], row["reviewer"], row["error_categories"]
        if decision not in ("accept", "edit", "reject", "quarantine"):
            raise invalid("a completed decision is required.")
        if (not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 128
                or privacy_categories(reviewer, "")):
            raise invalid("provide a privacy-safe reviewer role or identifier.")
        if (not isinstance(categories, list) or any(code not in ERROR_CATEGORIES for code in categories)
                or len(categories) != len(set(categories))):
            raise invalid("invalid or repeated error category.")
        if row["notes"] is not None and not isinstance(row["notes"], str):
            raise invalid("notes must be text or null.")
        checks = row["checks"]
        if (not isinstance(checks, dict) or checks.keys() != set(CHECKS)
                or any(value is not None and type(value) is not bool for value in checks.values())):
            raise invalid("provide the review checks with true, false or null values.")
        if privacy_categories(candidate["source_en"], candidate["target_hi"]) and decision != "quarantine":
            raise invalid("a privacy-flagged source pair requires quarantine.")
        correction = row["corrected_target_hi"]
        if decision == "edit":
            if not isinstance(correction, str) or not correction.strip() or not categories:
                raise invalid("edit requires a corrected Hindi target and an error category.")
        elif correction is not None:
            raise invalid("only edit may supply a corrected target.")
        if decision in ("accept", "edit"):
            if not all(value is True for value in checks.values()) or "privacy" in categories:
                raise invalid("approval requires all checks to pass and no privacy error.")
            target = clean(correction) if correction is not None else candidate["target_hi"]
            issue = quality_issue(candidate["source_en"], target)
            if issue:
                raise invalid(f"approved pair failed revalidation ({issue}).")
            approved.append({
                **candidate, "target_hi": target, "review_status": "human_approved",
                "reviewer": reviewer.strip(), "review_decision": decision, "review_error_categories": categories,
                "review_flags": list(candidate["review_flags"]),
                **({"eligibility_hold": True} if "ambiguous_source" in categories else {}),
            })
        audit.append({"id": record_id, "decision": decision, "error_categories": categories})
    if seen != by_id.keys():
        raise ValueError(f"Missing decisions for {len(by_id) - len(seen)} candidate(s).")
    return approved, audit
