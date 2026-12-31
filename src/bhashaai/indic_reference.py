"""Generate optional IndicTrans2 reference signals for screened training pairs."""

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

from .config import GenerationSettings, InputLimits, Precision, load_model_settings
from .dataset_build import bundle_rows, index
from .dataset_quality import DEVANAGARI, EN_WORD, _digits, _numbers, privacy_categories, review_flags, source_key
from .dataset_review import read_objects
from .experiment import _gpu_process_lock, append_jsonl as _append
from .indictrans2 import (
    BEAMS, MODEL_ID, REVISION, SOURCE_LANGUAGE, TARGET_LANGUAGE, IndicInputTooLong, open_indictrans2,
)
from .prompts import InferenceRequest
from .review_dashboard import content_hash

_EN_NEGATION = re.compile(r"\b(?:no|not|never|cannot|without|neither)\b|n['’]t\b", re.I)
_HI_NEGATION = re.compile(r"नहीं|नही|बिना|मत(?:\s|$)|(?:^|\s)न\s")
_DATE = re.compile(r"\b(\d{1,4})[./-](\d{1,2})[./-](\d{1,4})\b")
_MONTHS = (
    ("january|jan", "जनवरी"), ("february|feb", "फ़रवरी|फरवरी"), ("march", "मार्च"),
    ("april|apr", "अप्रैल"), ("may", "मई"), ("june|jun", "जून"), ("july|jul", "जुलाई"),
    ("august|aug", "अगस्त"), ("september|sep|sept", "सितंबर|सितम्बर"),
    ("october|oct", "अक्टूबर|अक्तूबर"), ("november|nov", "नवंबर|नवम्बर"),
    ("december|dec", "दिसंबर|दिसम्बर"),
)
_WEEKDAYS = (
    ("monday", "सोमवार"), ("tuesday", "मंगलवार"), ("wednesday", "बुधवार"),
    ("thursday", "गुरुवार|बृहस्पतिवार"), ("friday", "शुक्रवार"),
    ("saturday", "शनिवार"), ("sunday", "रविवार"),
)
_TRACKING_ID = re.compile(
    r"(?:\b(?:tracking|claim)\s*(?:id|identifier|number|reference)\b|ट्रैकिंग\s*(?:आई[ .]?डी|नंबर|संख्या))"
    r"[\s:#=–-]+[a-z0-9_/-]{5,40}(?![\w/-])", re.I
)


def _private(source: str, target: str) -> bool:
    return bool(privacy_categories(source, target) or _TRACKING_ID.search(source) or _TRACKING_ID.search(target))


def _calendar_tokens(text: str, *, english: bool) -> set:
    fields = {tuple(map(int, match.groups())) for match in _DATE.finditer(_digits(text))}
    for kind, group in (("weekday", _WEEKDAYS), ("month", _MONTHS)):
        for number, (en, hi) in enumerate(group):
            pattern = rf"\b(?:{en})\b" if english else hi
            if english and en == "may":
                pattern = r"\b(?:(?:in|on|by|of|before|after|until|next|this)\s+may\b|may\s+\d|\d(?:st|nd|rd|th)?\s+may\b)"
            if re.search(pattern, text, re.I):
                fields.add((kind, number))
    return fields


def compare_translation(source: str, candidate: str, reference: str) -> dict:
    """Return triage signals. Matching Hindi can still be unfaithful."""
    clean_candidate, clean_reference = source_key(candidate), source_key(reference)
    similarity = SequenceMatcher(None, clean_candidate, clean_reference, autojunk=False).ratio()
    signals = []
    source_dates = _calendar_tokens(source, english=True)
    for name, target in (("candidate", candidate), ("reference", reference)):
        flags = review_flags(source, target)
        if "named_entity_check" in flags:
            signals.append(f"{name}_verify_name_or_transliteration")
        if "extra_latin_text" in flags or re.search(r"<\|[^>]+\|>|</?think>|^\s*[`{\[]", target):
            signals.append(f"{name}_unexpected_text")
        if "factual_fidelity_check" in flags:
            signals.append(f"{name}_verify_factual_markers")
        if _numbers(source) != _numbers(target):
            signals.append(f"{name}_number_difference")
        target_dates = _calendar_tokens(target, english=False)
        if source_dates != target_dates and (source_dates or target_dates):
            signals.append(f"{name}_calendar_difference")
        if bool(_EN_NEGATION.search(source)) != bool(_HI_NEGATION.search(target)):
            signals.append(f"{name}_verify_negation")
        words = source_key(target).split()
        triples = list(zip(words, words[1:], words[2:]))
        if triples and 2 * (len(triples) - len(set(triples))) >= len(triples):
            signals.append(f"{name}_possible_repetition")
        if not DEVANAGARI.search(target) or len(EN_WORD.findall(target)) > len(re.findall(r"[\u0900-\u097f]+", target)):
            signals.append(f"{name}_verify_hindi_script")
    for name, shorter, longer in (("candidate", clean_candidate, clean_reference), ("reference", clean_reference, clean_candidate)):
        if len(shorter) * 1.6 < len(longer):
            signals.append(f"{name}_possible_missing_text_or_extra_text_in_alternative")
    if similarity < 0.55:
        signals.append("low_character_similarity")
    return {"character_similarity": round(similarity, 4), "signals": signals,
            "review_priority": "high" if any("number_difference" in s or "calendar_difference" in s or
                                            "verify_negation" in s or "unexpected_text" in s for s in signals)
            else "medium" if signals else "normal"}


def _identity(row: dict, generation: dict) -> dict:
    return {"schema_version": 1, "id": row["id"], "source_en": row["source_en"], "target_hi": row["target_hi"],
            "input_content_hash": content_hash(row), "model_id": MODEL_ID, "revision": REVISION,
            "precision": "fp16", "generation": generation, "use": "reference_signal_only"}


def _resume(path: Path, candidates: dict, generation: dict) -> set:
    if not path.is_file():
        return set()
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError("Output ends in a partial record. Preserve the file and move only the unfinished line aside.")
    existing = index(read_objects(data, "IndicTrans2 references"))
    for key, result in existing.items():
        if key not in candidates:
            raise ValueError("Existing output contains a candidate excluded by the current privacy screen.")
        if any(result.get(field) != value for field, value in _identity(candidates[key], generation).items()):
            raise ValueError("Existing output differs in candidate content or generation configuration.")
        if result["reference_hi"] is not None and _private("", result["reference_hi"]):
            raise ValueError("Existing reference needs quarantine under the current privacy screen.")
    return set(existing)


def _generate(backend, batch: list[dict], settings: GenerationSettings) -> list:
    requests = [InferenceRequest(row["source_en"]) for row in batch]
    try:
        return backend.generate_batch(requests, settings)
    except IndicInputTooLong as exc:
        valid = [request for i, request in enumerate(requests) if i not in exc.indices]
        translated = iter(backend.generate_batch(valid, settings))
        return [None if i in exc.indices else next(translated) for i in range(len(batch))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--quarantine", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, help="Maximum new candidates for this invocation")
    parser.add_argument("--plan", action="store_true", help="Check scope, exclusions and resume state on CPU")
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 64 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size must be 1–64 and any limit must be positive.")
    if not 1 <= args.max_new_tokens <= 256:
        parser.error("The pinned checkpoint supports 1–256 output tokens.")
    try:
        rows, manifest, _ = bundle_rows(args.bundle, "candidates.jsonl")
        scope = manifest.get("review_scope")
        if scope != "training_candidates" and not (
            scope is None and "previously_reviewed.jsonl" in manifest["output_sha256"]
        ):
            raise ValueError("Reference generation requires the staged training candidates bundle.")
        by_id = index(rows)
        reviews = index(read_objects(args.reviews.read_bytes(), "AI reviews"))
        held = index([row for path in args.quarantine for row in read_objects(path.read_bytes(), "Quarantines")])
        for records in (reviews, held):
            if any(key not in by_id or rec["input_content_hash"] != content_hash(by_id[key])
                   for key, rec in records.items()):
                raise ValueError("Review or quarantine does not match the pinned candidate content.")
        if any(row.get("status") != "quarantined" for row in held.values()):
            raise ValueError("Exclusions must contain quarantine records.")
        eligible = {row["id"]: row for row in rows if row["mode"] == "translate" and row["id"] not in held
                    and not _private(row["source_en"], " ".join([row["target_hi"], *row.get("required_facts", [])]))}
        settings = GenerationSettings(max_new_tokens=args.max_new_tokens, do_sample=False)
        generation = {"max_new_tokens": settings.max_new_tokens, "num_beams": BEAMS, "do_sample": False,
                      "use_cache": settings.use_cache, "repetition_penalty": settings.repetition_penalty,
                      "src_lang": SOURCE_LANGUAGE, "tgt_lang": TARGET_LANGUAGE}
        model = load_model_settings(Path("configs/indictrans2.yaml"))
        if (model.model_id, model.revision, model.precision) != (MODEL_ID, REVISION, Precision.FP16):
            raise ValueError("Expected the pinned IndicTrans2 FP16 configuration.")

        def pending():
            done = _resume(args.output, eligible, generation)
            remaining = [row for key, row in sorted(eligible.items()) if key not in reviews and key not in done]
            print(json.dumps({"screened_translate": len(eligible), "completed": len(done), "pending": len(remaining)}),
                  flush=True)
            return remaining[:args.limit]

        if args.plan:
            pending()
            return 0
        with _gpu_process_lock():
            todo = pending()
            if not todo:
                return 0
            with open_indictrans2(model, InputLimits()) as backend:
                for start in range(0, len(todo), args.batch_size):
                    batch = todo[start:start + args.batch_size]
                    results = _generate(backend, batch, settings)
                    output = []
                    for row, result in zip(batch, results, strict=True):
                        reference = result.response if result is not None else None
                        withheld = reference is not None and _private("", reference)
                        status = "input_too_long" if result is None else "reference_withheld" if withheld else "generated"
                        output.append({
                            **_identity(row, generation), "status": status,
                            "reference_hi": None if withheld else reference,
                            "comparison": compare_translation(row["source_en"], row["target_hi"], reference)
                            if not withheld and reference is not None else None,
                            "decoding": result.decoding if result is not None else None,
                            "finish_reason": result.metrics.finish_reason if result is not None else None,
                        })
                    _append(args.output, output)
                    print(f"Saved {start + len(batch)}/{len(todo)} references in this run.", flush=True)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"BhashaAI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
