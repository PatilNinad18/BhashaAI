"""CPU-only diagnostics and matched validation metrics for Phase 3."""

from collections import Counter, defaultdict
from importlib.metadata import version

from .baseline import configure, read_predictions, write_json
from .dataset_quality import DEVANAGARI, _numbers, source_key
from .indic_reference import compare_translation


def _spread(values):
    values = sorted(values)
    if not values:
        return None
    result = {}
    for percentile in (50, 90, 95):
        rank = (len(values) - 1) * percentile / 100
        below = int(rank)
        low, high = values[below], values[min(below + 1, len(values) - 1)]
        result[f"p{percentile}"] = low + (high - low) * (rank - below)
    return {**result, "max": values[-1]}


def _overlap(pairs):
    if not pairs:
        return None
    try:
        from sacrebleu.metrics import BLEU, CHRF
    except ImportError:
        return {"status": "unavailable", "reason": "SacreBLEU is absent from the active environment"}
    outputs, targets = map(list, zip(*pairs))
    result = {"sacrebleu_version": version("sacrebleu"), "count": len(pairs)}
    for name, metric in (("chrf++", CHRF(word_order=2)), ("bleu", BLEU(tokenize="intl", effective_order=True))):
        score = metric.corpus_score(outputs, [targets])
        result[name] = {"score": score.score, "signature": str(metric.get_signature())}
    return result


def _rate(count, total):
    return {"count": count, "denominator": total, "rate": count / total if total else None}


def _observed(case, row):
    output = row["result"]["response"]
    signals = compare_translation(case.source_en, output, case.target_hi)["signals"]
    words = source_key(output).split()
    letters = [char for char in output if char.isalpha()]
    return {"output": output, "warnings": {flag.removeprefix("candidate_") for flag in signals
                                           if flag.startswith("candidate_")},
            "source_numbers": _numbers(case.source_en), "output_numbers": _numbers(output),
            "devanagari": any(DEVANAGARI.fullmatch(char) for char in letters),
            "devanagari_majority": bool(letters) and 2 * sum(bool(DEVANAGARI.fullmatch(char)) for char in letters) > len(letters),
            "repeated_single_word": len(words) >= 3 and len(set(words)) == 1}


def summarize_cases(cases, predictions, *, overlap=True):
    selected = [(case, predictions[case.id]) for case in cases if case.id in predictions]
    inspected = [(case, _observed(case, row)) for case, row in selected]
    stats = [row["result"]["metrics"] for _, row in selected]
    repeated = defaultdict(list)
    flags = Counter()
    numeric_pairs = []
    for case, item in inspected:
        flags.update(item["warnings"])
        if item["source_numbers"] or item["output_numbers"]:
            numeric_pairs.append(item["source_numbers"] == item["output_numbers"])
        output_key = source_key(item["output"])
        if output_key:
            repeated[output_key].append(case)
    reused = [group for group in repeated.values() if len({source_key(case.source_en) for case in group}) > 1]
    empty = [case.id for case, item in inspected if not item["output"].strip()]
    repeating = [case.id for case, item in inspected if item["repeated_single_word"]
                 or "possible_repetition" in item["warnings"]]
    capped = [case.id for case, row in selected if row["result"]["metrics"]["finish_reason"] == "token_limit"]
    n = len(stats)
    return {
        "expected": len(cases), "completed": n, "missing": len(cases) - n,
        "coverage": "missing" if not n else "complete" if len(cases) == n else "partial",
        "reference_overlap": _overlap([(item["output"], case.target_hi) for case, item in inspected]) if overlap else None,
        "numeric_digit_multiset_match": _rate(sum(numeric_pairs), len(numeric_pairs)),
        "warnings": {name: _rate(flags[name], n) for name in (
            "number_difference", "calendar_difference", "verify_negation", "verify_name_or_transliteration",
            "verify_hindi_script", "verify_factual_markers", "unexpected_text",
            "possible_missing_text_or_extra_text_in_alternative")},
        "contains_devanagari_letters": _rate(sum(item["devanagari"] for _, item in inspected), n),
        "majority_devanagari_letters": _rate(sum(item["devanagari_majority"] for _, item in inspected), n),
        "empty_output": _rate(len(empty), n),
        "repetition_warning": _rate(len(repeating), n),
        "flagged_ids": {"empty_output": empty, "repetition_warning": repeating, "token_limit_stop": capped},
        "shared_normalized_output_across_distinct_sources": _rate(sum(map(len, reused)), n),
        "duplicate_output_id_groups": [[case.id for case in group] for group in reused],
        "token_limit_stop": _rate(len(capped), n),
        "used_full_token_budget": _rate(sum(metrics["reached_token_limit"] for metrics in stats), n),
        "finish_reasons": dict(Counter(metrics["finish_reason"] for metrics in stats)),
        "seconds_generate_only": _spread(metrics["latency_seconds"] for metrics in stats),
        "seconds_warm_request": _spread(row["request_seconds"] for _, row in selected),
        "input_tokens": _spread(metrics["input_tokens"] for metrics in stats),
        "output_tokens": _spread(metrics["output_tokens"] for metrics in stats),
        "output_tokens_per_second": _spread(metrics["tokens_per_second"] for metrics in stats),
        "peak_allocated_gib": max((metrics["peak_vram_gib"] for metrics in stats), default=None),
        "peak_reserved_gib": max((metrics["peak_reserved_vram_gib"] for metrics in stats), default=None),
    }


GUIDANCE = (
    "Numeric, name, negation, language, length and repetition flags are review signals, not semantic judgments.",
    "Overlap is supplementary for Simplify and Explain; use the source-grounded rubric for fidelity and usefulness.",
    "Latency percentiles use linear interpolation. Request timing includes preprocessing and postprocessing; generation timing does not.",
    "Model token counts use different tokenizers. Warm-up, model loading and JSONL writing are outside scored request timing.",
    "Missing predictions stay missing. Measured empty predictions remain in corpus metrics.",
)


def model_report(run, *, save=False):
    manifest, predictions, checksum = read_predictions(run)
    groups = defaultdict(list)
    domains = defaultdict(list)
    for case in run.cases:
        groups[case.mode].append(case)
        domains[case.mode, case.domain].append(case)
    report = {"scope": "development_validation", "backend": run.backend,
              "configuration_sha256": manifest["configuration_sha256"] if manifest else None,
              "predictions_sha256": checksum, "guidance": GUIDANCE,
              "overall": summarize_cases(run.cases, predictions, overlap=False),
              "by_mode": {mode: summarize_cases(rows, predictions) for mode, rows in groups.items()},
              "by_mode_domain": {f"{mode}/{domain}": summarize_cases(rows, predictions)
                                 for (mode, domain), rows in domains.items()},
              "missing_ids": [case.id for case in run.cases if case.id not in predictions]}
    if save and predictions:
        write_json(run.directory / "metrics.json", report)
    return report


def matched_translation(qwen, indic, *, save=False):
    qwen_cases = tuple(case for case in qwen.cases if case.mode == "translate")
    if (qwen_cases != indic.cases or qwen.plan["dataset"] != indic.plan["dataset"]
            or qwen.backend != "qwen" or indic.backend != "indictrans2"):
        raise ValueError("Matched Translate comparison requires the same ordered cases, source texts and references.")
    _, qwen_rows, qwen_sha = read_predictions(qwen)
    _, indic_rows, indic_sha = read_predictions(indic)
    both = [case for case in qwen_cases if case.id in qwen_rows and case.id in indic_rows]
    report = {"scope": "development_validation_matched_translate", "guidance": GUIDANCE,
              "matched": len(both), "expected": len(qwen_cases), "complete": len(both) == len(qwen_cases),
              "missing_ids": [case.id for case in qwen_cases if case.id not in qwen_rows or case.id not in indic_rows],
              "predictions_sha256": {"qwen": qwen_sha, "indictrans2": indic_sha},
              "qwen": summarize_cases(both, qwen_rows), "indictrans2": summarize_cases(both, indic_rows)}
    if save and both:
        write_json(qwen.directory.parent / "comparison.json", report)
    return report


def compare_development(*, save=False):
    qwen, indic = configure("qwen"), configure("indictrans2")
    return model_report(qwen, save=save), model_report(indic, save=save), matched_translation(qwen, indic, save=save)
