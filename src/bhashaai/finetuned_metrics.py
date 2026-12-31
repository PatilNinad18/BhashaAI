"""CPU matched comparisons and source-grounded review materials for Phase 5A."""

import hashlib
import re
from collections import defaultdict

from . import baseline, finetuned
from .baseline_metrics import summarize_cases

MODES = ("translate", "simplify", "explain")
PREVIEW_ID = "eval-val_core-025-simplify"
_CUES = {
    "permission": (r"\b(?:can|may|permitted|allowed|optional)\b", r"सकत[ाीे]|अनुमति|इजाज़त|इजाजत|वैकल्पिक|चाहें तो|ज़रूरी नहीं|जरूरी नहीं"),
    "obligation": (r"\b(?:must|shall|mandatory|required|have to|has to|need to)\b",
                   r"(?:करना|देना|जाना|लेना|रखना|लाना|होना|करनी|देनी|लौटाना)\s+(?:होगा|पड़ेगा|पड़ेगा|पड़ेगी|पड़ेगी|है)|अनिवार्य|(?:ज़रूरी|जरूरी)(?!\s*नहीं)"),
    "deadline": (r"\b(?:no later than|before|until|deadline|due by|by\s+(?:\d|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|noon|midnight|tomorrow|the end))\b",
                 r"तक|पहले|समय[ -]?सीमा|अंतिम\s+(?:तिथि|तारीख)|आखिरी\s+(?:तिथि|तारीख)"),
}


def cue_warnings(case, output):
    """Lexical signals only, including contrast with the reviewed reference."""
    flags = []
    for name, (english, hindi) in _CUES.items():
        source = bool(re.search(english, case.source_en, re.I))
        reference = bool(re.search(hindi, case.target_hi))
        observed = bool(re.search(hindi, output))
        if (source and not observed) or observed != reference:
            flags.append(name + "_marker_difference")
    if (re.search(_CUES["permission"][0], case.source_en, re.I)
            and re.search(_CUES["obligation"][1], output)
            and not re.search(_CUES["permission"][1], output)):
        flags.append("possible_permission_to_obligation")
    return flags


def summary(cases, predictions, *, overlap=True):
    result = summarize_cases(cases, predictions, overlap=overlap)
    rows = [(case, predictions[case.id]) for case in cases if case.id in predictions]
    flags = defaultdict(list)
    for case, row in rows:
        for warning in cue_warnings(case, row["result"]["response"]):
            flags[warning].append(case.id)
    result["additional_heuristic_warnings"] = {
        key: {"count": len(flags[key]), "denominator": len(rows),
              "rate": len(flags[key]) / len(rows) if rows else None, "ids": flags[key]}
        for key in ("permission_marker_difference", "obligation_marker_difference", "deadline_marker_difference",
                    "possible_permission_to_obligation")}
    result["eos_stop_rate"] = result["finish_reasons"].get("eos", 0) / len(rows) if rows else None
    return result


def _difference(before, after):
    if before is None or after is None:
        return None
    return {"absolute": after - before, "relative_percent": (after - before) / before * 100 if before else None}


def changes(before, after):
    a, b = before["reference_overlap"], after["reference_overlap"]
    result = {}
    if a and b:
        for name in ("chrf++", "bleu"):
            if a[name]["signature"] != b[name]["signature"]:
                raise ValueError("Metric signatures must match for the paired comparison.")
            result[name] = _difference(a[name]["score"], b[name]["score"])
    for name in ("seconds_generate_only", "seconds_warm_request", "output_tokens_per_second", "input_tokens", "output_tokens"):
        result[name] = {key: _difference(before[name][key], after[name][key]) for key in ("p50", "p90", "p95", "max")} if before[name] and after[name] else None
    for name in ("peak_allocated_gib", "peak_reserved_gib", "eos_stop_rate"):
        result[name] = _difference(before[name], after[name])
    for name in ("empty_output", "repetition_warning", "token_limit_stop", "used_full_token_budget",
                 "numeric_digit_multiset_match", "majority_devanagari_letters", "shared_normalized_output_across_distinct_sources"):
        result[name] = _difference(before[name]["rate"], after[name]["rate"])
    for group in ("warnings", "additional_heuristic_warnings"):
        result[group] = {name: _difference(before[group][name]["rate"], after[group][name]["rate"])
                         for name in before[group]}
    return result


def matched(before, after, cases, *, name):
    common = tuple(case for case in cases if case.id in before and case.id in after)
    for case in common:
        expected = baseline.case_identity(case)
        if before[case.id]["case"] != expected or after[case.id]["case"] != expected:
            raise ValueError(f"Matched result source or reference differs for {case.id}.")
    groups = defaultdict(list)
    domains = defaultdict(list)
    for case in cases:
        groups[case.mode].append(case)
        domains[f"{case.mode}/{case.domain}"].append(case)

    def pair(rows):
        observed = [case for case in rows if case.id in before and case.id in after]
        left, right = summary(observed, before), summary(observed, after)
        return {"expected": len(rows), "matched": len(observed), "complete": len(observed) == len(rows),
                "baseline": left, "finetuned": right, "change": changes(left, right)}

    return {"baseline_name": name, "expected": len(cases), "matched": len(common),
            "complete": len(common) == len(cases), "missing_ids": [c.id for c in cases if c not in common],
            "by_mode": {key: pair(rows) for key, rows in groups.items()},
            "by_mode_domain": {key: pair(rows) for key, rows in domains.items()}}


def qualitative(cases, original, adapted, indic):
    rows = []
    for mode in MODES:
        mode_cases = [case for case in cases if case.mode == mode]
        selected = sorted(mode_cases, key=lambda case: hashlib.sha256(f"15122026:{case.id}".encode()).hexdigest())[:6]
        if mode == "simplify":
            selected.extend(case for case in mode_cases if case.id == PREVIEW_ID and case not in selected)
        for case in selected:
            outputs = {name: predictions[case.id]["result"]["response"] if case.id in predictions else None
                       for name, predictions in (("original", original), ("finetuned", adapted), ("indictrans2", indic))}
            rows.append({"id": case.id, "mode": mode, "domain": case.domain, "source_en": case.source_en,
                         "reference_hi": case.target_hi, "outputs": outputs,
                         "known_training_preview_check": case.id == PREVIEW_ID,
                         "heuristic_warnings": {name: cue_warnings(case, text) for name, text in outputs.items() if text is not None},
                         "human_assessment": None})
    return rows


def compare(run, *, save=False):
    qwen, indic = baseline.configure("qwen"), baseline.configure("indictrans2")
    if (run.cases != qwen.cases or run.plan["dataset"] != qwen.plan["dataset"]
            or run.plan["decoding"] != qwen.plan["decoding"] or run.plan["prompt_version"] != qwen.plan["prompt_version"]
            or tuple(case for case in run.cases if case.mode == "translate") != indic.cases):
        raise ValueError("Matched comparison requires the original cases, prompts and Qwen decoding.")
    qm, q, qsha = baseline.read_predictions(qwen)
    im, i, isha = baseline.read_predictions(indic)
    fm, f, fsha = finetuned.read_predictions(run)
    if len(q) != len(qwen.cases) or len(i) != len(indic.cases):
        raise ValueError("Original development baselines must be complete.")
    if any(baseline.file_sha256(qwen.directory.parent / name) != digest
           for name, digest in run.plan["baseline_sha256"].items()):
        raise ValueError("A saved baseline artifact changed during comparison.")
    report = {"scope": "phase5a_research_validation", "complete": len(f) == len(run.cases),
              "adapter": run.plan["model"]["adapter"], "predictions_sha256": {"original": qsha, "indictrans2": isha, "finetuned": fsha},
              "diagnostic_policy": "Automatic marker differences are heuristic review signals. Human semantic assessments require explicit review.",
              "runtime": {"original": qm["runtime"], "indictrans2": im["runtime"], "finetuned": fm["runtime"] if fm else None},
              "original_comparison": matched(q, f, run.cases, name="original_qwen"),
              "indictrans2_comparison": matched(i, f, indic.cases, name="indictrans2"),
              "qualitative": qualitative(run.cases, q, f, i)}
    if save and f:
        baseline.write_json(run.directory / "comparison.json", report)
        baseline.write_json(run.directory / "qualitative.json", report["qualitative"])
    return report


def model_report(run, *, save=False):
    manifest, rows, sha = finetuned.read_predictions(run)
    result = {"scope": "phase5a_research_validation", "predictions_sha256": sha,
              "configuration_sha256": manifest["configuration_sha256"] if manifest else None,
              "adapter": run.plan["model"]["adapter"], "overall": summary(run.cases, rows, overlap=False),
              "by_mode": {}, "by_mode_domain": {}}
    for mode in MODES:
        selected = [case for case in run.cases if case.mode == mode]
        result["by_mode"][mode] = summary(selected, rows)
        for domain in sorted({case.domain for case in selected}):
            result["by_mode_domain"][f"{mode}/{domain}"] = summary([case for case in selected if case.domain == domain], rows)
    result["missing_ids"] = [case.id for case in run.cases if case.id not in rows]
    if save and rows:
        baseline.write_json(run.directory / "metrics.json", result)
    return result


def comparison_charts(report, *, output=None):
    from matplotlib import pyplot as plt

    original = report["original_comparison"]["by_mode"]
    indic = report["indictrans2_comparison"]["by_mode"]["translate"]
    if not all(original[mode]["matched"] for mode in MODES):
        raise ValueError("Charts require observed predictions in each mode.")
    # On Translate, all three systems use the same matched IDs.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for axis, metric in zip(axes, ("chrf++", "bleu", "latency"), strict=True):
        for index, mode in enumerate(MODES):
            pair = original[mode]
            values = [pair["baseline"], pair["finetuned"]]
            if mode == "translate":
                values.append(indic["baseline"])
            scores = [v["seconds_generate_only"]["p50"] if metric == "latency" else v["reference_overlap"][metric]["score"] for v in values]
            for offset, (score, color, name) in enumerate(zip(scores, ("#64748b", "#2563eb", "#059669"),
                                                               ("Qwen original", "Fine-tuned", "IndicTrans2"))):
                axis.bar(index + (offset - 1) * 0.24, score, width=0.23, color=color,
                         label=name if index == 0 else None)
        axis.set_xticks(range(3), [mode.title() for mode in MODES])
        axis.set_title("Median generation seconds" if metric == "latency" else metric.upper())
        axis.grid(axis="y", alpha=0.2)
        axis.legend(fontsize=8)
    fig.suptitle("Matched development validation" + (" · partial coverage" if not report["complete"] else ""))
    if output:
        fig.savefig(output, dpi=150)
    return fig
