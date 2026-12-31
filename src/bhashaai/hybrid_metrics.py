"""Matched pilot metrics and optional explicit qualitative assessments."""

import re
from collections import Counter, defaultdict

from . import baseline, hybrid
from .finetuned_metrics import changes, cue_warnings, matched, summary
from .indic_reference import compare_translation


def condition_warning(source, target):
    en = bool(re.search(r"\b(?:if|unless|once|provided that|subject to|only when|until)\b", source, re.I))
    hi = bool(re.search(r"अगर|यदि|जब|तभी|शर्त|बशर्ते|जब तक|होने पर|कहे तो|तो ही", target))
    return en and not hi


def quality_summary(cases, rows):
    metrics = summary(cases, rows)
    observed = [case for case in cases if case.id in rows]
    flags = [case.id for case in observed if condition_warning(case.source_en, rows[case.id]["result"]["response"])]
    metrics["condition_marker_warning"] = {"count": len(flags), "denominator": len(observed),
                                           "rate": len(flags) / len(observed) if observed else None, "ids": flags}
    return metrics


def case_output(case, row):
    if row is None:
        return None
    output = row["result"]["response"]
    warnings = list(cue_warnings(case, output))
    warnings.extend(flag for flag in compare_translation(case.source_en, output, case.target_hi)["signals"]
                    if flag.startswith("candidate_"))
    if condition_warning(case.source_en, output):
        warnings.append("condition_marker_warning")
    return {"text": output, "sha256": baseline.object_sha256(row), "heuristic_warnings": warnings,
            "generation_seconds": row["result"]["metrics"]["latency_seconds"], "finish_reason": row["result"]["metrics"]["finish_reason"]}


def review_template(rows):
    return [{"id": row["id"], "assessor": None, "assessor_type": None,
             "outcomes": {key: {"prediction_sha256": value["sha256"] if value else None,
                                  "severity": None, "notes": None} for key, value in row["outputs"].items()}}
            for row in rows]


def verified_translation_rows(experiment, cases):
    """Link verified saved Translate rows to their exact task-case sources."""
    cached = {}
    for case in cases:
        evidence = experiment.cache[case.id]
        original = experiment.indic[evidence["id"]]
        if (original["case"]["id"] != evidence["id"]
                or case.source_en != evidence["source_en"] or case.source_en != original["case"]["source_en"]
                or original["case"]["mode"] != "translate" or original["result"]["request"]["mode"] != "translate"
                or original["result"]["request"]["source"] != case.source_en
                or original["result"]["model"]["backend"] != "indictrans2-transformers"
                or baseline.object_sha256(original) != evidence["prediction_sha256"]
                or original["result"]["response"] != evidence["translation_hi"]):
            raise ValueError(f"Translation-only comparator source or prediction differs for {case.id}.")
        cached[case.id] = original
    return cached


def translation_only_comparison(experiment, cases, adapted):
    """Score the verified cached translation as a task-output comparator on the same IDs."""
    cached = verified_translation_rows(experiment, cases)
    groups = {mode: [case for case in cases if case.mode == mode] for mode in hybrid.MODES}
    result = {}
    for mode, group in groups.items():
        common = [case for case in group if case.id in adapted]
        left, right = quality_summary(common, cached), quality_summary(common, adapted)
        result[mode] = {"expected": len(group), "matched": len(common), "indic_translation_only": left,
                        "B": right, "change_B_vs_indic": changes(left, right)}
    return {"scope": "cached_translation_as_simplify_explain_comparator", "by_mode": result,
            "interpretation": "Reference overlap measures similarity to the task answer. Assess useful transformation and fidelity separately."}


def translation_review_summary(experiment, qualitative, assessments, *, strategies=("A", "B", "C")):
    """Summarize explicitly assessed translation-only and B transformation judgments."""
    if not assessments:
        return None
    by_id = {row["id"]: row for row in qualitative}
    counts = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    for item in assessments:
        if "indic_translation" not in item or "B_contribution" not in item:
            continue
        key = item["id"]
        if key not in by_id or key in seen or not item["assessor"] or item["assessor_type"] not in {"human", "ai_assisted"}:
            raise ValueError("Translation-only reviews require unique case IDs and a declared assessor.")
        seen.add(key)
        translation = item["indic_translation"]
        contribution = item["B_contribution"]
        if (translation["prediction_sha256"] != experiment.cache[key]["prediction_sha256"]
                or translation["severity"] not in {"pass", "minor", "material", "critical", "uncertain"}
                or contribution["category"] not in {"useful", "minimal", "unchanged", "degradation", "mixed"}
                or not translation.get("notes") or not contribution.get("notes")):
            raise ValueError(f"Invalid translation-only review for {key}.")
        if item["outcomes"]["B"]["prediction_sha256"] != by_id[key]["outputs"]["B"]["sha256"]:
            raise ValueError(f"Transformation review refers to a changed B prediction for {key}.")
        kind = item["assessor_type"]
        counts[kind]["indic_severity"][translation["severity"]] += 1
        counts[kind]["B_contribution"][contribution["category"]] += 1
        for strategy in strategies:
            suitability = item["outcomes"][strategy].get("task_suitability")
            if suitability not in {"adequate", "limited", "unsuitable"}:
                raise ValueError(f"Invalid task suitability for {key} / {strategy}.")
            counts[kind][f"{strategy}_task_suitability"][suitability] += 1
        if translation.get("task_suitability") in {"adequate", "limited", "unsuitable"}:
            counts[kind]["indic_task_suitability"][translation["task_suitability"]] += 1
    return {"reviewed": len(seen), "counts_by_assessor_type": {kind: {key: dict(value) for key, value in groups.items()}
                                                               for kind, groups in counts.items()}}


def recommendation(rows, assessments, *, strategies=("A", "B", "C")):
    if not rows or any(not all(row["outputs"].values()) for row in rows):
        return {"candidate": None, "reason": "Awaiting all matched predictions."}
    if not assessments:
        return {"candidate": None, "reason": "Awaiting source-grounded qualitative evidence. Scores and lexical warnings alone are insufficient."}
    by_id = {row["id"]: row for row in rows}
    reviewed = set()
    seen = set()
    counts = {strategy: Counter() for strategy in strategies}
    by_type = defaultdict(lambda: {strategy: Counter() for strategy in counts})
    regressions = Counter()
    types = set()
    for item in assessments:
        key = item["id"]
        if key not in by_id or key in seen:
            raise ValueError("Qualitative assessments require unique case IDs.")
        seen.add(key)
        if not item["assessor"] or item["assessor_type"] not in {"human", "ai_assisted"}:
            continue
        outcomes = item["outcomes"]
        if set(outcomes) != set(counts):
            raise ValueError("Assess all compared strategies on the same case.")
        for strategy, entry in outcomes.items():
            if entry["prediction_sha256"] != by_id[key]["outputs"][strategy]["sha256"]:
                raise ValueError("Qualitative decision refers to a changed prediction.")
            if entry["severity"] is not None and (entry["severity"] not in {"pass", "minor", "material", "critical", "uncertain"}
                                                   or not isinstance(entry["notes"], str) or not entry["notes"].strip()):
                raise ValueError("Provide an explicit severity and source-grounded note.")
        if any(entry["severity"] is None for entry in outcomes.values()):
            continue
        reviewed.add(key)
        types.add(item["assessor_type"])
        for strategy in counts:
            severity = outcomes[strategy]["severity"]
            counts[strategy][severity] += 1
            by_type[item["assessor_type"]][strategy][severity] += 1
            if strategy != "A" and severity == "critical" and outcomes["A"]["severity"] != "critical":
                regressions[strategy] += 1
    evidence = {"reviewed": len(reviewed), "assessor_types": sorted(types),
                "severity_counts_by_assessor_type": {kind: {key: dict(c) for key, c in groups.items()}
                                                     for kind, groups in by_type.items()}}
    if len(reviewed) != len(rows) or any(c["uncertain"] for c in counts.values()):
        return {"candidate": None, "reason": "Qualitative evidence remains incomplete or uncertain.", **evidence}
    serious = {key: c["material"] + c["critical"] for key, c in counts.items()}
    candidates = [key for key in strategies[1:] if serious[key] < serious["A"] and not regressions[key]
                  and counts[key]["critical"] <= counts["A"]["critical"]]
    if not candidates:
        return {"candidate": None, "reason": "No candidate reduced serious errors without new critical regressions.",
                "new_critical_regressions": dict(regressions), **evidence}
    best = min(candidates, key=lambda key: (counts[key]["critical"], serious[key]))
    tied = [key for key in candidates if (counts[key]["critical"], serious[key]) == (counts[best]["critical"], serious[best])]
    if len(tied) > 1:
        return {"candidate": None, "reason": "The candidates tied on serious-error evidence.", **evidence}
    return {"candidate": best, "reason": "Candidate reduced serious errors on the reviewed cases without new critical regressions.", **evidence}


def evaluate(experiment, *, save=False, assessments=None):
    predictions = {"A": experiment.control}
    hashes = {"A": experiment.identities["A_sha256"]}
    runtime = {"A": experiment.identities["A"], "indic_cache": experiment.identities["indictrans2"]}
    for key in ("B", "C"):
        manifest, predictions[key], hashes[key] = hybrid.read_predictions(experiment, key)
        runtime[key] = manifest["runtime"] if manifest else None
    pilot = [case for case in experiment.cases if case.id in experiment.pilot_ids]
    common = [case for case in pilot if all(case.id in rows for rows in predictions.values())]
    groups = {mode: [case for case in common if case.mode == mode] for mode in hybrid.MODES}
    domains = {f"{mode}/{domain}": [case for case in cases if case.domain == domain]
               for mode, cases in groups.items() for domain in sorted({case.domain for case in cases})}

    def scores(cases):
        summaries = {key: quality_summary(cases, rows) for key, rows in predictions.items()}
        # Include stage-wise measured time. Sums are historical estimates, not an end-to-end measurement.
        sums = [experiment.cache[case.id]["metrics"]["latency_seconds"] + predictions["B"][case.id]["result"]["metrics"]["latency_seconds"]
                for case in cases if case.id in predictions["B"]]
        from .baseline_metrics import _spread
        return {"matched": len(cases), "summary": summaries,
                "changes_vs_A": {key: changes(summaries["A"], summaries[key]) for key in ("B", "C")},
                "B_two_stage_generation_seconds_sum_estimate": _spread(sums)}

    qualitative = [{"id": case.id, "mode": case.mode, "domain": case.domain, "source_en": case.source_en,
                    "reference_hi": case.target_hi, "indic_context": experiment.cache[case.id]["translation_hi"],
                    "outputs": {key: case_output(case, rows.get(case.id)) for key, rows in predictions.items()}}
                   for case in pilot]
    translation_route = matched(experiment.control, experiment.indic, experiment.translation_cases,
                                name="A_direct_qwen_vs_B_indic")
    translation_route["system_labels"] = {"baseline": "A direct Qwen", "finetuned": "B IndicTrans2"}
    report = {"scope": "phase5a1_validation_research", "pilot_ids": list(experiment.pilot_ids), "matched": len(common),
              "expected": len(pilot), "complete": len(common) == len(pilot), "prediction_sha256": hashes, "runtime": runtime,
              "by_mode": {key: scores(rows) for key, rows in groups.items()},
              "by_mode_domain": {key: scores(rows) for key, rows in domains.items()},
              "coverage": {key: len(set(experiment.pilot_ids) & rows.keys()) for key, rows in predictions.items()},
              "translation_route": translation_route,
              "expanded_validation": {key: matched(predictions["A"], predictions[key], experiment.cases, name=f"A_vs_{key}")
                                      for key in ("B", "C")},
              "qualitative": qualitative, "recommendation": recommendation(qualitative, assessments),
              "translation_only_comparison": translation_only_comparison(experiment, pilot, predictions["B"]),
              "translation_review": translation_review_summary(experiment, qualitative, assessments),
              "limitations": ["Lexical and length warnings are heuristic. Qualitative judgments need source-grounded review.",
                              "B uses cached translation. Its measured Qwen stage excludes Indic generation; stage sums estimate sequential latency.",
                              "The targeted pilot is descriptive and cannot establish generalization or population error rates."]}
    if save and any(predictions[key] for key in ("B", "C")):
        baseline.write_json(experiment.directory / "comparison.json", report)
        template = experiment.directory / "qualitative_template.json"
        if report["complete"] and not template.exists():
            baseline.write_json(template, review_template(qualitative))
    return report


def evaluate_expanded(experiment, *, pilot_assessments=None, expanded_assessments=None):
    """Compare the complete A/B/cache cohort independently of C's pilot coverage."""
    from .baseline_metrics import _spread

    cases = experiment.cases
    expected = {case.id for case in cases}
    manifest, adapted, checksum = hybrid.read_predictions(experiment, "B")
    if manifest is None or set(adapted) != expected or not expected <= experiment.control.keys():
        raise ValueError("Expanded comparison requires complete matched A and B predictions.")
    for case in cases:
        identity = baseline.case_identity(case)
        if any(rows[case.id]["case"] != identity for rows in (experiment.control, adapted)):
            raise ValueError(f"Expanded matched case identity differs for {case.id}.")
    cached = verified_translation_rows(experiment, cases)
    predictions = {"A": experiment.control, "B": adapted, "IndicOnly": cached}
    strategies = ("A", "B")
    groups = {mode: [case for case in cases if case.mode == mode] for mode in hybrid.MODES}
    domains = {f"{mode}/{domain}": [case for case in group if case.domain == domain]
               for mode, group in groups.items() for domain in sorted({case.domain for case in group})}

    def scores(group):
        summaries = {key: quality_summary(group, rows) for key, rows in predictions.items()}
        deltas = {key: changes(summaries[key], summaries["B"]) for key in ("A", "IndicOnly")}
        for key, delta in deltas.items():
            left = summaries[key]["condition_marker_warning"]["rate"]
            right = summaries["B"]["condition_marker_warning"]["rate"]
            delta["condition_marker_warning"] = {"absolute": right - left,
                                                 "relative_percent": (right - left) / left * 100 if left else None}
        sums = [cached[case.id]["result"]["metrics"]["latency_seconds"]
                + adapted[case.id]["result"]["metrics"]["latency_seconds"] for case in group]
        return {"matched": len(group), "summary": summaries, "changes_B_vs": deltas,
                "B_two_stage_generation_seconds_sum_estimate": _spread(sums)}

    qualitative = [{"id": case.id, "mode": case.mode, "domain": case.domain,
                    "source_en": case.source_en, "reference_hi": case.target_hi,
                    "indic_translation_case_id": experiment.cache[case.id]["id"],
                    "outputs": {key: case_output(case, rows[case.id]) for key, rows in predictions.items()}}
                   for case in cases]
    pilot_ids = set(experiment.pilot_ids)
    assessments = []
    for entries, allowed in ((pilot_assessments, pilot_ids), (expanded_assessments, expected - pilot_ids)):
        if entries is None:
            continue
        ids = [item["id"] for item in entries]
        if len(ids) != len(set(ids)) or set(ids) != allowed:
            raise ValueError("Expanded qualitative assessments must exactly cover their designated partition.")
        for item in entries:
            assessments.append({**item, "outcomes": {key: item["outcomes"][key] for key in strategies}})
    gate_rows = [{**row, "outputs": {key: row["outputs"][key] for key in strategies}} for row in qualitative]
    gate = recommendation(gate_rows, assessments, strategies=strategies)
    regressions = [item["id"] for item in assessments if item["outcomes"]["B"]["severity"] == "critical"
                   and item["outcomes"]["A"]["severity"] not in (None, "critical")]
    review_by_mode = {}
    for mode, group in groups.items():
        ids = {case.id for case in group}
        selected = [item for item in assessments if item["id"] in ids]
        mode_rows = [row for row in gate_rows if row["id"] in ids]
        review_by_mode[mode] = {"gate": recommendation(mode_rows, selected, strategies=strategies),
                                "translation_review": translation_review_summary(experiment, mode_rows, selected, strategies=strategies)}
    configuration_hashes = {}
    for key, rows in predictions.items():
        hashes = {rows[case.id]["configuration_sha256"] for case in cases}
        if len(hashes) != 1:
            raise ValueError(f"Expanded configuration provenance differs within {key}.")
        configuration_hashes[key] = hashes.pop()
    if configuration_hashes["B"] != manifest["configuration_sha256"]:
        raise ValueError("Expanded B configuration does not match its manifest.")
    return {"scope": "phase5a1_expanded_development_validation_research", "complete": True,
            "expected": len(cases), "matched": len(cases), "coverage": {key: len(cases) for key in predictions},
            "pilot_count": len(pilot_ids), "new_case_count": len(cases) - len(pilot_ids),
            "prediction_sha256": {"A": experiment.identities["A_sha256"], "B": checksum,
                                  "IndicOnly": experiment.identities["indic_sha256"]},
            "configuration_sha256": configuration_hashes,
            "runtime": {"A": experiment.identities["A"], "B": manifest["runtime"], "IndicOnly": experiment.identities["indictrans2"]},
            "B_configuration_sha256": manifest["configuration_sha256"], "B_plan": manifest["plan"],
            "by_mode": {key: scores(group) for key, group in groups.items()},
            "by_mode_domain": {key: scores(group) for key, group in domains.items()},
            "qualitative": qualitative, "assessments": assessments, "recommendation": gate, "new_critical_regression_ids": regressions,
            "translation_review": translation_review_summary(experiment, gate_rows, assessments, strategies=strategies),
            "review_by_mode": review_by_mode,
            "limitations": ["IndicOnly scores use Simplify and Explain references to assess translation-only as a comparator.",
                            "B latency measures cached-context Qwen generation only; IndicOnly latency is historical translation generation.",
                            "Stage sums estimate sequential generation time, without a measured end-to-end request.",
                            "Warning counts are heuristic signals; qualitative judgments are reported separately by assessor type."]}


def expanded_charts(report, output=None):
    from matplotlib import pyplot as plt

    if not report["complete"] or not all(report["by_mode"][mode]["matched"] for mode in hybrid.MODES):
        raise ValueError("Expanded chart requires complete matched validation coverage.")
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    labels = ("A direct Qwen", "B hybrid Qwen stage", "IndicTrans2 only")
    for axis, metric in zip(axes, ("chrf++", "bleu", "latency"), strict=True):
        for index, mode in enumerate(hybrid.MODES):
            summaries = report["by_mode"][mode]["summary"]
            for offset, (key, label, color) in enumerate(zip(("A", "B", "IndicOnly"), labels, ("#64748b", "#2563eb", "#059669"), strict=True)):
                group = summaries[key]
                value = group["seconds_generate_only"]["p50"] if metric == "latency" else group["reference_overlap"][metric]["score"]
                axis.bar(index + (offset - 1) * .24, value, width=.23, color=color, label=label if index == 0 else None)
        axis.set_xticks(range(len(hybrid.MODES)), [f"{mode.title()} (n={report['by_mode'][mode]['matched']})" for mode in hybrid.MODES])
        axis.set_title("Median recorded stage seconds" if metric == "latency" else metric.upper())
        axis.grid(axis="y", alpha=.2)
    figure.suptitle("Expanded matched development validation · B latency excludes translation")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="lower center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, .08, 1, .93))
    if output:
        figure.savefig(output, dpi=150)
    return figure


def charts(report, output=None):
    from matplotlib import pyplot as plt

    if not all(report["by_mode"][mode]["matched"] for mode in hybrid.MODES):
        raise ValueError("Charts require three-way matched results in both modes.")
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for axis, metric in zip(axes, ("chrf++", "bleu", "latency"), strict=True):
        for index, mode in enumerate(hybrid.MODES):
            groups = report["by_mode"][mode]["summary"]
            for offset, (strategy, color) in enumerate(zip(("A", "B", "C"), ("#64748b", "#2563eb", "#059669"))):
                group = groups[strategy]
                value = group["seconds_generate_only"]["p50"] if metric == "latency" else group["reference_overlap"][metric]["score"]
                axis.bar(index + (offset - 1) * .24, value, width=.23, color=color, label=strategy if index == 0 else None)
        axis.set_xticks(range(len(hybrid.MODES)), [mode.title() for mode in hybrid.MODES])
        axis.set_title("Median Qwen generation seconds" if metric == "latency" else metric.upper())
        axis.grid(axis="y", alpha=.2)
        axis.legend()
    figure.suptitle("Matched hybrid pilot" + (" · partial coverage" if not report["complete"] else ""))
    if output:
        figure.savefig(output, dpi=150)
    return figure
