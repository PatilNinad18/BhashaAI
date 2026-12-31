"""CPU-only final evaluation reports, with separate task and benchmark denominators."""

import hashlib
from collections import defaultdict

from . import baseline, final_benchmarks, final_evaluation as final, hybrid_metrics
from .baseline_metrics import _spread


def _batch_timing(rows):
    batches = {row["batch"]["id"]: row["batch"] for row in rows.values()}
    generation = sum(batch["generation_seconds"] for batch in batches.values())
    request = sum(batch["request_seconds"] for batch in batches.values())
    tokens = sum(row["result"]["metrics"]["output_tokens"] for row in rows.values())
    return {"batches": len(batches), "examples": len(rows), "output_tokens": tokens,
            "batch_sizes": _spread(batch["size"] for batch in batches.values()),
            "batch_generation_seconds": _spread(batch["generation_seconds"] for batch in batches.values()),
            "batch_request_seconds": _spread(batch["request_seconds"] for batch in batches.values()),
            "total_generation_seconds": generation, "total_request_seconds": request,
            "examples_per_generation_second": len(rows) / generation if generation else None,
            "examples_per_request_second": len(rows) / request if request else None,
            "output_tokens_per_generation_second": tokens / generation if generation else None}


def benchmark_summary(run, predictions):
    result = hybrid_metrics.quality_summary(run.cases, predictions)
    result["batch_timing"] = _batch_timing(predictions)
    result["configured_batch_size"] = run.plan["batch_size"]
    if run.plan["batch_size"] > 1:
        # The backend records one elapsed generation time per batch, shared by its result rows.
        # Discard repeated per-row latency/throughput summaries and report actual batch measurements.
        for key in ("seconds_generate_only", "seconds_warm_request", "output_tokens_per_second"):
            result[key] = None
        result["timing_scope"] = "batch_only; single-request latency unavailable"
    else:
        result["timing_scope"] = "single_request"
    return result


def _groups(cases, rows):
    domains = defaultdict(list)
    for case in cases:
        domains[case.domain].append(case)
    return {"overall": hybrid_metrics.quality_summary(cases, rows),
            "by_domain": {domain: hybrid_metrics.quality_summary(group, rows) for domain, group in sorted(domains.items())}}


def _development_delta(development, observed):
    if observed["coverage"] != "complete":
        return None
    scores = {}
    for metric in ("chrf++", "bleu"):
        before, after = development["reference_overlap"][metric], observed["reference_overlap"][metric]
        if before["signature"] != after["signature"]:
            raise ValueError("Development and final metric signatures differ.")
        scores[metric] = {"development": before["score"], "heldout": after["score"],
                          "difference_points": after["score"] - before["score"]}
    return {"development_count": development["completed"], "heldout_count": observed["completed"], "scores": scores,
            "interpretation": "Different source sets; descriptive score difference, not a matched model comparison."}


def _review_samples(cases, predictions, *, per_domain=True, limit=6):
    eligible = [case for case in cases if all(case.id in rows for rows in predictions.values())]
    rank = lambda case: hashlib.sha256(f"15122026:{case.id}".encode()).hexdigest()
    if per_domain:
        groups = defaultdict(list)
        for case in eligible:
            groups[case.domain].append(case)
        selected = [min(group, key=rank) for _, group in sorted(groups.items())]
    else:
        selected = sorted(eligible, key=rank)[:limit]
    return [{"id": case.id, "mode": case.mode, "domain": case.domain, "source_en": case.source_en,
             "reference_hi": case.target_hi, "outputs": {key: hybrid_metrics.case_output(case, rows[case.id])
                                                         for key, rows in predictions.items()},
             "semantic_assessment": None, "assessor_type": None} for case in selected]


def report(evaluation, *, save=False):
    runs = evaluation.indic_runs
    manifests, predictions, digests = {}, {}, {}
    for name, run in runs.items():
        manifests[name], predictions[name], digests[name] = final.read_indic_predictions(run)
    custom_run = runs[final.INDIC_RUNS[0]]
    translations = predictions[final.INDIC_RUNS[0]]
    custom = evaluation.groups["heldout"]
    transform_rows = {}
    hybrid_manifest, hybrid_digest = None, None
    blocker = None
    if len(translations) == len(custom_run.cases) and all(row["result"]["response"].strip() for row in translations.values()):
        experiment = final.configure_hybrid(evaluation)
        hybrid_manifest, transform_rows, hybrid_digest = final.read_hybrid_predictions(experiment)
    else:
        blocker = "Complete the custom translations with nonempty outputs before hybrid generation."
        if (evaluation.directory / final.HYBRID_RUN / "manifest.json").exists():
            raise ValueError("Hybrid artifacts exist without a complete verified translation cache.")
    source_rows = {case.source_en: translations[case.id] for case in custom_run.cases if case.id in translations}
    by_mode = {"translate": {"primary_IndicTrans2": _groups(custom_run.cases, translations)}}
    qualitative = _review_samples(custom_run.cases, {"primary_IndicTrans2": translations})
    compare = evaluation.selected["expanded_development_comparison"]
    development = final_benchmarks.load_comparison(compare)
    compare = evaluation.selected["development_comparison"]
    translate_dev = final_benchmarks.load_comparison(compare)["indictrans2"]
    dev_deltas = {"translate": {"primary_IndicTrans2": _development_delta(translate_dev, by_mode["translate"]["primary_IndicTrans2"]["overall"])}}
    for mode in ("simplify", "explain"):
        cases = [case for case in custom if case.mode == mode]
        cached = {case.id: source_rows[case.source_en] for case in cases if case.source_en in source_rows}
        by_mode[mode] = {"experimental_B": _groups(cases, transform_rows),
                         "IndicTrans2_only_comparator": _groups(cases, cached)}
        common = [case for case in cases if case.id in cached and case.id in transform_rows]
        left, right = (hybrid_metrics.quality_summary(common, rows) for rows in (cached, transform_rows))
        by_mode[mode]["matched_translation_comparison"] = {"expected": len(cases), "matched": len(common),
                "indic_only": left, "experimental_B": right,
                "B_minus_indic": hybrid_metrics.changes(left, right),
                "sequential_generation_seconds_sum_estimate": _spread(cached[case.id]["result"]["metrics"]["latency_seconds"]
                    + transform_rows[case.id]["result"]["metrics"]["latency_seconds"] for case in common)}
        scores = development["by_mode"][mode]["summary"]
        dev_deltas[mode] = {"experimental_B": _development_delta(scores["B"], by_mode[mode]["experimental_B"]["overall"]),
                            "IndicTrans2_only_comparator": _development_delta(scores["IndicOnly"], by_mode[mode]["IndicTrans2_only_comparator"]["overall"])}
        qualitative.extend(_review_samples(cases, {"IndicTrans2_only_comparator": cached, "experimental_B": transform_rows}))
    benchmarks = {name: benchmark_summary(runs[name], predictions[name]) for name in final.INDIC_RUNS[1:]}
    external_samples = {name: _review_samples(runs[name].cases, {"IndicTrans2": predictions[name]}, per_domain=False)
                        for name in benchmarks}
    coverage = {"heldout_translate": {"expected": 30, "completed": len(translations)},
                "heldout_simplify": {"expected": 30, "completed": sum(case.mode == "simplify" and case.id in transform_rows for case in custom)},
                "heldout_explain": {"expected": 30, "completed": sum(case.mode == "explain" and case.id in transform_rows for case in custom)},
                **{name: {"expected": len(runs[name].cases), "completed": len(predictions[name])} for name in benchmarks}}
    result = {"scope": "phase5b_final_research_evaluation_only", "dataset_integrity": evaluation.integrity,
              "identity": evaluation.identity, "routing": evaluation.selected["routing"],
              "strict_development_gate": evaluation.selected["expanded_development_comparison"]["strict_gate"],
              "complete": all(item["completed"] == item["expected"] for item in coverage.values()),
              "coverage": coverage, "hybrid_blocker": blocker,
              "prediction_sha256": {**digests, final.HYBRID_RUN: hybrid_digest},
              "configuration_sha256": {key: value["configuration_sha256"] if value else None for key, value in
                                        {**manifests, final.HYBRID_RUN: hybrid_manifest}.items()},
              "runtime": {key: value["runtime"] if value else None for key, value in
                          {**manifests, final.HYBRID_RUN: hybrid_manifest}.items()},
              "custom_by_mode": by_mode, "external_benchmarks": benchmarks, "development_vs_heldout": dev_deltas,
              "qualitative_samples": qualitative, "external_qualitative_samples": external_samples,
              "review_status": {"ai_assisted_assessments": 0, "human_confirmed_assessments": 0},
              "research_only": True, "deferred_statistical_audit_records": 535,
              "limitations": ["Semantic warnings are heuristic; no qualitative approvals are inferred from them.",
                              "IndicTrans2-only outputs are translations scored against task references, not completed transformations.",
                              "B timing measures its Qwen stage; the two-stage sum is an estimate, not measured end-to-end latency.",
                              "Batch elapsed time and aggregate throughput are distinct from single-request latency.",
                              "Development and final datasets differ. No threshold or frozen routing is changed using final scores.",
                              "Research-only; experimental transformations disabled by default; no production certification or public distribution."]}
    if save:
        baseline.write_json(evaluation.directory / "final_report.json", result)
    return result
