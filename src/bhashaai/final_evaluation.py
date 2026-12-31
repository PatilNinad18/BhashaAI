"""Frozen Phase 5B research evaluation. GPU execution always requires explicit opt-in."""

import json
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

from . import baseline, hybrid, final_benchmarks
from .dataset_quality import SourceIndex, check_cross_split, source_key
from .dataset_review import read_objects, read_in22
from .experiment import append_jsonl
from .prepare_data import REVISION
from .training import require_gpu

PLAN = baseline.ROOT / "configs/phase5_final_plan.json"
PLAN_SHA256 = "0daffa18fdbbc8e4ff8d0855532c4a8acc7577c4dde2621dc71ed0499e66c51e"
INDIC_RUNS = ("heldout-indictrans2", "IN22-Gen", "IN22-Conv")
HYBRID_RUN = "heldout-hybrid-B"


def _json(path):
    return json.loads(path.read_bytes())


def frozen_plan(*, confirm=False):
    if not confirm:
        raise ValueError("Final evaluation requires explicit confirmation of frozen model selection.")
    if baseline.file_sha256(PLAN) != PLAN_SHA256:
        raise ValueError("Frozen final evaluation plan SHA-256 differs.")
    selection_sha = final_benchmarks.authorize(PLAN, confirm=True)
    plan = _json(PLAN)
    selected = _json(Path(plan["frozen_selection"]["file"]))
    expanded = selected["expanded_development_comparison"]
    comparison = final_benchmarks.load_comparison(expanded)
    expected_routes = {"translate": {"system": "indictrans2", "enabled_by_default": True},
                       **{mode: {"system": "B", "enabled_by_default": False} for mode in hybrid.MODES}}
    if (selected["routing"] != expected_routes or selected["research_only"] is not True
            or selected["production_certification_available"] is not False
            or selected["deferred_statistical_audit_records"] != 535
            or comparison["matched"] != 70 or comparison["complete"] is not True
            or comparison["recommendation"] != expanded["strict_gate"]
            or expanded["strict_gate"]["candidate"] is not None
            or expanded["strict_gate"]["new_critical_regressions"] != {"B": 3}):
        raise ValueError("Frozen research routing or failed development gate differs.")
    return plan, selected, selection_sha


def _check_unique_families(cases):
    families = {}
    for case in cases:
        members = families.setdefault(case.source_family_id, {})
        if case.mode in members:
            raise ValueError("Duplicate task within a held-out source family.")
        members[case.mode] = case
    if (len(families) != 30 or any(set(members) != {"translate", *hybrid.MODES}
            or len({case.source_en for case in members.values()}) != 1
            for members in families.values())
            or len({members["translate"].source_en for members in families.values()}) != len(families)):
        raise ValueError("Held-out families must contain exact matching three-mode sources.")


def split_integrity(train, validation, heldout, external):
    """Recheck the release isolation rules without altering published examples."""
    splits = {"training": train, "validation": validation, "heldout": heldout}
    check_cross_split(splits)
    target_keys = set()
    ids = set()
    for name, rows in splits.items():
        keys = {source_key(row["target_hi"]) for row in rows}
        row_ids = {row["id"] for row in rows}
        if keys & target_keys or row_ids & ids or len(row_ids) != len(rows):
            raise ValueError(f"Custom split identity or normalized Hindi overlap in {name}.")
        target_keys.update(keys)
        ids.update(row_ids)
    index = SourceIndex()
    for rows in splits.values():
        for row in rows:
            index.add(source_key(row["source_en"]))
    counts = {}
    for name, cases in external.items():
        source_matches = sum(index.match(source_key(case.source_en)) is not None for case in cases)
        target_matches = sum(source_key(case.target_hi) in target_keys for case in cases)
        if source_matches or target_matches:
            raise ValueError(f"Reserved {name} overlaps the custom release ({source_matches} source, {target_matches} target).")
        counts[name] = {"source_overlap": source_matches, "normalized_target_overlap": target_matches}
    return {"custom_cross_split_overlap": False, "external_vs_custom": counts,
            "source_families": {name: len({row["source_family_id"] for row in rows}) for name, rows in splits.items()}}


def verify_integrity(plan, groups):
    settings = baseline._read_mapping(baseline.CONFIG)["dataset"]
    directory = Path(settings["directory"]).resolve()
    custody = directory.parent / "heldout" / directory.name
    manifest_path = custody / "manifest.json"
    if baseline.file_sha256(manifest_path) != plan["datasets"]["heldout_manifest_sha256"]:
        raise ValueError("Held-out custody manifest SHA-256 differs.")
    release = _json(directory / "manifest.json")
    manifest = _json(manifest_path)
    if (manifest["scope"] != "heldout_reference_custody" or manifest["evaluation_only"] is not True
            or any(manifest[key] is not False for key in ("training_eligible", "model_selection_eligible",
                    "research_training_permitted", "research_validation_permitted", "full_statistical_audit_passed",
                    "production_certification_available"))
            or manifest["deferred_statistical_audit_records"] != 535
            or release["heldout_sha256"] != plan["datasets"]["heldout_sha256"]
            or release["protected_inputs"] != manifest["protected_inputs"]
            or manifest["use_terms_by_split"]["test"] != {"BhashaAI-project-authorized-local-research": 90}):
        raise ValueError("Held-out custody permission, provenance or research terms differ.")
    # The development loader verifies the release, train and validation hashes before any split analysis.
    baseline.development_cases(settings)
    train, validation = [read_objects((directory / f"{name}.jsonl").read_bytes(), name) for name in ("train", "validation")]
    heldout = read_objects((custody / "test.jsonl").read_bytes(), "heldout")
    if (any(row["use_terms"] != "BhashaAI-project-authorized-local-research" for row in heldout)
            or any(row["provenance"]["split"] != "test" for row in heldout)
            or len(train) != 2500 or len(validation) != 250):
        raise ValueError("Unexpected release terms, provenance or split count.")
    reservations = [item for item in manifest["protected_inputs"]
                    if "file" in item and Path(item["file"]).name == "test_sources.jsonl"]
    if len(reservations) != 1 or reservations[0]["rows"] != 30:
        raise ValueError("Missing unique held-out source reservation.")
    source_reservation = reservations[0]
    reserved_path = Path(source_reservation["file"])
    if baseline.file_sha256(reserved_path) != source_reservation["sha256"]:
        raise ValueError("Held-out source reservation SHA-256 differs.")
    reserved_rows = read_objects(reserved_path.read_bytes(), "heldout source reservation")
    reserved = {row["source_family_id"]: row for row in reserved_rows}
    if (len(reserved_rows) != 30 or len(reserved) != 30
            or any(row["source_family_id"] not in reserved
                   or row["provenance"]["reserved_source_sha256"] != source_reservation["sha256"]
                   or row["mode"] not in reserved[row["source_family_id"]]["reserved_modes"]
                   or any(row[key] != reserved[row["source_family_id"]][key] for key in ("source_id", "source_en", "domain"))
                   for row in heldout)):
        raise ValueError("Held-out source identity or reservation provenance differs.")
    if {name: len(cases) for name, cases in groups.items()} != plan["datasets"]["expected_counts"]:
        raise ValueError("Reserved dataset coverage differs from the frozen plan.")
    _check_unique_families(groups["heldout"])
    external = {name: groups[name] for name in final_benchmarks.EXPECTED}
    evidence = []
    for metadata, rows in read_in22(final_benchmarks.IN22_ARCHIVE, REVISION):
        external_reservation = {**metadata, "rows": len(rows)}
        if external_reservation not in manifest["protected_inputs"] or metadata["use"] != "evaluation_only":
            raise ValueError("IN22 provenance, license or evaluation reservation differs.")
        evidence.append(external_reservation)
    isolation = split_integrity(train, validation, heldout, external)
    return {"counts": {name: len(cases) for name, cases in groups.items()},
            "custom_modes": dict(Counter(case.mode for case in groups["heldout"])),
            "heldout_manifest_sha256": plan["datasets"]["heldout_manifest_sha256"],
            "heldout_sha256": plan["datasets"]["heldout_sha256"], "heldout_source_reservation_sha256": source_reservation["sha256"],
            "in22_archive_sha256": plan["datasets"]["in22_archive_sha256"],
            "custom_terms": manifest["use_terms_by_split"]["test"], "external_provenance": evidence, "isolation": isolation,
            "evaluation_only": True, "model_selection_eligible": False}


def _verify_system(run, manifest, selected):
    if (baseline.object_sha256(run.plan) != selected["development_plan_sha256"]
            or manifest["configuration_sha256"] != selected["development_configuration_sha256"]
            or baseline.file_sha256(run.directory / "manifest.json") != selected["development_manifest_sha256"]
            or not _runtime_matches(manifest["runtime"], selected["runtime"], run.backend)):
        raise ValueError(f"Frozen development configuration differs for {selected['id']}.")


def _batch_size(directory, requested, default, allowed):
    path = directory / "manifest.json"
    stored = _json(path)["plan"]["batch_size"] if path.exists() else None
    size = requested if requested is not None else stored if stored is not None else default
    if type(size) is not int or not allowed[0] <= size <= allowed[1]:
        raise ValueError("Invalid IndicTrans2 batch size.")
    if stored is not None and size != stored:
        raise ValueError("Batch size is immutable after the benchmark run starts.")
    return size


def _final_run(base, directory, cases, identity, selected, batch_size):
    plan = {**base.plan, "phase": "5B", "dataset": identity, "count": len(cases),
            "case_set_sha256": baseline.object_sha256([asdict(case) for case in cases]),
            "batch_size": batch_size, "final_run": directory.name,
            "frozen_runtime": selected["runtime"],
            "code_sha256": {**base.plan["code_sha256"], **{name: baseline.file_sha256(Path(__file__).with_name(name))
                            for name in ("final_evaluation.py", "final_benchmarks.py", "dataset_review.py", "dataset_quality.py")}}}
    return replace(base, directory=directory, cases=cases, plan=plan)


@dataclass(frozen=True)
class Evaluation:
    directory: Path
    groups: dict
    identity: dict
    integrity: dict
    selected: dict
    indic_runs: dict
    hybrid_base: baseline.Run


def configure(*, confirm=False, batch_sizes=None):
    plan, selected, selection_sha = frozen_plan(confirm=confirm)
    systems = {system["id"]: system for system in selected["systems"]}
    dev = hybrid.configure()
    indic = baseline.configure("indictrans2")
    im, _, isha = baseline.read_predictions(indic)
    bm, _, bsha = hybrid.read_predictions(dev, "B")
    cm, _, csha = hybrid.read_predictions(dev, "C")
    _verify_system(indic, im, systems["indictrans2"])
    _verify_system(dev.runs["B"], bm, systems["B"])
    _verify_system(dev.runs["C"], cm, systems["C"])
    for name, digest in (("indictrans2", isha), ("B", bsha), ("C", csha), ("A", dev.identities["A_sha256"])):
        if digest != systems[name]["development_prediction_sha256"]:
            raise ValueError(f"Frozen development prediction hash differs for {name}.")
    groups, identity = final_benchmarks.load_final_cases(PLAN, confirm=True)
    if identity["frozen_selection_sha256"] != selection_sha:
        raise ValueError("Final evaluation selection hash differs.")
    identity = {**identity, "frozen_plan_sha256": PLAN_SHA256}
    integrity = verify_integrity(plan, groups)
    directory = Path(plan["output_directory"]).resolve()
    if directory.parent != dev.directory.parent or directory.name != "phase5-final-v1":
        raise ValueError("Use the isolated final evaluation directory.")
    batches = batch_sizes or {}
    if set(batches) - {"IN22-Gen", "IN22-Conv"}:
        raise ValueError("Only external benchmark batch sizes are configurable.")
    runs = {}
    for name in INDIC_RUNS:
        cases = tuple(case for case in groups["heldout"] if case.mode == "translate") if name == INDIC_RUNS[0] else groups[name]
        size = _batch_size(directory / name, batches.get(name), plan["indic_batch_sizes"][name], plan["batch_size_range"])
        if name == INDIC_RUNS[0] and size != 1:
            raise ValueError("Custom translation must use individual requests.")
        runs[name] = _final_run(indic, directory / name, cases, {**identity, "split": name}, systems["indictrans2"], size)
    return Evaluation(directory, groups, identity, integrity, selected, runs, dev.runs["B"])


def _runtime_matches(runtime, expected, backend):
    # Older local plans pin an executable. Public plans identify the worker by backend.
    venv, _ = baseline.KERNELS[backend]
    executable = expected.get("executable", baseline.ROOT / venv / "Scripts/python.exe")
    return (Path(runtime["executable"]).resolve() == Path(executable).resolve()
            and {key: value for key, value in runtime.items() if key != "executable"}
            == {key: value for key, value in expected.items() if key != "executable"})


def read_indic_predictions(run):
    manifest, rows, checksum = baseline.read_predictions(run)
    if manifest is None:
        return manifest, rows, checksum
    if not _runtime_matches(manifest["runtime"], run.plan["frozen_runtime"], run.backend):
        raise ValueError("IndicTrans2 runtime differs from the frozen development runtime.")
    ordered = list(rows)
    expected = [case.id for case in run.cases]
    if ordered != expected[:len(ordered)]:
        raise ValueError("IndicTrans2 predictions must be an ordered prefix of the benchmark.")
    size = run.plan["batch_size"]
    for start in range(0, len(ordered), size):
        ids = expected[start:start + size]
        if ordered[start:start + size] != ids:
            raise ValueError("Incomplete committed batch. Preserve the original file before manual recovery.")
        batch = rows[ids[0]]["batch"]
        if (batch["ids"] != ids or batch["id"] != baseline.object_sha256(ids)
                or batch["size"] != len(ids) or not baseline._number(batch["generation_seconds"])
                or not baseline._number(batch["request_seconds"]) or batch["request_seconds"] < batch["generation_seconds"]
                or any(rows[key]["batch"] != batch or rows[key]["request_seconds"] != batch["request_seconds"]
                       or rows[key]["result"]["metrics"]["latency_seconds"] != batch["generation_seconds"] for key in ids)):
            raise ValueError("Invalid batch provenance or shared timing.")
    return manifest, rows, checksum


def _verify_runtime(run):
    runtime = baseline.environment(run)
    gpu = baseline.gpu_status()
    runtime["gpu"] = {key: value for key, value in gpu.items() if key != "free_bytes"}
    # Windows executable paths are case-insensitive. The notebook kernels use the registered paths.
    expected = run.plan["frozen_runtime"]
    if not _runtime_matches(runtime, expected, run.backend):
        raise RuntimeError("GPU or package runtime differs from the frozen model configuration.")


@contextmanager
def indic_session(run, *, enabled=False):
    require_gpu(enabled)
    read_indic_predictions(run)
    _verify_runtime(run)
    with baseline.gpu_session(run) as (backend, info):
        read_indic_predictions(run)
        yield backend, info


def generate_indic_pending(run, backend):
    manifest, saved, _ = read_indic_predictions(run)
    if manifest is None:
        raise ValueError("Open the verified IndicTrans2 session before writing formal predictions.")
    pending = run.cases[len(saved):]
    size = run.plan["batch_size"]
    for start in range(0, len(pending), size):
        cases = pending[start:start + size]
        requests = [case.request for case in cases]
        started = perf_counter()
        results = backend.generate_batch(requests, run.generation)
        elapsed = perf_counter() - started
        if len(results) != len(cases):
            raise ValueError("IndicTrans2 batch returned the wrong number of predictions.")
        ids = [case.id for case in cases]
        timing = {"id": baseline.object_sha256(ids), "ids": ids, "size": len(ids),
                  "generation_seconds": results[0].metrics.latency_seconds, "request_seconds": elapsed}
        rows = []
        for case, result in zip(cases, results, strict=True):
            row = {"schema_version": baseline.SCHEMA_VERSION, "configuration_sha256": manifest["configuration_sha256"],
                   "case": baseline.case_identity(case), "request_seconds": elapsed, "batch": timing, "result": asdict(result)}
            baseline.validate_record(row, case, manifest)
            if result.metrics.latency_seconds != timing["generation_seconds"]:
                raise ValueError("IndicTrans2 returned inconsistent batch timing.")
            rows.append(row)
        # Validate the entire batch before committing any of it. The existing writer flushes and fsyncs.
        append_jsonl(run.predictions, rows)
        yield ids, timing


def configure_hybrid(evaluation):
    indic = evaluation.indic_runs[INDIC_RUNS[0]]
    _, rows, checksum = read_indic_predictions(indic)
    if len(rows) != len(indic.cases):
        raise ValueError("Complete all custom IndicTrans2 predictions before experimental transformations.")
    cases = tuple(case for case in evaluation.groups["heldout"] if case.mode in hybrid.MODES)
    cache = hybrid.verified_cache(cases, indic.cases, rows, checksum)
    systems = {system["id"]: system for system in evaluation.selected["systems"]}
    run = _final_run(evaluation.hybrid_base, evaluation.directory / HYBRID_RUN, cases,
                     {**evaluation.identity, "split": HYBRID_RUN}, systems["B"], 1)
    # Rebind only case-dependent fields; retain the frozen B model, prompt and decoding.
    ids = tuple(case.id for case in cases)
    plan = {**run.plan, "pilot_ids": list(ids), "indic_cache_sha256": checksum,
            "prompt_sha256": {case.id: baseline.object_sha256(hybrid.build_prompt(case.request, "B", cache[case.id]["translation_hi"]))
                              for case in cases}}
    run = replace(run, plan=plan)
    # The legacy generator's pilot_ids field is its explicit generation target; here it is all 60 final cases.
    return hybrid.Experiment(evaluation.directory, cases, indic.cases, ids, {}, rows, cache, {"B": run}, {})


def read_hybrid_predictions(experiment):
    manifest, rows, checksum = hybrid.read_predictions(experiment, "B")
    run = experiment.runs["B"]
    if manifest is not None and not _runtime_matches(manifest["runtime"], run.plan["frozen_runtime"], run.backend):
        raise ValueError("Hybrid runtime differs from frozen development runtime.")
    return manifest, rows, checksum


@contextmanager
def hybrid_session(experiment, *, enabled=False):
    require_gpu(enabled)
    read_hybrid_predictions(experiment)
    _verify_runtime(experiment.runs["B"])
    with hybrid.gpu_session(experiment, "B", enabled=True) as (backend, info):
        read_hybrid_predictions(experiment)
        yield backend, info


def generate_hybrid_pending(experiment, backend):
    read_hybrid_predictions(experiment)
    yield from hybrid.generate_pending(experiment, "B", backend)


def indic_input_budget(evaluation):
    """CPU-only tokenizer preflight; no model weight loading or CUDA session."""
    from .experiment import select_backend
    result = {}
    first = evaluation.indic_runs[INDIC_RUNS[0]]
    with select_backend(first.model.model_id)(first.model, first.limits) as backend:
        for name, run in evaluation.indic_runs.items():
            lengths = []
            for start in range(0, len(run.cases), 32):
                lengths.extend(backend.input_lengths([case.request for case in run.cases[start:start + 32]]))
            result[name] = baseline.summarize(lengths)
    return result
