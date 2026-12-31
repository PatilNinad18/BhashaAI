"""Pinned Phase 3 development inputs, GPU sessions, and resumable result records."""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .config import GenerationSettings, InputLimits, ModelSettings, Precision, _read_mapping
from .config import load_generation_settings, load_model_settings
from .dataset_review import load_review_tokenizer, read_objects, summarize
from .experiment import _gpu_process_lock, append_jsonl, select_backend
from .indictrans2 import BEAMS, MODEL_ID as INDIC_ID, REVISION as INDIC_REVISION, SOURCE_LANGUAGE, TARGET_LANGUAGE
from .inference import QWEN_MODEL_ID
from .prompts import PROMPT_VERSION, InferenceRequest, Mode, build_messages, check_input_tokens

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/phase3_baseline.yaml"
VALIDATION_COUNTS = {"translate": 180, "simplify": 40, "explain": 30}
KERNELS = {"qwen": (".aiml_venv", "5.20.2"), "indictrans2": (".indic_venv", "4.51.3")}
PACKAGE_NAMES = ("torch", "transformers", "accelerate", "safetensors", "tokenizers", "numpy")
SCHEMA_VERSION = 1


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_sha256(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def write_json(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".phase3-", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data.encode("utf-8"))
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Case:
    id: str
    mode: str
    domain: str
    source_family_id: str
    source_en: str
    target_hi: str

    def __post_init__(self):
        Mode(self.mode)
        if any(not isinstance(value, str) or not value.strip() for value in asdict(self).values()):
            raise ValueError("Evaluation case requires a source, reference and complete identifiers.")

    @property
    def request(self):
        return InferenceRequest(self.source_en, self.mode)


def development_cases(settings):
    """Whitelist the research validation split. The train file is only hashed."""
    directory = Path(settings["directory"]).resolve()
    if directory.name != "research-v1" or "heldout" in {part.casefold() for part in directory.parts}:
        raise ValueError("Development evaluation is restricted to research-v1 validation.")
    paths = {key: directory / name for key, name in (
        ("manifest_sha256", "manifest.json"), ("train_sha256", "train.jsonl"),
        ("validation_sha256", "validation.jsonl"))}
    if any(path.resolve() != path for path in paths.values()):
        raise ValueError("Development files must be the exact release files, without redirected paths.")
    manifest_data = paths["manifest_sha256"].read_bytes()
    validation_data = paths["validation_sha256"].read_bytes()
    observed = {"manifest_sha256": hashlib.sha256(manifest_data).hexdigest(),
                "train_sha256": file_sha256(paths["train_sha256"]),
                "validation_sha256": hashlib.sha256(validation_data).hexdigest()}
    for key, checksum in observed.items():
        if checksum != settings[key]:
            raise ValueError(f"Dataset SHA-256 mismatch for {paths[key].name}.")
    manifest = json.loads(manifest_data)
    if (manifest["status"] != "research_accepted" or manifest.get("research_validation_permitted") is not True
            or any(manifest["output_sha256"][paths[key].name] != observed[key]
                   for key in ("train_sha256", "validation_sha256"))):
        raise ValueError("Research manifest does not authorize development or match the pinned files.")
    rows = read_objects(validation_data, "Phase 3 validation")
    cases = tuple(Case(**{key: row[key] for key in Case.__dataclass_fields__}) for row in rows)
    if (Counter(case.mode for case in cases) != VALIDATION_COUNTS
            or len({case.id for case in cases}) != len(cases)
            or any(row["review_status"] != "human_reviewed" for row in rows)):
        raise ValueError("Validation coverage differs from the 250 uniquely identified, verified references.")
    return cases, {**observed, "release": directory.name, "split": "validation",
                   "tokenizer_revision": manifest["tokenizer_revision"], "prompt_version": manifest["prompt_version"]}


@dataclass(frozen=True)
class Run:
    backend: str
    directory: Path
    cases: tuple[Case, ...]
    model: ModelSettings
    limits: InputLimits
    generation: GenerationSettings
    plan: dict

    @property
    def predictions(self):
        return self.directory / "predictions.jsonl"


def configure(backend, config_path=CONFIG):
    if backend not in KERNELS:
        raise ValueError("Use qwen or indictrans2 for development evaluation.")
    config = _read_mapping(config_path)
    cases, dataset = development_cases(config["dataset"])
    output = Path(config["output_directory"])
    if not output.is_absolute():
        raise ValueError("Use an absolute development run directory.")
    output = output.resolve()
    release = Path(config["dataset"]["directory"]).resolve()
    if output.is_relative_to(release.parent) or "heldout" in {
            part.casefold() for part in output.parts}:
        raise ValueError("Use a development run directory outside the processed dataset and held-out custody.")
    backend_config = config["models"][backend]
    model = load_model_settings(ROOT / backend_config["configuration"])
    limits, generation = load_generation_settings(ROOT / config["generation_config"])
    if generation.do_sample:
        raise ValueError("Phase 3 requires deterministic decoding without sampling.")
    decoding = {**generation.decoding_kwargs(), **backend_config["generation_tokens"], "return_dict_in_generate": False}
    if backend == "qwen":
        if (model.model_id, model.revision, model.precision) != (
                QWEN_MODEL_ID, dataset["tokenizer_revision"], Precision.NF4) or PROMPT_VERSION != dataset["prompt_version"]:
            raise ValueError("Qwen needs the original pinned NF4 base and the release's prompt version.")
        prompt_version, dtype, seed, implementation = PROMPT_VERSION, "bfloat16", generation.seed, "qwen3-transformers"
        decoding["enable_thinking"] = False
    else:
        if (model.model_id, model.revision, model.precision) != (INDIC_ID, INDIC_REVISION, Precision.FP16):
            raise ValueError("IndicTrans2 requires the reviewed FP16 checkpoint.")
        cases = tuple(case for case in cases if case.mode == "translate")
        limits = replace(limits, max_input_tokens=min(limits.max_input_tokens, 256))
        prompt_version, dtype, seed, implementation = "indicprocessor-1.1.1", "float16", None, "indictrans2-transformers"
        decoding.update(num_beams=BEAMS, num_return_sequences=1, src_lang=SOURCE_LANGUAGE, tgt_lang=TARGET_LANGUAGE)
    source_files = ("baseline.py", "config.py", "experiment.py", "inference.py", "metrics.py", "prompts.py")
    if backend == "indictrans2":
        source_files += ("indictrans2.py",)
    plan = {"schema_version": SCHEMA_VERSION, "backend": backend, "dataset": dataset,
            "model": {"model_id": model.model_id, "revision": model.revision, "precision": model.precision.value,
                      "compute_dtype": dtype, "backend": implementation, "adapter": None,
                      "snapshot_sha256": backend_config["files"]},
            "decoding": decoding, "seed": seed, "prompt_version": prompt_version, "variant": "zero-shot",
            "limits": asdict(limits), "batch_size": 1, "count": len(cases),
            "case_set_sha256": object_sha256([asdict(case) for case in cases]),
            "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in source_files}}
    return Run(backend, output / backend, cases, model, limits, generation, plan)


def verify_snapshot(run):
    for name, checksum in run.plan["model"]["snapshot_sha256"].items():
        if Path(name).name != name or file_sha256(run.model.snapshot_path / name) != checksum:
            raise ValueError(f"Local snapshot SHA-256 mismatch for {name}.")
    config = json.loads((run.model.snapshot_path / "generation_config.json").read_bytes())
    if any(config.get(key) != value for key, value in run.plan["decoding"].items() if key.endswith("_token_id")):
        raise ValueError("Pinned decoder token IDs differ from the checkpoint generation configuration.")


def qwen_prompt_budget(run):
    if run.backend != "qwen":
        raise ValueError("Qwen prompt budgets use the Qwen kernel and tokenizer.")
    tokenizer = load_review_tokenizer(ROOT / "configs/model.yaml")
    lengths = {mode: {"prompt": [], "reference_with_eos": []} for mode in VALIDATION_COUNTS}
    for case in run.cases:
        messages = build_messages(case.request, run.limits)
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               enable_thinking=False, return_dict=True)["input_ids"]
        check_input_tokens(len(prompt), run.limits)
        lengths[case.mode]["prompt"].append(len(prompt))
        lengths[case.mode]["reference_with_eos"].append(len(tokenizer.encode(
            case.target_hi + tokenizer.eos_token, add_special_tokens=False)))
    return {mode: {part: summarize(values) for part, values in parts.items()} for mode, parts in lengths.items()}


def indic_input_budget(run):
    if run.backend != "indictrans2":
        raise ValueError("IndicTrans2 encoder budgets require the IndicTrans2 kernel.")
    with select_backend(run.model.model_id)(run.model, run.limits) as backend:
        lengths = [backend.input_lengths([case.request])[0] for case in run.cases]
    return summarize(lengths)


def environment(run):
    venv, transformers_version = KERNELS[run.backend]
    if Path(sys.prefix).resolve() != (ROOT / venv).resolve() or version("transformers") != transformers_version:
        raise RuntimeError(f"Select the registered {venv} notebook kernel.")
    extras = ("bitsandbytes",) if run.backend == "qwen" else ("IndicTransToolkit", "sentencepiece", "sacremoses")
    return {"python": platform.python_version(), "executable": sys.executable, "platform": platform.platform(),
            "packages": {name: version(name) for name in (*PACKAGE_NAMES, *extras)}}


def _read_manifest(run):
    path = run.directory / "manifest.json"
    if not path.exists():
        if run.predictions.exists() or (run.directory / "sessions.jsonl").exists():
            raise ValueError("Run artifacts exist without a pinned manifest.")
        return None
    manifest = json.loads(path.read_bytes())
    if (manifest["plan"] != run.plan or manifest["configuration_sha256"] != object_sha256({
            "plan": manifest["plan"], "runtime": manifest["runtime"]})):
        raise ValueError("Existing run has different configuration, code, model or inputs. Choose a fresh run directory.")
    return manifest


def _bind(run, runtime):
    old = _read_manifest(run)
    if old is not None:
        if old["runtime"] != runtime:
            raise ValueError("Runtime differs from the frozen run. Choose a fresh run directory.")
        return old
    identity = {"plan": run.plan, "runtime": runtime}
    manifest = {**identity, "configuration_sha256": object_sha256(identity),
                "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(run.directory / "manifest.json", manifest)
    return manifest


def case_identity(case):
    return {**asdict(case), "input_sha256": object_sha256(asdict(case))}


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_record(row, case, manifest):
    plan = manifest["plan"]
    result, model, metrics = row["result"], row["result"]["model"], row["result"]["metrics"]
    baseline = row["schema_version"] == SCHEMA_VERSION and row["configuration_sha256"] == manifest["configuration_sha256"]
    metadata = all(model[key] == plan["model"][key] for key in (
        "model_id", "revision", "precision", "compute_dtype", "backend"))
    decoder = result["decoding"] == plan["decoding"]
    if (not baseline or row["case"] != case_identity(case) or not metadata or not decoder
            or result["request"] != asdict(case.request) or result["prompt_version"] != plan["prompt_version"]
            or result["seed"] != plan["seed"] or not isinstance(result["response"], str)
            or model["device"] != manifest["runtime"]["gpu"]["device"]
            or datetime.fromisoformat(result["timestamp_utc"]).utcoffset() is None):
        raise ValueError(f"Result disagrees with the pinned input or configuration for {case.id}.")
    cap = plan["decoding"]["max_new_tokens"]
    if (type(metrics["input_tokens"]) is not int or not 0 < metrics["input_tokens"] <= plan["limits"]["max_input_tokens"]
            or type(metrics["output_tokens"]) is not int or not 0 <= metrics["output_tokens"] <= cap
            or metrics["reached_token_limit"] is not (metrics["output_tokens"] == cap)
            or metrics["finish_reason"] not in {"eos", "token_limit", "other"}
            or (metrics["finish_reason"] == "token_limit" and not metrics["reached_token_limit"])
            or (metrics["finish_reason"] == "eos" and not metrics["output_tokens"])
            or not all(_number(metrics[key]) for key in ("latency_seconds", "tokens_per_second", "peak_vram_gib", "peak_reserved_vram_gib"))
            or metrics["peak_reserved_vram_gib"] < metrics["peak_vram_gib"]
            or not _number(row["request_seconds"]) or row["request_seconds"] < metrics["latency_seconds"]):
        raise ValueError(f"Invalid token, latency, memory or stopping fields for {case.id}.")


def read_predictions(run):
    manifest = _read_manifest(run)
    if manifest is None or not run.predictions.exists():
        return manifest, {}, None
    data = run.predictions.read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError("Predictions end in a partial line. Back up the file and preserve the incomplete fragment before resuming.")
    cases = {case.id: case for case in run.cases}
    results = {}
    for line_number, row in enumerate(read_objects(data, "Phase 3 predictions"), 1):
        try:
            key = row["case"]["id"]
            if key not in cases or key in results:
                raise ValueError(f"Unknown or duplicate prediction ID: {key}.")
            validate_record(row, cases[key], manifest)
            results[key] = row
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid prediction at record {line_number}: {exc}") from exc
    return manifest, results, hashlib.sha256(data).hexdigest()


def gpu_status():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the selected kernel and CUDA_VISIBLE_DEVICES.")
    device = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    return {"device": device.name, "capability": list(torch.cuda.get_device_capability(0)),
            "bf16": torch.cuda.is_bf16_supported(including_emulation=False), "cuda_build": torch.version.cuda,
            "total_bytes": total, "free_bytes": free}


@contextmanager
def gpu_session(run):
    """Hold the shared GPU lock across loading, warm-up and generation."""
    import torch

    runtime = environment(run)
    verify_snapshot(run)
    with _gpu_process_lock():
        gpu = gpu_status()
        if run.backend == "qwen" and not gpu["bf16"]:
            raise RuntimeError("The formal Qwen NF4 baseline requires native BF16 compute.")
        runtime["gpu"] = {key: value for key, value in gpu.items() if key != "free_bytes"}
        manifest = _bind(run, runtime)
        read_predictions(run)
        try:
            with select_backend(run.model.model_id)(run.model, run.limits) as backend:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                model = backend.prepare()
                torch.cuda.synchronize()
                linear4bit = sum(type(module).__name__ == "Linear4bit" for module in model.modules())
                if run.backend == "qwen" and not linear4bit:
                    raise RuntimeError("Qwen loaded without the required four-bit layers.")
                info = {"event": "model_loaded", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "configuration_sha256": manifest["configuration_sha256"], "load_seconds": perf_counter() - started,
                        "maximum_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                        "maximum_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                        "free_before_load_gib": gpu["free_bytes"] / 1024**3,
                        "stored_parameter_elements": sum(parameter.numel() for parameter in model.parameters()),
                        "linear4bit_modules": linear4bit,
                        "quantization": run.model.precision.value, "compute_dtype": run.plan["model"]["compute_dtype"]}
                del model
                append_jsonl(run.directory / "sessions.jsonl", [info])
                yield backend, info
        finally:
            gc.collect()
            torch.cuda.empty_cache()


def sanity(run, backend):
    """Warm once per supported mode. Keep these observations outside the scored JSONL."""
    for mode in dict.fromkeys(case.mode for case in run.cases):
        case = next(case for case in run.cases if case.mode == mode)
        yield case.id, backend.generate(case.request, run.generation)


def generate_pending(run, backend):
    manifest, saved, _ = read_predictions(run)
    if manifest is None:
        raise ValueError("Open a Phase 3 GPU session before writing formal results.")
    for case in run.cases:
        if case.id in saved:
            continue
        started = perf_counter()
        result = backend.generate(case.request, run.generation)
        row = {"schema_version": SCHEMA_VERSION, "configuration_sha256": manifest["configuration_sha256"],
               "case": case_identity(case), "request_seconds": perf_counter() - started, "result": asdict(result)}
        validate_record(row, case, manifest)
        append_jsonl(run.predictions, [row])
        yield case.id, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-snapshots", action="store_true", help="Stream SHA-256 checks of local model files.")
    parser.add_argument("--qwen-tokenizer", action="store_true", help="Measure validation token lengths on CPU in .aiml_venv.")
    parser.add_argument("--indic-tokenizer", action="store_true", help="Measure preprocessed encoder lengths on CPU in .indic_venv.")
    args = parser.parse_args(argv)
    for backend in KERNELS:
        run = configure(backend)
        if args.verify_snapshots:
            verify_snapshot(run)
        print(backend, json.dumps(dict(Counter(case.mode for case in run.cases))))
        if backend == "qwen" and args.qwen_tokenizer:
            print(json.dumps(qwen_prompt_budget(run), indent=2))
        elif backend == "indictrans2" and args.indic_tokenizer:
            print(json.dumps(indic_input_budget(run), indent=2))


if __name__ == "__main__":
    main()
