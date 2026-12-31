"""Verified Phase 5 adapter inference through the immutable Phase 3 evaluator."""

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from . import baseline
from .config import _read_mapping
from .experiment import append_jsonl
from .inference import ModelMetadata
from .training import _verify_adapter_tensors, require_gpu
from .training_checkpoint import checkpoints, history, read_manifest, verify_checkpoint
from .training_data import load_config, verify_baseline

CONFIG = baseline.ROOT / "configs/phase5_evaluation.yaml"
BACKEND = "qwen3-peft-transformers"


def verify_adapter(directory, manifest, best, qwen):
    """Verify the exported PEFT files against the selected optimizer checkpoint."""
    actual = {path.name: baseline.file_sha256(path) for path in directory.iterdir()
              if path.is_file() and path.name != "manifest.json"}
    expected = {name.removeprefix("adapter/"): digest for name, digest in best["sha256"].items()
                if name.startswith("adapter/")}
    if (actual != manifest["sha256"] or actual != expected
            or not {"adapter_model.safetensors", "adapter_config.json"} <= actual.keys()
            or any(path.is_symlink() or not path.is_file() for path in directory.iterdir())):
        raise ValueError("Exported adapter hashes differ from the selected checkpoint.")
    config = json.loads((directory / "adapter_config.json").read_bytes())
    if (Path(config["base_model_name_or_path"]).resolve() != qwen.model.snapshot_path.resolve()
            or config["peft_type"] != "LORA" or config["task_type"] != "CAUSAL_LM"
            or config["inference_mode"] is not True
            or any(config[field] != manifest["configuration"][key] for field, key in (
                ("r", "rank"), ("lora_alpha", "alpha"), ("lora_dropout", "dropout"), ("bias", "bias")))
            or set(config["target_modules"]) != set(manifest["configuration"]["target_modules"])):
        raise ValueError("Exported PEFT configuration differs from the pinned training base or LoRA settings.")
    return actual


def verify_training(settings, qwen):
    root = Path(settings["training_directory"]).resolve()
    pins = settings["training_sha256"]
    if any(baseline.file_sha256(root / name) != digest for name, digest in pins.items()):
        raise ValueError("A pinned Phase 4 artifact changed.")
    run = read_manifest(root)
    identity = run["identity"]
    selected, total = settings["selected_step"], settings["completed_steps"]
    all_checkpoints = checkpoints(root)
    if len(all_checkpoints) != settings["checkpoint_count"] or all_checkpoints[-1].name != f"step-{total:06d}":
        raise ValueError("The completed training checkpoint inventory differs.")
    best = verify_checkpoint(root / "checkpoints" / f"step-{selected:06d}", run["run_sha256"])
    latest = verify_checkpoint(all_checkpoints[-1], run["run_sha256"])
    exported = json.loads((root / "final-adapter/manifest.json").read_bytes())
    reload = json.loads((root / "reload_verification.json").read_bytes())
    data = identity["dataset"]
    if (identity["purpose"] != "research" or identity["schedule"]["total_steps"] != total
            or identity["model"] != qwen.plan["model"] or data["deferred_statistical_audit_records"] != 535
            or any(data.get(key) != value for key, value in qwen.plan["dataset"].items() if key != "split")
            or exported["run_sha256"] != run["run_sha256"] or exported["purpose"] != "research"
            or exported["status"] != "adapter_exported" or exported["selected_step"] != selected
            or exported["completed_steps"] != total or exported["dataset"] != data
            or exported["model"] != identity["model"] or exported["configuration"] != identity["configuration"]
            or best["cursor"]["best_step"] != selected or latest["cursor"]["best_step"] != selected
            or any(item["cursor"]["best_validation_loss"] != exported["validation_loss"] for item in (best, latest))
            or reload["adapter_reloaded"] is not True or reload["selected_step"] != selected
            or reload["tensor_count"] != 392):
        raise ValueError("Training, dataset, selected checkpoint or adapter reload provenance differs.")
    effective = history(root)
    if (set(effective["train"]) != set(range(1, total + 1))
            or sum(row["samples"] for row in effective["train"].values()) != 5000
            or min((row["loss"], step) for step, row in effective["validation"].items())
            != (exported["validation_loss"], selected)):
        raise ValueError("Training journal does not support the selected adapter.")
    hashes = verify_adapter(root / "final-adapter", exported, best, qwen)
    return {"directory": str(root / "final-adapter"), "selected_step": selected,
            "run_sha256": run["run_sha256"], "sha256": hashes, "manifest_sha256": pins["final-adapter/manifest.json"],
            "tensor_count": reload["tensor_count"], "validation_loss": exported["validation_loss"]}


def configure(config_path=CONFIG):
    settings = _read_mapping(config_path)
    original = baseline.configure("qwen")
    evidence = verify_baseline(load_config(), original)
    adapter = verify_training(settings, original)
    output = Path(settings["output_directory"]).resolve()
    if output.parent != original.directory.parent.parent or output.name != "phase5-finetuned-v1":
        raise ValueError("Choose the dedicated Phase 5 validation directory.")
    plan = {**original.plan, "phase": "5A", "model": {**original.plan["model"], "backend": BACKEND,
            "adapter": adapter}, "peft_version": "0.18.0", "baseline_sha256": evidence["sha256"],
            "code_sha256": {**original.plan["code_sha256"],
            "finetuned.py": baseline.file_sha256(Path(__file__))}}
    return replace(original, directory=output, plan=plan)


def read_predictions(run):
    manifest, results, checksum = baseline.read_predictions(run)
    adapter = run.plan["model"]["adapter"]
    for key, row in results.items():
        model = row["result"]["model"]
        if (model.get("adapter_sha256") != adapter["sha256"]["adapter_model.safetensors"]
                or model.get("adapter_step") != adapter["selected_step"]
                or model.get("adapter_enabled") is not True):
            raise ValueError(f"Prediction lacks the exact enabled adapter evidence for {key}.")
    return manifest, results, checksum


def assert_active(model):
    status = model.get_model_status()
    if (status.enabled is not True or status.active_adapters != ["default"] or status.merged_adapters != []
            or status.num_adapter_layers != 196 or status.requires_grad.get("default") is not False
            or status.devices.get("default") != ["cuda"]):
        raise RuntimeError("Expected all 196 unmerged, enabled default LoRA layers on CUDA in inference mode.")


@dataclass(frozen=True)
class AdapterMetadata(ModelMetadata):
    adapter_sha256: str
    adapter_step: int
    adapter_enabled: bool


class AdapterBackend:
    def __init__(self, backend, adapter):
        self.backend, self.adapter = backend, adapter

    def generate(self, request, settings):
        assert_active(self.backend.prepare())
        result = self.backend.generate(request, settings)
        values = asdict(result.model)
        values["backend"] = BACKEND
        return replace(result, model=AdapterMetadata(**values, adapter_sha256=self.adapter["sha256"]["adapter_model.safetensors"],
                       adapter_step=self.adapter["selected_step"], adapter_enabled=True))


@contextmanager
def gpu_session(run, *, enabled=False):
    require_gpu(enabled)
    if version("peft") != run.plan["peft_version"]:
        raise RuntimeError("Use the verified PEFT 0.18.0 Qwen kernel.")
    import torch
    from peft import PeftModel

    read_predictions(run)
    adapter = run.plan["model"]["adapter"]
    directory = Path(adapter["directory"])
    if (baseline.file_sha256(directory / "manifest.json") != adapter["manifest_sha256"]
            or any(baseline.file_sha256(directory / name) != checksum for name, checksum in adapter["sha256"].items())):
        raise ValueError("Adapter changed after evaluation configuration was pinned.")
    with baseline.gpu_session(run) as (backend, base_info):
        torch.cuda.synchronize()
        started = perf_counter()
        # The existing backend owns the single quantized model and clears it on context exit.
        backend._model = PeftModel.from_pretrained(backend.prepare(), directory, is_trainable=False,
                                                  local_files_only=True).eval()
        assert_active(backend._model)
        count = _verify_adapter_tensors(torch, backend._model, directory, restore=False)
        if count != adapter["tensor_count"]:
            raise ValueError("Unexpected adapter tensor count.")
        torch.cuda.synchronize()
        info = {"event": "adapter_loaded", "configuration_sha256": base_info["configuration_sha256"],
                "adapter_sha256": adapter["sha256"]["adapter_model.safetensors"], "step": adapter["selected_step"],
                "enabled": True, "tensors_verified": count, "load_seconds": perf_counter() - started,
                "allocated_gib": torch.cuda.memory_allocated() / 2**30, "reserved_gib": torch.cuda.memory_reserved() / 2**30}
        append_jsonl(run.directory / "sessions.jsonl", [info])
        yield AdapterBackend(backend, adapter), {"base": base_info, "adapter": info}


def generate_pending(run, backend):
    # Validate adapter provenance on existing rows before the shared writer resumes.
    read_predictions(run)
    if not isinstance(backend, AdapterBackend) or backend.adapter != run.plan["model"]["adapter"]:
        raise ValueError("Formal predictions require the exact verified adapter backend.")
    yield from baseline.generate_pending(run, backend)
