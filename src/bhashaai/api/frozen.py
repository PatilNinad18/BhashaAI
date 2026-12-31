"""Read the immutable Phase 5 routing without reading evaluation or training examples."""

import hashlib
import json
import os
from ..config import InputLimits, load_generation_settings, load_model_settings
from .settings import ROOT

SELECTION = ROOT / "configs/phase5_final_selection.json"
SELECTION_SHA256 = "7652e7602d7dad1026ea17a4cc1c3b4e419217cf9709797a4b6ef858327c44fb"
RESEARCH_NOTICE = "Local research only. Semantic acceptance failed; 535 statistical audit decisions remain deferred."
EXPERIMENTAL_NOTICE = "Experimental output may change facts, amounts, conditions, permissions or deadlines. Check the English source and original Hindi translation."
ENGINE_IDS = {"indic": "indictrans2", "qwen": "B"}


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def load_selection():
    raw = SELECTION.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SELECTION_SHA256:
        raise ValueError("Frozen research model selection differs.")
    data = json.loads(raw)
    gate = data["expanded_development_comparison"]["strict_gate"]
    if (data["status"] != "model_selection_frozen" or data["research_only"] is not True
            or data["production_certification_available"] is not False
            or data["deferred_statistical_audit_records"] != 535 or gate["candidate"] is not None
            or gate["new_critical_regressions"] != {"B": 3}
            or data["routing"] != {"translate": {"system": "indictrans2", "enabled_by_default": True},
                                    "simplify": {"system": "B", "enabled_by_default": False},
                                    "explain": {"system": "B", "enabled_by_default": False}}):
        raise ValueError("Frozen routing or research acceptance differs.")
    return data


def system_for(selection, engine):
    return next(system for system in selection["systems"] if system["id"] == ENGINE_IDS[engine])


def inference_settings(system, engine):
    model = load_model_settings(ROOT / "configs" / ("indictrans2.yaml" if engine == "indic" else "model.yaml"))
    limits, generation = load_generation_settings(ROOT / "configs/phase3_generation.yaml")
    expected = system["model"]
    if (model.model_id, model.revision, model.precision.value) != (expected["model_id"], expected["revision"], expected["precision"]):
        raise ValueError("Local model settings differ from the frozen selection.")
    frozen_limits = InputLimits(**system["limits"])
    if (frozen_limits.max_source_chars != limits.max_source_chars
            or frozen_limits.max_input_tokens != (min(limits.max_input_tokens, 256) if engine == "indic" else limits.max_input_tokens)):
        raise ValueError("Frozen input limits differ.")
    options = generation.decoding_kwargs()
    if engine == "indic":
        options["num_beams"] = 5
    if any(system["decoding"][key] != value for key, value in options.items()):
        raise ValueError("Frozen decoding differs.")
    if engine == "qwen" and (generation.seed != system["seed"] or system["decoding"]["enable_thinking"] is not False):
        raise ValueError("Frozen Qwen seed or thinking setting differs.")
    return model, frozen_limits, generation


def adapter_directory(adapter):
    return ROOT / (os.environ.get("BHAASHAAI_ADAPTER_DIR") or adapter["directory"])


def verify_code(system):
    for name, digest in system["code_sha256"].items():
        if file_hash(ROOT / "src/bhashaai" / name) != digest:
            raise ValueError("Frozen inference implementation differs.")
