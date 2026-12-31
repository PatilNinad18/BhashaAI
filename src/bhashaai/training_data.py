"""CPU verification and input planning for the pinned Phase 4 research run."""

import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from .baseline import CONFIG as BASELINE_CONFIG, ROOT, configure, file_sha256, object_sha256, read_predictions
from .config import InputLimits, _read_mapping
from .dataset_quality import check_cross_split, source_key
from .dataset_review import load_review_tokenizer, read_objects, summarize
from .prompts import PROMPT_VERSION, InferenceRequest, build_messages
from .qlora_smoke import IGNORE, collate, encode_example

CONFIG = ROOT / "configs/phase4_qlora.yaml"
MODES = ("translate", "simplify", "explain")
COUNTS = {"train": dict(zip(MODES, (1800, 400, 300))), "validation": dict(zip(MODES, (180, 40, 30)))}
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PACKAGES = {"torch": "2.9.1+cu126", "transformers": "5.20.2", "peft": "0.18.0", "trl": "0.24.0",
            "bitsandbytes": "0.48.2", "accelerate": "1.15.0"}


def load_config(path=CONFIG):
    settings = _read_mapping(path)
    config = settings["training"]
    fixed = {"precision": "nf4", "double_quantization": True, "compute_dtype": "bf16", "bias": "none",
             "max_length": 512, "optimizer": "torch-adamw", "scheduler": "cosine", "use_cache": False,
             "gradient_checkpointing": True}
    if any(type(config.get(key)) is not type(value) or config[key] != value for key, value in fixed.items()):
        raise ValueError("Use the pinned NF4/BF16 QLoRA settings and the 512-token budget.")
    integer_fields = ("rank", "alpha", "batch_size", "gradient_accumulation", "epochs", "validation_every_steps",
                      "checkpoint_every_steps", "preview_max_new_tokens", "preflight_train_per_mode",
                      "preflight_validation_per_mode", "seed")
    for key in integer_fields:
        minimum = 0 if key == "seed" else 1
        if type(config.get(key)) is not int or config[key] < minimum:
            raise ValueError(f"Invalid training integer {key}.")
    if (tuple(config["target_modules"]) != TARGETS or config["preview_max_new_tokens"] > config["max_length"]
            or config["seed"] >= 2**32):
        raise ValueError("Invalid LoRA target modules, preview budget, or seed.")
    for key in ("dropout", "warmup_ratio", "weight_decay", "learning_rate", "max_gradient_norm"):
        value = config.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid training scalar {key}.")
    if not (0 <= config["dropout"] < 1 and 0 <= config["warmup_ratio"] < 1
            and config["learning_rate"] > 0 and config["max_gradient_norm"] > 0):
        raise ValueError("Invalid learning, warmup, dropout or clipping values.")
    # Each accepted field participates in the immutable configuration fingerprint.
    expected_keys = fixed.keys() | set(integer_fields) | {
        "target_modules", "dropout", "warmup_ratio", "weight_decay", "learning_rate", "max_gradient_norm"}
    if config.keys() != expected_keys:
        raise ValueError("Unexpected Phase 4 configuration fields.")
    return settings


def environment():
    import platform
    import sys

    if Path(sys.prefix).resolve() != (ROOT / ".aiml_venv").resolve():
        raise RuntimeError(f"Select Python (BhashaAI) from {ROOT / '.aiml_venv/Scripts/python.exe'}.")
    actual = {name: version(name) for name in (*PACKAGES, "safetensors", "tokenizers", "numpy", "tqdm", "matplotlib")}
    if any(actual[name] != value for name, value in PACKAGES.items()):
        raise RuntimeError("Installed training package versions differ from the verified stack.")
    return {"python": platform.python_version(), "platform": platform.platform(), "executable": sys.executable,
            "packages": actual}


def verify_baseline(settings, qwen=None):
    qwen = qwen or configure("qwen")
    indic = configure("indictrans2")
    root = qwen.directory.parent
    expected = {"comparison.json"} | {f"{model}/{name}" for model in ("qwen", "indictrans2")
                                      for name in ("manifest.json", "metrics.json", "predictions.jsonl", "sessions.jsonl")}
    pins = settings["baseline_sha256"]
    if set(pins) != expected:
        raise ValueError("Phase 4 requires the complete nine-file Phase 3 baseline evidence.")
    if any(file_sha256(root / name) != expected_hash for name, expected_hash in pins.items()):
        raise ValueError("A saved Phase 3 baseline artifact differs from its pinned digest.")
    comparison = json.loads((root / "comparison.json").read_bytes())
    if not comparison["complete"] or comparison["matched"] != 180 or comparison["missing_ids"]:
        raise ValueError("The saved matched baseline is incomplete.")
    metrics = {}
    for run in (qwen, indic):
        _, predictions, digest = read_predictions(run)
        report = json.loads((run.directory / "metrics.json").read_bytes())
        if (len(predictions) != len(run.cases) or report["missing_ids"]
                or report["predictions_sha256"] != digest or comparison["predictions_sha256"][run.backend] != digest):
            raise ValueError(f"Saved predictions and baseline metrics disagree for {run.backend}.")
        metrics[run.backend] = {mode: {"count": result["completed"],
                                       "chrf++": result["reference_overlap"]["chrf++"]["score"],
                                       "bleu": result["reference_overlap"]["bleu"]["score"],
                                       "median_generation_seconds": result["seconds_generate_only"]["p50"]}
                                for mode, result in report["by_mode"].items()}
    return {"sha256": pins, "matched": 180, "metrics": metrics}


def verify_examples(rows, tokenizer, split, max_length=512):
    if Counter(row["mode"] for row in rows) != COUNTS[split] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected counts or duplicate IDs in {split}.")
    statuses = {"human_reviewed"} if split == "validation" else {
        "human_reviewed", "ai_reviewed", "ai_reviewed_corrected"}
    examples = []
    for row in rows:
        if (not all(isinstance(row.get(key), str) and row[key].strip() for key in (
                "id", "source_en", "target_hi", "domain", "source_id", "source_family_id", "use_terms"))
                or row["review_status"] not in statuses or not isinstance(row.get("provenance"), dict)
                or not row["provenance"]):
            raise ValueError(f"Invalid schema or review state for {row['id']}.")
        expected_messages = [*build_messages(InferenceRequest(row["source_en"], row["mode"]), InputLimits()),
                             {"role": "assistant", "content": row["target_hi"]}]
        encoded = encode_example(tokenizer, row, max_length)
        if (row["messages"] != expected_messages or row["complete_tokens"] != len(encoded["input_ids"])
                or (split == "train" and any(row[key] != values or any(type(x) is not int for x in row[key])
                                              for key, values in encoded.items()))
                or encoded["labels"][-1] != tokenizer.eos_token_id):
            raise ValueError(f"Pinned prompt, labels or EOS differ for {row['id']}.")
        examples.append({key: row[key] for key in ("id", "mode", "source_en", "target_hi")} | encoded)
    for start in range(0, len(examples), 32):
        chunk = examples[start:start + 32]
        batch = collate(chunk, tokenizer.pad_token_id)
        for i, row in enumerate(chunk):
            size = len(row["input_ids"])
            pad = len(batch["labels"][i]) - size
            if (batch["input_ids"][i] != row["input_ids"] + [tokenizer.pad_token_id] * pad
                    or batch["attention_mask"][i] != [1] * size + [0] * pad
                    or batch["labels"][i] != row["labels"] + [IGNORE] * pad):
                raise ValueError(f"Unexpected padding for {row['id']}.")
    return tuple(examples)


@dataclass(frozen=True)
class Corpus:
    train: tuple
    validation: tuple
    tokenizer: object
    identity: dict
    baseline: dict
    model: object


def load_corpus(settings):
    qwen = configure("qwen")
    baseline = verify_baseline(settings, qwen)
    release = Path(_read_mapping(BASELINE_CONFIG)["dataset"]["directory"]).resolve()
    manifest = json.loads((release / "manifest.json").read_bytes())
    if (manifest["research_training_permitted"] is not True or manifest["full_statistical_audit_passed"] is not False
            or manifest["deferred_statistical_audit_records"] != 535 or manifest["enable_thinking"] is not False):
        raise ValueError("Unexpected research authorization or audit state.")
    rows = {}
    for split in COUNTS:
        path = release / f"{split}.jsonl"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != qwen.plan["dataset"][f"{split}_sha256"]:
            raise ValueError(f"Training dataset bytes changed for {split}.")
        rows[split] = read_objects(data, split)
    check_cross_split(rows)
    if ({source_key(row["target_hi"]) for row in rows["train"]}
            & {source_key(row["target_hi"]) for row in rows["validation"]}):
        raise ValueError("Normalized Hindi overlaps training and validation.")
    tokenizer = load_review_tokenizer(ROOT / "configs/model.yaml")
    if tokenizer.pad_token_id is None or tokenizer.eos_token_id is None:
        raise ValueError("The pinned Qwen tokenizer must define both pad and EOS IDs.")
    train, validation = (verify_examples(rows[split], tokenizer, split, settings["training"]["max_length"])
                         for split in COUNTS)
    identity = {key: value for key, value in qwen.plan["dataset"].items() if key != "split"}
    identity.update(splits=list(COUNTS), prompt_version=PROMPT_VERSION, deferred_statistical_audit_records=535)
    return Corpus(train, validation, tokenizer, identity, baseline, qwen)


def describe(rows):
    return {"count": len(rows), "modes": dict(Counter(row["mode"] for row in rows)),
            "tokens": summarize([len(row["input_ids"]) for row in rows])}


def expected_trainable_parameters(model_settings, rank):
    shape = json.loads((model_settings.snapshot_path / "config.json").read_bytes())
    hidden, inner = shape["hidden_size"], shape["intermediate_size"]
    query = shape["head_dim"] * shape["num_attention_heads"]
    key_value = shape["head_dim"] * shape["num_key_value_heads"]
    per_layer = 2 * (hidden + query) + 2 * (hidden + key_value) + 3 * (hidden + inner)
    return rank * shape["num_hidden_layers"] * per_layer


def long_subset(rows, count):
    by_mode = [sorted((r for r in rows if r["mode"] == mode), key=lambda r: (-len(r["input_ids"]), r["id"]))[:count]
               for mode in MODES]
    if any(len(group) != count for group in by_mode):
        raise ValueError("Insufficient long examples for all preflight modes.")
    return tuple(row for group in zip(*by_mode, strict=True) for row in group)


@dataclass(frozen=True)
class Schedule:
    samples: int
    batch_size: int
    accumulation: int
    epochs: int
    seed: int

    @property
    def group_size(self):
        return self.batch_size * self.accumulation

    @property
    def steps_per_epoch(self):
        return math.ceil(self.samples / self.group_size)

    @property
    def total_steps(self):
        return self.steps_per_epoch * self.epochs

    def order(self, epoch):
        return random.Random(self.seed + epoch).sample(range(self.samples), self.samples)

    def cursor(self, step):
        if type(step) is not int or not 0 <= step <= self.total_steps:
            raise ValueError("Checkpoint step is outside the schedule.")
        epoch, group = divmod(step, self.steps_per_epoch)
        return epoch, group * self.group_size

    def microbatches(self, order, offset):
        end = min(offset + self.group_size, self.samples)
        return [order[begin:min(begin + self.batch_size, end)] for begin in range(offset, end, self.batch_size)]


def plan_identity(corpus, config, train, validation, purpose):
    files = ("training.py", "training_data.py", "training_checkpoint.py", "training_monitor.py", "qlora_smoke.py", "prompts.py")
    return {"schema_version": 1, "purpose": purpose, "configuration": config, "dataset": corpus.identity,
            "model": corpus.model.plan["model"], "baseline_sha256": corpus.baseline["sha256"],
            "code_sha256": {name: file_sha256(Path(__file__).with_name(name)) for name in files},
            "training_ids_sha256": object_sha256([r["id"] for r in train]),
            "validation_ids_sha256": object_sha256([r["id"] for r in validation])}
