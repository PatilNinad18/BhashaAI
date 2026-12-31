"""Prepare and run the development-only Qwen QLoRA smoke test."""

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from .config import InputLimits, _read_mapping, load_model_settings
from .dataset_build import APPROVED_SHA256, DISAGREEMENTS, audit_smoke, bundle_rows
from .dataset_quality import SourceIndex, quality_issue, source_key
from .dataset_review import load_review_tokenizer, read_in22, write_jsonl_bundle
from .prepare_data import REVISION, _protect, _read_protected
from .prompts import PROMPT_VERSION, InferenceRequest, build_messages

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(_read_mapping(ROOT / "configs/phase3_baseline.yaml")["dataset"]["directory"]).parents[1]
CHECKPOINT_ROOT = Path(_read_mapping(ROOT / "configs/phase4_qlora.yaml")["checkpoint_root"])
MODEL_CONFIG = Path("configs/model.yaml")
SMOKE_CONFIG = Path("configs/qlora_smoke.yaml")
IGNORE = -100


def encode_example(tokenizer, row, max_length):
    messages = build_messages(InferenceRequest(row["source_en"], row["mode"]), InputLimits())
    template = {"add_generation_prompt": True, "enable_thinking": False}
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, **template)
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, **template)["input_ids"]
    target = row["target_hi"]
    if not target.strip() or any(piece in target for piece in tokenizer.all_special_tokens):
        raise ValueError("Empty target or embedded tokenizer control token.")
    full = tokenizer.encode(prefix + target + tokenizer.eos_token, add_special_tokens=False)
    target_ids = tokenizer.encode(target + tokenizer.eos_token, add_special_tokens=False)
    if (not prompt_ids or full != [*prompt_ids, *target_ids] or len(target_ids) < 2
            or full[-1] != tokenizer.eos_token_id or tokenizer.eos_token_id in target_ids[:-1]):
        raise ValueError("Training tokens do not preserve the inference prefix and a supervised EOS.")
    if len(full) > max_length:
        raise ValueError("Complete sequence exceeds the smoke budget. Truncation is disabled.")
    return {"input_ids": full, "labels": [IGNORE] * len(prompt_ids) + target_ids}


def collate(examples, pad_id):
    length = max(len(row["input_ids"]) for row in examples)
    batch = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in examples:
        size = len(row["input_ids"])
        missing = length - size
        batch["input_ids"].append(row["input_ids"] + [pad_id] * missing)
        batch["attention_mask"].append([1] * size + [0] * missing)
        batch["labels"].append(row["labels"] + [IGNORE] * missing)
    return batch


def verify_protected(root):
    reservation = root / "benchmarks/phase2b-custom-reservations-v1"
    files = [reservation / f"{part}_sources.jsonl" for part in ("validation", "test")]
    references = []
    for part, path in zip(("validation", "test"), files):
        bundle_rows(reservation, path.name)
        candidates = root / "benchmarks" / f"phase2b2-{part}-drafts-v1"
        rows, _, checksum = bundle_rows(candidates, "candidates.jsonl")
        references.append((rows, {"file": str(candidates / "candidates.jsonl"), "sha256": checksum,
                                  "rows": len(rows), "use": "overlap_check_only"}))
    sources, targets, evidence = _read_protected(Path("diagnostics/translation_fixtures.json"), files)
    families = set()
    for rows, provenance in references:
        families.update(row["source_family_id"] for row in rows)
        _protect(rows, sources, targets)
        evidence.append(provenance)
    manifest = json.loads((root / "manifests/bpcc_daily_hindi_source.json").read_bytes())
    in22 = Path(manifest["local_file"]).parent.parent / "additional/IN22_testset.zip"
    for provenance, rows in read_in22(in22, REVISION):
        evidence.append({**provenance, "rows": _protect(rows, sources, targets)})
    return sources, targets, families, evidence


def make_development_set(root, config, tokenizer):
    original, _, _ = audit_smoke(root / "review/bpcc-smoke-reviewed-v2.2", root / "review/bpcc-smoke-v2.2")
    staged, _, _ = bundle_rows(root / "candidates/phase2b2-training-v1", "previously_reviewed.jsonl")
    by_id = {row["id"]: row for row in staged}
    if set(by_id) != {row["id"] for row in original}:
        raise ValueError("Inherited candidate IDs differ from the pinned review.")
    sources, targets, families, evidence = verify_protected(root)
    order = sorted(original, key=lambda row: hashlib.sha256(f"{config['seed']}:{row['id']}".encode()).digest())
    accepted, excluded, selected = [], Counter(), SourceIndex()
    seen_families = set()
    for old in order:
        row = by_id[old["id"]]
        if any(row.get(key) != old.get(key) for key in ("mode", "source_en", "target_hi", "review_status", "provenance")):
            raise ValueError("Inherited case content differs from the pinned review.")
        if row.get("eligibility_hold") or row["id"] in DISAGREEMENTS:
            excluded["eligibility_hold"] += 1
            continue
        key = source_key(row["source_en"])
        family = row["source_family_id"]
        if (not family or family in families or sources.match(key) or source_key(row["target_hi"]) in targets
                or family in seen_families or selected.match(key)):
            excluded["source_family_or_overlap"] += 1
            continue
        if quality_issue(row["source_en"], row["target_hi"]):
            excluded["quality"] += 1
            continue
        try:
            encoded = encode_example(tokenizer, row, config["max_length"])
        except ValueError as exc:
            if "exceeds the smoke budget" not in str(exc):
                raise
            excluded["sequence_budget"] += 1
            continue
        accepted.append({key: row[key] for key in ("id", "mode", "source_en", "target_hi", "source_family_id")}
                        | encoded)
        seen_families.add(family)
        selected.add(key)
    if len(accepted) < 50:
        raise ValueError("Fewer than 50 development-only records passed all gates.")
    model = load_model_settings(MODEL_CONFIG)
    return accepted[:config["development_examples"]], {
        "use": "development_smoke_only", "human_approved_source_sha256": APPROVED_SHA256, "config": config,
        "model_id": model.model_id, "revision": model.revision, "prompt_version": PROMPT_VERSION,
        "passed": len(accepted), "excluded": dict(excluded), "protected_inputs": evidence,
    }


def load_quantized_base(model_settings):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                                      llm_int8_enable_fp32_cpu_offload=False)
    return AutoModelForCausalLM.from_pretrained(
        model_settings.snapshot_path, quantization_config=quantization, device_map={"": 0},
        dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False, attn_implementation="sdpa",
        use_safetensors=True,
    )


def attach_lora(base, config):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=config["gradient_checkpointing"],
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    return get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=config["rank"], lora_alpha=config["alpha"], lora_dropout=config["dropout"],
        target_modules=config["target_modules"], bias="none",
    ))


def train(rows, config, output, tokenizer, evidence):
    import torch
    from peft import PeftModel
    from transformers import set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and native BF16 are required for this smoke test.")
    if output.exists():
        raise FileExistsError("Choose a new checkpoint run name.")
    output.mkdir(parents=True)
    set_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    base = load_quantized_base(load_model_settings(MODEL_CONFIG))
    model = attach_lora(base, config)
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    trainable, total = model.get_nb_trainable_parameters()
    order = random.Random(config["seed"]).sample(rows, len(rows))
    accum = config["gradient_accumulation"]
    metrics = []

    def tensors(examples):
        return {key: torch.tensor(values, device="cuda") for key, values in
                collate(examples, tokenizer.pad_token_id).items()}

    with (output / "steps.jsonl").open("x", encoding="utf-8") as log:
        for step in range(config["optimizer_steps"]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for row in order[step * accum:(step + 1) * accum]:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**tensors([row])).loss
                losses.append(loss.detach().item())
                if not math.isfinite(losses[-1]):
                    raise RuntimeError("Non-finite training loss.")
                (loss / accum).backward()
            nonzero = sum(int(parameter.grad is not None and torch.count_nonzero(parameter.grad).item() > 0)
                          for parameter in parameters)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
            optimizer.step()
            torch.cuda.synchronize()
            result = {
                "step": step + 1, "loss": sum(losses) / len(losses), "gradient_l2_before_clip": norm,
                "tensors_with_nonzero_gradients": nonzero, "seconds": time.perf_counter() - start,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            metrics.append(result)
            log.write(json.dumps(result) + "\n")
            log.flush()
            print(f"Step {step + 1}: loss {result['loss']:.4f}, gradient norm {norm:.4f}", flush=True)

    sample = tensors(rows[:1])
    sample.pop("labels")
    model.eval()
    with torch.inference_mode():
        expected = model(**sample).logits[:, -1].float().cpu()
    adapter = output / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    unloaded = model.unload()
    del model, optimizer, parameters, loss, base
    torch.cuda.empty_cache()
    reloaded = PeftModel.from_pretrained(unloaded, adapter, is_trainable=False).eval()
    with torch.inference_mode():
        actual = reloaded(**sample).logits[:, -1].float().cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    summary = {
        **evidence, "gpu": torch.cuda.get_device_name(), "steps": len(metrics), "trainable_parameters": trainable,
        "total_parameters": total, "packages": {name: version(name) for name in
            ("torch", "transformers", "peft", "trl", "bitsandbytes", "accelerate")},
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "adapter_bytes": sum(file.stat().st_size for file in adapter.rglob("*") if file.is_file()),
        "adapter_reloaded": True, "max_reload_logit_difference": (expected - actual).abs().max().item(),
    }
    (output / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("steps", "trainable_parameters", "adapter_bytes",
                                                     "peak_allocated_bytes", "adapter_reloaded")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.run_name):
        parser.error("Use a simple lowercase run name.")
    config = _read_mapping(SMOKE_CONFIG)
    if (not 50 <= config["development_examples"] <= 100 or config["max_length"] != 256
            or (config["optimizer_steps"], config["batch_size"], config["gradient_accumulation"]) != (10, 1, 4)
            or (config["precision"], config["compute_dtype"]) != ("nf4", "bf16")):
        parser.error("The configuration must stay within the development smoke-test limits.")
    tokenizer = load_review_tokenizer(MODEL_CONFIG)
    rows, evidence = make_development_set(args.data_root, config, tokenizer)
    path = args.data_root / "development" / args.run_name
    if args.command == "prepare":
        write_jsonl_bundle(path, {"development.jsonl": rows}, evidence)
        print(json.dumps({"selected": len(rows), "passed": evidence["passed"], "excluded": evidence["excluded"],
                          "min_tokens": min(len(row["input_ids"]) for row in rows),
                          "max_tokens": max(len(row["input_ids"]) for row in rows)}, indent=2))
    else:
        prepared, manifest, checksum = bundle_rows(path, "development.jsonl")
        if prepared != rows or any(manifest.get(key) != value for key, value in evidence.items()):
            raise ValueError("The saved development subset differs from current verified evidence.")
        train(prepared, config, CHECKPOINT_ROOT / args.run_name, tokenizer, {**evidence, "dataset_sha256": checksum})


if __name__ == "__main__":
    main()
