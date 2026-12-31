"""Manually enabled Phase 4 QLoRA sessions and exact optimizer-boundary resume."""

import gc
import json
import math
import random
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

from .baseline import file_sha256, gpu_status, object_sha256, verify_snapshot, write_json
from .experiment import _gpu_process_lock
from .prompts import InferenceRequest, build_messages
from .qlora_smoke import IGNORE, attach_lora, collate, load_quantized_base
from .training_checkpoint import (bind_run, checkpoints, history, load_checkpoint, log, read_manifest,
                                  repair_log_tail, run_path, write_checkpoint)
from .training_data import MODES, Schedule, environment, expected_trainable_parameters, long_subset, plan_identity
from .training_monitor import begin_timing, memory, progress_bar, update_bar


@dataclass(frozen=True)
class Job:
    directory: object
    corpus: object
    train: tuple
    validation: tuple
    config: dict
    schedule: Schedule
    identity: dict


def make_job(corpus, settings, name, purpose):
    directory = run_path(settings, name, purpose)
    config = settings["training"]
    train, validation = corpus.train, corpus.validation
    if purpose == "preflight":
        train = long_subset(train, config["preflight_train_per_mode"])
        validation = long_subset(validation, config["preflight_validation_per_mode"])
    schedule = Schedule(len(train), config["batch_size"], config["gradient_accumulation"], config["epochs"], config["seed"])
    identity = plan_identity(corpus, config, train, validation, purpose)
    identity["schedule"] = {"samples": len(train), "validation_samples": len(validation),
                            "epochs": schedule.epochs, "steps_per_epoch": schedule.steps_per_epoch,
                            "total_steps": schedule.total_steps,
                            "warmup_steps": math.ceil(schedule.total_steps * config["warmup_ratio"])}
    return Job(directory, corpus, train, validation, config, schedule, identity)


def require_gpu(enabled):
    if enabled is not True:
        raise RuntimeError("Enable this GPU operation explicitly in the notebook.")


def inspect_gpu(*, enabled=False):
    require_gpu(enabled)
    return gpu_status()


def supervised_tokens(rows):
    return sum(label != IGNORE for row in rows for label in row["labels"][1:])


def microbatch_weight(rows, group_tokens):
    if group_tokens <= 0 or not 0 < (count := supervised_tokens(rows)) <= group_tokens:
        raise ValueError("Every microbatch needs supervised assistant tokens within its accumulation group.")
    return count, count / group_tokens


def new_cursor(schedule, step, *, smoothed_loss=None, best_step=None, best_validation_loss=None):
    epoch, offset = schedule.cursor(step)
    return {"step": step, "epoch": epoch, "offset": offset,
            "sample_order": schedule.order(epoch) if epoch < schedule.epochs else [],
            "smoothed_loss": smoothed_loss, "best_step": best_step, "best_validation_loss": best_validation_loss}


def verify_cursor(schedule, cursor):
    expected = new_cursor(schedule, cursor["step"], smoothed_loss=cursor["smoothed_loss"],
                          best_step=cursor["best_step"], best_validation_loss=cursor["best_validation_loss"])
    best = cursor["best_step"]
    if (cursor != expected or (best is None) != (cursor["best_validation_loss"] is None)
            or (best is not None and (not 1 <= best <= cursor["step"] or not math.isfinite(cursor["best_validation_loss"])))):
        raise ValueError("Saved checkpoint sample order, cursor or best validation state does not match the schedule.")


def _capture_rng(torch):
    import numpy as np

    name, keys, offset, has_gauss, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": (name, keys.tolist(), offset, has_gauss, cached),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state(0)}


def _restore_rng(torch, state):
    import numpy as np

    random.setstate(state["python"])
    name, keys, offset, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), offset, has_gauss, cached))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"], 0)


def _batch(torch, tokenizer, rows):
    return {name: torch.tensor(value, device="cuda:0") for name, value in collate(rows, tokenizer.pad_token_id).items()}


def _finite_loss(torch, model, tokenizer, rows):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(**_batch(torch, tokenizer, rows), use_cache=False).loss
    value = loss.detach().item()
    if not math.isfinite(value):
        raise RuntimeError("Nonfinite assistant loss. Resume from the last verified checkpoint.")
    return loss, value


def _verify_adapter_tensors(torch, model, path, *, restore):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    expected = load_file(str(path / "adapter_model.safetensors"), device="cpu")
    if restore:
        set_peft_model_state_dict(model, expected, adapter_name="default")
    actual = get_peft_model_state_dict(model, adapter_name="default")
    if not expected or actual.keys() != expected.keys():
        raise ValueError("Adapter tensor keys differ from the frozen checkpoint.")
    for key, value in actual.items():
        if not torch.equal(value.detach().cpu(), expected[key].to(value.dtype)):
            raise ValueError(f"Reloaded adapter tensor differs for {key}.")
    return len(expected)


@contextmanager
def training_session(job, *, enabled=False, resume=False):
    require_gpu(enabled)
    import torch

    runtime = environment()
    verify_snapshot(job.corpus.model)
    with _gpu_process_lock():
        gpu = inspect_gpu(enabled=True)
        if not gpu["bf16"]:
            raise RuntimeError("Phase 4 requires native BF16 capability from CUDA.")
        runtime["gpu"] = {key: value for key, value in gpu.items() if key != "free_bytes"}
        manifest = bind_run(job.directory, job.identity, runtime, resume=resume)
        if resume:
            repair_log_tail(job.directory)
        session = TrainingSession(job, manifest["run_sha256"], torch, resume)
        try:
            yield session
        finally:
            session.close()


class TrainingSession:
    def __init__(self, job, run_hash, torch, resume):
        self.job, self.run_hash, self.torch = job, run_hash, torch
        self.base = self.model = self.optimizer = self.scheduler = None
        self.parameters = []
        self.cursor = new_cursor(job.schedule, 0)
        self.resume = resume
        self.initial_done = False

    def load_base(self):
        from transformers import set_seed

        if self.base is not None or self.model is not None:
            raise RuntimeError("The model is already loaded in this GPU session.")
        set_seed(self.job.config["seed"])
        start = begin_timing(self.torch)
        self.base = load_quantized_base(self.job.corpus.model.model).eval()
        self.torch.cuda.synchronize(0)
        info = {"seconds": perf_counter() - start, **memory(self.torch)}
        log(self.job.directory, "model_loaded", **info)
        return info

    def initialize_adapter(self):
        from transformers import get_cosine_schedule_with_warmup

        if self.base is None or self.model is not None:
            raise RuntimeError("Load the pinned base once before initializing the adapter.")
        config = self.job.config
        self.model = attach_lora(self.base, config)
        self.base = None
        trainable, total = self.model.get_nb_trainable_parameters()
        if trainable != expected_trainable_parameters(self.job.corpus.model.model, config["rank"]):
            raise RuntimeError("Loaded LoRA trainable parameters differ from the seven pinned projections.")
        self.parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.optimizer = self.torch.optim.AdamW(self.parameters, lr=config["learning_rate"],
                                                weight_decay=config["weight_decay"], foreach=False)
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer, self.job.identity["schedule"]["warmup_steps"], self.job.schedule.total_steps)
        directory = self.job.directory
        if self.resume:
            existing = checkpoints(directory)
            if existing:
                path = existing[-1]
                state = load_checkpoint(path, self.run_hash)
                verify_cursor(self.job.schedule, state["cursor"])
                _verify_adapter_tensors(self.torch, self.model, path / "adapter", restore=True)
                self.optimizer.load_state_dict(state["optimizer"])
                self.scheduler.load_state_dict(state["scheduler"])
                if self.scheduler.last_epoch != state["cursor"]["step"]:
                    raise ValueError("Scheduler step disagrees with the saved optimizer cursor.")
                self.cursor = state["cursor"]
                _restore_rng(self.torch, state["rng"])
            log(directory, "resume", step=self.cursor["step"])
        info = {"trainable_parameters": trainable, "total_parameters": total, "step": self.cursor["step"],
                "quantization": "NF4 double quantization", "compute_dtype": "BF16", **memory(self.torch)}
        log(directory, "adapter_ready", **info)
        return info

    def _validate(self):
        torch, job = self.torch, self.job
        self.model.eval()
        start = begin_timing(torch)
        weighted, tokens = 0.0, 0
        try:
            with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
                for start_index in range(0, len(job.validation), job.config["batch_size"]):
                    batch = job.validation[start_index:start_index + job.config["batch_size"]]
                    _, value = _finite_loss(torch, self.model, job.corpus.tokenizer, batch)
                    count = supervised_tokens(batch)
                    weighted += value * count
                    tokens += count
        finally:
            self.model.train()
        torch.cuda.synchronize(0)
        event = {"step": self.cursor["step"], "loss": weighted / tokens, "supervised_tokens": tokens,
                 "samples": len(job.validation), "seconds": perf_counter() - start, **memory(torch)}
        log(job.directory, "validation", **event)
        return event

    def initial_validation(self):
        if self.model is None:
            raise RuntimeError("Initialize the adapter before evaluating validation loss.")
        previous = history(self.job.directory)["validation"].get(0)
        if previous is None and self.cursor["step"]:
            raise ValueError("The resumed run is missing its initial validation event.")
        result = previous or self._validate()
        self.initial_done = True
        return result

    def _step(self):
        torch, job, cursor = self.torch, self.job, self.cursor
        batches = [[job.train[index] for index in indices] for indices in
                   job.schedule.microbatches(cursor["sample_order"], cursor["offset"])]
        rows = [row for batch in batches for row in batch]
        tokens = supervised_tokens(rows)
        self.model.train()
        start = begin_timing(torch)
        self.optimizer.zero_grad(set_to_none=True)
        weighted = 0.0
        for batch in batches:
            _, weight = microbatch_weight(batch, tokens)
            loss, value = _finite_loss(torch, self.model, job.corpus.tokenizer, batch)
            weighted += value * weight
            (loss * weight).backward()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, job.config["max_gradient_norm"], error_if_nonfinite=True).item()
        lr = self.optimizer.param_groups[0]["lr"]
        self.optimizer.step()
        self.scheduler.step()
        torch.cuda.synchronize(0)
        seconds = perf_counter() - start
        smoothed = cursor["smoothed_loss"]
        smoothed = weighted if smoothed is None else 0.9 * smoothed + 0.1 * weighted
        step = cursor["step"] + 1
        epoch, offset = job.schedule.cursor(step)
        order = cursor["sample_order"] if epoch == cursor["epoch"] else (
            job.schedule.order(epoch) if epoch < job.schedule.epochs else [])
        self.cursor = {**cursor, "step": step, "epoch": epoch, "offset": offset,
                       "sample_order": order, "smoothed_loss": smoothed}
        input_tokens = sum(len(row["input_ids"]) for row in rows)
        event = {"step": step, "epoch": cursor["epoch"] + 1, "samples": len(rows), "microbatches": len(batches),
                 "supervised_tokens": tokens, "input_tokens": input_tokens,
                 "loss": weighted, "smoothed_loss": smoothed, "learning_rate": lr, "gradient_norm": norm,
                 "seconds": seconds, "samples_per_second": len(rows) / seconds,
                 "tokens_per_second": input_tokens / seconds, **memory(torch)}
        log(job.directory, "train", **event)
        return event

    def _checkpoint(self):
        state = {"cursor": self.cursor, "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                 "rng": _capture_rng(self.torch)}
        path = write_checkpoint(self.job.directory, self.run_hash, self.cursor, state,
                                lambda output: self.model.save_pretrained(output, safe_serialization=True))
        log(self.job.directory, "checkpoint", step=self.cursor["step"], checkpoint=path.name)

    def _preview(self):
        from transformers import GenerationConfig

        job, torch, step = self.job, self.torch, self.cursor["step"]
        if (job.identity["purpose"] != "research" or not step or step % job.schedule.steps_per_epoch
                or step in history(job.directory)["preview"]):
            return
        rows = [min((row for row in job.validation if row["mode"] == mode),
                    key=lambda row: object_sha256([job.config["seed"], row["id"]])) for mode in MODES]
        decode = job.corpus.model.plan["decoding"]
        generation = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                      max_new_tokens=job.config["preview_max_new_tokens"],
                                      **{key: value for key, value in decode.items() if key.endswith("_token_id")})
        tokenizer = job.corpus.tokenizer
        examples = []
        self.model.eval()
        try:
            with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
                for row in rows:
                    prompt_size = next(i for i, label in enumerate(row["labels"]) if label != IGNORE)
                    prompt = torch.tensor([row["input_ids"][:prompt_size]], device="cuda:0")
                    result = self.model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                                 generation_config=generation)
                    ids = result[0, prompt_size:].tolist()
                    examples.append({**{key: row[key] for key in ("id", "mode", "source_en", "target_hi")},
                                     "prediction": tokenizer.decode(ids, skip_special_tokens=True),
                                     "output_tokens": len(ids), "used_full_budget": len(ids) == generation.max_new_tokens})
        finally:
            self.model.train()
        log(job.directory, "preview", step=step, examples=examples)

    def fit(self, *, max_steps=None):
        if self.model is None:
            raise RuntimeError("Initialize the adapter before training.")
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError("An optional stop must be a positive optimizer-step count.")
        if not self.initial_done:
            self.initial_validation()
        job = self.job
        total = job.schedule.total_steps
        limit = total if max_steps is None else min(total, self.cursor["step"] + max_steps)
        self._preview()
        with progress_bar(total, self.cursor["step"]) as bar:
            while self.cursor["step"] < limit:
                row = self._step()
                update_bar(bar, row)
                step = row["step"]
                epoch_end = step % job.schedule.steps_per_epoch == 0
                validated = epoch_end or step % job.config["validation_every_steps"] == 0
                improved = False
                if validated:
                    evaluation = self._validate()
                    best_loss = self.cursor["best_validation_loss"]
                    improved = best_loss is None or evaluation["loss"] < best_loss
                    if improved:
                        self.cursor.update(best_step=step, best_validation_loss=evaluation["loss"])
                    bar.write(f"Step {step} validation loss {evaluation['loss']:.5f}")
                if improved or epoch_end or step == limit or step % job.config["checkpoint_every_steps"] == 0:
                    self._checkpoint()
                if epoch_end:
                    self._preview()
        return self.cursor.copy()

    def close(self):
        self.parameters.clear()
        self.scheduler = self.optimizer = self.model = self.base = None
        gc.collect()
        self.torch.cuda.empty_cache()


def verify_reload(job, *, enabled=False):
    """Open a fresh quantized base, load the exported PEFT adapter, and check a real loss."""
    require_gpu(enabled)
    import torch
    from peft import PeftModel

    root = job.directory / "final-adapter"
    manifest = json.loads((root / "manifest.json").read_bytes())
    run = read_manifest(job.directory)
    if (run["identity"] != job.identity or manifest["run_sha256"] != run["run_sha256"]
            or any(file_sha256(root / name) != checksum for name, checksum in manifest["sha256"].items())):
        raise ValueError("The exported adapter evidence differs from its run.")
    environment()
    verify_snapshot(job.corpus.model)
    with _gpu_process_lock():
        if not inspect_gpu(enabled=True)["bf16"]:
            raise RuntimeError("Adapter reload verification requires native BF16.")
        base = model = None
        try:
            base = load_quantized_base(job.corpus.model.model)
            model = PeftModel.from_pretrained(base, root, is_trainable=False).eval()
            checked = _verify_adapter_tensors(torch, model, root, restore=False)
            with torch.inference_mode():
                _, loss = _finite_loss(torch, model, job.corpus.tokenizer, job.validation[:1])
            result = {"adapter_reloaded": True, "tensor_count": checked, "validation_id": job.validation[0]["id"],
                      "finite_teacher_forced_loss": loss, "selected_step": manifest["selected_step"]}
            write_json(job.directory / "reload_verification.json", result)
            return result
        finally:
            model = base = None
            gc.collect()
            torch.cuda.empty_cache()
