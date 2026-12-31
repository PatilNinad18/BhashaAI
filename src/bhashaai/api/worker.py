"""Offline model session. Only bounded, correlated JSON frames use the stdout pipe."""

import json
import os
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from importlib.metadata import version
from types import SimpleNamespace

from .errors import ApiProblem
from .frozen import ROOT, SELECTION, adapter_directory, file_hash, inference_settings, load_selection, system_for, verify_code

MAX_IPC_BYTES = 256 * 1024
WORKER_STAGES = frozenset({"snapshot_verification", "session_check", "model_loading",
                           "tokenization", "generation", "cleanup"})


def _validate_request(payload, engine):
    if (not isinstance(payload, dict) or set(payload) != {"version", "request_id", "mode", "source_en", "translation_hi"}
            or payload["version"] != 1 or not isinstance(payload["request_id"], str)
            or not isinstance(payload["source_en"], str) or not payload["source_en"].strip()
            or len(payload["source_en"]) > 6000):
        raise ApiProblem("invalid_request")
    if engine == "indic":
        valid = payload["mode"] == "translate" and payload["translation_hi"] is None
    else:
        context = payload["translation_hi"]
        valid = payload["mode"] in {"simplify", "explain"} and isinstance(context, str) and bool(context.strip()) and len(context) <= 32768
    if not valid:
        raise ApiProblem("invalid_request")


def _artifact_stamp(engine, system, model):
    """Cheap change detection for a verified, local, read-only session."""
    paths = [SELECTION, ROOT / "configs/phase3_generation.yaml",
             ROOT / "configs" / ("indictrans2.yaml" if engine == "indic" else "model.yaml")]
    paths.extend(ROOT / "src/bhashaai" / name for name in system["code_sha256"])
    paths.extend(model.snapshot_path / name for name in system["model"]["snapshot_sha256"])
    adapter = system["model"]["adapter"]
    if adapter:
        directory = adapter_directory(adapter)
        paths.extend([directory, directory / "manifest.json"])
        paths.extend(directory / name for name in adapter["sha256"])
    stamps = []
    for path in paths:
        stat = path.stat()
        stamps.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(stamps)


def _verified_settings(engine):
    from .. import baseline

    try:
        system = system_for(load_selection(), engine)
        verify_code(system)
        model, limits, generation = inference_settings(system, engine)
        stamp = _artifact_stamp(engine, system, model)
        run = SimpleNamespace(backend="indictrans2" if engine == "indic" else "qwen", model=model,
                              plan={"model": system["model"], "decoding": system["decoding"]})
        runtime = baseline.environment(run)
        if runtime["packages"] != system["runtime"]["packages"] or runtime["python"] != system["runtime"]["python"]:
            raise ValueError("Model environment differs.")
        baseline.verify_snapshot(run)
        if engine == "qwen":
            adapter = system["model"]["adapter"]
            directory = adapter_directory(adapter)
            if (version("peft") != "0.18.0" or adapter["selected_step"] != 300
                    or file_hash(directory / "manifest.json") != adapter["manifest_sha256"]
                    or {path.name for path in directory.iterdir()} != {"manifest.json", *adapter["sha256"]}
                    or any(file_hash(directory / name) != digest for name, digest in adapter["sha256"].items())):
                raise ValueError("Selected adapter differs.")
        if stamp != _artifact_stamp(engine, system, model):
            raise ValueError("Artifacts changed during verification.")
        return system, model, limits, generation, stamp
    except Exception:
        raise ApiProblem("configuration_invalid") from None


@contextmanager
def _observe_boundary(backend, method, *, before=None, after=None):
    """Time a boundary in the pinned backend without changing its code or generation arguments."""
    original = getattr(backend, method)
    had_override = method in vars(backend)

    def observed(*args, **kwargs):
        if before:
            before()
        result = original(*args, **kwargs)
        if after:
            after(result)
        return result

    setattr(backend, method, observed)
    try:
        yield
    finally:
        if had_override:
            setattr(backend, method, original)
        else:
            delattr(backend, method)


class ModelSession:
    """One verified engine and one GPU lease, scoped to the lifetime of this child."""

    def __init__(self, engine):
        self.engine = engine
        self.stack = ExitStack()
        self.backend = None

    def close(self):
        self.stack.close()
        self.backend = None

    def _open(self, progress):
        from ..experiment import _gpu_process_lock
        from ..indictrans2 import open_indictrans2
        from ..inference import open_qwen

        progress("snapshot_verification")
        self.system, self.model, self.limits, self.generation, self.stamp = _verified_settings(self.engine)
        try:
            self.stack.enter_context(_gpu_process_lock())
        except RuntimeError:
            raise ApiProblem("gpu_busy") from None
        progress("model_loading")
        factory = open_indictrans2 if self.engine == "indic" else open_qwen
        self.backend = self.stack.enter_context(factory(self.model, self.limits))
        if self.engine == "indic":
            self.backend._prepare_tokenizer()
        else:
            self.backend._get_tokenizer()

    def _check(self):
        try:
            if self.stamp != _artifact_stamp(self.engine, self.system, self.model):
                raise ValueError("Verified files changed.")
        except (ValueError, OSError):
            raise ApiProblem("configuration_invalid") from None

    def generate(self, payload, progress):
        from ..prompts import InferenceRequest

        _validate_request(payload, self.engine)
        if self.backend is None:
            self._open(progress)
        else:
            progress("session_check")
            self._check()
        request = InferenceRequest(payload["source_en"], payload["mode"])
        progress("tokenization")
        if self.engine == "indic":
            result = self._translate(request, progress)
        else:
            result = self._transform(request, payload["translation_hi"], progress)
        progress("cleanup")
        self._check()
        return asdict(result)

    def _translate(self, request, progress):
        from ..indictrans2 import IndicInputTooLong

        def before_model():
            # The frozen backend calls this only after preprocessing and the token limit check.
            if self.backend.model is None:
                progress("model_loading")

        try:
            with _observe_boundary(self.backend, "_prepare_model", before=before_model,
                                   after=lambda model: progress("generation")):
                return self.backend.generate(request, self.generation)
        except IndicInputTooLong:
            raise ApiProblem("input_limit") from None

    def _transform(self, request, translation, progress):
        from .. import finetuned, hybrid

        raw = self.backend
        adapter = self.system["model"]["adapter"]
        if raw._model is None:
            # Preserve the pre-load budget check. Warm requests use the frozen backend's own check.
            prompt = hybrid.build_prompt(request, "B", translation)
            rendered = raw._get_tokenizer().apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                                               enable_thinking=False, return_dict=True)["input_ids"]
            if len(rendered) > self.limits.max_input_tokens:
                raise ApiProblem("input_limit")
            progress("model_loading")
            self._load_adapter(adapter)
            progress("tokenization")
        # The prompt/context is request-local. Only the verified model and tokenizer survive.
        case = SimpleNamespace(id="local", source_en=request.source, mode=request.mode.value, request=request)
        context = SimpleNamespace(cases=(case,), cache={case.id: {"translation_hi": translation}})
        backend = finetuned.AdapterBackend(hybrid.PromptBackend(raw, context, "B"), adapter)

        def after_encoding(inputs):
            if inputs["input_ids"].shape[-1] > self.limits.max_input_tokens:
                raise ApiProblem("input_limit")
            progress("generation")

        with _observe_boundary(raw._get_tokenizer(), "apply_chat_template", after=after_encoding):
            return backend.generate(request, self.generation)

    def _load_adapter(self, adapter):
        from .. import finetuned
        from ..training import _verify_adapter_tensors
        import torch
        from peft import PeftModel

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ApiProblem("configuration_invalid")
        directory = adapter_directory(adapter)
        raw = self.backend
        raw._model = PeftModel.from_pretrained(raw.prepare(), directory, is_trainable=False, local_files_only=True).eval()
        finetuned.assert_active(raw._model)
        if _verify_adapter_tensors(torch, raw._model, directory, restore=False) != adapter["tensor_count"]:
            raise ApiProblem("configuration_invalid")


def generate(engine, payload):
    """Single-call compatibility for CPU validation and local callers."""
    session = ModelSession(engine)
    try:
        return session.generate(payload, lambda stage: None)
    finally:
        session.close()


def _send(wire, frame):
    encoded = json.dumps(frame, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_IPC_BYTES:
        raise ApiProblem("invalid_output")
    wire.write(encoded + b"\n")
    wire.flush()


def _serve(engine, wire):
    session = ModelSession(engine)
    try:
        _send(wire, {"version": 1, "ready": engine})
        while raw := sys.stdin.buffer.readline(MAX_IPC_BYTES + 2):
            request_id = None
            try:
                if len(raw) > MAX_IPC_BYTES + 1 or not raw.endswith(b"\n"):
                    raise ApiProblem("invalid_request")
                payload = json.loads(raw)
                request_id = payload.get("request_id") if isinstance(payload, dict) else None

                def progress(stage):
                    _send(wire, {"version": 1, "request_id": request_id, "stage": stage})

                result = session.generate(payload, progress)
                _send(wire, {"version": 1, "request_id": request_id, "ok": True, "result": result})
                del payload, result, raw
            except Exception as exc:
                code = exc.code if isinstance(exc, ApiProblem) else "worker_failure"
                _send(wire, {"version": 1, "request_id": request_id, "ok": False, "error": code})
                return
    finally:
        session.close()


def main():
    # Discard all library/native output. Only the duplicated protocol pipe is visible to the parent.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as wire, open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), sys.stdout.fileno())
        os.dup2(sink.fileno(), sys.stderr.fileno())
        if len(sys.argv) == 2 and sys.argv[1] in {"indic", "qwen"}:
            _serve(sys.argv[1], wire)


if __name__ == "__main__":
    main()
