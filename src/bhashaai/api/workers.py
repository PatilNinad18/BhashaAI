"""Asynchronous subprocess IPC, output validation and cancellation-safe model ownership."""

import asyncio
import json
import logging
import os
import re
import subprocess
from time import monotonic
from uuid import uuid4

from pydantic import ValidationError

from .errors import ApiProblem, MESSAGES
from .frozen import inference_settings, system_for
from .schemas import ModelIdentity, StageMetrics, StageResult
from .settings import ROOT
from .worker import MAX_IPC_BYTES, WORKER_STAGES

logger = logging.getLogger("uvicorn.error")


def warning_codes(text, metrics):
    warnings = []
    if metrics.reached_token_limit:
        warnings.append("token_limit")
    if metrics.finish_reason != "eos":
        warnings.append("incomplete_generation")
    if re.search(r"([.\-।!?])\1{9,}|(\S+)(?:\s+\2){3,}", text):
        warnings.append("repetition")
    if not re.search(r"[\u0900-\u097f]", text):
        warnings.append("hindi_script_check")
    return warnings


def validate_generation(result, system, source, mode):
    try:
        expected_request = {"source": source, "mode": mode, "variant": "zero-shot"}
        model = ModelIdentity.model_validate(result["model"])
        metrics = StageMetrics.model_validate(result["metrics"])
        text = result["response"]
        expected = system["model"]
        cap = system["decoding"]["max_new_tokens"]
        if (result["request"] != expected_request or result["decoding"] != system["decoding"]
                or result["prompt_version"] != system["prompt_version"] or result["seed"] != system["seed"]
                or any(getattr(model, key) != expected[key] for key in ("model_id", "revision", "precision", "compute_dtype", "backend"))
                or model.device != system["runtime"]["gpu"]["device"]
                or not isinstance(text, str) or not text.strip() or len(text) > 32768
                or re.search(r"<\|[^>]+\|>|</?think>", text) or not 0 < metrics.output_tokens <= cap
                or metrics.input_tokens > system["limits"]["max_input_tokens"]
                or metrics.reached_token_limit != (metrics.output_tokens == cap)
                or (metrics.finish_reason == "token_limit" and not metrics.reached_token_limit)
                or (metrics.peak_reserved_vram_gib is not None and metrics.peak_reserved_vram_gib < metrics.peak_vram_gib)):
            raise ValueError("Invalid generation provenance or output.")
        adapter = expected["adapter"]
        if adapter:
            if (model.adapter_sha256 != adapter["sha256"]["adapter_model.safetensors"]
                    or model.adapter_step != adapter["selected_step"] or model.adapter_enabled is not True):
                raise ValueError("Invalid adapter evidence.")
        elif any(value is not None for value in (model.adapter_sha256, model.adapter_step, model.adapter_enabled)):
            raise ValueError("Unexpected adapter evidence.")
        return StageResult(text=text, model=model, metrics=metrics, prompt_version=result["prompt_version"],
                           seed=result["seed"], decoding=result["decoding"], warnings=warning_codes(text, metrics))
    except (KeyError, TypeError, ValueError, ValidationError):
        raise ApiProblem("invalid_output") from None


class SubprocessWorkers:
    def __init__(self, settings, selection):
        self.settings = settings
        self.selection = selection
        self._stage_lock = asyncio.Lock()
        self._process = None
        self._engine = None
        self._idle_task = None

    def _command(self, engine):
        venv = ".indic_venv" if engine == "indic" else ".aiml_venv"
        return [str(ROOT / venv / "Scripts/python.exe"), "-u", "-m", "bhashaai.api.worker", engine]

    def _environment(self, engine):
        env = dict(os.environ)
        for name, path in (("BHAASHAAI_MODEL_CACHE", self.settings.model_cache),
                           ("BHAASHAAI_ADAPTER_DIR", self.settings.adapter_dir)):
            if path is not None:
                env[name] = str(path)
        cache = self.settings.model_cache
        if cache is None:
            model, _, _ = inference_settings(system_for(self.selection, engine), engine)
            cache = model.snapshot_path.parents[3]
        temp = self.settings.temp_dir or ROOT / ".cache/worker-temp"
        temp.mkdir(parents=True, exist_ok=True)
        env.update(PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8", HF_HOME=str(cache),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", DO_NOT_TRACK="1",
                   TOKENIZERS_PARALLELISM="false", TMP=str(temp), TEMP=str(temp))
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
            env.pop(key, None)
        return env

    async def _stop(self, reason, *, force=False):
        process = self._process
        if process is None:
            return
        started = monotonic()
        engine = self._engine
        termination = "eof"

        async def reap():
            nonlocal termination
            if process.returncode is None and force:
                termination = "forced"
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), self.settings.worker_stop_seconds)
            except asyncio.TimeoutError:
                termination = "grace_timeout"
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                await process.wait()

        # Keep the stage lock until the process has actually exited, even on cancellation.
        task = asyncio.create_task(reap())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
        finally:
            if process.returncode is not None:
                self._process = self._engine = None
                exit_code = process.returncode
                unexpected = exit_code != 0 and termination == "eof"
                log = logger.warning if unexpected or termination == "grace_timeout" else logger.info
                log("engine=%s worker_exit=%s reason=%s termination=%s unload_s=%.3f grace_s=%.3f",
                    engine, exit_code, reason, termination, monotonic() - started, self.settings.worker_stop_seconds)

    async def _idle_unload(self):
        await asyncio.sleep(self.settings.worker_idle_seconds)
        async with self._stage_lock:
            self._idle_task = None
            await self._stop("idle")

    def _cancel_idle(self):
        if self._idle_task is not None:
            self._idle_task.cancel()
            self._idle_task = None

    async def close(self):
        async with self._stage_lock:
            self._cancel_idle()
            await self._stop("shutdown")

    async def _read_frame(self):
        try:
            raw = await self._process.stdout.readline()
            if not raw:
                raise ApiProblem("worker_failure")
            if len(raw) > MAX_IPC_BYTES + 1 or not raw.endswith(b"\n"):
                raise ValueError("Invalid frame size.")
            frame = json.loads(raw)
            if not isinstance(frame, dict) or frame.get("version") != 1:
                raise ValueError("Invalid IPC version.")
            return frame
        except (ValueError, UnicodeError, RecursionError):
            raise ApiProblem("invalid_output") from None

    async def _ensure_worker(self, engine, progress):
        if self._process is not None:
            if self._engine == engine and self._process.returncode is None:
                return
            progress(self._engine, "worker_unloading")
            await self._stop("switch" if self._engine != engine else "exited")
        progress(engine, "worker_startup")
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            *self._command(engine), cwd=ROOT, env=self._environment(engine), limit=MAX_IPC_BYTES + 1,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, **kwargs))
        try:
            self._process = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            # A cancelled launch may still have created an OS process.
            try:
                self._process = await spawn
            except OSError:
                raise asyncio.CancelledError from None
            self._engine = engine
            raise
        self._engine = engine
        if await self._read_frame() != {"version": 1, "ready": engine}:
            raise ApiProblem("invalid_output")

    async def _exchange(self, engine, payload, progress=lambda engine, stage: None):
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(encoded) > MAX_IPC_BYTES:
            raise ApiProblem("input_limit")
        await self._ensure_worker(engine, progress)
        self._process.stdin.write(encoded + b"\n")
        await self._process.stdin.drain()
        for _ in range(16):
            reply = await self._read_frame()
            if reply.get("request_id") != payload["request_id"]:
                raise ApiProblem("invalid_output")
            if "stage" in reply:
                stage = reply["stage"]
                if not isinstance(stage, str) or stage not in WORKER_STAGES or len(reply) != 3:
                    raise ApiProblem("invalid_output")
                progress(engine, stage)
                continue
            if reply.get("ok") is True and isinstance(reply.get("result"), dict):
                return reply["result"]
            if reply.get("ok") is False:
                code = reply.get("error")
                raise ApiProblem(code if isinstance(code, str) and code in MESSAGES else "worker_failure")
            raise ApiProblem("invalid_output")
        raise ApiProblem("invalid_output")

    async def generate(self, engine, source, mode, translation=None, *, progress=lambda engine, stage: None):
        payload = {"version": 1, "request_id": str(uuid4()), "mode": mode, "source_en": source, "translation_hi": translation}
        async with self._stage_lock:
            self._cancel_idle()
            try:
                result = await self._exchange(engine, payload, progress)
                output = validate_generation(result, system_for(self.selection, engine), source, mode)
                if self.settings.worker_idle_seconds:
                    self._idle_task = asyncio.create_task(self._idle_unload())
                else:
                    progress(engine, "worker_unloading")
                    await self._stop("per_request")
                return output
            except BaseException as exc:
                if self._process is not None:
                    progress(self._engine, "worker_unloading")
                    await self._stop("cancelled" if isinstance(exc, asyncio.CancelledError) else "failure", force=True)
                if isinstance(exc, (OSError, RuntimeError)):
                    raise ApiProblem("worker_failure") from None
                raise
