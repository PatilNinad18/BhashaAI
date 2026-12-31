"""Interfaces and offline, single-GPU Qwen inference."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from typing import Protocol

from .config import GenerationSettings, InputLimits, ModelSettings, Precision
from .metrics import GenerationMetrics
from .prompts import PROMPT_VERSION, InferenceRequest, build_messages, check_input_tokens

_ACTIVE_QWEN = Lock()
_DEVICE = "cuda:0"
QWEN_MODEL_ID = "Qwen/Qwen3-1.7B"


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    revision: str
    precision: str
    compute_dtype: str
    backend: str
    device: str


@dataclass(frozen=True)
class GenerationResult:
    request: InferenceRequest
    response: str
    model: ModelMetadata
    metrics: GenerationMetrics
    prompt_version: str
    seed: int | None
    decoding: dict
    timestamp_utc: str


class InferenceBackend(Protocol):
    """Implementations translate the common request into backend-specific inference.

    A translation-only backend should reject Simplify and Explain.
    """

    def generate(self, request: InferenceRequest, settings: GenerationSettings) -> GenerationResult:
        ...


@contextmanager
def open_qwen(settings: ModelSettings, limits: InputLimits) -> Iterator[InferenceBackend]:
    """Open one local Qwen checkpoint. Release it before opening another precision."""
    if settings.precision not in (Precision.NF4, Precision.BF16):
        raise ValueError("Qwen supports nf4 and bf16 in Phase 1.")
    if not _ACTIVE_QWEN.acquire(blocking=False):
        raise RuntimeError("Close the active Qwen session before opening another.")
    try:
        backend = _QwenBackend(settings, limits)
        try:
            yield backend
        finally:
            backend.close()
    finally:
        _ACTIVE_QWEN.release()


class _QwenBackend:
    def __init__(self, settings: ModelSettings, limits: InputLimits) -> None:
        self._settings = settings
        self._limits = limits
        self._model = None
        self._tokenizer = None
        self._closed = False
        self._lock = Lock()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._model is not None:
                import torch

                self._model = None
                torch.cuda.empty_cache()
            self._tokenizer = None

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from importlib.metadata import version

            if version("transformers") != "5.20.2":
                raise RuntimeError("Run Qwen with .aiml_venv and Transformers 5.20.2.")
            from transformers import AutoTokenizer

            path = self._settings.snapshot_path
            if not path.is_dir():
                raise FileNotFoundError(f"Missing local Qwen snapshot: {path}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                path, local_files_only=True, trust_remote_code=False
            )
        return self._tokenizer

    def _get_model(self, config):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        if self._model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("Qwen inference requires CUDA in the active Python environment.")
            with torch.cuda.device(_DEVICE):
                has_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            if self._settings.precision is Precision.BF16 and not has_bf16:
                raise RuntimeError("The selected GPU does not support native BF16.")
            self._dtype = torch.bfloat16 if has_bf16 else torch.float16
            quantization = {}
            if self._settings.precision is Precision.NF4:
                quantization["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self._dtype,
                    llm_int8_enable_fp32_cpu_offload=False,
                )
            self._model = AutoModelForCausalLM.from_pretrained(
                self._settings.snapshot_path,
                config=config,
                device_map={"": _DEVICE},
                dtype=self._dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                **quantization,
            ).eval()
        return self._model

    def _get_config(self):
        if self._model is not None:
            return self._model.config
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(self._settings.snapshot_path, local_files_only=True, trust_remote_code=False)
        if config.model_type != "qwen3":
            raise ValueError(f"Expected a Qwen3 checkpoint, found {config.model_type}.")
        return config

    def prepare(self):
        """Load the pinned base and tokenizer without including generation in the load timing."""
        with self._lock:
            if self._closed:
                raise RuntimeError("The Qwen session is closed.")
            self._get_tokenizer()
            return self._get_model(self._get_config())

    def generate(self, request: InferenceRequest, settings: GenerationSettings) -> GenerationResult:
        with self._lock:
            if self._closed:
                raise RuntimeError("The Qwen session is closed.")
            messages = build_messages(request, self._limits)
            return self._generate(request, settings, messages)

    def _generate(
        self, request: InferenceRequest, settings: GenerationSettings, messages: list[dict[str, str]]
    ) -> GenerationResult:
        tokenizer = self._get_tokenizer()
        import torch
        from transformers import GenerationConfig
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        )
        input_tokens = inputs["input_ids"].shape[-1]
        check_input_tokens(input_tokens, self._limits)
        config = self._get_config()
        if input_tokens + settings.max_new_tokens > config.max_position_embeddings:
            raise ValueError("The requested prompt and output budget exceed the model's context window.")

        try:
            model = self._get_model(config)
            inputs = inputs.to(_DEVICE)
            base = model.generation_config
            decoding = settings.decoding_kwargs()
            decoding.update(
                bos_token_id=base.bos_token_id,
                eos_token_id=base.eos_token_id,
                pad_token_id=base.pad_token_id,
                return_dict_in_generate=False,
            )
            generation_config = GenerationConfig(**decoding)
            with torch.cuda.device(_DEVICE), torch.random.fork_rng(devices=[0]), torch.inference_mode():
                torch.cuda.manual_seed(settings.seed)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                outputs = model.generate(**inputs, generation_config=generation_config)
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                peak_bytes = torch.cuda.max_memory_allocated()
                peak_reserved = torch.cuda.max_memory_reserved()
        except torch.OutOfMemoryError as exc:
            raise RuntimeError(
                f"CUDA ran out of memory using {self._settings.precision.value}. "
                "Release other GPU workloads or try NF4 with a shorter prompt or output budget."
            ) from exc

        output_ids = outputs[0, input_tokens:].tolist()
        eos_ids = base.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        metrics = GenerationMetrics.from_token_ids(
            input_tokens=input_tokens,
            output_ids=output_ids,
            eos_ids=eos_ids or [],
            max_new_tokens=settings.max_new_tokens,
            elapsed_seconds=elapsed,
            peak_allocated_bytes=peak_bytes,
            peak_reserved_bytes=peak_reserved,
        )
        return GenerationResult(
            request=request,
            response=tokenizer.decode(output_ids, skip_special_tokens=True).strip(),
            model=ModelMetadata(
                model_id=self._settings.model_id,
                revision=self._settings.revision,
                precision=self._settings.precision.value,
                compute_dtype=str(self._dtype).removeprefix("torch."),
                backend="qwen3-transformers",
                device=torch.cuda.get_device_name(_DEVICE),
            ),
            metrics=metrics,
            prompt_version=PROMPT_VERSION,
            seed=settings.seed,
            decoding={**decoding, "enable_thinking": False},
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

