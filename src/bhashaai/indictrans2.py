"""Pinned, offline IndicTrans2 English-to-Hindi inference."""

import hashlib
import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from time import perf_counter

from .config import GenerationSettings, InputLimits, ModelSettings, Precision
from .inference import GenerationResult, InferenceBackend, ModelMetadata
from .metrics import GenerationMetrics
from .prompts import InferenceRequest, Mode, PromptVariant

MODEL_ID = "ai4bharat/indictrans2-en-indic-dist-200M"
REVISION = "2cfd0a20057756d756bf3e53528f492afc52f91a"
SOURCE_LANGUAGE = "eng_Latn"
TARGET_LANGUAGE = "hin_Deva"
DEVICE = "cuda:0"
BEAMS = 5
_CODE_HASHES = {
    "configuration_indictrans.py": "d7e4ce84efacc18981228f5071b00dba6e3bf165f8ea7bcc8ecdada8942e1a52",
    "modeling_indictrans.py": "99a90c287f959ad4ad30c2dcfbd0bb0675e8658d6d40c1db3a218615a08f706f",
    "tokenization_indictrans.py": "35396cf65b9fdc21379f8bc12cd658eec32fbe5de87a25fa5f4df190c5ffc4e3",
}


class IndicInputTooLong(ValueError):
    def __init__(self, lengths: list[int], limit: int) -> None:
        super().__init__(f"IndicTrans2 input has {max(lengths)} tokens and the limit is {limit}.")
        self.indices = {i for i, length in enumerate(lengths) if length > limit}


def _verify_snapshot(settings: ModelSettings) -> tuple[int, int]:
    path = settings.snapshot_path
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing local IndicTrans2 safetensors: {path}")
    for name, expected in _CODE_HASHES.items():
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"IndicTrans2 custom code differs from the reviewed snapshot: {name}")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    tokenizer = json.loads((path / "tokenizer_config.json").read_text(encoding="utf-8"))
    if config.get("auto_map") != {
        "AutoConfig": "configuration_indictrans.IndicTransConfig",
        "AutoModelForSeq2SeqLM": "modeling_indictrans.IndicTransForConditionalGeneration",
    } or tokenizer.get("auto_map") != {
        "AutoTokenizer": ["tokenization_indictrans.IndicTransTokenizer", None],
    }:
        raise ValueError("Unexpected custom code entry points in the IndicTrans2 snapshot.")
    return config["max_source_positions"], config["max_target_positions"]


def validate_request(request: InferenceRequest, limits: InputLimits) -> None:
    if request.mode is not Mode.TRANSLATE:
        raise ValueError("IndicTrans2 supports Translate only.")
    if request.variant is not PromptVariant.ZERO_SHOT:
        raise ValueError("IndicTrans2 accepts source text without prompt examples or instructions.")
    if len(request.source) > limits.max_source_chars:
        raise ValueError(f"Source exceeds the {limits.max_source_chars} character limit.")


@contextmanager
def open_indictrans2(settings: ModelSettings, limits: InputLimits) -> Iterator[InferenceBackend]:
    if (settings.model_id, settings.revision, settings.precision) != (MODEL_ID, REVISION, Precision.FP16):
        raise ValueError("IndicTrans2 requires the reviewed model revision and fp16 precision.")
    backend = _IndicTrans2Backend(settings, limits)
    try:
        yield backend
    finally:
        backend.close()


class _IndicTrans2Backend:
    def __init__(self, settings: ModelSettings, limits: InputLimits) -> None:
        self.settings = settings
        self.limits = limits
        self.model = None
        self.tokenizer = None
        self.closed = False

    def close(self) -> None:
        self.closed = True
        if self.model is not None:
            import torch

            self.model = None
            torch.cuda.empty_cache()

    def generate(self, request: InferenceRequest, settings: GenerationSettings) -> GenerationResult:
        return self.generate_batch([request], settings)[0]

    def _prepare_tokenizer(self):
        if self.closed:
            raise RuntimeError("The IndicTrans2 session is closed.")
        if version("transformers") != "4.51.3" or version("IndicTransToolkit") != "1.1.1":
            raise RuntimeError("Run IndicTrans2 with .indic_venv, Transformers 4.51.3 and IndicTransToolkit 1.1.1.")
        if self.tokenizer is None:
            from transformers import AutoTokenizer

            self.source_positions, self.target_positions = _verify_snapshot(self.settings)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.settings.snapshot_path, trust_remote_code=True, local_files_only=True
            )

    def _prepare_model(self):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("IndicTrans2 requires CUDA in the active Python environment.")
        if self.model is None:
            from transformers import AutoModelForSeq2SeqLM

            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.settings.snapshot_path,
                trust_remote_code=True,
                local_files_only=True,
                use_safetensors=True,
                torch_dtype=torch.float16,
                attn_implementation="eager",
            ).to(DEVICE).eval()
        return self.model

    def prepare(self):
        """Load the inspected tokenizer and local FP16 model without generating."""
        self._prepare_tokenizer()
        return self._prepare_model()

    def _prepare_inputs(self, requests):
        for request in requests:
            validate_request(request, self.limits)
        self._prepare_tokenizer()
        from IndicTransToolkit.processor import IndicProcessor

        # The processor tracks entity placeholders between pre- and postprocessing.
        processor = IndicProcessor(inference=True)
        processed = processor.preprocess_batch(
            [request.source for request in requests], src_lang=SOURCE_LANGUAGE, tgt_lang=TARGET_LANGUAGE
        )
        inputs = self.tokenizer(
            processed, padding=True, truncation=False, return_tensors="pt", return_attention_mask=True
        )
        input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
        input_cap = min(self.source_positions, self.limits.max_input_tokens)
        if max(input_lengths) > input_cap:
            raise IndicInputTooLong(input_lengths, input_cap)
        return processor, inputs, input_lengths

    def input_lengths(self, requests: Sequence[InferenceRequest]) -> list[int]:
        """Check the actual preprocessed encoder lengths without loading model weights."""
        if not requests:
            return []
        return self._prepare_inputs(requests)[2]

    def generate_batch(
        self, requests: Sequence[InferenceRequest], settings: GenerationSettings
    ) -> list[GenerationResult]:
        if self.closed:
            raise RuntimeError("The IndicTrans2 session is closed.")
        if not requests:
            return []
        processor, inputs, input_lengths = self._prepare_inputs(requests)
        import torch

        if settings.max_new_tokens > self.target_positions:
            raise ValueError(f"IndicTrans2 allows up to {self.target_positions} output tokens.")
        try:
            self._prepare_model()
            inputs = inputs.to(DEVICE)
            base = self.model.generation_config
            decoding = {
                "max_new_tokens": settings.max_new_tokens,
                "do_sample": False,
                "num_beams": BEAMS,
                "num_return_sequences": 1,
                "use_cache": settings.use_cache,
                "repetition_penalty": settings.repetition_penalty,
                "return_dict_in_generate": False,
                "decoder_start_token_id": base.decoder_start_token_id,
                "eos_token_id": base.eos_token_id,
                "pad_token_id": base.pad_token_id,
            }
            with torch.cuda.device(DEVICE), torch.inference_mode():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                outputs = self.model.generate(**inputs, **decoding)
                torch.cuda.synchronize()
                elapsed = perf_counter() - started
                peak_bytes = torch.cuda.max_memory_allocated()
                peak_reserved = torch.cuda.max_memory_reserved()
        except torch.OutOfMemoryError as exc:
            raise RuntimeError("CUDA ran out of memory during IndicTrans2 inference.") from exc
        # Seq2seq output begins with the decoder start token, not the encoder prompt.
        eos_ids = base.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]
        eos_ids = eos_ids or []
        output_ids = []
        for token_ids in outputs[:, 1:].tolist():
            length = next((i + 1 for i, token in enumerate(token_ids) if token in eos_ids), len(token_ids))
            output_ids.append(token_ids[:length])
        decoded = self.tokenizer.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        translated = processor.postprocess_batch(decoded, lang=TARGET_LANGUAGE)
        model = ModelMetadata(
            MODEL_ID, REVISION, "fp16", "float16", "indictrans2-transformers", torch.cuda.get_device_name(DEVICE),
        )
        timestamp = datetime.now(timezone.utc).isoformat()
        return [GenerationResult(
            request=request, response=text.strip(), model=model,
            metrics=GenerationMetrics.from_token_ids(
                input_tokens=input_tokens,
                output_ids=token_ids,
                eos_ids=eos_ids,
                max_new_tokens=settings.max_new_tokens,
                elapsed_seconds=elapsed,
                peak_allocated_bytes=peak_bytes,
                peak_reserved_bytes=peak_reserved,
            ),
            prompt_version="indicprocessor-1.1.1",
            seed=None,
            decoding={**decoding, "src_lang": SOURCE_LANGUAGE, "tgt_lang": TARGET_LANGUAGE},
            timestamp_utc=timestamp,
        ) for request, input_tokens, token_ids, text in zip(
            requests, input_lengths, output_ids, translated, strict=True,
        )]
