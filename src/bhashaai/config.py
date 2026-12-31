"""Configuration and validation for Phase 1 inference."""

import math
import os
import re
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


class Precision(str, Enum):
    NF4 = "nf4"
    BF16 = "bf16"
    FP16 = "fp16"


def _integer(name: str, value: int, minimum: int, maximum: int | None = None) -> None:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        requirement = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{name} must be an integer {requirement}.")


def _number(name: str, value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")


@dataclass(frozen=True)
class ModelSettings:
    model_id: str
    revision: str
    snapshot_path: Path
    precision: Precision = Precision.NF4

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(self.revision, str) or not re.fullmatch("[0-9a-f]{40}", self.revision):
            raise ValueError("revision must be a full, lowercase Hugging Face commit hash.")
        snapshot = Path(self.snapshot_path)
        if snapshot.name != self.revision:
            raise ValueError("snapshot_path must end in the configured revision.")
        object.__setattr__(self, "snapshot_path", snapshot)
        object.__setattr__(self, "precision", Precision(self.precision))


@dataclass(frozen=True)
class InputLimits:
    max_source_chars: int = 6000
    max_input_tokens: int = 1024

    def __post_init__(self) -> None:
        _integer("max_source_chars", self.max_source_chars, 1)
        _integer("max_input_tokens", self.max_input_tokens, 1)


@dataclass(frozen=True)
class GenerationSettings:
    seed: int = 42
    max_new_tokens: int = 256
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    use_cache: bool = True

    def __post_init__(self) -> None:
        _integer("seed", self.seed, 0, 2**63 - 1)
        _integer("max_new_tokens", self.max_new_tokens, 1)
        _integer("top_k", self.top_k, 0)
        for name in ("do_sample", "use_cache"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be true or false.")
        for name in ("temperature", "top_p", "min_p", "repetition_penalty"):
            _number(name, getattr(self, name))
        if not (self.temperature > 0 and self.repetition_penalty > 0):
            raise ValueError("temperature and repetition_penalty must be positive.")
        if not (0 < self.top_p <= 1 and 0 <= self.min_p <= 1):
            raise ValueError("top_p must be in (0, 1] and min_p must be in [0, 1].")

    def decoding_kwargs(self) -> dict:
        options = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "num_beams": 1,
            "repetition_penalty": self.repetition_penalty,
            "use_cache": self.use_cache,
        }
        if self.do_sample:
            options.update(
                temperature=self.temperature, top_p=self.top_p, top_k=self.top_k, min_p=self.min_p
            )
        return options


def research_path(value: str) -> Path:
    """Resolve project research locations without changing the identity of the artifacts."""
    path = Path(value)
    if path.is_absolute():
        return path
    roots = {"data": "BHAASHAAI_DATA_ROOT", "checkpoints": "BHAASHAAI_CHECKPOINT_ROOT"}
    if path.parts and path.parts[0] in roots:
        root = os.getenv(roots[path.parts[0]]) or path.parts[0]
        return ROOT / root / Path(*path.parts[1:])
    return ROOT / path


def _read_mapping(path: Path) -> dict:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid configuration in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    for key in ("output_directory", "training_directory", "checkpoint_root"):
        if key in value:
            value[key] = str(research_path(value[key]))
    if isinstance(value.get("dataset"), dict) and "directory" in value["dataset"]:
        value["dataset"]["directory"] = str(research_path(value["dataset"]["directory"]))
    return value


def load_model_settings(path: str | Path) -> ModelSettings:
    path = Path(path)
    try:
        model = ModelSettings(**_read_mapping(path))
        cache = os.getenv("BHAASHAAI_MODEL_CACHE")
        if cache:
            repository = "models--" + model.model_id.replace("/", "--")
            snapshot = ROOT / cache / "hub" / repository / "snapshots" / model.revision
        else:
            snapshot = ROOT / model.snapshot_path
        return replace(model, snapshot_path=snapshot)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid model settings in {path}: {exc}") from exc


def load_generation_settings(path: str | Path) -> tuple[InputLimits, GenerationSettings]:
    path = Path(path)
    try:
        data = _read_mapping(path)
        if data.keys() != {"limits", "decoding"}:
            raise ValueError("Expected exactly the limits and decoding sections.")
        return InputLimits(**data["limits"]), GenerationSettings(**data["decoding"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid generation settings in {path}: {exc}") from exc

