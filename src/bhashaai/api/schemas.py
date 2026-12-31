"""Typed HTTP contracts for the local research API."""

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TextRequest(Schema):
    source_en: str = Field(min_length=1, max_length=6000, description="Original English source, preserved exactly.")
    source_language: Literal["en"] = "en"
    target_language: Literal["hi"] = "hi"
    experimental_opt_in: bool = False

    @field_validator("source_en")
    @classmethod
    def validate_source(cls, value):
        if not value.strip() or any(ord(char) < 32 and char not in "\t\n\r" for char in value):
            raise ValueError("Provide nonempty text without unsupported control characters.")
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise ValueError("Provide valid Unicode text.") from None
        return value


class ErrorDetail(Schema):
    code: str
    message: str


class ErrorResponse(Schema):
    error: ErrorDetail


class ModelIdentity(Schema):
    model_id: str
    revision: str
    precision: str
    compute_dtype: str
    backend: str
    device: str
    adapter_sha256: str | None = None
    adapter_step: int | None = None
    adapter_enabled: bool | None = None


class StageMetrics(Schema):
    input_tokens: int = Field(gt=0)
    output_tokens: int = Field(ge=0)
    latency_seconds: float = Field(ge=0)
    tokens_per_second: float = Field(ge=0)
    peak_vram_gib: float = Field(ge=0)
    peak_reserved_vram_gib: float | None = Field(default=None, ge=0)
    finish_reason: Literal["eos", "token_limit", "other"]
    reached_token_limit: bool


class StageResult(Schema):
    text: str
    model: ModelIdentity
    metrics: StageMetrics
    prompt_version: str
    seed: int | None
    decoding: dict
    warnings: list[str]


class ExecutionStage(Schema):
    name: Literal["queue_wait", "worker_startup", "snapshot_verification", "session_check",
                  "model_loading", "tokenization", "generation", "cleanup", "worker_unloading"]
    engine: Literal["indic", "qwen"] | None
    elapsed_seconds: float | None = Field(default=None, ge=0, description="Null while the stage is active.")


class JobView(Schema):
    job_id: str
    state: JobState
    mode: Literal["translate", "simplify", "explain"]
    source_en: str
    experimental: bool
    research_only: bool = True
    semantic_acceptance_gate: Literal["failed"] = "failed"
    experimental_notice: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    stages: list[ExecutionStage] = Field(default_factory=list)
    translation: StageResult | None = None
    transformation: StageResult | None = None
    error: ErrorDetail | None = None


class Health(Schema):
    status: Literal["ok", "stopping"]
    queued: int
    running: int
    gpu_probe_performed: bool = False
    research_only: bool = True


class ModeCapability(Schema):
    available: bool
    experimental: bool
    requires_opt_in: bool


class Capabilities(Schema):
    modes: dict[str, ModeCapability]
    source_language: Literal["en"] = "en"
    target_language: Literal["hi"] = "hi"
    max_source_chars: int
    indic_input_tokens: int
    qwen_prompt_tokens: int
    max_new_tokens: int
    queue_capacity: int
    job_timeout_seconds: float
    research_notice: str
    experimental_notice: str
    semantic_acceptance_gate: Literal["failed"] = "failed"
    deferred_statistical_audit_records: Literal[535] = 535


class ModelDescription(Schema):
    id: str
    role: str
    model_id: str
    revision: str
    precision: str
    prompt_version: str
    adapter_sha256: str | None
    adapter_step: int | None
    decoding: dict


class Models(Schema):
    frozen_selection_sha256: str
    research_only: bool = True
    semantic_acceptance_gate: Literal["failed"] = "failed"
    models: list[ModelDescription]
