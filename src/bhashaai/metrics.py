"""Definitions for comparable single-request inference measurements."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class GenerationMetrics:
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    tokens_per_second: float
    peak_vram_gib: float
    reached_token_limit: bool
    finish_reason: Literal["eos", "token_limit", "other"]
    peak_reserved_vram_gib: float | None = None

    @classmethod
    def from_token_ids(
        cls,
        *,
        input_tokens: int,
        output_ids: Sequence[int],
        eos_ids: Collection[int],
        max_new_tokens: int,
        elapsed_seconds: float,
        peak_allocated_bytes: int,
        peak_reserved_bytes: int | None = None,
    ) -> "GenerationMetrics":
        output_tokens = len(output_ids)
        at_limit = output_tokens >= max_new_tokens
        if output_ids and output_ids[-1] in eos_ids:
            finish_reason = "eos"
        elif at_limit:
            finish_reason = "token_limit"
        else:
            finish_reason = "other"
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_seconds=elapsed_seconds,
            tokens_per_second=output_tokens / elapsed_seconds,
            peak_vram_gib=peak_allocated_bytes / 1024**3,
            reached_token_limit=at_limit,
            finish_reason=finish_reason,
            peak_reserved_vram_gib=None if peak_reserved_bytes is None else peak_reserved_bytes / 1024**3,
        )

