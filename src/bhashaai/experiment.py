"""Persist results and run local experiments from PowerShell or a notebook."""

import argparse
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from .config import GenerationSettings, Precision, load_generation_settings, load_model_settings
from .indictrans2 import MODEL_ID as INDIC_MODEL_ID, open_indictrans2
from .inference import QWEN_MODEL_ID, GenerationResult, InferenceBackend, open_qwen
from .prompts import InferenceRequest, Mode, PromptVariant


def append_result(path: str | Path, result: GenerationResult) -> None:
    record = asdict(result)
    if record["metrics"]["peak_reserved_vram_gib"] is None:
        del record["metrics"]["peak_reserved_vram_gib"]
    append_jsonl(Path(path), [{"schema_version": 1, **record}])


def append_jsonl(path: Path, rows: list[dict]) -> None:
    """Flush complete records, rolling back if an interrupted write returns control."""
    data = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        offset = handle.tell()
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.truncate(offset)
            raise


def run_experiment(
    backend: InferenceBackend,
    request: InferenceRequest,
    settings: GenerationSettings,
    output_path: str | Path,
) -> GenerationResult:
    result = backend.generate(request, settings)
    append_result(output_path, result)
    return result


def select_backend(model_id: str):
    if model_id == QWEN_MODEL_ID:
        return open_qwen
    if model_id == INDIC_MODEL_ID:
        return open_indictrans2
    raise ValueError(f"Unsupported model: {model_id}")


@contextmanager
def _gpu_process_lock():
    # All managed GPU runs in this checkout share the same lock across venvs.
    path = Path(__file__).resolve().parents[2] / ".cache" / "gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another BhashaAI process holds the GPU lock.") from exc
        yield


def _sources(args: argparse.Namespace) -> list[str]:
    if args.diagnostics is not None:
        fixtures = json.loads(args.diagnostics.read_text(encoding="utf-8-sig"))
        return [fixture["source"] for fixture in fixtures]
    if args.text_file is not None:
        return [args.text_file.read_text(encoding="utf-8-sig")]
    return [args.text]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="English source text")
    source.add_argument("--text-file", type=Path, help="UTF-8 source file")
    source.add_argument("--diagnostics", type=Path, help="JSON array of diagnostic fixtures")
    parser.add_argument("--mode", choices=[mode.value for mode in Mode], default=Mode.TRANSLATE.value)
    parser.add_argument("--variant", choices=[variant.value for variant in PromptVariant],
                        default=PromptVariant.ZERO_SHOT.value)
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--generation-config", type=Path, default=Path("configs/generation.yaml"))
    parser.add_argument("--precision", choices=[precision.value for precision in Precision])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--greedy", action="store_true", help="Disable sampling")
    parser.add_argument("--output", type=Path, default=Path("runs/phase1.jsonl"))
    args = parser.parse_args(argv)

    try:
        requests = [InferenceRequest(text, args.mode, args.variant) for text in _sources(args)]
        model_settings = load_model_settings(args.model_config)
        if args.precision is not None:
            model_settings = replace(model_settings, precision=Precision(args.precision))
        limits, generation = load_generation_settings(args.generation_config)
        overrides = {name: getattr(args, name) for name in ("seed", "max_new_tokens")
                     if getattr(args, name) is not None}
        if args.greedy:
            overrides["do_sample"] = False
        generation = replace(generation, **overrides)
        backend_factory = select_backend(model_settings.model_id)
        with _gpu_process_lock(), backend_factory(model_settings, limits) as backend:
            for request in requests:
                result = run_experiment(backend, request, generation, args.output)
                print(result.response)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"BhashaAI: {exc}", file=sys.stderr)
        return 1

    print(f"Appended result to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
