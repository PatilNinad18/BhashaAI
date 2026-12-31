"""Render measured outputs side by side from current or notebook JSONL files."""

import argparse
import html
import json
import sys
from collections import defaultdict
from pathlib import Path

from .indictrans2 import MODEL_ID as INDIC_MODEL_ID


def read_results(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                rows.append(_normalize(json.loads(line)))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid result ({exc})") from exc
    return rows


def _normalize(row: dict) -> dict:
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    if row.get("schema_version") == 1:
        request, model, metrics = row["request"], row["model"], row["metrics"]
        scope = "generate"
    elif "schema_version" not in row and row.get("model_id") == INDIC_MODEL_ID:
        request = {"source": row["source_en"], "mode": "translate", "variant": "zero-shot"}
        model = row
        metrics = {**row, "finish_reason": "unknown"}
        row = {
            "response": row["translation_hi"],
            "decoding": {key: row[key] for key in ("num_beams", "max_new_tokens")},
        }
        scope = "notebook pipeline"
    else:
        raise ValueError("unsupported result schema")
    result = {
        **{key: request[key] for key in ("source", "mode", "variant")},
        **{key: model[key] for key in ("model_id", "revision", "precision")},
        **{key: metrics[key] for key in (
            "latency_seconds", "input_tokens", "output_tokens", "peak_vram_gib",
            "finish_reason", "reached_token_limit",
        )},
        "response": row["response"],
        "decoding": row.get("decoding", {}),
        "prompt_version": row.get("prompt_version"),
        "seed": row.get("seed"),
        "scope": scope,
    }
    if not all(isinstance(result[key], str) for key in ("source", "mode", "response", "model_id")):
        raise ValueError("source, mode, response and model ID must be strings")
    return result


def _cell(value: object) -> str:
    return html.escape(str(value), quote=False).replace("|", "&#124;").replace("\r\n", "<br>").replace(
        "\r", "<br>"
    ).replace("\n", "<br>")


def render_report(rows: list[dict], fixtures: list[dict]) -> str:
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["mode"], row["source"]].append(row)
    fixture_ids = {fixture["source"]: fixture["id"] for fixture in fixtures}
    shared, other = [], []
    for key, entries in by_source.items():
        group = shared if len({entry["model_id"] for entry in entries}) > 1 else other
        group.append((key, entries))
    lines = [
        "# BhashaAI diagnostic comparison", "",
        f"{len(rows)} measured rows, {len(shared)} exact source and mode matches across models.", "",
        "Use the English source for human review. Hindi outputs are model predictions. "
        "Notebook pipeline latency includes preprocessing and postprocessing. "
        "Generate latency measures only the model call. Token counts use each model's tokenizer.",
        "",
    ]
    for title, groups in (("Matched outputs", shared), ("Outputs with one model", other)):
        lines.extend((f"## {title}", ""))
        if not groups:
            lines.extend(("No matching records in this group.", ""))
        for (mode, source), entries in groups:
            label = fixture_ids.get(source, "Unlisted source")
            lines.extend((
                f"### {_cell(label)} · {_cell(mode)}", "", _cell(source), "",
                "| Model and revision | Precision | Variant | Prompt version / seed | Decode settings | Hindi output | Input / output tokens | Latency (s) | Timing scope | Peak VRAM (GiB) | Finish / full budget |",
                "| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | --- |",
            ))
            for entry in entries:
                values = (
                    f"{entry['model_id']} @ {entry['revision']}", entry["precision"], entry["variant"],
                    f"{entry['prompt_version'] or '—'} / {entry['seed'] if entry['seed'] is not None else '—'}",
                    json.dumps(entry["decoding"], sort_keys=True), entry["response"],
                    f"{entry['input_tokens']} / {entry['output_tokens']}", entry["latency_seconds"],
                    entry["scope"], entry["peak_vram_gib"],
                    f"{entry['finish_reason']} / {entry['reached_token_limit']}",
                )
                lines.append("| " + " | ".join(_cell(value) for value in values) + " |")
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--fixtures", type=Path, default=Path("diagnostics/translation_fixtures.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() in {path.resolve() for path in [*args.results, args.fixtures]}:
            raise ValueError("Choose a report path distinct from the input files.")
        fixtures = json.loads(args.fixtures.read_text(encoding="utf-8-sig"))
        rows = [row for path in args.results for row in read_results(path)]
        report = render_report(rows, fixtures)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"BhashaAI: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
