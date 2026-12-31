"""Later-use, explicit final-evaluation gate. Development notebooks never import this module."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from .baseline import Case, CONFIG, file_sha256
from .config import _read_mapping, load_model_settings, research_path
from .dataset_review import read_in22, read_objects
from .prepare_data import REVISION

MODEL_CACHE = load_model_settings(Path(__file__).resolve().parents[2] / "configs/model.yaml").snapshot_path.parents[3]
IN22_ARCHIVE = (MODEL_CACHE / "datasets/datasets--ai4bharat--BPCC/snapshots" / REVISION
                / "additional/IN22_testset.zip")
IN22_SHA256 = "7b44c37d13028986a4a49889a0e9848732bcab8153edb6eb2daf59fa7a6c6e06"
HELDOUT_SHA256 = "d8fc38ada34484a8fc674f906ed502e684f4346dcf6cc49b04763c4420dcfe6f"
EXPECTED = {"IN22-Gen": 1024, "IN22-Conv": 1503}


def _verified_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Locked artifact SHA-256 differs for {path.name}.")
    return json.loads(raw)


def load_comparison(record):
    return _verified_json(research_path(record["file"]), record["sha256"])


def authorize(plan_path, *, confirm=False):
    if not confirm:
        raise ValueError("Final inputs require explicit confirmation after model selection closes.")
    plan = json.loads(plan_path.read_bytes())
    if (plan.get("schema_version") != 1 or plan.get("purpose") != "final_evaluation_only"
            or plan.get("model_selection_closed") is not True):
        raise ValueError("Provide a frozen final-evaluation plan with model selection closed.")
    selection = plan["frozen_selection"]
    selected = _verified_json(Path(selection["file"]), selection["sha256"])
    if selected.get("status") != "model_selection_frozen" or not selected.get("systems"):
        raise ValueError("The locked selection must identify the final systems.")
    for system in selected["systems"]:
        adapter = system["adapter_sha256"]
        if (not system["model_id"] or not re.fullmatch(r"[a-f0-9]{40}", system["revision"])
                or not system["decoding"] or not system["prompt_version"]
                or (adapter is not None and not re.fullmatch(r"[a-f0-9]{64}", adapter))):
            raise ValueError("Each final system requires a revision, prompt, decoding and applicable adapter digest.")
    development = selected["development_comparison"]
    comparison = load_comparison(development)
    if (comparison.get("scope") != "development_validation_matched_translate"
            or comparison.get("complete") is not True or comparison.get("matched") != 180):
        raise ValueError("The locked selection must reference a completed development comparison.")
    return selection["sha256"]


def load_final_cases(plan_path, *, confirm=False):
    """Return cases for a later evaluator. Keep them outside the development pipeline."""
    selection_sha = authorize(plan_path, confirm=confirm)
    development = Path(_read_mapping(CONFIG)["dataset"]["directory"])
    custody = development.parent / "heldout" / development.name
    manifest = json.loads((custody / "manifest.json").read_bytes())
    if (manifest.get("evaluation_only") is not True or manifest.get("model_selection_eligible") is not False
            or manifest["output_sha256"]["test.jsonl"] != HELDOUT_SHA256):
        raise ValueError("Unexpected held-out custody manifest.")
    raw = (custody / "test.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != HELDOUT_SHA256 or file_sha256(IN22_ARCHIVE) != IN22_SHA256:
        raise ValueError("Held-out or IN22 inputs differ from the pinned evaluation-only artifacts.")
    custom = read_objects(raw, "Protected held-out")
    if (Counter(row["mode"] for row in custom) != {"translate": 30, "simplify": 30, "explain": 30}
            or len({row["id"] for row in custom}) != len(custom)
            or any(row["review_status"] != "human_reviewed" for row in custom)):
        raise ValueError("Unexpected protected held-out coverage.")
    groups = {"heldout": tuple(Case(**{key: row[key] for key in Case.__dataclass_fields__}) for row in custom)}
    for evidence, rows in read_in22(IN22_ARCHIVE, REVISION):
        name = evidence["dataset_id"].rsplit("/", 1)[1]
        if name in groups or len(rows) != EXPECTED.get(name):
            raise ValueError("Unexpected IN22 benchmark coverage.")
        groups[name] = tuple(Case(f"{name}-{i:04d}", "translate", name, f"{name}-{i:04d}",
                                  row["source_en"], row["target_hi"]) for i, row in enumerate(rows, 1))
    if set(groups) != {"heldout", *EXPECTED}:
        raise ValueError("Both reserved IN22 sets must be present.")
    return groups, {"scope": "final_evaluation_only", "frozen_selection_sha256": selection_sha,
                    "heldout_sha256": HELDOUT_SHA256, "in22_archive_sha256": IN22_SHA256}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--confirm-model-selection-closed", action="store_true")
    args = parser.parse_args(argv)
    groups, identity = load_final_cases(args.plan, confirm=args.confirm_model_selection_closed)
    print(json.dumps({**identity, "counts": {name: len(rows) for name, rows in groups.items()}}, indent=2))


if __name__ == "__main__":
    main()
