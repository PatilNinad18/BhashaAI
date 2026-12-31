"""Immutable run identities, verified step checkpoints and append-only progress recovery."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .baseline import file_sha256, object_sha256, write_json
from .dataset_review import read_objects
from .experiment import append_jsonl


def run_path(settings, name, purpose):
    prefix = {"preflight": "phase4-preflight-", "research": "phase4-qlora-"}[purpose]
    if not isinstance(name, str) or not re.fullmatch(re.escape(prefix) + r"[a-z0-9][a-z0-9-]{0,38}", name):
        raise ValueError(f"Use a versioned run name beginning with {prefix}.")
    root = Path(settings["checkpoint_root"]).resolve()
    output = root / name
    if output.resolve() != output:
        raise ValueError("A Phase 4 run directory may not redirect to another path.")
    return output


def bind_run(directory, identity, runtime, *, resume):
    pinned = {"identity": identity, "runtime": runtime}
    manifest = {**pinned, "run_sha256": object_sha256(pinned)}
    destination = directory / "manifest.json"
    if resume:
        if read_manifest(directory) != manifest:
            raise ValueError("Resume configuration, dataset, code, model or runtime differs from the locked run.")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        write_json(destination, manifest)
    return manifest


def read_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["run_sha256"] != object_sha256({key: manifest[key] for key in ("identity", "runtime")}):
        raise ValueError("The training run manifest fingerprint is invalid.")
    return manifest


def checkpoints(directory):
    folder = directory / "checkpoints"
    return sorted(path for path in folder.glob("step-*") if path.is_dir() and re.fullmatch(r"step-\d{6}", path.name))


def _artifact_hashes(directory):
    files = {}
    for file in sorted(directory.rglob("*")):
        if file.is_symlink():
            raise ValueError("Checkpoint artifacts may not redirect to another path.")
        if file.is_file() and file != directory / "metadata.json":
            files[file.relative_to(directory).as_posix()] = file_sha256(file)
    return files


def write_checkpoint(directory, identity, cursor, state, save_adapter):
    import torch

    parent = directory / "checkpoints"
    parent.mkdir(exist_ok=True)
    destination = parent / f"step-{cursor['step']:06d}"
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists at step {cursor['step']}.")
    with TemporaryDirectory(dir=parent, prefix=".staging-") as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        save_adapter(stage / "adapter")
        with (stage / "trainer.pt").open("xb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        files = _artifact_hashes(stage)
        if not {"adapter/adapter_config.json", "adapter/adapter_model.safetensors", "trainer.pt"} <= files.keys():
            raise ValueError("The checkpoint is missing adapter or training state artifacts.")
        write_json(stage / "metadata.json", {"schema_version": 1, "run_sha256": identity, "cursor": cursor,
                                             "sha256": files})
        stage.rename(destination)
    return destination


def verify_checkpoint(path, identity):
    meta = json.loads((path / "metadata.json").read_bytes())
    if (meta["schema_version"] != 1 or meta["run_sha256"] != identity
            or path.name != f"step-{meta['cursor']['step']:06d}" or meta["sha256"] != _artifact_hashes(path)):
        raise ValueError(f"Checkpoint hashes, step, or run identity differ in {path.name}.")
    return meta


def load_checkpoint(path, identity):
    import torch

    metadata = verify_checkpoint(path, identity)
    state = torch.load(path / "trainer.pt", weights_only=True, map_location="cpu")
    if state["cursor"] != metadata["cursor"]:
        raise ValueError("Binary trainer state does not match checkpoint metadata.")
    return state


def repair_log_tail(directory):
    """Preserve an incomplete final write from a hard interruption before appending."""
    path = directory / "events.jsonl"
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    offset = data.rfind(b"\n") + 1
    tail = data[offset:]
    fragment = directory / f"events-partial-{hashlib.sha256(tail).hexdigest()}.bin"
    if not fragment.exists():
        with fragment.open("xb") as stream:
            stream.write(tail)
            stream.flush()
            os.fsync(stream.fileno())
    elif fragment.read_bytes() != tail:
        raise ValueError("Stored partial training log does not match its content hash.")
    with path.open("r+b") as stream:
        if stream.read() != data:
            raise RuntimeError("Training log changed while preparing resume.")
        stream.truncate(offset)


def log(directory, event, **fields):
    append_jsonl(directory / "events.jsonl", [{"event": event, **fields}])


def history(directory):
    path = directory / "events.jsonl"
    if not path.exists():
        return {"train": {}, "validation": {}, "preview": {}}
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        data = data[:data.rfind(b"\n") + 1]
    effective = {"train": {}, "validation": {}, "preview": {}}
    for row in read_objects(data, "Phase 4 training events"):
        event = row["event"]
        if event == "resume":
            for group in effective.values():
                for step in tuple(group):
                    if step > row["step"]:
                        del group[step]
        elif event in effective:
            effective[event][row["step"]] = row
    return effective


def export_adapter(directory, expected_steps):
    manifest = read_manifest(directory)
    all_checkpoints = checkpoints(directory)
    if not all_checkpoints:
        raise ValueError("Train and save a checkpoint before adapter export.")
    latest = verify_checkpoint(all_checkpoints[-1], manifest["run_sha256"])
    if latest["cursor"]["step"] != expected_steps or latest["cursor"]["best_step"] is None:
        raise ValueError("Final adapter export requires the complete schedule and a validated best checkpoint.")
    root = directory / "final-adapter"
    if root.exists():
        raise FileExistsError("The final adapter was already exported.")
    best = all_checkpoints[-1].parent / f"step-{latest['cursor']['best_step']:06d}"
    pinned_best = verify_checkpoint(best, manifest["run_sha256"])
    if pinned_best["cursor"]["best_validation_loss"] != latest["cursor"]["best_validation_loss"]:
        raise ValueError("Best checkpoint does not agree with the final validation record.")
    with TemporaryDirectory(dir=directory, prefix=".staging-adapter-") as temp:
        output = Path(temp) / "adapter"
        shutil.copytree(best / "adapter", output)
        hashes = {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()}
        if hashes != {name.removeprefix("adapter/"): digest for name, digest in pinned_best["sha256"].items()
                      if name.startswith("adapter/")}:
            raise ValueError("Best adapter files changed during export.")
        write_json(output / "manifest.json", {
            "status": "adapter_exported", "run_sha256": manifest["run_sha256"],
            "purpose": manifest["identity"]["purpose"], "selection_criterion": "minimum assistant-token-weighted validation loss",
            "selected_step": latest["cursor"]["best_step"], "validation_loss": latest["cursor"]["best_validation_loss"],
            "completed_steps": expected_steps, "dataset": manifest["identity"]["dataset"],
            "model": manifest["identity"]["model"], "configuration": manifest["identity"]["configuration"],
            "sha256": hashes})
        output.rename(root)
    return root
