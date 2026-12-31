"""Notebook progress, CPU plots and estimates derived from recorded preflight measurements."""

from time import perf_counter

from .training_checkpoint import history, read_manifest


def progress_bar(total, initial):
    from tqdm.auto import tqdm

    return tqdm(total=total, initial=initial, unit="step", desc="QLoRA", dynamic_ncols=True)


def update_bar(bar, row):
    bar.set_postfix({"epoch": row["epoch"], "loss": f'{row["loss"]:.3f}',
                     "ema": f'{row["smoothed_loss"]:.3f}', "lr": f'{row["learning_rate"]:.2e}',
                     "grad": f'{row["gradient_norm"]:.2f}', "samples/s": f'{row["samples_per_second"]:.2f}',
                     "tokens/s": f'{row["tokens_per_second"]:.0f}',
                     "allocated GiB": f'{row["allocated_bytes"] / 2**30:.2f}',
                     "reserved GiB": f'{row["reserved_bytes"] / 2**30:.2f}'}, refresh=False)
    bar.update(1)


def memory(torch):
    return {"allocated_bytes": torch.cuda.memory_allocated(0), "reserved_bytes": torch.cuda.memory_reserved(0),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(0)}


def begin_timing(torch):
    torch.cuda.synchronize(0)
    torch.cuda.reset_peak_memory_stats(0)
    return perf_counter()


def estimate_from_preflight(directory, config, schedule, validation_count):
    preflight = read_manifest(directory)["identity"]
    if preflight["purpose"] != "preflight" or preflight["configuration"] != config:
        raise ValueError("ETA requires a preflight with the same training configuration.")
    events = history(directory)
    steps = sorted(events["train"].values(), key=lambda row: row["step"])
    expected = preflight["schedule"]["total_steps"]
    if len(steps) != expected or expected < 2 or len(events["validation"]) < 2:
        raise ValueError("Complete the measured development preflight before estimating the full duration.")
    steady = steps[1:]
    validation = [row for step, row in events["validation"].items() if step]
    train_seconds = sum(row["seconds"] for row in steady) / sum(row["samples"] for row in steady)
    val_seconds = sum(row["seconds"] for row in validation) / sum(row["samples"] for row in validation)
    checkpoints = {0, *range(config["validation_every_steps"], schedule.total_steps + 1,
                             config["validation_every_steps"]),
                   *range(schedule.steps_per_epoch, schedule.total_steps + 1, schedule.steps_per_epoch)}
    train_total = train_seconds * schedule.samples * schedule.epochs
    val_total = val_seconds * validation_count * len(checkpoints)
    return {"training_hours": train_total / 3600, "teacher_forced_validation_hours": val_total / 3600,
            "estimated_hours": (train_total + val_total) / 3600, "validation_passes": len(checkpoints),
            "measured_steps_after_warmup": len(steady), "sample_seconds": train_seconds,
            "scope": "Excludes model loading, checkpoint writes, preview generation and notebook overhead."}


def plots(directory, *, save=False):
    from matplotlib import pyplot as plt

    events = history(directory)
    train = sorted(events["train"].values(), key=lambda row: row["step"])
    validation = sorted(events["validation"].values(), key=lambda row: row["step"])
    if not train and not validation:
        raise ValueError("No measured training or validation logs are available yet.")
    figure, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    series = [
        ("Training loss", train, (("loss", "Step loss", 1), ("smoothed_loss", "EMA", 1))),
        ("Teacher-forced validation loss", validation, (("loss", "Validation", 1),)),
        ("Learning rate", train, (("learning_rate", "Effective LR", 1),)),
        ("Gradient norm before clipping", train, (("gradient_norm", "L2 norm", 1),)),
        ("Peak allocated and reserved VRAM (GiB)", train,
         (("peak_allocated_bytes", "Allocated", 2**30), ("peak_reserved_bytes", "Reserved", 2**30))),
        ("Training throughput (tokens/s)", train, (("tokens_per_second", "Non-padding tokens/s", 1),)),
    ]
    for axis, (title, rows, columns) in zip(axes.flat, series, strict=True):
        for key, label, divisor in columns:
            if rows:
                axis.plot([row["step"] for row in rows], [row[key] / divisor for row in rows],
                          label=label, marker="o" if rows is validation else None)
        axis.set(title=title, xlabel="Optimizer step")
        axis.grid(alpha=0.25)
        if rows and len(columns) > 1:
            axis.legend()
    if save:
        figure.savefig(directory / "training_curves.png", dpi=150)
    return figure
