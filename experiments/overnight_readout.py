"""Compare paired augmentation, recall losses and membrane decay on SHD.

Run with uv run -m experiments.overnight_readout. Use --queue to load trials
and settings from JSON. Repeat the command to resume.
"""
import argparse
import csv
import json
import math
import re
import statistics
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from shd_fsvae.data import SHD
from train import collate
from .readout_ablations import GLOBAL_CONFIG, PRESETS, ReadoutAblationAE
from .shd_augmentation import AugmentedSHDCollate, SHDAugmentation
from .shd_runner import run_epoch


DEFAULTS = dict(seeds=[42, 43, 44], split_seed=42, min_epochs=30,
                max_epochs=100, patience=10, batch_size=4, lr=0.001,
                steps=None, threads=4, grid=False, data_dir="~/data/shd/SHD")


@dataclass(frozen=True)
class Trial:
    name: str
    window: int
    augmentation: str = "none"
    positive_weight: float = 4.0
    voltage_weight: float = 0.5
    fn_weight: float = 1.0
    hidden_beta: float = 0.8
    latent_beta: float = 0.8
    output_beta: float = 0.2
    learn_beta: bool = False

    def config(self):
        config = {**GLOBAL_CONFIG, **PRESETS["combined"], "initialization_window": 8}
        config.update({k: v for k, v in asdict(self).items() if k not in ("name", "augmentation")})
        return config


def trials(grid):
    yield Trial("1ms-control", 1)
    yield Trial("1ms-shift", 1, "shift")
    yield Trial("1ms-stretch-shift", 1, "stretch-shift")
    yield Trial("8ms-control", 8)
    yield Trial("8ms-stretch-shift", 8, "stretch-shift")

    # Share the 1 ms control. By default change a single loss term per run.
    defaults = (4, 0.5, 1)
    for weights in product((4, 6, 8, 12), (0.5, 0.25, 1), (1, 1.25, 1.5, 2)):
        changes = sum(a != b for a, b in zip(weights, defaults))
        if changes == 1 or (grid and changes > 1):
            pos, voltage, fn = weights
            yield Trial(f"1ms-pos{pos}-v{voltage}-fn{fn}", 1, positive_weight=pos,
                        voltage_weight=voltage, fn_weight=fn)

    # Membrane carry has no effect on a single-frame sequence.
    yield Trial("8ms-learn-beta", 8, learn_beta=True)
    yield Trial("8ms-fast-hidden", 8, hidden_beta=0.2)
    yield Trial("8ms-fast-latent", 8, latent_beta=0.2)
    yield Trial("8ms-zero-output-beta", 8, output_beta=0.0)


def read_queue(path):
    config = json.loads(path.expanduser().read_text())
    if not isinstance(config, dict):
        raise ValueError("Queue JSON must contain an object")
    unknown = config.keys() - (DEFAULTS.keys() | {"trials"})
    if unknown:
        raise ValueError(f"Unknown queue settings: {', '.join(sorted(unknown))}")
    entries = config.pop("trials", None)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Queue JSON requires a nonempty trials list")

    trial_list = []
    names = set()
    for index, entry in enumerate(entries, 1):
        try:
            if not isinstance(entry, dict):
                raise ValueError("Expected a trial object")
            trial = Trial(**entry)
            if not isinstance(trial.name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", trial.name):
                raise ValueError("Use a name containing letters, digits, dots, underscores or hyphens")
            if trial.name.casefold() in names:
                raise ValueError(f"Duplicate trial name {trial.name}")
            if type(trial.window) is not int or (trial.window != -1 and trial.window < 1):
                raise ValueError("Window must be a positive integer or -1 for full recordings")
            if trial.augmentation not in ("none", "shift", "stretch-shift"):
                raise ValueError("Augmentation must be none, shift or stretch-shift")
            if type(trial.learn_beta) is not bool:
                raise ValueError("learn_beta must be true or false")
            for setting in ("positive_weight", "voltage_weight", "fn_weight",
                            "hidden_beta", "latent_beta", "output_beta"):
                value = getattr(trial, setting)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{setting} must be a finite nonnegative number")
                if setting.endswith("_beta") and value > 1:
                    raise ValueError(f"{setting} must be between 0 and 1")
        except (TypeError, ValueError) as error:
            raise ValueError(f"Trial {index}: {error}") from error
        names.add(trial.name.casefold())
        trial_list.append(trial)
    return config, trial_list


def validate_settings(settings):
    for key in ("min_epochs", "max_epochs", "patience", "batch_size", "threads"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings["min_epochs"] > settings["max_epochs"]:
        raise ValueError("min_epochs must be at most max_epochs")
    steps = settings["steps"]
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError("steps must be null or a positive integer")
    seeds = settings["seeds"]
    torch_seed_range = range(-(2**63), 2**64)
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed not in torch_seed_range for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be a nonempty list of distinct PyTorch seed integers")
    if type(settings["split_seed"]) is not int or settings["split_seed"] not in torch_seed_range:
        raise ValueError("split_seed must be a PyTorch seed integer")
    lr = settings["lr"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a positive finite number")
    if type(settings["grid"]) is not bool:
        raise ValueError("grid must be true or false")
    if not isinstance(settings["data_dir"], str) or not settings["data_dir"].strip():
        raise ValueError("data_dir must be a nonempty path string")


def save(path, value):
    temporary = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(value, temporary)
    elif path.suffix == ".csv":
        with temporary.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=value[0])
            writer.writeheader()
            writer.writerows(value)
    else:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def train(args, trial, seed, folder, datasets, deadline):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training, validation, testing = datasets
    shuffle = torch.Generator().manual_seed(seed)
    transform = collate
    augmentation = None
    if trial.augmentation != "none":
        stretch = 0.05 if trial.augmentation == "stretch-shift" else 0
        augmentation = SHDAugmentation(0.5, stretch, 0, 10)
        transform = AugmentedSHDCollate(augmentation, seed)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                        generator=shuffle, collate_fn=transform)
    val = DataLoader(validation, batch_size=args.batch_size, collate_fn=collate)
    test = DataLoader(testing, batch_size=args.batch_size, collate_fn=collate)
    config = trial.config()
    model = ReadoutAblationAE(**config).to(device)
    optimizer = torch.optim.Adam(model.optimizer_groups(args.lr), lr=args.lr)
    options = dict(device=device, bin_ms=1.0, quantized=False)
    latest = folder / "latest.pt"
    best_path = folder / "best_f1.pt"
    history = []
    best_epoch = 0
    best_f1 = -1
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        shuffle.set_state(state["shuffle"])
        if augmentation:
            transform.generator.set_state(state["augmentation_rng"])
        history = state["history"]
        best_epoch, best_f1 = state["best_epoch"], state["best_f1"]
        del state
        print(f"Resuming after epoch {len(history)}", flush=True)

    while len(history) < args.max_epochs:
        if len(history) >= args.min_epochs and len(history) - best_epoch >= args.patience:
            break
        if time.monotonic() >= deadline:
            return None
        epoch = len(history) + 1
        start = time.monotonic()
        training_metrics, _ = run_epoch(model, loader, title=f"Train {epoch}/{args.max_epochs}",
                                        optimizer=optimizer, **options)
        metrics, _ = run_epoch(model, val, title=f"Validation {epoch}", **options)
        betas = {f"beta_{key}": cell.beta.item() for key, cell in
                 zip(("encoder", "latent", "decoder", "output"), model.decay_cells())}
        history.append(dict(epoch=epoch, seconds=time.monotonic() - start, **betas,
                            **{f"train_{k}": v for k, v in training_metrics.items()},
                            **{f"validation_{k}": v for k, v in metrics.items()}))
        if metrics["f1"] > best_f1:
            best_epoch, best_f1 = epoch, metrics["f1"]
            save(best_path, dict(model_name=trial.name, model=model.state_dict(), config=config,
                                 seed=seed, split_seed=args.split_seed, epoch=epoch, bin_ms=1.0,
                                 steps=args.steps, spiking_readout=True, quantized=False,
                                 threshold=0.5, selection_metric="f1", validation_metrics=metrics,
                                 recon_loss=model.recon_loss_name,
                                 augmentation=asdict(augmentation) if augmentation else None))
        save(latest, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                          shuffle=shuffle.get_state(), history=history, best_epoch=best_epoch,
                          best_f1=best_f1, augmentation_rng=transform.generator.get_state()
                          if augmentation else None))
        save(folder / "metrics.csv", history)
        print(f"Epoch {epoch} validation F1 {metrics['f1']:.2%}, best {best_f1:.2%} "
              f"at epoch {best_epoch}, {history[-1]['seconds']:.1f}s", flush=True)

    checkpoint = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    result, _ = run_epoch(model, test, title=f"Test (epoch {best_epoch})",
                          raster_path=folder / "test_f1.png", **options)
    row = dict(**asdict(trial), seed=seed, epochs=len(history), best_epoch=best_epoch,
               validation_f1=best_f1, test_f1=result["f1"], test_precision=result["precision"],
               test_recall=result["recall"])
    save(folder / "result.json", row)
    latest.unlink(missing_ok=True)
    return row


def report(out, rows):
    import matplotlib.pyplot as plt

    save(out / "summary.csv", rows)
    groups = {}
    for row in rows:
        groups.setdefault(row["name"], []).append(row)
    averages = []
    for name, group in groups.items():
        stats = dict(name=name, seeds=len(group))
        for key in ("validation_f1", "test_f1", "test_precision", "test_recall"):
            values = [row[key] for row in group]
            stats[key] = statistics.mean(values)
            stats[key + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        averages.append(stats)
    averages.sort(key=lambda row: row["validation_f1"], reverse=True)
    save(out / "ranking.csv", averages)
    fig, ax = plt.subplots(figsize=(10, max(3, 1.5 + len(averages) * .36)), layout="constrained")
    labels = [f"{r['name']}  (n={r['seeds']})" for r in averages]
    bars = ax.barh(labels, [100*r["validation_f1"] for r in averages],
                   xerr=[100*(r["validation_f1_sd"] or 0) for r in averages], color="#19786a")
    ax.bar_label(bars, fmt="%.2f", padding=4)
    ax.invert_yaxis()
    ax.set(xlim=(0, 110), xlabel="Validation F1 (%)", title="SHD reconstruction · mean ± sample SD across seeds")
    fig.savefig(out / "ranking.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--queue", type=Path, default=None,
                        help="JSON file with run settings and an ordered list of trials")
    parser.add_argument("--out", type=Path, default=Path("output_models/overnight-readout"))
    parser.add_argument("--data-dir")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--min-epochs", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--hours", type=float, default=None,
                        help="Pause at an epoch boundary after this many hours")
    parser.add_argument("--grid", action="store_true", help="Include all interactions between loss weights")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="Print the queue without training")
    args = parser.parse_args()
    if args.queue and getattr(args, "grid", False):
        parser.error("Use --grid with the built-in queue only")
    if args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0):
        parser.error("--hours must be a positive finite number")
    try:
        config, trial_list = read_queue(args.queue) if args.queue else ({}, None)
        overrides = {key: value for key, value in vars(args).items() if key in DEFAULTS}
        settings = DEFAULTS | config | overrides
        validate_settings(settings)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    vars(args).update(settings)
    if trial_list is None:
        trial_list = list(trials(args.grid))
    queue = [(trial, seed) for seed in args.seeds for trial in trial_list]
    print(f"{len(queue)} runs, {args.min_epochs}–{args.max_epochs} epochs each", flush=True)
    if args.dry_run:
        for trial, seed in queue:
            print(seed, trial.name)
        return

    deadline = time.monotonic() + args.hours * 3600 if args.hours else float("inf")
    torch.set_num_threads(args.threads)
    data_dir = Path(args.data_dir).expanduser().resolve()
    data = SHD(data_dir / "shd_train.h5", steps=args.steps)
    test = SHD(data_dir / "shd_test.h5", steps=args.steps)
    n_val = max(1, len(data) // 10)
    train_set, val_set = random_split(data, [len(data) - n_val, n_val],
                                      generator=torch.Generator().manual_seed(args.split_seed))
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    settings.update(data_dir=str(data_dir), trials=[asdict(trial) for trial in trial_list])
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            parser.error("Settings differ from the saved queue. Use a new --out or restore the original settings.")
    elif any(out.iterdir()):
        parser.error("Use a fresh --out directory for a new queue")
    else:
        save(manifest, settings)

    rows = []
    for index, (trial, seed) in enumerate(queue, 1):
        folder = out / f"seed-{seed}" / trial.name
        result_path = folder / "result.json"
        if result_path.exists():
            rows.append(json.loads(result_path.read_text()))
            continue
        print(f"[{index}/{len(queue)}] {trial.name}, seed {seed}", flush=True)
        folder.mkdir(parents=True, exist_ok=True)
        result = train(args, trial, seed, folder, (train_set, val_set, test), deadline)
        if result is None:
            print("Time budget reached. Repeat the command to resume.")
            break
        rows.append(result)
        report(out, rows)
    else:
        if rows:
            report(out, rows)
        print(f"All runs complete. Results in {out}")


if __name__ == "__main__":
    main()
