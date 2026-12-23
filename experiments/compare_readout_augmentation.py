"""Run the eight combinations of SHD augmentation on the 1 ms combined readout.

Run from the repository root:
    uv run -m experiments.compare_readout_augmentation

Every variant starts from the same initialization and uses the same splits.
Training stops after five epochs without higher validation F1 by default.
The summary compares the validation-F1-selected checkpoints on original SHD.
"""

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

from .readout_ablations import run_ablation
from .shd_augmentation import SHDAugmentation


BASELINE = "baseline"
VARIANTS = {
    BASELINE: (),
    "stretch": ("time_stretch",),
    "jitter": ("time_jitter",),
    "shift": ("channel_shift",),
    "stretch-jitter": ("time_stretch", "time_jitter"),
    "stretch-shift": ("time_stretch", "channel_shift"),
    "jitter-shift": ("time_jitter", "channel_shift"),
    "all": ("time_stretch", "time_jitter", "channel_shift"),
}


def variant_settings(name, defaults):
    disabled = {field: 0 for field in VARIANTS["all"] if field not in VARIANTS[name]}
    if name == BASELINE:
        disabled["probability"] = 0
    return replace(defaults, **disabled)


def read_results(folder):
    with (folder / "metrics.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    validation = [row for row in rows if row["split"] == "validation"]
    test = next(row for row in rows if row["split"] == "test_f1")
    selected = next(row for row in validation if row["epoch"] == test["epoch"])
    return dict(
        epochs_trained=len(validation),
        selected_epoch=int(test["epoch"]),
        validation_f1=float(selected["f1"]),
        **{f"test_{metric}": float(test[metric]) for metric in ("f1", "precision", "recall")},
    )


def plot_comparison(rows, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = [row["variant"].replace("-", " + ") for row in rows]
    labels[0] = "unaugmented"
    figure, axes = plt.subplots(1, 2, figsize=(10, max(3.5, len(rows) * .48 + 1.6)),
                               sharey=True, layout="constrained")
    for axis, key, title in zip(axes, ("validation_f1", "test_f1"),
                                ("Selected validation F1", "Held-out test F1")):
        scores = [row[key] for row in rows]
        bars = axis.barh(labels, scores, color=["#536476"] + ["#207c69"] * (len(rows) - 1))
        axis.axvline(scores[0], color="#536476", linestyle="--", linewidth=1)
        axis.bar_label(bars, labels=[f"{score:.2%}" for score in scores], padding=4)
        axis.set(title=title, xlabel="Exact-bin spike F1", xlim=(0, 1.12),
                 xticks=[0, .25, .5, .75, 1])
        axis.xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].invert_yaxis()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = SHDAugmentation()
    parser.add_argument("--out", type=Path, default=Path("output_models/readout-augmentation-ablation"))
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        help="Run only the chosen variants, plus the baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, help="Optional recording length in 1 ms bins")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, help="Optional epoch cap shared by every variant")
    parser.add_argument("--aug-probability", type=float, default=defaults.probability)
    parser.add_argument("--aug-time-stretch", type=float, default=defaults.time_stretch)
    parser.add_argument("--aug-time-jitter", type=int, default=defaults.time_jitter)
    parser.add_argument("--aug-channel-shift", type=int, default=defaults.channel_shift)
    args = parser.parse_args()
    if min(args.batch_size, args.patience) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Batch size, patience, and learning rate must be positive")
    if any(value is not None and value < 1 for value in (args.steps, args.max_epochs)):
        parser.error("Recording length and epoch cap must be positive when specified")
    try:
        defaults = SHDAugmentation(args.aug_probability, args.aug_time_stretch,
                                   args.aug_time_jitter, args.aug_channel_shift)
    except ValueError as error:
        parser.error(str(error))
    selected = set(args.variants) if args.variants else set(VARIANTS)
    settings = {name: variant_settings(name, defaults)
                for name in VARIANTS if name == BASELINE or name in selected}

    data_dir = args.data_dir.expanduser().resolve()
    for name in ("shd_train.h5", "shd_test.h5"):
        if not (data_dir / name).is_file():
            parser.error(f"Missing dataset file {data_dir / name}")
    out = args.out.expanduser()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output directory already exists: {out}. Choose a new --out directory.")
    config = dict(vars(args), data_dir=data_dir, bin_ms=1.0,
                  variants={name: asdict(options) for name, options in settings.items()})
    (out / "run.json").write_text(json.dumps(config, indent=2, default=str) + "\n")

    common = ["--data-dir", str(data_dir), "--seed", str(args.seed), "--f1-patience", str(args.patience),
              "--batch-size", str(args.batch_size), "--lr", str(args.lr)]
    for option, value in (("--epochs", args.max_epochs), ("--steps", args.steps)):
        if value is not None:
            common.extend((option, str(value)))

    rows = []
    fields = ["variant", "probability", "time_stretch", "time_jitter", "channel_shift",
              "epochs_trained", "selected_epoch", "validation_f1", "test_f1", "test_precision",
              "test_recall", "validation_delta_pp", "test_delta_pp"]
    with (out / "summary.csv").open("x", newline="") as file:
        summary = csv.DictWriter(file, fields)
        summary.writeheader()
        for name, options in settings.items():
            variant_dir = out / name
            variant_args = []
            if name != BASELINE:
                for key, value in asdict(options).items():
                    variant_args.extend((f"--aug-{key.replace('_', '-')}", str(value)))
            print(f"\nTraining augmentation variant: {name}", flush=True)
            run_ablation("combined", augment=name != BASELINE,
                         argv=[*common, "--out", str(variant_dir), *variant_args])
            row = dict(variant=name, **asdict(options), **read_results(variant_dir))
            baseline = rows[0] if rows else row
            row.update(validation_delta_pp=100 * (row["validation_f1"] - baseline["validation_f1"]),
                       test_delta_pp=100 * (row["test_f1"] - baseline["test_f1"]))
            rows.append(row)
            summary.writerow(row)
            file.flush()
            plot_comparison(rows, out / "augmentation_comparison.png")
            print(f"{name}: validation F1 {row['validation_f1']:.2%}, test F1 {row['test_f1']:.2%} "
                  f"({row['test_delta_pp']:+.2f} pp vs baseline)", flush=True)
    print(f"Comparison saved in {out}", flush=True)


if __name__ == "__main__":
    main()
