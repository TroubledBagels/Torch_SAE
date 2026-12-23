"""Plot the overnight readout sweep by experiment category and control."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import PercentFormatter


METRICS = {
    "test_f1": "Held-out test F1",
    "validation_f1": "Validation F1",
    "test_precision": "Held-out test precision",
    "test_recall": "Held-out test recall",
}
TITLES = {
    "augmentation": "Window length and augmentation",
    "loss": "Loss weighting",
    "decay": "Membrane dynamics",
}
INDIVIDUAL_TITLE = "All configurations"
BASELINE_COLOURS = LinearSegmentedColormap.from_list(
    "baseline_difference", ["#b42318", "#9aa6b2", "#167044"], N=257,
)
BASELINE_SCALE = Normalize(vmin=-5, vmax=5, clip=True)


def load_sweep(run_dir, metric):
    manifest = json.loads((run_dir / "run.json").read_text())
    trials = {trial["name"]: trial for trial in manifest["trials"]}
    seeds = set(manifest["seeds"])
    values = {name: {} for name in trials}
    with (run_dir / "summary.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            name, seed, score = row["name"], int(row["seed"]), float(row[metric])
            if name not in trials or seed not in seeds:
                raise ValueError(f"Run {name}, seed {seed} is absent from the manifest")
            if seed in values[name] or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Duplicate or invalid result for {name}, seed {seed}")
            values[name][seed] = score
    return trials, values, len(seeds)


def group_trials(trials):
    groups = {"augmentation": [], "loss": ["1ms-control"], "decay": ["8ms-control"]}
    loss_fields = ("positive_weight", "voltage_weight", "fn_weight")
    decay_fields = ("hidden_beta", "latent_beta", "output_beta", "learn_beta")
    for name, trial in trials.items():
        control = trials[f"{trial['window']}ms-control"]
        if any(trial[field] != control[field] for field in loss_fields):
            groups["loss"].append(name)
        elif any(trial[field] != control[field] for field in decay_fields):
            groups["decay"].append(name)
        else:
            groups["augmentation"].append(name)
    return groups


def draw_category(ax, names, trials, scores, total_seeds, title):
    for row, name in enumerate(names):
        samples = list(scores[name].values())
        count = len(samples)
        label = f"Pending  (0/{total_seeds})"
        delta_label, delta_colour = "—", "#536276"
        if count:
            mean = statistics.mean(samples)
            sd = statistics.stdev(samples) if count > 1 else None
            bar_colour = BASELINE_COLOURS(BASELINE_SCALE(0))
            spread = f"{sd:.2%}" if sd is not None else "n/a"
            label = f"{mean:.2%} ± {spread}  ({count}/{total_seeds})"
            control_name = f"{trials[name]['window']}ms-control"
            control_scores = scores[control_name].values()
            if name == control_name:
                delta_label = "Control"
            elif control_scores:
                difference = 100 * (mean - statistics.mean(control_scores))
                bar_colour = BASELINE_COLOURS(BASELINE_SCALE(difference))
                delta = round(difference, 2)
                if delta > 0:
                    delta_label, delta_colour = f"{delta:+.2f} pp", "#167044"
                elif delta < 0:
                    delta_label, delta_colour = f"{delta:+.2f} pp", "#b42318"
                else:
                    delta_label = "0.00 pp"
            ax.barh(row, mean, color=bar_colour, height=.64)
            if sd is not None:
                ax.errorbar(mean, row, xerr=sd, fmt="none", ecolor="#16222e", capsize=3)
        coordinates = ax.get_yaxis_transform()
        ax.annotate(label, (1, row), xycoords=coordinates, xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9)
        ax.annotate(delta_label, (1, row), xycoords=coordinates, xytext=(132, 0),
                    textcoords="offset points", va="center", fontsize=9, weight="bold", color=delta_colour)
    ax.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 1.01), ylim=(len(names)-.5, -.5))
    ax.set_title(title, loc="left", weight="bold")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def save_chart(out, categories, groups, trials, scores, total_seeds, metric):
    heights = [len(groups[category]) for category in categories]
    fig, axes = plt.subplots(len(categories), 1, figsize=(11, 1.4 + .38 * sum(heights) + .65 * len(heights)),
                            height_ratios=heights, squeeze=False, layout="constrained")
    fig.suptitle(f"Overnight readout sweep · {METRICS[metric]}\n"
                 "Mean ± sample SD · difference from the matching control in percentage points",
                 fontsize=13, weight="bold")
    for ax, category in zip(axes[:, 0], categories):
        draw_category(ax, groups[category], trials, scores, total_seeds, TITLES.get(category, INDIVIDUAL_TITLE))
    colour_key = fig.colorbar(plt.cm.ScalarMappable(norm=BASELINE_SCALE, cmap=BASELINE_COLOURS),
                            ax=list(axes[:, 0]), orientation="horizontal", shrink=.48,
                            aspect=35, extend="both")
    colour_key.set_ticks([-5, 0, 5], labels=["−5 pp", "0 pp", "+5 pp"])
    colour_key.set_label("Difference from matching control")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=175, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("output_models/overnight-readout"))
    parser.add_argument("--metric", choices=METRICS, default="test_f1")
    parser.add_argument("--category", choices=(*TITLES, "individual", "all", "each"), default="all",
                        help="Use individual for all runs in one panel, all for grouped panels, or each for separate files")
    parser.add_argument("--out", type=Path, help="Figure path, or output directory with --category each")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser()
    try:
        trials, scores, total_seeds = load_sweep(run_dir, args.metric)
        groups = group_trials(trials)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    groups["individual"] = list(trials)
    if args.category == "each":
        directory = (args.out or run_dir).expanduser()
        if directory.exists() and not directory.is_dir():
            parser.error("--out must be a directory when using --category each")
        for category in groups:
            out = directory / f"{args.metric}_{category}_by_category.png"
            save_chart(out, [category], groups, trials, scores, total_seeds, args.metric)
        return
    categories = list(TITLES) if args.category == "all" else [args.category]
    out = (args.out or run_dir / f"{args.metric}_{args.category}_by_category.png").expanduser()
    save_chart(out, categories, groups, trials, scores, total_seeds, args.metric)


if __name__ == "__main__":
    main()
