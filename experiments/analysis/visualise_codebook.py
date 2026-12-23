"""Plot the CSVs produced by train_vq_diagnostics.py (no retraining required).

Example:
    uv run -m experiments.analysis.visualise_codebook --run-dir output_models/vq-diagnostics
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


SPLIT_COLOURS = {"train": "#2878B5", "validation": "#D65F25"}


def load_diagnostics(run_dir):
    metrics = pd.read_csv(run_dir / "metrics.csv")
    usage = pd.read_csv(run_dir / "code_usage.csv")
    metric_cols = {"epoch", "split", "loss", "reconstruction", "vq", "f1", "precision", "recall",
                   "output_density", "target_density", "density_strength", "codes_used",
                   "active_codes_used", "perplexity", "active_perplexity", "top_code_share",
                   "active_top_code_share", "silent_patch_fraction"}
    usage_cols = {"epoch", "split", "code_id", "assignments", "active", "silent"}
    for frame, required, name in ((metrics, metric_cols, "metrics.csv"), (usage, usage_cols, "code_usage.csv")):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {', '.join(sorted(missing))}")
    # An ongoing run may be in the middle of writing its last histogram.
    usage = usage.dropna(subset=list(usage_cols)).copy()
    usage["code_id"] = usage["code_id"].astype(int)
    usage["epoch"] = usage["epoch"].astype(int)
    if usage.empty:
        raise ValueError("No codebook assignments have been logged yet")
    if usage.duplicated(["split", "epoch", "code_id"]).any():
        raise ValueError("Duplicate code IDs for an epoch/split; use CSVs from a single run")
    expected = np.arange(usage["code_id"].max() + 1)
    complete = []
    for (split, epoch), group in usage.groupby(["split", "epoch"]):
        if np.array_equal(np.sort(group["code_id"].to_numpy()), expected):
            complete.append(group)
        else:
            print(f"Skipping incomplete histogram: {split}, epoch {epoch}")
    if not complete:
        raise ValueError("No complete codebook histogram found")
    usage = pd.concat(complete, ignore_index=True)
    if (usage[["assignments", "active", "silent"]] < 0).any().any() or not (
        usage["assignments"] == usage["active"] + usage["silent"]
    ).all():
        raise ValueError("Invalid assignment counts in code_usage.csv")
    return metrics, usage, len(expected)


def finish(fig, out, name):
    path = out / f"{name}.png"
    fig.savefig(path, dpi=170, bbox_inches="tight")
    print(f"Saved {path}")


def plot_metrics(metrics, total_codes, out):
    # Test rows contain different selection criteria, not additional epochs.
    metrics = metrics[metrics["split"].isin(SPLIT_COLOURS)].sort_values("epoch")
    if metrics.empty:
        raise ValueError("No training or validation metrics found")
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
    panels = [
        ("Total objective", [("loss", "Total", "-")], False),
        ("Reconstruction and VQ losses", [("reconstruction", "Reconstruction", "-"), ("vq", "VQ", "--")], False),
        ("Reconstruction quality", [("f1", "F1", "-"), ("precision", "Precision", "--"), ("recall", "Recall", ":")], False),
        ("Spike occupancy", [("output_density", "Predicted", "-"), ("target_density", "Target", "--")], True),
        ("Distinct code IDs", [("codes_used", "All patches", "-"), ("active_codes_used", "Active patches", "--")], False),
        ("Effective codebook size (perplexity)", [("perplexity", "All patches", "-"), ("active_perplexity", "Active patches", "--")], False),
        ("Most-used code's share", [("top_code_share", "All patches", "-"), ("active_top_code_share", "Active patches", "--")], True),
        ("Silent patch fraction", [("silent_patch_fraction", "Silent", "-")], True),
        ("Density weighting strength", [("density_strength", "Strength", "-")], False),
    ]
    for ax, (title, columns, percent) in zip(axes.flat, panels):
        for split, color in SPLIT_COLOURS.items():
            data = metrics[metrics["split"] == split]
            for col, label, style in columns:
                if not data.empty:
                    ax.plot(data["epoch"], data[col], color=color, linestyle=style, marker=".",
                            label=f"{split.capitalize()} · {label}" if len(columns) > 1 else split.capitalize())
        ax.set(title=title, xlabel="Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8, loc="best")
    axes[0, 2].set_ylim(0, 1)
    axes[1, 1].axhline(total_codes, color=".5", linestyle=":", label=f"Capacity ({total_codes})")
    axes[1, 1].set_ylim(0, total_codes * 1.05)
    axes[1, 1].legend(fontsize=8)
    axes[2, 0].set_ylim(0, 1)
    axes[2, 1].set_ylim(0, 1)
    axes[2, 2].set_ylim(0, 1.05)
    fig.suptitle("Temporal VQ-VAE training diagnostics", fontsize=17)
    finish(fig, out, "training_metrics")


def plot_heatmaps(usage, split, total_codes, out):
    data = usage[usage["split"] == split]
    if data.empty:
        raise ValueError(f"No complete {split} code histograms found")
    epochs = sorted(data["epoch"].unique())
    grids = []
    for kind in ("assignments", "active", "silent"):
        counts = data.pivot(index="code_id", columns="epoch", values=kind).reindex(index=range(total_codes), columns=epochs)
        # Each column is normalised independently; raw train/val count differences do not affect colours.
        share = counts.div(counts.sum(axis=0).replace(0, np.nan), axis=1).to_numpy()
        grids.append(np.ma.masked_invalid(np.ma.masked_less_equal(share, 0)))
    positive = np.concatenate([grid.compressed() for grid in grids])
    minimum = min(float(positive.min()), 0.01) if positive.size else 1e-6
    norm = LogNorm(vmin=minimum, vmax=1)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), sharey=True, layout="constrained")
    ticks = np.unique(np.linspace(0, len(epochs) - 1, min(len(epochs), 10), dtype=int))
    for ax, grid, title in zip(axes, grids, ("All patches", "Active patches only", "Silent patches only")):
        image = ax.imshow(grid, aspect="auto", interpolation="nearest", origin="lower", cmap=cmap, norm=norm)
        ax.set(title=title, xlabel="Epoch", xticks=ticks, xticklabels=[str(epochs[i]) for i in ticks])
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    axes[0].set_ylabel("Code ID")
    fig.colorbar(image, ax=axes, label="Share of assignments (log scale)",
                 format=FuncFormatter(lambda value, _: f"{100 * value:.3g}%"))
    fig.suptitle(f"Codebook usage over time — {split}\nGrey = unused; each column sums to 100% when assignments exist", fontsize=15)
    finish(fig, out, f"codebook_heatmap_{split}")


def plot_distribution(usage, split, top_k, out):
    data = usage[usage["split"] == split]
    epoch = int(data["epoch"].max())
    latest = data[data["epoch"] == epoch].sort_values("assignments", ascending=False)
    total = latest["assignments"].sum()
    if not total:
        raise ValueError(f"No assignments in {split} epoch {epoch}")
    top = latest[latest["assignments"] > 0].head(top_k).copy()
    tail = latest.loc[~latest.index.isin(top.index)]
    labels = top["code_id"].astype(str).tolist()
    active = top["active"].tolist()
    silent = top["silent"].tolist()
    if tail["assignments"].sum() > 0:
        labels.append("Other")
        active.append(tail["active"].sum())
        silent.append(tail["silent"].sum())
    active = np.array(active) / total
    silent = np.array(silent) / total
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    x = np.arange(len(labels))
    left.bar(x, active, label="Active patches", color="#2878B5")
    left.bar(x, silent, bottom=active, label="Silent patches", color="#C3C9CD")
    left.set(title="Most-used codes (active + silent)", xlabel="Code ID", ylabel="Share of all assignments",
             xticks=x, xticklabels=labels)
    left.tick_params(axis="x", labelrotation=45)
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend()
    for kind, label, color in (("assignments", "All patches", "#343434"), ("active", "Active", "#2878B5"), ("silent", "Silent", "#D65F25")):
        values = np.sort(latest[kind].to_numpy())[::-1]
        values = values[values > 0]
        if values.size:
            right.plot(np.arange(1, len(values) + 1), values / values.sum(), label=label, color=color, marker=".")
    right.set(title="Ranked code frequency", xlabel="Code rank (1 = most frequent)", ylabel="Share within patch type", yscale="log")
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.3g}%"))
    right.xaxis.set_major_locator(MaxNLocator(integer=True))
    right.set_xlim(left=1)
    right.legend()
    for ax in (left, right):
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"Codebook distribution — {split}, epoch {epoch}", fontsize=16)
    finish(fig, out, f"code_distribution_{split}_epoch_{epoch:03d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("output_models/vq-diagnostics"), help="Directory containing both diagnostic CSVs")
    parser.add_argument("--out", type=Path, help="Plot directory (default: <run-dir>/plots)")
    parser.add_argument("--split", choices=["train", "validation"], default="validation", help="Split for code usage heatmaps and the final distribution")
    parser.add_argument("--top-k", type=int, default=15, help="Number of leading codes in the distribution bar chart")
    parser.add_argument("--show", action="store_true", help="Display the plots as well as saving PNGs")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if not args.show:
        plt.switch_backend("Agg")
    try:
        metrics, usage, total_codes = load_diagnostics(args.run_dir)
        out = args.out or args.run_dir / "plots"
        out.mkdir(parents=True, exist_ok=True)
        plot_metrics(metrics, total_codes, out)
        plot_heatmaps(usage, args.split, total_codes, out)
        plot_distribution(usage, args.split, args.top_k, out)
    except (FileNotFoundError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        parser.error(str(exc))
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
