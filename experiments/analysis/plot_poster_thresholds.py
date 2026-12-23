"""Plot SHD rasters and threshold metrics from a saved poster reproduction run."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from shd_fsvae.data import SHD
from ..train_poster_shd_reproduction import MODEL_NAME, PosterReproductionAE


BLUE, BROWN = "#2f62a4", "#a96336"
ERROR_COLOURS = {"Matched spike": "#1d786a", "Extra spike": "#bd4f3d", "Missed spike": "#85729b"}


@torch.inference_mode()
def threshold_scores(model, data, thresholds, device, batch_size):
    """Compute micro scores by counting probability intervals in one inference pass."""
    boundaries = torch.tensor(thresholds, dtype=torch.float32, device=device)
    emitted = torch.zeros(len(thresholds) + 1, dtype=torch.long, device=device)
    matched = torch.zeros_like(emitted)
    target_count = torch.zeros((), dtype=torch.long, device=device)
    for target, _, _ in DataLoader(data, batch_size=batch_size):
        target = target.to(device)
        probabilities = model(target)[0].sigmoid().flatten()
        # An event exactly on a threshold belongs to the accepted interval.
        intervals = torch.bucketize(probabilities, boundaries, right=True)
        positives = target.flatten().bool()
        emitted += torch.bincount(intervals, minlength=emitted.numel())
        matched += torch.bincount(intervals[positives], minlength=matched.numel())
        target_count += positives.sum()
    emitted = emitted[1:].flip(0).cumsum(0).flip(0).cpu().numpy()
    matched = matched[1:].flip(0).cumsum(0).flip(0).cpu().numpy()
    actual = int(target_count)
    precision = np.divide(matched, emitted, out=np.full(len(thresholds), np.nan), where=emitted > 0)
    recall = matched / max(1, actual)
    f1 = 2 * matched / np.maximum(1, actual + emitted)
    return np.stack((precision, recall, f1)), emitted


def draw_events(ax, mask, bin_ms, colour):
    time, channel = torch.where(mask)
    ax.scatter((time.numpy() + 0.5) * bin_ms, channel.numpy(), s=2, c=colour,
               marker="s", linewidths=0)


@torch.inference_mode()
def plot_rasters(model, data, samples, threshold, reference, device, bin_ms, out):
    items = [data[index] for index in samples]
    targets = torch.stack([item[0] for item in items])
    probabilities = model(targets.to(device))[0].sigmoid().cpu()
    fig, axes = plt.subplots(4, len(samples), figsize=(4.4 * len(samples), 9),
                             sharex=True, sharey=True, squeeze=False, layout="constrained")
    fig.suptitle("SHD spike reconstruction at two output thresholds", fontsize=17, weight="bold")
    for col, (index, (_, label, _), y, p) in enumerate(zip(samples, items, targets.bool(), probabilities)):
        pred = p >= threshold
        rows = [(f"Target · recording {index} · class {label}", y, "#25364b"),
                (f"Threshold {reference:g}", p >= reference, BROWN),
                (f"Threshold {threshold:g}", pred, BLUE)]
        for row, (title, mask, colour) in enumerate(rows):
            ax = axes[row, col]
            draw_events(ax, mask, bin_ms, colour)
            ax.set_title(title, loc="left", fontsize=10)
            ax.text(.99, .04, f"{int(mask.sum()):,} occupied bins", transform=ax.transAxes,
                    ha="right", fontsize=8, bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=2))
        ax = axes[3, col]
        for key, mask in (("Missed spike", y & ~pred), ("Extra spike", pred & ~y), ("Matched spike", y & pred)):
            draw_events(ax, mask, bin_ms, ERROR_COLOURS[key])
        ax.set_title(f"Exact-bin matches and errors at {threshold:g}", loc="left", fontsize=10)
        ax.set_xlabel("Time (ms)")
    for ax in axes.flat:
        ax.set(xlim=(0, targets.size(1) * bin_ms), ylim=(-1, 700), yticks=[0, 200, 400, 600])
        ax.grid(alpha=.12)
    for ax in axes[:, 0]:
        ax.set_ylabel("Cochlear channel")
    legend = [Line2D([], [], color=colour, marker="s", linestyle="none", label=label)
              for label, colour in ERROR_COLOURS.items()]
    fig.legend(handles=legend, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(out, dpi=175)
    plt.close(fig)


def plot_performance(model, valid, test, threshold, reference, device, batch_size, out):
    sweep = np.unique(np.r_[np.arange(2, 81, 2) / 100, threshold, reference])
    validation, _ = threshold_scores(model, valid, sweep, device, batch_size)
    # bucketize needs ascending boundaries. Restore the requested display order.
    test_thresholds = sorted((threshold, reference))
    scores, emitted = threshold_scores(model, test, test_thresholds, device, batch_size)
    order = [test_thresholds.index(t) for t in (threshold, reference)]
    scores, emitted = scores[:, order], emitted[order]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), width_ratios=[1.4, 1], layout="constrained")
    fig.suptitle(f"SHD reconstruction at thresholds {threshold:g} and {reference:g}", fontsize=17, weight="bold")
    names = ["Precision", "Recall", "F1"]
    for name, values, colour in zip(names, validation, ("#bd4f3d", "#1d786a", BLUE)):
        left.plot(sweep, values, color=colour, linewidth=2, label=name)
    for value, colour, height in ((threshold, BLUE, .06), (reference, BROWN, .18)):
        left.axvline(value, color=colour, linestyle="--", alpha=.65)
        left.text(value, height, f" {value:g}", color=colour, ha="right" if value > .76 else "left")
    left.set(title=f"Validation sweep · {len(valid):,} recordings", xlabel="Spike probability threshold",
             ylabel="Exact-bin micro score", ylim=(0, 1.05), xlim=(0, min(1, max(sweep) + .02)))
    left.legend(frameon=False)
    positions, width = np.arange(3), .32
    for i, (value, colour) in enumerate(((threshold, BLUE), (reference, BROWN))):
        bars = right.bar(positions + (i - .5) * width, np.nan_to_num(scores[:, i]), width, color=colour,
                         label=f"{value:g} · {emitted[i]:,} spikes")
        right.bar_label(bars, labels=["n/a" if np.isnan(v) else "<0.01%" if 0 < v < .0001 else f"{v:.1%}"
                                      for v in scores[:, i]], padding=3, fontsize=8)
    right.set(title=f"Held-out test · {len(test):,} recordings", xticks=positions, xticklabels=names, ylim=(0, 1.18))
    right.legend(frameon=False, loc="upper right", fontsize=8)
    for ax in (left, right):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
    fig.savefig(out, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("output_models/poster-shd-reproduction-14ms/best.pt"))
    parser.add_argument("--data-dir", type=Path, help="SHD directory. Defaults to the checkpoint's training data path.")
    parser.add_argument("--out", type=Path, help="Plot directory. Defaults to a threshold-specific directory beside the checkpoint.")
    parser.add_argument("--threshold", type=float, default=.25)
    parser.add_argument("--reference-threshold", type=float, help="Defaults to the checkpoint's evaluation threshold.")
    parser.add_argument("--samples", type=int, nargs="+", default=[0, 1, 2], help="Test recording indices for the raster figure.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("model_name") != MODEL_NAME:
        parser.error("Expected a checkpoint from train_poster_shd_reproduction.py")
    reference = saved["threshold"] if args.reference_threshold is None else args.reference_threshold
    if not 0 < args.threshold < 1 or not 0 < reference < 1 or args.threshold == reference or args.batch_size < 1:
        parser.error("Use distinct thresholds in (0, 1) and a positive batch size")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
    data_dir = (args.data_dir or Path(saved["settings"]["data_dir"])).expanduser()
    dataset_options = dict(steps=saved["steps"], bin_ms=saved["bin_ms"])
    train = SHD(data_dir / "shd_train.h5", **dataset_options)
    test = SHD(data_dir / "shd_test.h5", **dataset_options)
    if len(train) < 2 or any(not 0 <= index < len(test) for index in args.samples):
        parser.error("Need at least two training recordings and valid test sample indices")
    n_val = max(1, len(train) // 10)
    seed = saved["settings"]["seed"]
    _, valid = random_split(train, [len(train) - n_val, n_val], generator=torch.Generator().manual_seed(seed))
    model = PosterReproductionAE(**saved["config"])
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    out = (args.out or checkpoint.parent / "plots" / f"threshold-{args.threshold:g}-vs-{reference:g}").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    raster_path = out / "poster_spike_rasters.png"
    performance_path = out / "poster_threshold_performance.png"
    plot_rasters(model, test, args.samples, args.threshold, reference, device, saved["bin_ms"], raster_path)
    plot_performance(model, valid, test, args.threshold, reference, device, args.batch_size, performance_path)
    print(f"Saved {raster_path}\nSaved {performance_path}")


if __name__ == "__main__":
    main()
