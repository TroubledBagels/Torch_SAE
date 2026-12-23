"""Plot the number of occupied time bins for each SHD cochlear channel."""

import argparse
import math
from pathlib import Path

import matplotlib
import torch

from shd_fsvae.data import NUM_CHANNELS, SHD

from .evaluate_channel_cutoff import count_channel_spikes

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


def cumulative_markers(counts):
    total = int(counts.sum())
    if total == 0:
        return {}
    # Place each line after the first whole channel that reaches the threshold.
    targets = torch.tensor([(total * decile + 9) // 10 for decile in range(1, 10)])
    boundaries = torch.searchsorted(counts.cumsum(0), targets).tolist()
    markers = {}
    for decile, channel in enumerate(boundaries, 1):
        markers.setdefault(channel + 1, []).append(10 * decile)
    return markers


def save_plot(counts, split, bin_ms, cutoff, out):
    figure, axis = plt.subplots(figsize=(7.5, 8), layout="constrained")
    edges = [channel - 0.5 for channel in range(NUM_CHANNELS + 1)]
    markers = cumulative_markers(counts)
    stops = sorted({0, *markers, NUM_CHANNELS})
    colors = matplotlib.colormaps["PuBuGn"]
    for band, (start, stop) in enumerate(zip(stops, stops[1:])):
        axis.stairs(counts[start:stop].tolist(), edges[start:stop + 1],
                    orientation="horizontal", fill=True,
                    color=colors(0.35 + 0.55 * band / max(1, len(stops) - 2)))
    if markers:
        positions = [edges[stop] for stop in markers]
        labels = [f"{levels[0]}%" if len(levels) == 1 else f"{levels[0]}–{levels[-1]}%"
                  for levels in markers.values()]
        for position in positions:
            axis.axhline(position, color="#4c6071", linewidth=0.8, alpha=0.75)
        cumulative_axis = axis.secondary_yaxis("right")
        cumulative_axis.set_yticks(positions, labels)
        cumulative_axis.set_ylabel("Cumulative spikes from channel 0")
        cumulative_axis.spines["right"].set_visible(False)
        cumulative_axis.tick_params(length=0, labelsize=9)
    if 0 < cutoff < NUM_CHANNELS:
        axis.axhline(cutoff - 0.5, color="#243746", linestyle="--", linewidth=1,
                     label=f"Keep channel {cutoff} and above")
        axis.legend(loc="lower right", frameon=False)
    axis.set(xlim=(0, None), ylim=(edges[0], edges[-1]), xlabel="Occupied time bins",
             ylabel="Cochlear channel (zero-based)", title=f"SHD spike counts per channel · {split} · {bin_ms:g} ms bins")
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(out, dpi=175)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--split", choices=("train", "test", "both"), default="test")
    parser.add_argument("--bin-ms", type=float, default=1.0)
    parser.add_argument("--steps", type=int, help="Recording length in bins")
    parser.add_argument("--min-channel", type=int, default=350, help="Channel at which to mark the cutoff")
    parser.add_argument("--out", type=Path, help="Output path, defaulting to a PNG in output_models/")
    args = parser.parse_args()
    if not math.isfinite(args.bin_ms) or args.bin_ms <= 0:
        parser.error("--bin-ms must be positive and finite")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if not 0 <= args.min_channel <= NUM_CHANNELS:
        parser.error(f"--min-channel must be in [0, {NUM_CHANNELS}]")

    torch.set_num_threads(1)
    splits = ("train", "test") if args.split == "both" else (args.split,)
    counts = torch.zeros(NUM_CHANNELS, dtype=torch.int64)
    try:
        for split in splits:
            path = args.data_dir.expanduser() / f"shd_{split}.h5"
            data = SHD(path, steps=args.steps, bin_ms=args.bin_ms)
            if not len(data):
                raise ValueError(f"Empty SHD split: {path}")
            counts += count_channel_spikes(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    out = (args.out or Path("output_models") / f"shd-channel-spike-counts-{args.split}.png").expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    split_label = "train + test" if args.split == "both" else args.split
    save_plot(counts, split_label, args.bin_ms, args.min_channel, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
