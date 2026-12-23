"""Score an SHD reconstruction made by zeroing channels below a cutoff."""

import argparse
import math
from pathlib import Path

import torch

from shd_fsvae.data import NUM_CHANNELS, SHD


def count_channel_spikes(dataset):
    counts = torch.zeros(NUM_CHANNELS, dtype=torch.int64)
    for index in range(len(dataset)):
        raster, _, _ = dataset[index]
        counts += raster.count_nonzero(dim=0)
    return counts


def count_spikes(dataset, cutoff):
    counts = count_channel_spikes(dataset)
    return int(counts[cutoff:].sum()), int(counts[:cutoff].sum())


def print_scores(name, retained, removed):
    precision = float(retained > 0)
    recall = retained / max(1, retained + removed)
    f1 = 2 * retained / max(1, 2 * retained + removed)
    print(f"{name}: reconstruction F1 {f1:.2%} | precision {precision:.2%} | recall {recall:.2%}")
    print(f"  TP {retained:,} | FP 0 | FN {removed:,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--split", choices=("train", "test", "both"), default="test")
    parser.add_argument("--min-channel", type=int, default=350, help="First channel to retain (zero-based)")
    parser.add_argument("--bin-ms", type=float, default=1.0)
    parser.add_argument("--steps", type=int, help="Recording length in bins, defaulting to the SHD loader setting")
    args = parser.parse_args()
    if not 0 <= args.min_channel <= NUM_CHANNELS:
        parser.error(f"--min-channel must be in [0, {NUM_CHANNELS}]")
    if not math.isfinite(args.bin_ms) or args.bin_ms <= 0:
        parser.error("--bin-ms must be positive and finite")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")

    # Single-recording raster operations are small and run faster on one CPU thread.
    torch.set_num_threads(1)
    splits = ("train", "test") if args.split == "both" else (args.split,)
    total_retained = total_removed = 0
    for split in splits:
        try:
            path = args.data_dir.expanduser() / f"shd_{split}.h5"
            dataset = SHD(path, steps=args.steps, bin_ms=args.bin_ms)
            if not len(dataset):
                raise ValueError(f"Empty SHD split: {path}")
            retained, removed = count_spikes(dataset, args.min_channel)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print_scores(split, retained, removed)
        total_retained += retained
        total_removed += removed
    if args.split == "both":
        print_scores("pooled", total_retained, total_removed)


if __name__ == "__main__":
    main()
