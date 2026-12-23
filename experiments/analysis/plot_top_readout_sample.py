"""Plot one SHD test recording and its reconstructions by the top three readouts."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch

from shd_fsvae.data import SHD

from ..readout_ablations import ReadoutAblationAE
from .plot_readout_sweep import plt


def read_scores(run_dir):
    scores = {}
    with (run_dir / "summary.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            name, seed, score = row["name"], int(row["seed"]), float(row["validation_f1"])
            values = scores.setdefault(name, {})
            if seed in values or not 0 <= score <= 1:
                raise ValueError(f"Duplicate or invalid validation score for {name}, seed {seed}")
            values[seed] = score
    return scores


def select_models(scores, required_seeds, seed):
    eligible = [name for name, values in scores.items()
                if required_seeds.issubset(values)]
    top = sorted(eligible, key=lambda name: (-statistics.mean(scores[name].values()), name))[:3]
    if len(top) < 3:
        raise ValueError(f"Need results for three eligible models, found {len(top)}")
    common_seeds = set.intersection(*(set(scores[name]) for name in top))
    if not common_seeds:
        raise ValueError("The three top models have no completed seed in common")
    if seed is None:
        seed = min(common_seeds)
    if seed not in common_seeds:
        available = ", ".join(map(str, sorted(common_seeds)))
        raise ValueError(f"Seed {seed} is unavailable for all three models. Choose from {available}.")
    return top, seed


@torch.inference_mode()
def reconstruct(saved, raster):
    model = ReadoutAblationAE(**saved["config"]).eval()
    model.load_state_dict(saved["model"])
    output, _, _, _ = model(raster.unsqueeze(0), torch.tensor([len(raster)]))
    return output[0].bool()


def save_plot(out, sample, label, seed, target, reconstructions):
    figure, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, sharey=True,
                                layout="constrained")
    panels = [(f"Original · {int(target.sum()):,} occupied bins", target, "#21364a")]
    for name, epoch, mean_f1, prediction in reconstructions:
        hits = int((target & prediction).sum())
        sample_f1 = 2 * hits / max(1, int(target.sum() + prediction.sum()))
        title = (f"{name} · epoch {epoch} · mean validation F1 {mean_f1:.2%}"
                 f" · sample F1 {sample_f1:.2%}")
        panels.append((title, prediction, "#16766e"))

    for axis, (title, spikes, colour) in zip(axes, panels):
        time, channel = spikes.nonzero(as_tuple=True)
        axis.scatter(time.numpy() + 0.5, channel.numpy(), s=4, marker="|",
                     linewidths=0.7, color=colour, rasterized=True)
        axis.set_title(title, loc="left", fontsize=10, weight="bold")
        axis.set(xlim=(0, len(target)), ylim=(-0.5, target.size(1) - 0.5))
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.18)
        axis.spines[["top", "right"]].set_visible(False)

    figure.suptitle(f"SHD test recording {sample} (class {label}) · seed {seed}", weight="bold")
    figure.supylabel("Cochlear channel")
    axes[-1].set_xlabel("Time (ms)")
    figure.savefig(out, dpi=175)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("output_models/overnight-readout"))
    parser.add_argument("--sample", type=int, default=0, help="Index in the official SHD test split")
    parser.add_argument("--seed", type=int, help="Defaults to the lowest completed seed shared by the top three")
    parser.add_argument("--complete-only", action="store_true", help="Require all scheduled seeds for ranking")
    parser.add_argument("--data-dir", type=Path, help="Defaults to the data directory in run.json")
    parser.add_argument("--out", type=Path, help="Output path, defaulting to a PNG inside the run directory")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser()
    torch.set_num_threads(min(torch.get_num_threads(), 4))

    try:
        manifest = json.loads((run_dir / "run.json").read_text())
        scores = read_scores(run_dir)
        required_seeds = set(manifest["seeds"]) if args.complete_only else set()
        top, seed = select_models(scores, required_seeds, args.seed)
        checkpoints = {
            name: torch.load(run_dir / f"seed-{seed}" / name / "best_f1.pt",
                             map_location="cpu", weights_only=True)
            for name in top
        }
        steps = checkpoints[top[0]]["steps"]
        for name, saved in checkpoints.items():
            if saved["bin_ms"] != 1.0 or saved["steps"] != steps or not saved["spiking_readout"]:
                raise ValueError(f"Incompatible raster settings or readout for {name}, seed {seed}")
        source = (args.data_dir or Path(manifest["data_dir"])).expanduser()
        data = SHD(source / "shd_test.h5", steps=steps, bin_ms=1.0)
        if not 0 <= args.sample < len(data):
            raise ValueError(f"--sample must be in [0, {len(data) - 1}]")
        raster, label, _ = data[args.sample]
        reconstructions = []
        for name, saved in checkpoints.items():
            prediction = reconstruct(saved, raster)
            reconstructions.append((name, saved["epoch"], statistics.mean(scores[name].values()), prediction))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    out = (args.out or run_dir / f"top3_readout_test_{args.sample}_seed_{seed}.png").expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    save_plot(out, args.sample, label, seed, raster.bool(), reconstructions)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
