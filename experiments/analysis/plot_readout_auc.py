"""Plot ROC and precision–recall curves for overnight readout checkpoints."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.readout_ablations import ReadoutAblationAE
from shd_fsvae.data import SHD


@torch.inference_mode()
def collect_scores(model, loader, device, bins):
    """Count positive and negative cells by binned, monotonic voltage score."""
    histogram = np.zeros((2, bins), dtype=np.int64)
    native = np.zeros(2, dtype=np.int64)
    for target, _, _ in loader:
        target = target.to(device)
        batch, time, channels = target.shape
        lengths = torch.full((batch,), time, dtype=torch.long, device=device)
        spikes = model(target, lengths)[0].bool()
        margin = model.readout.last_margin.reshape(batch, -1, channels)[:, :time]
        # arctan preserves ordering and keeps extreme voltages in a finite
        # range without sigmoid's floating-point saturation near 0 and 1.
        score = ((margin.atan() / math.pi + .5) * bins).long().clamp_(0, bins - 1)
        labels = target.bool()
        intervals = (score + labels.long() * bins).reshape(-1).cpu().numpy()
        histogram += np.bincount(intervals, minlength=2 * bins).reshape(2, bins)
        native += [(spikes & ~labels).sum().item(), (spikes & labels).sum().item()]
    return histogram, native


def curves(histogram):
    negative, positive = histogram.sum(axis=1)
    if not positive or not negative:
        raise ValueError("ROC and precision–recall require both spike and silent target cells")
    fp, tp = np.pad(histogram[:, ::-1].cumsum(axis=1), ((0, 0), (1, 0)))
    recall = tp / positive
    fpr = fp / negative
    precision = np.divide(tp, tp + fp, out=np.ones_like(recall), where=(tp + fp) > 0)
    auc = float(np.sum(np.diff(fpr) * (recall[:-1] + recall[1:]) / 2))
    ap = float(np.sum(np.diff(recall) * precision[1:]))
    return fpr, recall, precision, auc, ap, positive / (positive + negative)


def plot_grid(results, kind, target, n_recordings):
    columns = min(4, len(results))
    rows = math.ceil(len(results) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.9 * columns, 3.3 * rows),
                            squeeze=False, layout="constrained")
    roc = kind == "roc"
    title = "ROC" if roc else "Precision–recall"
    fig.suptitle(f"Overnight readout sweep · {title}\n{n_recordings:,} SHD test recordings · pooled across completed seeds",
                 fontsize=15, weight="bold")
    for ax, (name, histogram, native, seed_scores) in zip(axes.flat, results):
        fpr, recall, precision, auc, ap, prevalence = curves(histogram)
        negative, positive = histogram.sum(axis=1)
        fp, tp = native
        if roc:
            ax.plot([0, 1], [0, 1], color=".65", linestyle="--", linewidth=1)
            ax.plot(fpr, recall, color="#247d71", label=f"AUROC {auc:.4f}")
            ax.scatter(fp / negative, tp / positive, color="#b45336", zorder=3, label="Native firing")
            ax.set(xlabel="False positive rate", ylabel="True positive rate")
        else:
            ax.axhline(prevalence, color=".65", linestyle="--", linewidth=1)
            ax.step(recall, precision, where="pre", color="#247d71", label=f"AP {ap:.4f}")
            if tp + fp:
                ax.scatter(tp / positive, tp / (tp + fp), color="#b45336", zorder=3, label="Native firing")
            ax.set(xlabel="Recall", ylabel="Precision")
        ax.set(title=f"{name} · n={len(seed_scores)}", xlim=(0, 1), ylim=(0, 1.03))
        ax.grid(alpha=.15)
        ax.legend(loc="lower right" if roc else "lower left", frameon=False, fontsize=8)
    for ax in list(axes.flat)[len(results):]:
        ax.set_visible(False)
    fig.savefig(target, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("output_models/overnight-readout"))
    parser.add_argument("--data-dir", type=Path, help="Defaults to the data directory in run.json")
    parser.add_argument("--out", type=Path, help="Output directory, defaulting to auc/ inside the run directory")
    parser.add_argument("--models", nargs="+", help="Restrict evaluation to these configuration names")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bins", type=int, default=4096, help="Histogram resolution for the approximate curves")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Use only the first N test recordings for a quick check")
    args = parser.parse_args()
    if args.bins < 2 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use at least two bins and positive batch size and recording limit")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    run_dir = args.run_dir.expanduser()
    manifest = json.loads((run_dir / "run.json").read_text())
    names = [trial["name"] for trial in manifest["trials"]]
    if args.models:
        unknown = set(args.models) - set(names)
        if unknown:
            parser.error(f"Unknown configurations: {', '.join(sorted(unknown))}")
        names = list(dict.fromkeys(args.models))
    with (run_dir / "summary.csv").open(newline="") as handle:
        completed = {(row["name"], int(row["seed"])) for row in csv.DictReader(handle)}
    source = (args.data_dir or Path(manifest["data_dir"])).expanduser()
    data = SHD(source / "shd_test.h5", steps=manifest["steps"], bin_ms=1.0)
    if args.limit is not None:
        data = Subset(data, range(min(args.limit, len(data))))
    if not len(data):
        parser.error("Test split is empty")
    loader = DataLoader(data, batch_size=args.batch_size)
    results, summary, per_seed = [], [], []
    for name in names:
        histogram = np.zeros((2, args.bins), dtype=np.int64)
        native = np.zeros(2, dtype=np.int64)
        seed_scores = []
        for seed in manifest["seeds"]:
            if (name, seed) not in completed:
                continue
            checkpoint = run_dir / f"seed-{seed}" / name / "best_f1.pt"
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if saved["bin_ms"] != 1.0 or saved["steps"] != manifest["steps"]:
                raise ValueError(f"Incompatible raster settings in {checkpoint}")
            model = ReadoutAblationAE(**saved["config"])
            model.load_state_dict(saved["model"])
            model.to(device).eval()
            print(f"Evaluating {name}, seed {seed} ({len(data)} recordings)", flush=True)
            counts, operating_point = collect_scores(model, loader, device, args.bins)
            _, _, _, auc, ap, _ = curves(counts)
            per_seed.append(dict(name=name, seed=seed, epoch=saved["epoch"], auroc=auc, average_precision=ap))
            histogram += counts
            native += operating_point
            seed_scores.append((auc, ap))
        if not seed_scores:
            print(f"Skipping {name}: no completed seeds", flush=True)
            continue
        _, _, _, auc, ap, prevalence = curves(histogram)
        seed_auc, seed_ap = zip(*seed_scores)
        summary.append(dict(name=name, seeds=len(seed_scores), recordings_per_seed=len(data), histogram_bins=args.bins,
                            pooled_auroc=auc, pooled_average_precision=ap, prevalence=prevalence,
                            mean_auroc=statistics.mean(seed_auc), auroc_sd=statistics.stdev(seed_auc) if len(seed_auc)>1 else None,
                            mean_average_precision=statistics.mean(seed_ap),
                            average_precision_sd=statistics.stdev(seed_ap) if len(seed_ap)>1 else None))
        results.append((name, histogram, native, seed_scores))
    if not results:
        parser.error("No completed checkpoints for the requested configurations")
    out = (args.out or run_dir / "auc").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("auc_summary.csv", summary), ("auc_per_seed.csv", per_seed)):
        with (out / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot_grid(results, "roc", out / "roc_curves.png", len(data))
    plot_grid(results, "pr", out / "precision_recall_curves.png", len(data))
    print(f"Saved curves and scores in {out}")


if __name__ == "__main__":
    main()
