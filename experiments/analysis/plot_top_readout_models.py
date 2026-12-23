"""Compare the three highest validation-ranked overnight readout models."""

import argparse
import statistics
from pathlib import Path

from .plot_readout_sweep import METRICS, draw_category, load_sweep, plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("output_models/overnight-readout"))
    parser.add_argument("--out", type=Path, help="Output PNG or SVG path")
    parser.add_argument("--complete-only", action="store_true", help="Rank only models with every scheduled seed complete")
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser()
    try:
        trials, validation, total_seeds = load_sweep(run_dir, "validation_f1")
        eligible = [name for name, values in validation.items()
                    if values and (not args.complete_only or len(values) == total_seeds)]
        top = sorted(eligible, key=lambda name: (-statistics.mean(validation[name].values()), name))[:3]
        if not top:
            raise ValueError("No configurations have the required completed seeds")
        metrics = {"validation_f1": validation}
        for metric in ("test_f1", "test_precision", "test_recall"):
            _, metrics[metric], _ = load_sweep(run_dir, metric)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    figure, axes = plt.subplots(4, 1, figsize=(11, 8.4), layout="constrained")
    figure.suptitle(f"Top {len(top)} readout models ranked by mean validation F1\n"
                    "Mean ± sample SD · colour shows difference from matching control (±5 pp)",
                    fontsize=13, weight="bold")
    for axis, (metric, scores) in zip(axes, metrics.items()):
        draw_category(axis, top, trials, scores, total_seeds, METRICS[metric])
    out = (args.out or run_dir / "top3_readout_models.png").expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=175, bbox_inches="tight", pad_inches=.12)
    plt.close(figure)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
