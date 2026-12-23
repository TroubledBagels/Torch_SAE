"""Compare window lengths for the combined spiking readout on SHD.

Run from the repository root with the SHD HDF5 files in place:
    uv run -m experiments.compare_readout_windows

All windows use 1 ms bins and the same seeded split. Each autoencoder stops
after five epochs without a strict validation F1 gain. A separate Walters CNN
trains on each frozen reconstruction and stops on validation accuracy using
the same patience. The official test set scores the selected checkpoints.
"""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from shd_fsvae.data import SHD

from .readout_ablations import ReadoutAblationAE, run_ablation
from .train_walters_classifier import (
    CLASSIFIER_PROTOCOLS, DEFAULT_PROTOCOL, check_classifier_memory, prepare_inputs, run_epoch, train_classifier,
)


BIN_MS = 1.0
PATIENCE = 5
WINDOWS = (1, 8, 16, 32, 64)


def reconstruction_metrics(output):
    with (output / "metrics.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    test = next(row for row in rows if row["split"] == "test_f1")
    epochs_trained = max(int(row["epoch"]) for row in rows if row["split"] == "validation")
    return dict(
        ae_epochs_trained=epochs_trained,
        ae_selected_epoch=int(test["epoch"]),
        **{f"test_{key}": float(test[key]) for key in ("f1", "precision", "recall")},
    )


def classify_reconstructions(checkpoint, output, training, validation, test, args, device):
    autoencoder = ReadoutAblationAE(**checkpoint["config"])
    autoencoder.load_state_dict(checkpoint["model"])
    autoencoder.to(device).eval().requires_grad_(False)
    window = checkpoint["config"]["window"]
    name = f"{window} ms"
    inputs = prepare_inputs(training.dataset, autoencoder, "native", None, args, device,
                            f"{name} CNN train/validation rasters")
    weights_path = output / ".classifier-best.pt"
    with (output / "classifier_metrics.csv").open("x", newline="") as file:
        metrics = csv.DictWriter(file, ["source", "epoch", "split", "loss", "accuracy", "samples"])
        metrics.writeheader()
        model, best = train_classifier(name, inputs, training.indices, validation.indices,
                                       args, device, metrics, file, weights_path)
        del inputs
        test_inputs = prepare_inputs(test, autoencoder, "native", None, args, device,
                                     f"{name} CNN test rasters")
        result = run_epoch(model, DataLoader(test_inputs, batch_size=args.batch_size), device,
                           title=f"{name} classifier test")
        metrics.writerow(dict(source=name, epoch=best["epoch"], split="test", **result))
    torch.save(dict(**best, model=model.cpu().state_dict(), test=result, input_size=args.input_size,
                    architecture=args.architecture,
                    input_scale=args.input_scale, trim_recording=args.trim_recording,
                    window_ms=window, bin_ms=BIN_MS),
               output / "classifier.pt")
    weights_path.unlink()
    return dict(
        cnn_epochs_trained=best["epochs_trained"],
        cnn_selected_epoch=best["epoch"],
        cnn_validation_accuracy=best["validation"]["accuracy"],
        cnn_test_accuracy=result["accuracy"],
        test_samples=result["samples"],
    )


def plot_summary(rows, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    windows = [row["window_ms"] for row in rows]
    labels = [str(window) for window in windows]
    figure, (spikes, digits) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for key, name in (("test_f1", "F1"), ("test_precision", "Precision"), ("test_recall", "Recall")):
        spikes.plot(labels, [row[key] for row in rows], marker="o", label=name)
    digits.bar(labels, [row["cnn_test_accuracy"] for row in rows], color="#2563a6")
    digits.bar_label(digits.containers[0], labels=[f"{row['cnn_test_accuracy']:.1%}" for row in rows])
    spikes.legend()
    spikes.set_title("Exact-bin spike reconstruction")
    digits.set_title("Downstream SHD digit accuracy")
    for axis in (spikes, digits):
        axis.set(xlabel="Window duration (ms)", ylim=(0, 1.06))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output_models/readout-window-sweep"))
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--windows", nargs="+", type=int, default=WINDOWS, metavar="MS")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=min(torch.get_num_threads(), 4))
    parser.add_argument("--classifier-protocol", choices=CLASSIFIER_PROTOCOLS, default=DEFAULT_PROTOCOL)
    parser.add_argument("--max-epochs", type=int, help="Optional epoch cap for both stages")
    args = parser.parse_args()
    if len(set(args.windows)) != len(args.windows) or min(args.windows) < 1:
        parser.error("Window lengths must be distinct positive integers")
    if args.cpu_threads < 1 or (args.max_epochs is not None and args.max_epochs < 1):
        parser.error("CPU threads and any epoch cap must be positive")
    windows = sorted(args.windows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    data_dir = args.data_dir.expanduser().resolve()
    data = SHD(data_dir / "shd_train.h5", bin_ms=BIN_MS)
    test = SHD(data_dir / "shd_test.h5", bin_ms=BIN_MS)
    if len(data) < 2 or not len(test):
        parser.error("SHD needs at least two training recordings and one test recording")
    n_val = max(1, len(data) // 10)
    training, validation = random_split(
        data, [len(data) - n_val, n_val], generator=torch.Generator().manual_seed(args.seed),
    )
    cnn_args = argparse.Namespace(
        epochs=args.max_epochs, patience=PATIENCE, seed=args.seed, reconstruction_batch_size=16,
        **CLASSIFIER_PROTOCOLS[args.classifier_protocol],
    )
    try:
        check_classifier_memory(cnn_args, device, len(data))
    except ValueError as error:
        parser.error(str(error))
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), windows=windows, data_dir=data_dir, bin_ms=BIN_MS,
                  device=str(device), ae_patience=PATIENCE, cnn=vars(cnn_args),
                  train_indices=training.indices, validation_indices=validation.indices,
                  test_samples=len(test))
    (out / "run.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    ae_args = ["--data-dir", str(data_dir), "--bin-ms", str(BIN_MS),
               "--seed", str(args.seed), "--f1-patience", str(PATIENCE)]
    if args.max_epochs is not None:
        ae_args.extend(("--epochs", str(args.max_epochs)))

    rows = []
    fields = ["window_ms", "ae_epochs_trained", "ae_selected_epoch", "test_f1", "test_precision",
              "test_recall", "cnn_epochs_trained", "cnn_selected_epoch", "cnn_validation_accuracy",
              "cnn_test_accuracy", "test_samples"]
    with (out / "summary.csv").open("x", newline="") as file:
        summary = csv.DictWriter(file, fields)
        summary.writeheader()
        for window in windows:
            print(f"\nTraining {window} ms combined readout", flush=True)
            output = out / f"window-{window:02d}ms"
            run_ablation("combined", window=window, argv=[*ae_args, "--out", str(output)])
            checkpoint = torch.load(output / "best_f1.pt", map_location="cpu", weights_only=True)
            row = dict(
                window_ms=window,
                **reconstruction_metrics(output),
                **classify_reconstructions(checkpoint, output, training, validation, test, cnn_args, device),
            )
            rows.append(row)
            summary.writerow(row)
            file.flush()
            print(f"{window} ms: test spike F1 {row['test_f1']:.2%}, "
                  f"test digit accuracy {row['cnn_test_accuracy']:.2%}", flush=True)
    plot_summary(rows, out / "window_comparison.png")
    print(f"Comparison saved in {out}", flush=True)


if __name__ == "__main__":
    main()
