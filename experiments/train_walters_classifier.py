"""Compare SHD classification on original and reconstructed spike rasters.

Walters et al. (2026), section 5.2, trained a separate CNN on each input
representation. The layer settings come from SHD/model.py and SHD/CNNtrain.py
in the authors' SHD.zip (DOI 10.1016/j.neucom.2026.133759).
The default classifier uses the 700 × 600 raster with two extra convolution
and pooling blocks. Use --protocol walters for the published three blocks
or --protocol compact for the earlier 56 × 48 runs.
This evaluation selects checkpoints on validation data.

Run from the repository root: uv run -m experiments.train_walters_classifier
Pass --patience 5 to stop each CNN after five epochs without a new best
validation accuracy. Use --epochs as well to set an explicit upper bound.
"""

import argparse
import csv
import json
import math
import os
from itertools import count
from pathlib import Path

import matplotlib
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm.auto import tqdm

from shd_fsvae.data import SHD
from train import collate

from .readout_ablations import ReadoutAblationAE
from .train_global_spiking import GlobalSpikingAE


OUTPUT_MODELS = Path("output_models")
NUM_CLASSES = 20
SOURCE_LABELS = {
    "original": "Original SHD",
    "combined": "Combined spiking readout",
    "non_spiking_readout": "Non-spiking readout",
}
WALTERS_INPUT_SIZE = (700, 600)
CONV_CHANNELS = {
    "three-block": (80, 100, 80),
    "five-block": (80, 100, 80, 64, 32),
}
DEFAULT_PROTOCOL = "five-block"
CLASSIFIER_PROTOCOLS = {
    "five-block": dict(input_size=WALTERS_INPUT_SIZE, architecture="five-block", optimizer="sgd",
                       lr=0.01, batch_size=8, input_scale=1.0, output_bias="default", trim_recording=True),
    "walters": dict(input_size=WALTERS_INPUT_SIZE, optimizer="sgd", lr=0.01, batch_size=64,
                    input_scale=1.0, output_bias="default", trim_recording=True, architecture="three-block"),
    "compact": dict(input_size=(56, 48), optimizer="adam", lr=1e-3, batch_size=64,
                    input_scale=20.0, output_bias=5.0, trim_recording=False, architecture="three-block"),
}


def minimum_input_size(architecture):
    # Each unpadded 5 × 5 convolution and 2 × 2 pool maps n to (n - 4) // 2.
    return 5 * 2 ** len(CONV_CHANNELS[architecture]) - 4


class SHDClassifier(nn.Module):
    """The Walters SHD CNN, parameterised by raster height and width."""

    def __init__(self, input_size, architecture="three-block"):
        super().__init__()
        minimum = minimum_input_size(architecture)
        if min(input_size) < minimum:
            raise ValueError(f"The {architecture} CNN requires both input sides to be at least {minimum}")
        layers = []
        in_channels = 1
        height, width = input_size
        for out_channels in CONV_CHANNELS[architecture]:
            layers.extend((
                nn.Conv2d(in_channels, out_channels, kernel_size=5),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
            ))
            in_channels = out_channels
            height, width = (height - 4) // 2, (width - 4) // 2
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * height * width, 5000),
            nn.ReLU(),
            nn.Linear(5000, 512),
            nn.ReLU(),
            nn.Linear(512, NUM_CLASSES),
            nn.ReLU(),
        )

    def forward(self, rasters):
        return self.head(self.features(rasters))


@torch.no_grad()
def prepare_inputs(data, model, representation, threshold, args, device, title):
    """Cache resized rasters once so each CNN epoch reuses frozen reconstructions."""
    loader = DataLoader(data, batch_size=args.reconstruction_batch_size, collate_fn=collate)
    dtype = torch.float32 if args.input_size == WALTERS_INPUT_SIZE else torch.float16
    rasters = torch.empty((len(data), 1, *args.input_size), dtype=dtype)
    labels = torch.empty(len(data), dtype=torch.long)
    offset = 0
    for inputs, lengths, targets in tqdm(loader, desc=title):
        inputs, lengths = inputs.to(device), lengths.to(device)
        values = inputs if model is None else model(inputs, lengths)[0]
        if representation == "probabilities":
            values = values.sigmoid()
        elif representation == "thresholded":
            values = (values.sigmoid() >= threshold).float()
        valid = torch.arange(values.size(1), device=device) < lengths[:, None]
        values = values.masked_fill(~valid.unsqueeze(-1), 0)
        images = values.transpose(1, 2).unsqueeze(1).contiguous().cpu()
        if args.trim_recording:
            # The authors resize variable-length examples. Use the span of the
            # original recording for both its input and its reconstruction.
            active = inputs.bool().any(dim=2).cpu()
            resized_recordings = []
            for image, mask in zip(images, active):
                bins = mask.nonzero(as_tuple=True)[0]
                span = image[..., bins[0]:bins[-1] + 1] if len(bins) else image[..., :1]
                resized_recordings.append(resize_raster(span.unsqueeze(0), args.input_size))
            resized = torch.cat(resized_recordings)
        else:
            resized = resize_raster(images, args.input_size)
        end = offset + len(targets)
        rasters[offset:end].copy_(resized.mul_(args.input_scale))
        labels[offset:end].copy_(targets)
        offset = end
    return TensorDataset(rasters, labels)


def resize_raster(images, size):
    return F.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True)


def check_classifier_memory(args, device, recordings):
    if args.input_size != WALTERS_INPUT_SIZE:
        return
    height, width = args.input_size
    with torch.device("meta"):
        parameters = sum(param.numel() for param in SHDClassifier(args.input_size, args.architecture).parameters())
    # Parameter and gradient storage, SGD or Adam state, and the first
    # convolution's saved activations and pooling indices. Deeper feature
    # maps, temporary kernels, and the runtime add to this lower bound.
    parameter_bytes = parameters * 4 * (4 if args.optimizer == "adam" else 2)
    batch = min(args.batch_size, recordings)
    first_activation_bytes = batch * 80 * ((height - 4) * (width - 4) * 4
                                           + ((height - 4) // 2) * ((width - 4) // 2) * 8)
    training_bytes = parameter_bytes + first_activation_bytes
    cache_bytes = recordings * height * width * 4
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        required = training_bytes
        resource = f"{device} free memory"
    elif device.type in ("cpu", "mps") and hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        free_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        required = training_bytes + cache_bytes
        resource = "shared system memory" if device.type == "mps" else "system RAM"
    else:
        return
    if required > free_bytes:
        raise ValueError(
            f"The 700 × 600 run needs at least {required / 1024**3:.1f} GiB of {resource} "
            f"with this batch and data cache, before deeper activations and runtime overhead. "
            f"Detected {free_bytes / 1024**3:.1f} GiB. Use a machine with more memory."
        )


def run_epoch(model, loader, device, optimizer=None, predictions=None, *, title=None):
    model.train(optimizer is not None)
    totals = torch.zeros(2, device=device)
    with torch.set_grad_enabled(optimizer is not None), tqdm(
        loader, desc=title, unit="batch", mininterval=1.0, disable=title is None,
    ) as batches:
        for rasters, labels in batches:
            rasters = rasters.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            labels = labels.to(device)
            logits = model(rasters)
            loss = F.cross_entropy(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            totals[0] += loss.detach() * len(labels)
            predicted = logits.detach().argmax(dim=1)
            totals[1] += (predicted == labels).sum()
            if predictions is not None:
                predictions.extend(zip(labels.tolist(), predicted.tolist()))
    loss, accuracy = (totals / len(loader.dataset)).tolist()
    return dict(loss=loss, accuracy=accuracy, samples=len(loader.dataset))


def train_classifier(source, inputs, train_indices, val_indices, args, device, metrics, metrics_file,
                     checkpoint_path):
    print(f"{source}: training {args.architecture} classifier on {device} "
          f"({len(train_indices):,} train, {len(val_indices):,} validation, batch size {args.batch_size})",
          flush=True)
    torch.manual_seed(args.seed)
    initial_device = device if args.input_size == WALTERS_INPUT_SIZE else torch.device("cpu")
    with torch.device(initial_device):
        model = SHDClassifier(args.input_size, args.architecture).to(device=device, memory_format=torch.channels_last)
    if args.output_bias != "default":
        # Start all classes in the active region of the published final ReLU.
        nn.init.constant_(model.head[-2].bias, float(args.output_bias))
    optimizer_type = torch.optim.Adam if args.optimizer == "adam" else torch.optim.SGD
    optimizer = optimizer_type(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    training = DataLoader(Subset(inputs, train_indices), batch_size=args.batch_size,
                          shuffle=True, generator=generator)
    validation = DataLoader(Subset(inputs, val_indices), batch_size=args.batch_size)
    best_score = (-math.inf, -math.inf)
    stale_epochs = 0
    epochs = count(1) if args.epochs is None else range(1, args.epochs + 1)
    for epoch in epochs:
        epoch_label = str(epoch) if args.epochs is None else f"{epoch}/{args.epochs}"
        train_result = run_epoch(model, training, device, optimizer,
                                 title=f"{source} epoch {epoch_label} train")
        val_result = run_epoch(model, validation, device,
                               title=f"{source} epoch {epoch_label} validation")
        metrics.writerow(dict(source=source, epoch=epoch, split="train", **train_result))
        metrics.writerow(dict(source=source, epoch=epoch, split="validation", **val_result))
        metrics_file.flush()
        score = (val_result["accuracy"], -val_result["loss"])
        stale_epochs = 0 if score[0] > best_score[0] else stale_epochs + 1
        if score > best_score:
            best_score = score
            best = dict(epoch=epoch, validation=val_result)
            torch.save(model.state_dict(), checkpoint_path)
        print(f"{source} {epoch_label}  train {train_result['accuracy']:.2%}  "
              f"validation {val_result['accuracy']:.2%}", flush=True)
        if args.patience is not None and stale_epochs >= args.patience:
            print(f"{source} stopped at epoch {epoch} after {stale_epochs} epochs without "
                  "higher validation accuracy", flush=True)
            break
    best["epochs_trained"] = epoch
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state)
    return model, best


def plot_comparison(out, confusions, source_labels):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    with (out / "metrics.csv").open(newline="") as file:
        metrics = list(csv.DictReader(file))
    with (out / "summary.csv").open(newline="") as file:
        summary = {row["source"]: row for row in csv.DictReader(file)}

    figure, (accuracy, loss, test) = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    colors = plt.get_cmap("tab10").colors
    for index, (source, label) in enumerate(source_labels.items()):
        color = colors[index % len(colors)]
        for split, style in (("train", "--"), ("validation", "-")):
            rows = [row for row in metrics if row["source"] == source and row["split"] == split]
            epochs = [int(row["epoch"]) for row in rows]
            accuracy.plot(epochs, [float(row["accuracy"]) for row in rows], style, color=color)
            loss.plot(epochs, [float(row["loss"]) for row in rows], style, color=color,
                      label=label if split == "validation" else None)
        row = summary[source]
        accuracy.scatter(int(row["epoch"]), float(row["validation_accuracy"]), color=color, zorder=3)
    figure.suptitle("SHD digit classification", fontsize=16)
    accuracy.set(title="Accuracy by epoch", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    accuracy.yaxis.set_major_formatter(PercentFormatter(1))
    loss.set(title="Loss by epoch", xlabel="Epoch", ylabel="Cross-entropy")
    loss.legend(loc="upper right", fontsize=8)
    accuracy.plot([], [], "--", color="0.4", label="Train")
    accuracy.plot([], [], "-", color="0.4", label="Validation")
    accuracy.scatter([], [], color="0.4", label="Selected epoch")
    accuracy.legend(loc="lower right", fontsize=8)
    scores = [float(summary[source]["test_accuracy"]) for source in source_labels]
    bars = test.barh(list(source_labels.values()), scores, color=colors)
    test.invert_yaxis()
    test.bar_label(bars, labels=[f"{score:.1%}" for score in scores], padding=4)
    test.set(title="Official test set", xlabel="Accuracy", xlim=(0, 1.12))
    test.set_xticks([0, .25, .5, .75, 1])
    test.xaxis.set_major_formatter(PercentFormatter(1))
    for axis in (accuracy, loss, test):
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(out / "classifier_comparison.png", dpi=180)
    plt.close(figure)

    columns = min(len(source_labels), 3)
    n_rows = math.ceil(len(source_labels) / columns)
    figure, axes = plt.subplots(n_rows, columns, figsize=(4.3 * columns, 4.2 * n_rows),
                                sharey=True, squeeze=False, layout="constrained")
    figure.suptitle("SHD test confusion matrices")
    for axis, (source, label) in zip(axes.flat, source_labels.items()):
        counts = confusions[source]
        support = counts.sum(dim=1, keepdim=True)
        fractions = (counts / support.clamp_min(1)).masked_fill(support == 0, float("nan"))
        raster = axis.imshow(fractions, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        axis.set(title=label, xlabel="Predicted class", xticks=range(0, NUM_CLASSES, 2),
                 yticks=range(0, NUM_CLASSES, 2))
    for axis in axes[:, 0]:
        axis.set_ylabel("True class")
    for axis in list(axes.flat)[len(source_labels):]:
        axis.set_visible(False)
    colorbar = figure.colorbar(raster, ax=list(axes.flat)[:len(source_labels)], format=PercentFormatter(1))
    colorbar.set_label("Share of true class")
    figure.savefig(out / "classifier_confusions.png", dpi=180)
    plt.close(figure)


def _build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--out", type=Path, default=OUTPUT_MODELS / "walters-classifier")
    parser.add_argument("--combined-checkpoint", type=Path,
                        default=OUTPUT_MODELS / "global-readout-combined-1ms-224/best_f1.pt")
    parser.add_argument("--non-spiking-checkpoint", type=Path,
                        default=OUTPUT_MODELS / "global-spiking-1ms-224/best_f1.pt")
    parser.add_argument("--non-spiking-output", choices=("thresholded", "probabilities"),
                        default="thresholded", help="Use the checkpoint threshold or sigmoid probabilities")
    parser.add_argument("--sweep-dir", type=Path,
                        help="Also classify reconstructions from every saved window checkpoint in this directory")
    parser.add_argument("--protocol", choices=CLASSIFIER_PROTOCOLS, default=DEFAULT_PROTOCOL)
    parser.add_argument("--epochs", type=int,
                        help="Maximum epochs. Defaults to 30 when --patience is omitted")
    parser.add_argument("--patience", type=int,
                        help="Stop after this many epochs without higher validation accuracy")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--reconstruction-batch-size", type=int, default=4)
    parser.add_argument("--optimizer", choices=("adam", "sgd"))
    parser.add_argument("--lr", type=float, help="Defaults to 0.001 for Adam or 0.01 for SGD")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="PyTorch device: cpu, cuda, cuda:N or mps")
    parser.add_argument("--cpu-threads", type=int, default=min(torch.get_num_threads(), 4))
    parser.add_argument("--input-size", metavar=("CHANNELS", "TIME"), nargs=2, type=int,
                        help="Override the selected protocol's raster size")
    parser.add_argument("--input-scale", type=float,
                        help="Common multiplier after resizing to compensate for sparse averaged inputs")
    parser.add_argument("--output-bias",
                        help="Initial shared bias before the final ReLU, or 'default' for PyTorch initialization")
    parser.add_argument("--limit", type=int, help="Cap each split at this many recordings for a smoke run")
    return parser


def _apply_protocol_defaults(args, parser):
    """Apply the selected protocol before validating command-line overrides."""
    for key, value in CLASSIFIER_PROTOCOLS[args.protocol].items():
        if key != "lr" and getattr(args, key, None) is None:
            setattr(args, key, value)
    if args.epochs is None and args.patience is None:
        args.epochs = 30
    if (args.epochs is not None and args.epochs < 1) or (args.patience is not None and args.patience < 1):
        parser.error("--epochs and --patience must be positive when specified")
    if args.lr is None:
        args.lr = 1e-3 if args.optimizer == "adam" else 1e-2
    if min(args.batch_size, args.reconstruction_batch_size, args.cpu_threads) < 1 or \
            not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Batch sizes, CPU threads and learning rate must be positive")
    minimum = minimum_input_size(args.architecture)
    if min(args.input_size) < minimum:
        parser.error(f"The {args.architecture} CNN requires both input sides to be at least {minimum}")
    args.input_size = tuple(args.input_size)
    if not math.isfinite(args.input_scale) or args.input_scale <= 0:
        parser.error("--input-scale must be finite and positive")
    if args.output_bias != "default":
        try:
            args.output_bias = float(args.output_bias)
            if not math.isfinite(args.output_bias):
                raise ValueError
        except ValueError:
            parser.error("--output-bias must be finite or 'default'")
    if args.limit is not None and args.limit < 2:
        parser.error("--limit must be at least 2")


def _select_device(args, parser):
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    if device.type == "cuda":
        device_count = torch.cuda.device_count()
        if not torch.cuda.is_available() or device_count == 0:
            parser.error("CUDA is unavailable in this PyTorch environment. "
                         "Use --device mps for an available Apple GPU or --device cpu.")
        if device.index is not None and device.index >= device_count:
            parser.error(f"CUDA device index {device.index} is unavailable; found {device_count} device(s)")
    elif device.type == "mps":
        if not torch.backends.mps.is_available():
            parser.error("Apple GPU support (MPS) is unavailable in this PyTorch environment. Use --device cpu.")
        if device.index not in (None, 0):
            parser.error("Use --device mps or --device mps:0 for the Apple GPU")
    elif device.type != "cpu":
        parser.error("--device must select a CPU, CUDA GPU or Apple GPU (MPS)")
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    return device


def _load_checkpoints(args, parser):
    checkpoint_paths = {
        "combined": args.combined_checkpoint.expanduser(),
        "non_spiking_readout": args.non_spiking_checkpoint.expanduser(),
    }
    source_labels = dict(SOURCE_LABELS)
    if args.sweep_dir is not None:
        sweep_paths = sorted(args.sweep_dir.expanduser().glob("window-*ms/best_f1.pt"))
        if not sweep_paths:
            parser.error(f"No saved window checkpoints found in {args.sweep_dir}")
        for path in sweep_paths:
            source = path.parent.name
            checkpoint_paths[source] = path
            source_labels[source] = f"Sweep, {int(source[7:-2])} ms"
    checkpoints = {source: torch.load(path, map_location="cpu", weights_only=True)
                   for source, path in checkpoint_paths.items()}
    combined = checkpoints["combined"]
    non_spiking = checkpoints["non_spiking_readout"]
    if not combined.get("spiking_readout") or non_spiking.get("spiking_readout"):
        parser.error("Expected a combined spiking readout and a non-spiking readout checkpoint")
    bin_ms, steps = combined["bin_ms"], combined["steps"]
    for source, checkpoint in checkpoints.items():
        if (bin_ms, steps) != (checkpoint["bin_ms"], checkpoint["steps"]):
            parser.error(f"{source} uses a different SHD time bin or recording length")
        if source.startswith("window-") and (
            not checkpoint.get("spiking_readout") or checkpoint["config"]["window"] != int(source[7:-2])
        ):
            parser.error(f"{source} does not match its saved spiking window configuration")
    threshold = non_spiking.get("threshold", 0.5)
    if not 0 < threshold < 1:
        parser.error("The non-spiking checkpoint must have a probability threshold between zero and one")
    return checkpoints, checkpoint_paths, source_labels, threshold


def main():
    parser = _build_parser()
    args = parser.parse_args()
    _apply_protocol_defaults(args, parser)
    device = _select_device(args, parser)
    checkpoints, checkpoint_paths, source_labels, threshold = _load_checkpoints(args, parser)
    combined = checkpoints["combined"]
    non_spiking = checkpoints["non_spiking_readout"]
    bin_ms, steps = combined["bin_ms"], combined["steps"]
    data_dir = args.data_dir.expanduser()
    training = SHD(data_dir / "shd_train.h5", steps=steps, bin_ms=bin_ms)
    test = SHD(data_dir / "shd_test.h5", steps=steps, bin_ms=bin_ms)
    if len(training) < 2 or len(test) == 0:
        parser.error("SHD needs at least two training samples and one test sample")
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(args.seed)).tolist()
    n_val = max(1, len(training) // 10)
    train_indices, val_indices = order[:-n_val][:args.limit], order[-n_val:][:args.limit]
    test_indices = list(range(len(test)))[:args.limit]
    # Cache the selected train and validation samples in HDF5 index order.
    selected = sorted(train_indices + val_indices)
    positions = {index: pos for pos, index in enumerate(selected)}
    train_data = Subset(training, selected)
    test_data = Subset(test, test_indices)
    try:
        check_classifier_memory(args, device, len(train_data))
    except ValueError as error:
        parser.error(str(error))

    sources = [("original", None, "native")]
    for source, checkpoint in checkpoints.items():
        spiking = checkpoint.get("spiking_readout", False)
        model_type = ReadoutAblationAE if spiking else GlobalSpikingAE
        autoencoder = model_type(**checkpoint["config"])
        autoencoder.load_state_dict(checkpoint["model"])
        sources.append((source, autoencoder, "native" if spiking else args.non_spiking_output))

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    run_config = dict(
        vars(args), bin_ms=bin_ms, steps=training.steps, threshold=threshold,
        architecture_source="Walters et al. (2026), SHD.zip/SHD/model.py and CNNtrain.py",
        combined_epoch=combined["epoch"], non_spiking_epoch=non_spiking["epoch"],
        combined_seed=combined.get("seed"), non_spiking_seed=non_spiking.get("seed"),
        reconstruction_checkpoints={source: dict(path=checkpoint_paths[source], epoch=ckpt["epoch"],
                                                 window_bins=ckpt["config"]["window"])
                                    for source, ckpt in checkpoints.items()},
        train_indices=train_indices, validation_indices=val_indices, test_indices=test_indices,
    )
    with (out / "run.json").open("x") as file:
        json.dump(run_config, file, indent=2, default=str)

    confusions = {}
    with (
        (out / "metrics.csv").open("x", newline="") as metrics_file,
        (out / "summary.csv").open("x", newline="") as summary_file,
        (out / "predictions.csv").open("x", newline="") as predictions_file,
        (out / "per_class.csv").open("x", newline="") as class_file,
    ):
        metrics = csv.DictWriter(metrics_file, ["source", "epoch", "split", "loss", "accuracy", "samples"])
        summary = csv.DictWriter(summary_file, ["source", "epoch", "epochs_trained",
                                                "validation_accuracy", "test_accuracy",
                                                "test_loss", "test_samples", "test_correct",
                                                "gap_vs_original_pp"])
        predictions_writer = csv.writer(predictions_file)
        class_writer = csv.writer(class_file)
        metrics.writeheader()
        summary.writeheader()
        predictions_writer.writerow(["source", "test_index", "label", "prediction"])
        class_writer.writerow(["source", "class", "samples", "correct", "recall"])
        for source, autoencoder, representation in sources:
            if autoencoder is not None:
                autoencoder.to(device).eval().requires_grad_(False)
            inputs = prepare_inputs(train_data, autoencoder, representation, threshold, args, device,
                                    f"{source} train/validation rasters")
            best_weights = out / f".{source}-best.pt"
            model, best = train_classifier(source, inputs, [positions[i] for i in train_indices],
                                           [positions[i] for i in val_indices], args, device, metrics,
                                           metrics_file, best_weights)
            del inputs
            test_inputs = prepare_inputs(test_data, autoencoder, representation, threshold, args, device,
                                         f"{source} test rasters")
            predictions = []
            test_result = run_epoch(model, DataLoader(test_inputs, batch_size=args.batch_size),
                                    device, predictions=predictions, title=f"{source} classifier test")
            del test_inputs
            if autoencoder is not None:
                autoencoder.cpu()

            predictions_writer.writerows((source, index, label, pred)
                                         for index, (label, pred) in zip(test_indices, predictions, strict=True))
            labels, guesses = torch.tensor(predictions).T
            counts = (labels * NUM_CLASSES + guesses).bincount(minlength=NUM_CLASSES**2)
            counts = counts.reshape(NUM_CLASSES, NUM_CLASSES)
            confusions[source] = counts
            correct = counts.diag().tolist()
            support = counts.sum(dim=1).tolist()
            class_writer.writerows((source, label, n, hits, hits / n if n else "")
                                   for label, (n, hits) in enumerate(zip(support, correct)))
            if source == "original":
                original_accuracy = test_result["accuracy"]
            metrics.writerow(dict(source=source, epoch=best["epoch"], split="test", **test_result))
            gap = 100 * (test_result["accuracy"] - original_accuracy)
            summary.writerow(dict(source=source, epoch=best["epoch"], epochs_trained=best["epochs_trained"],
                                  validation_accuracy=best["validation"]["accuracy"],
                                  test_accuracy=test_result["accuracy"], test_loss=test_result["loss"],
                                  test_samples=test_result["samples"], test_correct=sum(correct),
                                  gap_vs_original_pp=gap))
            torch.save(dict(**best, model=model.state_dict(), source=source, test=test_result, confusion=counts,
                            bin_ms=bin_ms, steps=training.steps, input_size=args.input_size,
                            architecture=args.architecture,
                            input_scale=args.input_scale, trim_recording=args.trim_recording,
                            representation=representation,
                            threshold=threshold if representation == "thresholded" else None),
                       out / f"{source}.pt")
            best_weights.unlink()
            del model
            metrics_file.flush()
            summary_file.flush()
            predictions_file.flush()
            class_file.flush()
            print(f"{source} test {test_result['accuracy']:.2%} ({gap:+.2f} pp vs original)", flush=True)
    plot_comparison(out, confusions, source_labels)
    print(f"Comparison saved in {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
