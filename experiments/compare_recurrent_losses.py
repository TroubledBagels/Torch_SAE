"""Compare the legacy and combined readout losses on the same recurrent SHD SAE.

Run with uv run -m experiments.compare_recurrent_losses.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm.auto import tqdm

from FreezeTrain import van_rossum_loss_count
from shd_fsvae.data import DEFAULT_DURATION_MS, SHD
from utils.DECOLLE import nearby_reconstruction_metrics, reconstruction_metrics
from utils.Network import RecurrentSpikingAutoencoder

from .losses import target_normalised_spike_loss, voltage_bce


MODEL_CONFIG = dict(input_size=700, recurrent_size=140, encoder_sizes=[313],
                    decoder_sizes=[313], beta=0, multiply_weights=True, threshold=0.5)
LOSS_CONFIG = {
    "van_rossum": dict(tau=10.0, count_weight=0.0),
    "combined_readout": dict(fn_weight=2.0, voltage_weight=0.5, positive_weight=4.0),
}


def build_model(seed):
    torch.manual_seed(seed)
    model = RecurrentSpikingAutoencoder(**MODEL_CONFIG)
    # The legacy script applies a second 10x scaling to these weights.
    with torch.no_grad():
        for layer in (*model.encoder_layers, *model.decoder_layers):
            layer.weight.mul_(10)
    return model


def training_loss(model, target, variant):
    settings = LOSS_CONFIG[variant]
    if variant == "van_rossum":
        return van_rossum_loss_count(model(target), target, **settings)

    margins = []

    def record_margin(cell, _inputs, output):
        _, membrane = output
        # The legacy LIF uses delayed reset, so this is the voltage used to fire.
        margins.append(membrane - cell.threshold)

    with model.output_lif.register_forward_hook(record_margin):
        spikes = model(target).transpose(1, 2)
    target = target.transpose(1, 2)
    voltage = torch.stack(margins, dim=1)
    # The SHD loader returns fixed-length rasters. Every bin is observed.
    valid = torch.ones_like(target[:, :, 0], dtype=torch.bool)
    spike_loss = target_normalised_spike_loss(spikes, target, valid, settings["fn_weight"])
    voltage_loss = voltage_bce(voltage, target, valid, settings["positive_weight"])
    return spike_loss + settings["voltage_weight"] * voltage_loss


def train_epoch(model, loader, optimizer, variant, device, title):
    model.train()
    loss_sum = torch.zeros((), device=device)
    for rasters, _, _ in tqdm(loader, desc=title, leave=False):
        target = rasters.to(device).transpose(1, 2)
        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, target, variant)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {title}")
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * len(target)
    return loss_sum.item() / len(loader.dataset)


def scores(precision_hits, predictions, recall_hits, targets):
    precision = precision_hits / max(1, predictions)
    recall = recall_hits / max(1, targets)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(precision=precision, recall=recall, f1=f1)


@torch.no_grad()
def evaluate(model, loader, device, tolerance, title):
    model.eval()
    exact = torch.zeros(3, dtype=torch.int64, device=device)
    nearby = torch.zeros(4, dtype=torch.int64, device=device)
    for rasters, _, _ in tqdm(loader, desc=title, leave=False):
        target = rasters.to(device).transpose(1, 2)
        spikes = model(target)
        exact += torch.stack(reconstruction_metrics(spikes, target))
        nearby += torch.stack(nearby_reconstruction_metrics(spikes, target, tolerance)).long()
    hits, false_positives, misses = exact.tolist()
    exact_scores = scores(hits, hits + false_positives, hits, hits + misses)
    nearby_scores = scores(*nearby.tolist())
    return {**{f"exact_{key}": value for key, value in exact_scores.items()},
            **{f"nearby_{key}": value for key, value in nearby_scores.items()}}


def run_variant(args, seed, variant, datasets, device, out):
    training, validation, testing = datasets
    training_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                                 generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(validation, batch_size=args.batch_size)
    test_loader = DataLoader(testing, batch_size=args.batch_size)
    model = build_model(seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    out.mkdir(parents=True)
    best_path = out / "best_f1.pt"
    best_f1 = -1.0
    with (out / "metrics.csv").open("w", newline="") as file:
        for epoch in range(1, args.epochs + 1):
            title = f"Seed {seed} {variant} {epoch}/{args.epochs}"
            loss = train_epoch(model, training_loader, optimizer, variant, device, title)
            metrics = evaluate(model, validation_loader, device, args.tolerance_ms, "Validation")
            row = dict(epoch=epoch, train_loss=loss,
                       **{f"validation_{key}": value for key, value in metrics.items()})
            if epoch == 1:
                writer = csv.DictWriter(file, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            if metrics["exact_f1"] > best_f1:
                best_f1 = metrics["exact_f1"]
                torch.save(dict(model=model.state_dict(), model_config=MODEL_CONFIG,
                                variant=variant, seed=seed, epoch=epoch, validation=metrics),
                           best_path)
            print(f"{title} | validation F1 {best_f1:.2%} best, "
                  f"{metrics['exact_f1']:.2%} exact, {metrics['nearby_f1']:.2%} nearby", flush=True)

    best = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best["model"])
    test = evaluate(model, test_loader, device, args.tolerance_ms, "Official test")
    return dict(seed=seed, variant=variant, best_epoch=best["epoch"],
                **{f"validation_{key}": value for key, value in best["validation"].items()},
                **{f"test_{key}": value for key, value in test.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--out", type=Path, default=Path("output_models/recurrent-loss-comparison"))
    parser.add_argument("--epochs", type=int, default=30, help="Fixed budget per loss and seed")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=DEFAULT_DURATION_MS,
                        help="Recording length in 1 ms bins")
    parser.add_argument("--tolerance-ms", type=int, default=1,
                        help="Maximum timing error on the same channel for nearby F1")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.steps, args.threads) < 1:
        parser.error("Epochs, batch size, steps and threads must be positive.")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.tolerance_ms < 0:
        parser.error("Use a positive learning rate and a nonnegative timing tolerance.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds.")

    data_dir = args.data_dir.expanduser()
    train_path, test_path = (data_dir / name for name in ("shd_train.h5", "shd_test.h5"))
    for path in (train_path, test_path):
        if not path.is_file():
            parser.error(f"Missing dataset file {path}")
    train, test = (SHD(path, steps=args.steps) for path in (train_path, test_path))
    if len(train) < 2 or not len(test):
        parser.error("Need at least two training recordings and one test recording.")
    validation_size = max(1, len(train) // 10)
    training, validation = random_split(train, [len(train) - validation_size, validation_size],
                                        generator=torch.Generator().manual_seed(args.split_seed))
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = args.out.expanduser()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {out}. Choose a fresh --out directory.")
    config = dict(vars(args), device=str(device), bin_ms=1, model=MODEL_CONFIG, losses=LOSS_CONFIG)
    (out / "run.json").write_text(json.dumps(config, default=str, indent=2) + "\n")

    with (out / "summary.csv").open("w", newline="") as file:
        writer = None
        for seed in args.seeds:
            for variant in LOSS_CONFIG:
                row = run_variant(args, seed, variant, (training, validation, test),
                                  device, out / f"seed-{seed}" / variant)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                print(f"Seed {seed} {variant} | test F1 {row['test_exact_f1']:.2%} exact, "
                      f"{row['test_nearby_f1']:.2%} nearby", flush=True)


if __name__ == "__main__":
    main()
