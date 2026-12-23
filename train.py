"""Train an SHD autoencoder selected by --model."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
from tqdm.auto import tqdm

from shd_fsvae.data import DEFAULT_DURATION_MS, SHD
from shd_fsvae.model import SHDFSVAE, RecurrentSHDFSVAE
from temporal_vq_shd.model import TemporalVQVAE
from temporal_vq_shd.views import save_gradient_view, save_raster

DEFAULT_MODEL = "temporal-vqvae"
VQ_RECON_LOSS = "mse"  # mse, l1, or bce
MAX_DENSITY_WEIGHT = 4.0  # Set to 1.0 for unweighted reconstruction.
FS_CONFIG = dict(hidden=128, latent=32, candidates=8)
MODELS = {
    "fsvae": (SHDFSVAE, FS_CONFIG),
    "recurrent-fsvae": (RecurrentSHDFSVAE, FS_CONFIG),
    "temporal-vqvae": (TemporalVQVAE, dict(window=8, bands=7, hidden=64, features=16, codes=256)),
}


class DensitySchedule:
    """Halve excess density weighting after consecutive stalled validation epochs."""

    def __init__(self, loss_patience):
        if loss_patience < 1:
            raise ValueError("loss_patience must be at least 1")
        self.patience = loss_patience
        self.strength = 1.0
        self.best_gap = float("inf")
        self.stalled = 0

    def update(self, gap):
        # Absolute density units: 0.0001 is 0.01 percentage points.
        if gap < self.best_gap - 1e-4:
            self.best_gap = gap
            self.stalled = 0
        else:
            self.stalled += 1
            if self.stalled >= self.patience:
                self.strength *= 0.5
                self.stalled = 0


def collate(batch):
    rasters, labels, _ = zip(*batch)
    lengths = torch.tensor([len(r) for r in rasters])
    if (lengths == 0).any():
        raise ValueError("An empty recording has no time bins to reconstruct.")
    return pad_sequence(rasters, batch_first=True), lengths, torch.tensor(labels)


def forward_loss(model, x, lengths, valid, density_strength=1.0):
    if isinstance(model, TemporalVQVAE):
        logits, _, code_loss, commitment = model(x, lengths)
        aux = code_loss + 0.25 * commitment
    else:
        logits, q, p, _ = model(x)
        delta = q.mean(-1) - p.mean(-1)
        trace = torch.zeros_like(delta[:, 0])
        energies = []
        for frame in delta.unbind(1):
            trace = trace + (frame - trace) / 2
            energies.append(trace.square().mean(-1))
        aux = (torch.stack(energies, 1) * valid).sum() / valid.sum()

    recon_name = VQ_RECON_LOSS if isinstance(model, TemporalVQVAE) else "bce"
    recon = weighted_reconstruction(logits, x.detach(), valid, recon_name, density_strength)
    return logits, recon, aux


def weighted_reconstruction(logits, target, valid, kind, density_strength=1.0):
    if kind == "bce":
        errors = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    elif kind == "mse":
        errors = F.mse_loss(logits.sigmoid(), target, reduction="none")
    elif kind == "l1":
        errors = F.l1_loss(logits.sigmoid(), target, reduction="none")
    else:
        raise ValueError(f"Unknown reconstruction loss: {kind}")

    # Ratios are per recording, so padding and the other recordings in a
    # minibatch do not affect a recording's weights. One pseudocount handles silence.
    observed = valid.unsqueeze(-1)
    with torch.no_grad():
        true_spike = target.bool()
        predicted = ((logits >= 0) & observed).sum((1, 2), keepdim=True)
        actual = (true_spike & observed).sum((1, 2), keepdim=True)
        ratio = ((actual + 1.0) / (predicted + 1.0)).sqrt()
        positive = ratio.clamp(1.0, MAX_DENSITY_WEIGHT)
        negative = ratio.reciprocal().clamp(1.0, MAX_DENSITY_WEIGHT)
        base_weights = torch.where(true_spike, positive, negative)
        weights = 1.0 + density_strength * (base_weights - 1.0)

    return (errors * weights * observed).sum() / (valid.sum() * target.size(-1))


def gradient_view(model, dataset, device, path, epoch, seed, density_strength=1.0):
    # Differentiate the model input while treating the reconstruction target as fixed.
    model.eval()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    raster, label, cropped = dataset[0]
    x = raster.unsqueeze(0).to(device).requires_grad_()
    lengths = torch.tensor([len(raster)], device=device)
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
    logits, recon, aux = forward_loss(model, x, lengths, valid, density_strength)
    loss = recon + aux
    loss.backward()
    save_gradient_view(model, raster, logits, x.grad, dataset.bin_ms, path, epoch, label, cropped, loss)


def run_epoch(model, loader, device, title, optimizer=None, raster_path=None, bin_ms=1.0, density_strength=1.0):
    model.train(optimizer is not None)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    frames = hits = predicted = actual = 0
    quantized = isinstance(model, TemporalVQVAE)
    recon_name = VQ_RECON_LOSS if quantized else "bce"
    aux_name = "vq" if quantized else "psp"
    with torch.set_grad_enabled(optimizer is not None), tqdm(loader, desc=title, unit="batch") as bar:
        for x, lengths, labels in bar:
            x, lengths = x.to(device), lengths.to(device)
            valid = torch.arange(x.size(1), device=device)[None, :] < lengths[:, None]
            logits, recon, aux = forward_loss(model, x, lengths, valid, density_strength)
            loss = recon + aux
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            with torch.no_grad():
                mask = (logits >= 0) & valid.unsqueeze(-1)
                target = x.bool() & valid.unsqueeze(-1)
                if frames == 0 and raster_path is not None:
                    n = int(lengths[0])
                    example = target[0, :n].cpu(), mask[0, :n].cpu(), int(labels[0])
                hits += (mask & target).sum().item()
                predicted += mask.sum().item()
                actual += target.sum().item()
                count = int(lengths.sum())
                frames += count
                totals += count * torch.stack((recon, aux)).detach()
                mean_recon, mean_aux = (totals / frames).tolist()
                f1 = 2 * hits / max(1, predicted + actual)
                cells_seen = frames * x.size(-1)
                bar.set_postfix({
                    "loss": f"{mean_recon + mean_aux:.4f}",
                    f"weighted_{recon_name}": f"{mean_recon:.4f}",
                    aux_name: f"{mean_aux:.4f}",
                    "F1": f"{f1:.4f}",
                    "output_density": f"{predicted / cells_seen:.3%}",
                    "target_density": f"{actual / cells_seen:.3%}",
                })
    if frames == 0:
        raise ValueError("Empty split")
    if raster_path is not None:
        save_raster(*example, bin_ms, title, f1, raster_path)
    return mean_recon + mean_aux, f1, abs(predicted - actual) / cells_seen


def evaluate(model, loader, device, title, path, bin_ms, seed):
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        return run_epoch(model, loader, device, title, raster_path=path, bin_ms=bin_ms)


def train(args):
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0:
        raise ValueError("epochs, batch size and learning rate must be positive")
    schedule = DensitySchedule(args.loss_patience)
    seed = 42
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = args.data_dir.expanduser()
    data = SHD(data_dir / "shd_train.h5", steps=args.steps, bin_ms=args.bin_ms)
    test = SHD(data_dir / "shd_test.h5", steps=args.steps, bin_ms=args.bin_ms)
    if len(data) < 2 or len(test) < 1:
        raise ValueError("Need at least two training recordings and one test recording")
    n_val = max(1, len(data) // 10)
    training, validation = random_split(data, [len(data) - n_val, n_val],
                                        generator=torch.Generator().manual_seed(seed))
    loader_args = dict(batch_size=args.batch_size, collate_fn=collate)
    training = DataLoader(training, shuffle=True, generator=torch.Generator().manual_seed(seed),
                          **loader_args)
    validation = DataLoader(validation, **loader_args)

    model_type, config = MODELS[args.model]
    model = model_type(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    out = args.output_dir.expanduser() / args.model
    out.mkdir(parents=True, exist_ok=True)
    validation_dir = out / "validation_rasters"
    validation_dir.mkdir(exist_ok=True)
    checkpoint = out / "best.pt"
    best, best_epoch = float("-inf"), 0
    for epoch in range(1, args.epochs + 1):
        run_epoch(model, training, device, f"Train {epoch}/{args.epochs}", optimizer,
                  density_strength=schedule.strength)
        # Use the original fixed weighting for comparable validation scores.
        score, f1, gap = evaluate(model, validation, device, f"Validation {epoch}",
                                  validation_dir / f"validation_epoch_{epoch:03d}.png", args.bin_ms, seed)
        if score > best:
            best, best_epoch = score, epoch
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(dict(model_name=args.model, config=config, model=model.state_dict(), epoch=epoch,
                            steps=args.steps, bin_ms=args.bin_ms, validation_loss=score,
                            validation_f1=f1, loss_patience=args.loss_patience,
                            train_density_strength=schedule.strength, validation_density_gap=gap,
                            max_density_weight=MAX_DENSITY_WEIGHT,
                            recon_loss=VQ_RECON_LOSS if args.model == "temporal-vqvae" else "bce"), tmp)
            tmp.replace(checkpoint)
        old_strength = schedule.strength
        schedule.update(gap)
        if schedule.strength < old_strength:
            tqdm.write(f"Density plateau: strength {old_strength:g} -> {schedule.strength:g} for the next epoch")
        tqdm.write(f"Epoch {epoch}: density gap {gap:.3%}, validation loss {score:.5f}, F1 {f1:.4f}, best epoch {best_epoch}")

    if best_epoch == 0:
        raise RuntimeError("No finite validation loss")
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    score, f1, _ = evaluate(model, DataLoader(test, **loader_args), device, f"Test · epoch {best_epoch}",
                            out / "test_best.png", args.bin_ms, seed)
    gradient_view(model, test, device, out / "gradient_view.html", best_epoch, seed, saved["train_density_strength"])
    tqdm.write(f"Test loss {score:.5f}, micro-F1 {f1:.4f}. Outputs: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--output-dir", type=Path, default=Path("output_models"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--loss-patience", "--loss_patience", type=int, default=5,
                        help="Validation epochs without density-gap improvement before halving extra weighting")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bin-ms", type=float, default=5.0)
    parser.add_argument(
        "--steps", type=int, default=None,
        help=f"Fixed window in bins. Defaults to {DEFAULT_DURATION_MS} ms rounded to whole bins.",
    )
    train(parser.parse_args())
