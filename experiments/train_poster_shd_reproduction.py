"""Reproduce the SHD poster's documented method, with explicit local defaults.

The figures give 100 timesteps over about 1.4 s, layer widths, pre-linear
normalisation, dropout, learnable decays, BCE, AdamW, OneCycleLR, clipping,
validation-loss stopping, and the augmentation magnitudes. See --help for
choices where the figures leave details open.
"""

import argparse
import csv
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from shd_fsvae.data import SHD
from train import save_raster
from .train_poster_shd import SynapticStage


BIN_MS = 14.0
STEPS = 100
MODEL_NAME = "poster-shd-reproduction"


class PreNormStage(SynapticStage):
    def __init__(self, inputs, outputs, dropout, capture_voltage=False):
        super().__init__(inputs, outputs, dropout, capture_voltage)
        self.project = nn.Sequential(nn.LayerNorm(inputs), self.project)
        self.norm = nn.Identity()


class PosterReproductionAE(nn.Module):
    """Synaptic LIF at each stage, with output voltage margins as BCE logits."""

    def __init__(self, dropout=0.1):
        super().__init__()
        self.encoder = nn.Sequential(PreNormStage(700, 512, dropout), PreNormStage(512, 256, dropout))
        self.latent = PreNormStage(256, 64, dropout)
        self.decoder = nn.Sequential(PreNormStage(64, 256, dropout), PreNormStage(256, 512, dropout))
        self.readout = PreNormStage(512, 700, dropout, capture_voltage=True)

    def forward(self, x):
        latent = self.latent(self.encoder(x))
        self.readout(self.decoder(latent))
        return self.readout.last_margin, latent

    @torch.no_grad()
    def clamp_decays(self):
        for layer in self.modules():
            if isinstance(layer, PreNormStage):
                layer.cell.alpha.clamp_(0, 0.999)
                layer.cell.beta.clamp_(0, 0.999)


def augment(x, target_mode):
    """Stretch each recording, jitter events, then drop events and channels."""
    batch, steps, channels = x.shape
    recording, frame, channel = x.nonzero(as_tuple=True)
    stretch = torch.empty(batch, device=x.device).uniform_(0.8, 1.2)
    jitter = torch.randint(-4, 5, frame.shape, device=x.device)
    shifted = ((frame + 0.5) * stretch[recording]).floor().long() + jitter
    inside = (shifted >= 0) & (shifted < steps)
    warped = torch.zeros_like(x)
    warped[recording[inside], shifted[inside], channel[inside]] = 1
    r, t, c = warped.nonzero(as_tuple=True)
    channel_keep = torch.ones((batch, channels), device=x.device, dtype=torch.bool)
    drop = torch.rand((batch, channels), device=x.device).topk(round(0.05 * channels), dim=1).indices
    channel_keep.scatter_(1, drop, False)
    keep = (torch.rand(r.shape, device=x.device) >= 0.2) & channel_keep[r, c]
    corrupted = torch.zeros_like(x)
    corrupted[r[keep], t[keep], c[keep]] = 1
    targets = {"clean": x, "aligned": warped, "augmented": corrupted}
    return corrupted, targets[target_mode]


def run_epoch(model, loader, device, title, args, target_rate, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros(6, device=device, dtype=torch.float64)
    samples = 0
    example = None
    with torch.set_grad_enabled(training):
        for x, labels, _ in tqdm(loader, desc=title, leave=False):
            x = x.to(device)
            inputs, targets = augment(x, args.target_mode) if training else (x, x)
            logits, latent = model(inputs)
            bce = F.binary_cross_entropy_with_logits(logits, targets)
            rate = latent.mean(dim=(0, 2))
            sparsity = ((rate / target_rate - 1).clamp_min(0).square()).mean()
            loss = bce + args.sparsity_weight * sparsity
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm, error_if_nonfinite=True)
                optimizer.step()
                model.clamp_decays()
                scheduler.step()
            with torch.no_grad():
                pred = logits.sigmoid() >= args.threshold
                active = targets.bool()
                count = len(x)
                samples += count
                total += torch.stack((bce * count, loss * count, latent.mean() * count,
                                      (pred & active).sum(), pred.sum(), active.sum())).double()
                if example is None and not training:
                    example = active[0].cpu(), pred[0].cpu(), int(labels[0])
    bce, loss, rate, tp, pred, active = total.tolist()
    return dict(bce=bce / samples, loss=loss / samples, latent_rate=rate / samples,
                f1=2 * tp / max(1, pred + active), precision=tp / max(1, pred), recall=tp / max(1, active)), example


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--out", type=Path, default=Path("output_models/poster-shd-reproduction-14ms"))
    parser.add_argument("--epochs", type=int, default=35, help="Initial training budget")
    parser.add_argument("--fine-epochs", type=int, default=55, help="Fine-tuning budget, or 0 to skip")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial OneCycleLR peak")
    parser.add_argument("--fine-lr", type=float, default=3e-4, help="Fine-tuning OneCycleLR peak")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=float, default=0.3, help="OneCycleLR warmup fraction for each phase")
    parser.add_argument("--patience", type=int, default=12, help="Stop after this many epochs without a validation BCE improvement")
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--target-rate", type=float, default=0.08)
    parser.add_argument("--fine-target-rate", type=float, help="Override the firing-rate target during fine-tuning")
    parser.add_argument("--sparsity-weight", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=0.75, help="Probability threshold for raster metrics")
    parser.add_argument("--target-mode", choices=("aligned", "clean", "augmented"), default="aligned",
                        help="Use time-warped targets before dropout, original targets, or fully augmented targets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    fine_rate = args.target_rate if args.fine_target_rate is None else args.fine_target_rate
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.fine_epochs < 0:
        parser.error("epochs, batch size and patience must be positive, with nonnegative fine epochs")
    if any(not math.isfinite(v) or v <= 0 for v in (args.lr, args.fine_lr, args.clip_norm)):
        parser.error("learning rates and clipping norm must be finite and positive")
    if any(not 0 < v < 1 for v in (args.warmup, args.threshold, args.target_rate, fine_rate)):
        parser.error("warmup, threshold and firing rates must be in (0, 1)")
    if not 0 <= args.dropout < 1 or any(not math.isfinite(v) or v < 0 for v in (args.weight_decay, args.sparsity_weight)):
        parser.error("invalid dropout, weight decay or sparsity weight")
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    source = args.data_dir.expanduser()
    data = SHD(source / "shd_train.h5", steps=STEPS, bin_ms=BIN_MS)
    test = SHD(source / "shd_test.h5", steps=STEPS, bin_ms=BIN_MS)
    if len(data) < 2 or len(test) < 1:
        parser.error("SHD needs at least two training and one test recording")
    n_val = max(1, len(data) // 10)
    train, valid = random_split(data, [len(data) - n_val, n_val], generator=torch.Generator().manual_seed(args.seed))
    train = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    valid = DataLoader(valid, batch_size=args.batch_size)
    test = DataLoader(test, batch_size=args.batch_size)
    config = dict(dropout=args.dropout)
    model = PosterReproductionAE(**config).to(args.device)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "best.pt"
    if checkpoint.exists() or (out / "metrics.csv").exists():
        parser.error(f"Choose a new output directory. Results already exist in {out}")
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    best, epoch = float("inf"), 0
    with (out / "metrics.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "phase", "split", "target_rate", "bce", "loss",
                                                    "latent_rate", "f1", "precision", "recall"])
        writer.writeheader()
        for phase, epochs, lr, target_rate in (("initial", args.epochs, args.lr, args.target_rate),
                                               ("fine", args.fine_epochs, args.fine_lr, fine_rate)):
            if epochs == 0:
                continue
            if phase == "fine":
                model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True)["model"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
            total_steps = epochs * len(train)
            # OneCycleLR requires nonzero phase lengths. A one-batch smoke run has no cycle.
            warmup = args.warmup if args.warmup * total_steps != 1 else min(0.99, 1.5 / total_steps)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=total_steps,
                                                            pct_start=warmup, anneal_strategy="cos")
            phase_best, stalled = float("inf"), 0
            for _ in range(epochs):
                epoch += 1
                tr, _ = run_epoch(model, train, args.device, f"Train {epoch}", args, target_rate, optimizer, scheduler)
                va, _ = run_epoch(model, valid, args.device, f"Validation {epoch}", args, target_rate)
                for split, metrics in (("train", tr), ("validation", va)):
                    writer.writerow(dict(epoch=epoch, phase=phase, split=split, target_rate=target_rate, **metrics))
                handle.flush()
                print(f"Epoch {epoch} ({phase})  val BCE={va['bce']:.5f}  F1={va['f1']:.4f}  latent={va['latent_rate']:.2%}", flush=True)
                if va["bce"] < best:
                    best = va["bce"]
                    tmp = checkpoint.with_suffix(".tmp")
                    torch.save(dict(model_name=MODEL_NAME, model=model.state_dict(), config=config, epoch=epoch,
                                    phase=phase, target_rate=target_rate, bin_ms=BIN_MS, steps=STEPS,
                                    threshold=args.threshold, validation_metrics=va, settings=settings), tmp)
                    tmp.replace(checkpoint)
                if va["bce"] < phase_best:
                    phase_best, stalled = va["bce"], 0
                else:
                    stalled += 1
                    if stalled >= args.patience:
                        break
        saved = torch.load(checkpoint, map_location=args.device, weights_only=True)
        model.load_state_dict(saved["model"])
        results, example = run_epoch(model, test, args.device, "Test", args, saved["target_rate"])
        writer.writerow(dict(epoch=saved["epoch"], phase=saved["phase"], split="test",
                             target_rate=saved["target_rate"], **results))
    save_raster(*example, BIN_MS, f"Test, epoch {saved['epoch']}", results["f1"], out / "test_best.png")
    print(f"Test BCE={results['bce']:.5f}  F1={results['f1']:.4f}  Outputs in {out}")


if __name__ == "__main__":
    main()
