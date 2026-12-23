"""Shared training, evaluation and checkpointing for SHD ablations."""

import argparse
import csv
from dataclasses import asdict
from itertools import count
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm.auto import tqdm

from train import (DensitySchedule, MODELS, VQ_RECON_LOSS, collate,
                   save_raster, weighted_reconstruction)
from shd_fsvae.data import NUM_CHANNELS, SHD
from temporal_vq_shd.model import TemporalVQVAE


def code_stats(hist):
    """Distinct codes, entropy perplexity and largest assignment fraction."""
    total = hist.sum().item()
    if not total:
        return 0, None, None
    probs = hist[hist > 0].double() / total
    return len(probs), (-probs * probs.log()).sum().exp().item(), probs.max().item()


def _active_patches(model, target):
    """Find window/band pairs with at least one target spike."""
    batch_size, time_bins, _ = target.shape
    window = model.window
    padded = torch.nn.functional.pad(target, (0, 0, 0, (-time_bins) % window))
    patches = padded.reshape(
        batch_size, -1, window, model.bands, model.channels_per_band
    )
    return patches.any(dim=2).any(dim=-1)


def _observed_latent_counts(model, lengths, time_bins):
    """Count spikes per shared latent neuron, omitting padding in each window."""
    batch_size = lengths.numel()
    window = model.window_bins(time_bins)
    blocks = (time_bins + window - 1) // window
    spikes = model.pre_vq.last_spikes.reshape(
        batch_size, blocks, model.bands, window, model.features
    )
    observed = torch.arange(blocks * window, device=lengths.device)[None, :] < lengths[:, None]
    observed = observed.reshape(batch_size, blocks, 1, window, 1)
    return (spikes.bool() & observed).sum(dim=(0, 1, 2, 3))


def run_epoch(model, loader, device, title, optimizer=None, strength=1.0,
              threshold=0.5, raster_path=None, bin_ms=5.0, quantized=True):
    model.train(optimizer is not None)
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    counts = torch.zeros(3, dtype=torch.long, device=device)  # TP, predicted, target
    frames = 0
    scheduler_predicted = 0
    hist = torch.zeros(model.codebook.num_embeddings, dtype=torch.long, device=device) if quantized else None
    active_hist = torch.zeros_like(hist) if quantized else None
    silent_hist = torch.zeros_like(hist) if quantized else None
    spiking_latent = getattr(model, "spiking_latent", False)
    spiking_readout = getattr(model, "spiking_readout", False)
    latent_counts = torch.zeros(model.features, dtype=torch.long, device=device) if spiking_latent else None
    has_diagnostics = hasattr(model, "experiment_diagnostics")
    separate_scheduler_threshold = not spiking_readout and threshold != 0.5
    diagnostics = {}
    readout_gradient_sum = 0.0
    readout_gradient_batches = 0
    example = None
    with torch.set_grad_enabled(optimizer is not None), tqdm(loader, desc=title) as bar:
        for rasters, lengths, labels in bar:
            rasters = rasters.to(device)
            lengths = lengths.to(device)
            valid = torch.arange(rasters.size(1), device=device)[None, :] < lengths[:, None]
            logits, ids, code_loss, commitment = model(rasters, lengths)
            if spiking_readout:
                reconstruction = model.reconstruction_loss(logits, rasters.detach(), valid)
            else:
                reconstruction = weighted_reconstruction(
                    logits, rasters.detach(), valid, VQ_RECON_LOSS, strength
                )
            auxiliary = code_loss + 0.25 * commitment
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                (reconstruction + auxiliary).backward()
                if has_diagnostics:
                    grad = model.readout.project.weight.grad
                    if grad is not None:
                        readout_gradient_sum += grad.detach().norm().item()
                        readout_gradient_batches += 1
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if hasattr(model, "post_optimizer_step"):
                    model.post_optimizer_step()

            with torch.no_grad():
                observed = valid.unsqueeze(-1)
                target = rasters.bool() & observed
                if spiking_readout:
                    predicted = logits.bool()
                elif separate_scheduler_threshold:
                    predicted = logits.sigmoid() >= threshold
                    scheduler_predicted += int(((logits >= 0) & observed).sum())
                else:
                    predicted = logits >= 0
                predicted = predicted & observed
                counts += torch.stack(((predicted & target).sum(), predicted.sum(), target.sum()))
                batch_frames = int(lengths.sum())
                frames += batch_frames
                totals += batch_frames * torch.stack((reconstruction, auxiliary)).detach()
                if has_diagnostics:
                    for key, value in model.experiment_diagnostics(valid).items():
                        diagnostics[key] = diagnostics.get(key, 0.0) + batch_frames * float(value)
                if example is None and raster_path is not None:
                    length = int(lengths[0])
                    example = target[0, :length].cpu(), predicted[0, :length].cpu(), int(labels[0])

                if quantized:
                    active = _active_patches(model, target)
                    assigned = ids >= 0
                    hist += torch.bincount(ids[assigned], minlength=hist.numel())
                    active_hist += torch.bincount(ids[assigned & active], minlength=hist.numel())
                    silent_hist += torch.bincount(ids[assigned & ~active], minlength=hist.numel())

                if spiking_latent:
                    latent_counts += _observed_latent_counts(model, lengths, rasters.size(1))

                true_positives, predicted_count, actual_count = counts.tolist()
                mean_reconstruction, mean_auxiliary = (totals / frames).tolist()
                f1 = 2 * true_positives / max(1, predicted_count + actual_count)
                precision = true_positives / max(1, predicted_count)
                recall = true_positives / max(1, actual_count)
                cells = frames * NUM_CHANNELS
                postfix = dict(
                    loss=f"{mean_reconstruction + mean_auxiliary:.4f}",
                    recon=f"{mean_reconstruction:.4f}",
                    vq=f"{mean_auxiliary:.4f}",
                    F1=f"{f1:.4f}",
                    prec=f"{precision:.4f}",
                    rec=f"{recall:.4f}",
                    o_dens=f"{predicted_count / cells:.3%}",
                    t_dens=f"{actual_count / cells:.3%}",
                )
                if quantized:
                    postfix["codes"] = int((hist > 0).sum())
                if spiking_latent:
                    postfix["l_dens"] = f"{latent_counts.sum().item()/(frames*model.bands*model.features):.3%}"
                bar.set_postfix(postfix)

    if not frames:
        raise ValueError("Empty split")
    scheduler_count = scheduler_predicted if separate_scheduler_threshold else predicted_count
    result = dict(
        loss=mean_reconstruction + mean_auxiliary,
        reconstruction=mean_reconstruction,
        vq=mean_auxiliary,
        f1=f1,
        precision=precision,
        recall=recall,
        output_density=predicted_count / cells,
        target_density=actual_count / cells,
        density_gap=abs(predicted_count - actual_count) / cells,
        scheduler_density_gap=abs(scheduler_count - actual_count) / cells,
    )
    if quantized:
        used, perplexity, top_share = code_stats(hist)
        active_used, active_perplexity, active_top_share = code_stats(active_hist)
        result.update(codes_used=used, perplexity=perplexity, top_code_share=top_share,
                      active_codes_used=active_used, active_perplexity=active_perplexity,
                      active_top_code_share=active_top_share,
                      silent_patch_fraction=silent_hist.sum().item() / max(1, hist.sum().item()))
    if spiking_latent:
        result.update(latent_density=latent_counts.sum().item() / (frames * model.bands * model.features),
                      latent_units_used=int((latent_counts > 0).sum()))
    if has_diagnostics:
        result.update({key: value / frames for key, value in diagnostics.items()})
        result.update(model.epoch_diagnostics())
        result["readout_grad_norm"] = (readout_gradient_sum / readout_gradient_batches
                                       if readout_gradient_batches else None)
    if example is not None:
        save_raster(*example, bin_ms, title, f1, raster_path)
    return result, (hist.cpu(), active_hist.cpu(), silent_hist.cpu()) if quantized else None


def record(out, epoch, split, result, histograms, strength):
    row = dict(epoch=epoch, split=split, density_strength=strength, **result)
    path = out / "metrics.csv"
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    if histograms is not None:
        path = out / "code_usage.csv"
        with path.open("a", newline="") as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(["epoch", "split", "code_id", "assignments", "active", "silent"])
            writer.writerows((epoch, split, i, *counts) for i, counts in enumerate(zip(*(h.tolist() for h in histograms))))
    message = (f"{split} {epoch}: loss={result['loss']:.5f}, F1={result['f1']:.4f}, "
               f"precision={result['precision']:.4f}, recall={result['recall']:.4f}")
    if histograms is not None:
        message += (f", codes={result['codes_used']}, perplexity={result['perplexity'] or 0:.2f}, "
                    f"active perplexity={result['active_perplexity'] or 0:.2f}, "
                    f"silent patches={result['silent_patch_fraction']:.1%}")
    if "latent_density" in result:
        message += (f", latent density={result['latent_density']:.3%}, "
                    f"latent units used={result['latent_units_used']}")
    tqdm.write(message)


def main(model_type=TemporalVQVAE, quantized=True, run_name=None, description=None, model_config=None,
         default_bin_ms=5.0, argv=None, augment=False):
    name = run_name or ("vq-diagnostics" if quantized else "continuous-bottleneck")
    parser = argparse.ArgumentParser(description=description or (__doc__ if quantized else "Experiment 5: bypass vector quantisation."))
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--out", type=Path, default=Path("output_models") / name)
    parser.add_argument("--epochs", type=int,
                        help="Maximum epochs. Defaults to 30 when --f1-patience is omitted")
    parser.add_argument("--f1-patience", type=int,
                        help="Stop after this many epochs without higher validation F1")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bin-ms", type=float, default=default_bin_ms,
                        help=f"Time-bin width in milliseconds (default: {default_bin_ms:g})")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--loss-patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold for metrics and F1 checkpoint selection; does not change training")
    if augment:
        from .shd_augmentation import AugmentedSHDCollate, SHDAugmentation

        defaults = SHDAugmentation()
        group = parser.add_argument_group("Training augmentation")
        group.add_argument("--aug-probability", type=float, default=defaults.probability,
                           help="Per-recording probability of a transform (default: 0.5)")
        group.add_argument("--aug-time-stretch", type=float, default=defaults.time_stretch,
                           help="Maximum fractional stretch or compression (default: 0.05)")
        group.add_argument("--aug-time-jitter", type=int, default=defaults.time_jitter,
                           help="Maximum independent timing jitter per spike in ms (default: 1)")
        group.add_argument("--aug-channel-shift", type=int, default=defaults.channel_shift,
                           help="Maximum signed cochlear-channel shift per recording (default: 10)")
    args = parser.parse_args(argv)
    if args.epochs is None and args.f1_patience is None:
        args.epochs = 30
    if (args.epochs is not None and args.epochs < 1) or (args.f1_patience is not None and args.f1_patience < 1):
        parser.error("--epochs and --f1-patience must be positive when specified")
    if min(args.batch_size, args.loss_patience) < 1 or args.lr <= 0 or not 0 < args.threshold < 1:
        parser.error("Positive batch size, loss patience and LR required; threshold must be between 0 and 1")
    train_collate = collate
    augmentation_metadata = {}
    if augment:
        if args.bin_ms != 1.0:
            parser.error("This augmentation experiment uses 1 ms bins")
        try:
            augmentation = SHDAugmentation(args.aug_probability, args.aug_time_stretch,
                                           args.aug_time_jitter, args.aug_channel_shift)
        except ValueError as error:
            parser.error(str(error))
        train_collate = AugmentedSHDCollate(augmentation, args.seed)
        augmentation_metadata = {"augmentation": asdict(augmentation)}
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = SHD(args.data_dir.expanduser() / "shd_train.h5", steps=args.steps, bin_ms=args.bin_ms)
    test = SHD(args.data_dir.expanduser() / "shd_test.h5", steps=args.steps, bin_ms=args.bin_ms)
    if len(data) < 2 or not len(test):
        raise ValueError("Need at least two training recordings and one test recording")
    n_val = max(1, len(data) // 10)
    training, validation = random_split(data, [len(data) - n_val, n_val], generator=torch.Generator().manual_seed(args.seed))
    loader_args = dict(batch_size=args.batch_size, collate_fn=collate)
    train_loader = DataLoader(training, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
                              batch_size=args.batch_size, collate_fn=train_collate)
    val_loader = DataLoader(validation, **loader_args)
    test_loader = DataLoader(test, **loader_args)
    config = dict(MODELS["temporal-vqvae"][1] if model_config is None else model_config)
    model = model_type(**config).to(device)
    spiking_readout = getattr(model, "spiking_readout", False)
    if spiking_readout and args.threshold != 0.5:
        parser.error("A spiking readout has no probability threshold; omit --threshold")
    parameters = (model.optimizer_groups(args.lr) if hasattr(model, "optimizer_groups")
                  else (p for p in model.parameters() if p.requires_grad))
    optimizer = torch.optim.Adam(parameters, lr=args.lr)
    schedule = DensitySchedule(args.loss_patience)
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ("metrics.csv", "best.pt", "best_f1.pt", "best_recon.pt", "code_usage.csv")):
        parser.error(f"Outputs already exist in {out}; choose a fresh --out directory")
    validation_dir = out / "validation_rasters"
    validation_dir.mkdir(exist_ok=True)
    best = {"loss": float("inf"), "f1": -float("inf"), "reconstruction": float("inf")}
    checkpoints = {"loss": "best.pt", "f1": "best_f1.pt", "reconstruction": "best_recon.pt"}
    options = dict(device=device, threshold=args.threshold, bin_ms=args.bin_ms, quantized=quantized)
    if augment:
        tqdm.write(f"Training augmentation: {augmentation}")
    stale_epochs = 0
    epochs = count(1) if args.epochs is None else range(1, args.epochs + 1)
    for epoch in epochs:
        epoch_label = str(epoch) if args.epochs is None else f"{epoch}/{args.epochs}"
        result, hist = run_epoch(model, train_loader, title=f"Train {epoch_label}", optimizer=optimizer,
                                 strength=schedule.strength, **options)
        record(out, epoch, "train", result, hist, schedule.strength)
        result, hist = run_epoch(model, val_loader, title=f"Validation {epoch}",
                                 raster_path=validation_dir / f"validation_epoch_{epoch:03d}.png", **options)
        record(out, epoch, "validation", result, hist, 1.0)
        stale_epochs = 0 if result["f1"] > best["f1"] else stale_epochs + 1
        for metric, filename in checkpoints.items():
            better = result[metric] > best[metric] if metric == "f1" else result[metric] < best[metric]
            if better:
                best[metric] = result[metric]
                path = out / filename
                temporary = path.with_suffix(".tmp")
                torch.save(dict(model_name=name, model=model.state_dict(), config=config, epoch=epoch,
                                bin_ms=args.bin_ms, steps=args.steps, seed=args.seed, threshold=args.threshold,
                                recon_loss=model.recon_loss_name if spiking_readout else VQ_RECON_LOSS,
                                spiking_readout=spiking_readout, quantized=quantized, selection_metric=metric,
                                train_density_strength=schedule.strength, validation_metrics=result,
                                **augmentation_metadata), temporary)
                temporary.replace(path)
        # Same objective and density scheduler as train.py, regardless of reporting threshold.
        old = schedule.strength
        if not spiking_readout:
            schedule.update(result["scheduler_density_gap"])
        if old != schedule.strength:
            tqdm.write(f"Density plateau: strength {old:g} -> {schedule.strength:g}")
        if args.f1_patience is not None and stale_epochs >= args.f1_patience:
            tqdm.write(f"Stopped at epoch {epoch} after {stale_epochs} epochs without higher validation F1")
            break

    for metric, filename in checkpoints.items():
        saved = torch.load(out / filename, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        result, hist = run_epoch(model, test_loader, title=f"Test ({metric}, epoch {saved['epoch']})",
                                 raster_path=out / f"test_{metric}.png", **options)
        record(out, saved["epoch"], f"test_{metric}", result, hist, 1.0)
    tqdm.write(f"Outputs: {out}")
