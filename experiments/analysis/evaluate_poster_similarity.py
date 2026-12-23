"""Evaluate a saved poster SHD model at its checkpoint's native bin width.

Methods: exact and one-to-one tolerance F1, Schreiber-style Gaussian cosine,
van Rossum distance, discrete-bin STTC, and channel-count cosine. See the
report's metric definitions for aggregation and empty-train conventions.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import lfilter
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from shd_fsvae.data import SHD
from ..train_poster_shd import PosterSHDAutoencoder
from ..train_poster_shd_reproduction import MODEL_NAME, PosterReproductionAE


def matched_events(pred, target, radius):
    """Maximum-cardinality one-to-one matching within each channel."""
    if radius == 0:
        return int((pred & target).sum())
    frames = pred.shape[-1]
    active_channels = pred.any(axis=-1) & target.any(axis=-1)
    bins = np.arange(frames)

    # Replace silence with a sentinel beyond the valid time bins. Sorting
    # moves those sentinels after the occupied bins within each channel.
    predicted_bins = np.sort(np.where(pred[active_channels], bins, frames), axis=-1)
    target_bins = np.sort(np.where(target[active_channels], bins, frames), axis=-1)
    channels = np.arange(len(predicted_bins))
    predicted_index = np.zeros(len(channels), dtype=int)
    target_index = predicted_index.copy()
    matches = 0
    while channels.size:
        predicted_time = predicted_bins[channels, predicted_index]
        target_time = target_bins[channels, target_index]
        has_events = (predicted_time < frames) & (target_time < frames)
        channels = channels[has_events]
        predicted_index = predicted_index[has_events]
        target_index = target_index[has_events]
        predicted_time = predicted_time[has_events]
        target_time = target_time[has_events]

        # Consume both events on a match. Otherwise advance the earlier side.
        matches += int((np.abs(predicted_time - target_time) <= radius).sum())
        predicted_index += predicted_time <= target_time + radius
        target_index += target_time <= predicted_time + radius
        has_bins = (predicted_index < frames) & (target_index < frames)
        channels = channels[has_bins]
        predicted_index = predicted_index[has_bins]
        target_index = target_index[has_bins]
    return matches


def cosine(p, y, axes):
    numerator = (p * y).sum(axis=axes)
    denominator = np.sqrt((p * p).sum(axis=axes) * (y * y).sum(axis=axes))
    return np.divide(numerator, denominator, out=np.zeros_like(denominator), where=denominator > 0)


def rossum_energy(x, tau_bins):
    """Squared single-spike-normalised distance for signed impulses on a grid.

    This evaluates sum_ij x_i x_j exp(-|i-j|/tau), including the filter tail,
    independently per channel and then summed across channels.
    """
    filtered = lfilter([1.0], [1.0, -math.exp(-1 / tau_bins)], x, axis=-1)
    return np.maximum((x * (2 * filtered - x)).sum(axis=(1, 2)), 0)


def discrete_sttc(p, y, radius):
    """Return STTC for nonempty channel pairs using bin coverage fractions."""
    both = p.any(-1) & y.any(-1)
    p, y = p[both], y[both]
    near_p = maximum_filter1d(p, 2 * radius + 1, axis=-1, mode="constant")
    near_y = maximum_filter1d(y, 2 * radius + 1, axis=-1, mode="constant")

    def term(events, other_tiles):
        overlap = (events & other_tiles).sum(-1) / events.sum(-1)
        coverage = other_tiles.mean(-1)
        denominator = 1 - overlap * coverage
        return np.divide(overlap - coverage, denominator,
                         out=np.ones_like(denominator), where=denominator > 0)

    return (term(p, near_y) + term(y, near_p)) / 2


def evaluate(model, loader, device, bin_ms, tolerances, scales, probability_threshold=None):
    hits = {ms: 0 for ms in tolerances}
    sums = {ms: np.zeros(3) for ms in scales}
    sttc_sum = {ms: 0.0 for ms in tolerances if ms > 0}
    predicted = actual = cells = recordings = sttc_pairs = nonempty = 0
    count_cosine = 0.0
    with torch.inference_mode():
        for raster, _, _ in tqdm(loader, desc="SHD evaluation", unit="batch"):
            raster = raster.to(device)
            lengths = torch.full((len(raster),), raster.size(1), device=device, dtype=torch.long)
            if probability_threshold is None:
                reconstruction = model(raster, lengths)[0]
            else:
                reconstruction = model(raster)[0].sigmoid() >= probability_threshold
            p = reconstruction.bool().transpose(1, 2).cpu().numpy()
            y = raster.bool().transpose(1, 2).cpu().numpy()
            recordings += len(raster)
            cells += p.size
            predicted += int(p.sum())
            actual += int(y.sum())
            sttc_pairs += int((p.any(-1) & y.any(-1)).sum())
            for ms in tolerances:
                radius = math.floor(ms / bin_ms + 1e-9)
                hits[ms] += matched_events(p, y, radius)
                if ms > 0:
                    sttc_sum[ms] += discrete_sttc(p, y, radius).sum()

            p, y = p.astype(np.float32), y.astype(np.float32)
            active = (p + y).any(axis=(1, 2))
            nonempty += int(active.sum())
            count_cosine += cosine(p.sum(-1), y.sum(-1), 1)[active].sum()
            delta = p - y
            for ms in scales:
                scale = ms / bin_ms
                smooth_p = gaussian_filter1d(p, scale, axis=-1, mode="constant")
                smooth_y = gaussian_filter1d(y, scale, axis=-1, mode="constant")
                distance_sq = rossum_energy(delta, scale)
                reference = rossum_energy(p, scale) + rossum_energy(y, scale)
                relative = np.divide(distance_sq, reference, out=np.zeros_like(reference), where=reference > 0)
                sums[ms] += [cosine(smooth_p, smooth_y, (1, 2))[active].sum(),
                             np.sqrt(distance_sq)[active].sum(), np.sqrt(relative)[active].sum()]

    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    return {
        "recordings": recordings, "occupied_bins_predicted": predicted, "occupied_bins_target": actual,
        "predicted_density": predicted / cells, "target_density": actual / cells,
        "raster_accuracy": 1 - (predicted + actual - 2 * hits[0]) / cells,
        "all_silent_accuracy": 1 - actual / cells,
        "event_matching": [dict(tolerance_ms=ms, radius_bins=math.floor(ms / bin_ms + 1e-9),
                                matches=matched, precision=ratio(matched, predicted),
                                recall=ratio(matched, actual), f1=ratio(2 * matched, predicted + actual),
                                jaccard=ratio(matched, predicted + actual - matched))
                           for ms, matched in hits.items()],
        "channel_count_cosine": ratio(count_cosine, nonempty),
        "smoothed_metrics": [dict(scale_ms=ms, gaussian_cosine=ratio(a, nonempty),
                                  van_rossum_distance=ratio(b, nonempty),
                                  relative_van_rossum_distance=ratio(c, nonempty))
                             for ms, (a, b, c) in sums.items()],
        "discrete_sttc": [dict(tolerance_ms=ms, mean=ratio(total, sttc_pairs), channel_pairs=sttc_pairs)
                          for ms, total in sttc_sum.items()],
        "nonempty_recordings_for_cosine_and_distance": nonempty,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("output_models/poster-shd-14ms/best_f1.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N test recordings")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tolerance-ms", type=float, nargs="+")
    parser.add_argument("--scale-ms", type=float, nargs="+")
    parser.add_argument("--out", type=Path, help="Optional path for the JSON report")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch size and limit must be positive")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    checkpoint = args.checkpoint.expanduser()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    bin_ms = float(saved["bin_ms"])
    tolerances = sorted(set([0.0, *(args.tolerance_ms or [bin_ms, 2 * bin_ms])]))
    scales = sorted(set(args.scale_ms or [bin_ms, 2 * bin_ms]))
    if any(not math.isfinite(ms) or ms < 0 for ms in tolerances):
        parser.error("tolerances must be finite and nonnegative")
    if any(not math.isfinite(ms) or ms <= 0 for ms in scales):
        parser.error("smoothing scales must be finite and positive")
    reproduction = saved.get("model_name") == MODEL_NAME
    model_class = PosterReproductionAE if reproduction else PosterSHDAutoencoder
    model = model_class(**saved["config"])
    model.load_state_dict(saved["model"])
    model.to(args.device).eval()
    dataset = SHD(args.data_dir.expanduser() / "shd_test.h5", steps=saved["steps"], bin_ms=bin_ms)
    if not len(dataset):
        parser.error("test split is empty")
    bins = dataset.steps
    if args.limit is not None:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=args.batch_size)
    results = {
        "checkpoint": str(checkpoint), "checkpoint_epoch": saved["epoch"],
        "split": "official_shd_test", "bin_ms": bin_ms, "bins_per_recording": bins,
        "definitions": {
            "event_matching": "Micro-average, same channel, unique matches within floor(tolerance / bin_width) bins.",
            "gaussian_cosine": "Schreiber-style cosine with Gaussian sigma in ms, zero-padded smoothing and joint channel-time norm. Mean across recordings with activity on either side.",
            "van_rossum_distance": "Causal exponential tau in ms, distance summed in quadrature across channels and then averaged across nonempty recordings. Single spike vs empty has distance 1.",
            "relative_van_rossum_distance": "Distance divided per recording by sqrt(sum of the two self-energies). Lower is better.",
            "discrete_sttc": "STTC using tiled raster-bin coverage, averaged only over channel pairs with spikes on both sides.",
            "channel_count_cosine": "Cosine of per-channel spike counts, averaged across nonempty recordings. Ignores timing.",
        },
        "probability_threshold": saved["threshold"] if reproduction else None,
        **evaluate(model, loader, args.device, bin_ms, tolerances, scales,
                   probability_threshold=saved["threshold"] if reproduction else None),
    }
    report = json.dumps(results, indent=2, allow_nan=False)
    if args.out:
        out = args.out.expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
