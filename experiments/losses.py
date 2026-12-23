"""Reconstruction objectives used in the SHD experiments."""

import torch
from torch.nn import functional as F


def spike_reconstruction_loss(spikes, target, valid):
    """Equal-weight class-balanced squared error and micro-F1 loss.

    Spikes are binary in the forward pass but retain surrogate gradients.
    Average errors separately over target-positive and target-negative cells
    so the overwhelming number of silent bins cannot dominate training.
    The F1 term additionally discourages false positives relative to hits.
    Mask all padded cells, including when calculating class counts.
    """
    observed = valid.unsqueeze(-1)
    y = target.detach() * observed
    s = spikes * observed
    negative = (1 - target.detach()) * observed
    errors = (s - y).square()
    positives = y.sum()
    negatives = negative.sum()
    positive_error = (errors * y).sum() / positives.clamp_min(1)
    negative_error = (errors * negative).sum() / negatives.clamp_min(1)
    present = (positives > 0).to(s.dtype) + (negatives > 0).to(s.dtype)
    balanced = (positive_error + negative_error) / present.clamp_min(1)
    # A silent batch should have zero loss for a silent reconstruction.
    # Unlike a pure F1 objective, this still penalises spurious spikes.
    tp = (s * y).sum()
    f1_loss = 1 - 2 * tp / (s.sum() + positives).clamp_min(1)
    f1_loss = f1_loss.where(positives > 0, negative_error)
    return 0.5 * balanced + 0.5 * f1_loss


def target_normalised_spike_loss(spikes, target, valid, fn_weight=1.0):
    """Per-event squared error with optional FN weighting plus micro-F1.

    Normalise squared spike error by target spike count, not by separate
    class counts. A silent batch uses its number of observed cells instead.
    """
    mask = valid.unsqueeze(-1)
    y = target.detach() * mask
    s = spikes * mask
    actual = y.sum()
    silent_denominator = mask.sum() * target.size(-1)
    denominator = torch.where(actual > 0, actual, silent_denominator).clamp_min(1)
    errors = (s - y).square()
    if fn_weight != 1.0:
        errors = errors * (1 + (fn_weight - 1) * y)
    error = errors.sum() / denominator
    f1 = 2 * (s * y).sum() / (s.sum() + actual).clamp_min(1)
    f1_loss = torch.where(actual > 0, 1 - f1, error)
    return 0.5 * error + 0.5 * f1_loss


def voltage_bce(margin, target, valid, positive_weight=4.0):
    """BCE on pre-reset membrane voltage minus the actual firing threshold.

    This smooth auxiliary objective provides gradients even for silent or
    saturated neurons. Predictions and F1 still use hard output spikes.
    """
    y = target.detach()
    weight = margin.new_tensor(positive_weight)
    loss = F.binary_cross_entropy_with_logits(margin, y, pos_weight=weight, reduction="none")
    return (loss * valid.unsqueeze(-1)).sum() / (valid.sum() * y.size(-1)).clamp_min(1)


def fixed_positive_bce(logits, target, valid, pos_weight=3.0):
    """Masked BCE on raw logits with a fixed false-negative penalty.

    logits and binary target: [batch, time, channels].
    valid: Boolean [batch, time] mask of real recording bins.
    pos_weight: positive scalar (try 1, 2, 3, 4 in controlled runs).

    Normalise by the number of valid cells, not the sum of class weights,
    so increasing pos_weight explicitly increases the positive loss/gradient.
    This only replaces the reconstruction term, not the VQ auxiliary loss.
    """
    if logits.ndim != 3 or target.shape != logits.shape or valid.shape != logits.shape[:2]:
        raise ValueError("Expected matching [batch,time,channels] logits/target and [batch,time] valid mask")
    weight = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    if weight.ndim != 0 or not torch.isfinite(weight) or weight <= 0:
        raise ValueError("pos_weight must be a finite positive scalar")
    valid = valid.to(device=logits.device, dtype=torch.bool)
    if not valid.any():
        raise ValueError("At least one valid time bin is required")
    # Index before BCE so padded logits and targets cannot affect the result.
    return F.binary_cross_entropy_with_logits(
        logits[valid], target.detach().to(logits)[valid], pos_weight=weight
    )
