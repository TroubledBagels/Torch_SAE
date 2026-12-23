"""Controlled ablations of the fully spiking 1 ms global SHD autoencoder.

All variants use the original initial synaptic weights, SHD split, dimensions,
optimizer settings and eight-bin windows by default. Single-change variants retain the
original spike loss unless explicitly testing its replacement. The combined
variant enables all changes. Every checkpoint stores its complete settings.
"""

import torch
import snntorch as snn
from torch import nn

from .train_global_spiking import GLOBAL_CONFIG, GlobalSpikingAE
from .losses import spike_reconstruction_loss, target_normalised_spike_loss, voltage_bce
from .shd_runner import main


class AblationReadout(nn.Module):
    """Original LIF dynamics, with optional channel-wise learned thresholds."""

    def __init__(self, project, learn_threshold=False, beta=0.8):
        super().__init__()
        self.project = project
        threshold = torch.ones(project.out_features) if learn_threshold else 1.0
        self.cell = snn.Leaky(beta=beta, threshold=threshold, learn_threshold=learn_threshold,
                              reset_mechanism="zero", reset_delay=True)
        self.last_margin = None
        self.last_current = None

    def forward(self, x):
        current = self.project(x)
        self.last_current = current.detach()
        mem = torch.zeros_like(current[:, 0])
        spikes, margins = [], []
        for frame in current.unbind(1):
            spike, mem = self.cell(frame, mem)
            spikes.append(spike)
            # With reset_delay=True, returned mem is the voltage used to fire.
            margins.append(mem - self.cell.threshold)
        self.cell.mem = current.new_empty(0)
        self.last_margin = torch.stack(margins, dim=1)
        return torch.stack(spikes, dim=1)


class ReadoutAblationAE(GlobalSpikingAE):
    spiking_readout = True

    def __init__(self, new_spike_loss=False, voltage_weight=0.0, stabilise=False,
                 learn_threshold=False, output_beta=0.8, window=GLOBAL_CONFIG["window"],
                 initialization_window=None, positive_weight=4.0, fn_weight=1.0,
                 hidden_beta=0.8, latent_beta=0.8, learn_beta=False, **kwargs):
        if type(window) is not int or (window != -1 and window < 1):
            raise ValueError("Window must be a positive integer or -1 for full recordings")
        # The parent constructs and discards a window-sized codebook. Use
        # the same size during initialization so its RNG draws match across runs.
        if initialization_window is None:
            initialization_window = GLOBAL_CONFIG["window"] if window == -1 else window
        super().__init__(window=initialization_window, **kwargs)
        self.window = window
        self.new_spike_loss = new_spike_loss
        self.voltage_weight = voltage_weight
        self.stabilise = stabilise
        self.learn_threshold = learn_threshold
        self.recon_loss_name = ("target_normalised_spike_mse_plus_f1" if new_spike_loss
                                else "balanced_spike_mse_plus_f1")
        if voltage_weight:
            self.recon_loss_name += "+voltage_bce"
        self.readout = AblationReadout(self.readout, learn_threshold, output_beta)
        self.positive_weight = positive_weight
        self.fn_weight = fn_weight
        self.learn_beta = learn_beta
        for cell, beta in zip(self.decay_cells(), (hidden_beta, latent_beta, hidden_beta, output_beta)):
            cell.beta.fill_(beta)
            if learn_beta:
                cell.beta = nn.Parameter(cell.beta.clone())
        self.last_loss_parts = {}

    def window_bins(self, time_bins):
        return time_bins if self.window == -1 else super().window_bins(time_bins)

    def decay_cells(self):
        return self.encoder.cell, self.pre_vq.cell, self.decoder.cell, self.readout.cell

    def reconstruction_loss(self, spikes, target, valid):
        if self.new_spike_loss:
            spike_loss = target_normalised_spike_loss(spikes, target, valid, self.fn_weight)
        else:
            spike_loss = spike_reconstruction_loss(spikes, target, valid)
        margin = self.readout.last_margin.reshape(target.size(0), -1, 700)[:, :target.size(1)]
        voltage = voltage_bce(margin, target, valid, self.positive_weight) if self.voltage_weight else spikes.new_zeros(())
        # The graph stays connected through the loss, but diagnostics need no graph.
        self.readout.last_margin = self.readout.last_margin.detach()
        self.last_loss_parts = {"spike_loss": spike_loss.detach(), "voltage_loss": voltage.detach()}
        return spike_loss + self.voltage_weight * voltage

    def optimizer_groups(self, lr):
        special = {id(self.readout.project.weight)} if self.stabilise else set()
        if self.learn_threshold:
            special.add(id(self.readout.cell.threshold))
        groups = [{"params": [p for p in self.parameters() if p.requires_grad and id(p) not in special]}]
        if self.stabilise:
            groups.append({"params": [self.readout.project.weight], "weight_decay": 1e-3})
        if self.learn_threshold:
            groups.append({"params": [self.readout.cell.threshold], "lr": lr * 0.1})
        return groups

    @torch.no_grad()
    def post_optimizer_step(self):
        if self.learn_beta:
            for cell in self.decay_cells():
                cell.beta.clamp_(0, 1)
        if self.stabilise:
            # Bound each output neuron's synaptic vector independently.
            weight = self.readout.project.weight
            weight.mul_(1.5 / weight.norm(dim=1, keepdim=True).clamp_min(1.5))
            self.readout.project.bias.clamp_(-3.0, 3.0)
        if self.learn_threshold:
            self.readout.cell.threshold.clamp_(0.1, 5.0)

    @torch.no_grad()
    def experiment_diagnostics(self, valid):
        b, t = valid.shape
        mask = valid.unsqueeze(-1)
        margin = self.readout.last_margin.reshape(b, -1, 700)[:, :t]
        current = self.readout.last_current.reshape(b, -1, 700)[:, :t]
        cells = (valid.sum() * 700).clamp_min(1)
        return dict(**self.last_loss_parts,
                    voltage_margin_abs_mean=(margin.abs() * mask).sum() / cells,
                    voltage_far_fraction=((margin.abs() > 5) * mask).sum() / cells,
                    current_abs_mean=(current.abs() * mask).sum() / cells)

    @torch.no_grad()
    def epoch_diagnostics(self):
        threshold = self.readout.cell.threshold
        weight = self.readout.project.weight
        return dict(readout_weight_std=weight.std().item(),
                    readout_row_norm_max=weight.norm(dim=1).max().item(),
                    threshold_mean=threshold.mean().item(), threshold_min=threshold.min().item(),
                    threshold_max=threshold.max().item())


PRESETS = {
    "loss": dict(new_spike_loss=True),
    "voltage": dict(voltage_weight=0.5),
    "stabilised": dict(stabilise=True),
    "thresholds": dict(learn_threshold=True),
    "fast-output": dict(output_beta=0.2),
    "combined": dict(new_spike_loss=True, voltage_weight=0.5, stabilise=True,
                     learn_threshold=True, output_beta=0.2),
}


def run_ablation(name, *, window=None, argv=None, augment=False):
    config = dict(GLOBAL_CONFIG, new_spike_loss=False, voltage_weight=0.0,
                  stabilise=False, learn_threshold=False, output_beta=0.8)
    config.update(PRESETS[name])
    if window is not None:
        config["initialization_window"] = config["window"]
        config["window"] = window
    variant = f"{name}-augmented" if augment else name
    main(model_type=ReadoutAblationAE, quantized=False,
         run_name=f"global-readout-{variant}-1ms-224", model_config=config,
         description=f"Global spiking readout ablation: {variant}", default_bin_ms=1.0,
         argv=argv, augment=augment)
