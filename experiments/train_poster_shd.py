"""Poster-inspired SHD spiking autoencoder with 14 ms bins.

The ATU abstract specifies the layer widths, learnable decays, layer norm,
dropout and an 8% latent sparsity constraint. The training loss, dropout
probability, decay initialisation and rate-penalty implementation are choices
for this reproduction. The 14 ms bin size is supplied by the experiment brief.
https://orc.library.atu.edu/atu_rs/2026/2026/58/
"""

import snntorch as snn
import torch
from torch import nn

from .losses import target_normalised_spike_loss, voltage_bce
from .shd_runner import main


class SynapticStage(nn.Module):
    def __init__(self, inputs, outputs, dropout, capture_voltage=False):
        super().__init__()
        self.project = nn.Linear(inputs, outputs)
        self.norm = nn.LayerNorm(outputs)
        self.dropout = nn.Dropout(dropout)
        self.cell = snn.Synaptic(alpha=torch.full((outputs,), 0.5),
                                 beta=torch.full((outputs,), 0.8), learn_alpha=True,
                                 learn_beta=True, reset_mechanism="zero")
        self.capture_voltage = capture_voltage
        self.last_margin = None
        self.last_spikes = None

    def forward(self, x):
        currents = self.dropout(self.norm(self.project(x)))
        syn = torch.zeros_like(currents[:, 0])
        mem = torch.zeros_like(syn)
        spikes, margins = [], []
        for current in currents.unbind(1):
            spike, syn, mem = self.cell(current, syn, mem)
            spikes.append(spike)
            if self.capture_voltage:
                margins.append(mem - self.cell.threshold)
        self.cell.syn = currents.new_empty(0)
        self.cell.mem = currents.new_empty(0)
        output = torch.stack(spikes, dim=1)
        self.last_spikes = output.detach()
        if self.capture_voltage:
            self.last_margin = torch.stack(margins, dim=1)
        return output


class PosterSHDAutoencoder(nn.Module):
    """Symmetric 700 → 512 → 256 → 64 → 256 → 512 → 700 spiking model."""

    spiking_readout = True
    spiking_latent = True
    # The shared trainer uses these fields to reshape latent diagnostics.
    # A single band and one bin per row require no temporal repacking.
    bands, window, features = 1, 1, 64
    recon_loss_name = "spike_f1_mse_plus_voltage_bce_and_rate_penalty"

    def __init__(self, dropout=0.1, target_rate=0.08, sparsity_weight=1.0, voltage_weight=0.5):
        super().__init__()
        if not 0 < target_rate <= 1 or min(sparsity_weight, voltage_weight) < 0:
            raise ValueError("Use a target rate in (0, 1] and nonnegative loss weights")
        self.encoder = nn.Sequential(SynapticStage(700, 512, dropout), SynapticStage(512, 256, dropout))
        self.pre_vq = SynapticStage(256, 64, dropout)
        self.decoder = nn.Sequential(SynapticStage(64, 256, dropout), SynapticStage(256, 512, dropout))
        self.readout = SynapticStage(512, 700, dropout, capture_voltage=True)
        self.target_rate = target_rate
        self.sparsity_weight = sparsity_weight
        self.voltage_weight = voltage_weight
        self.latent_spikes = None

    def forward(self, x, lengths):
        if x.ndim != 3 or x.size(-1) != 700 or x.size(1) < 1 or lengths.shape != (x.size(0),):
            raise ValueError("Expected [batch, time, 700] and one length per recording")
        self.latent_spikes = self.pre_vq(self.encoder(x))
        spikes = self.readout(self.decoder(self.latent_spikes))
        zero = spikes.new_zeros(())
        return spikes, None, zero, zero

    def reconstruction_loss(self, spikes, target, valid):
        spike_loss = target_normalised_spike_loss(spikes, target, valid)
        voltage = voltage_bce(self.readout.last_margin, target, valid)
        counts = valid.sum(1)
        rate = (self.latent_spikes * valid.unsqueeze(-1)).sum((1, 2)) / (counts * self.features).clamp_min(1)
        excess = (rate / self.target_rate - 1).clamp_min(0)
        sparsity = excess.square().sum() / (counts > 0).sum().clamp_min(1)
        self.latent_spikes = self.latent_spikes.detach()
        self.readout.last_margin = self.readout.last_margin.detach()
        return spike_loss + self.voltage_weight * voltage + self.sparsity_weight * sparsity

    @torch.no_grad()
    def post_optimizer_step(self):
        for layer in self.modules():
            if isinstance(layer, snn.Synaptic):
                layer.alpha.clamp_(0, 0.999)
                layer.beta.clamp_(0, 0.999)


if __name__ == "__main__":
    main(model_type=PosterSHDAutoencoder, quantized=False, run_name="poster-shd-14ms",
         description=__doc__, model_config=dict(dropout=0.1, target_rate=0.08,
                                                sparsity_weight=1.0, voltage_weight=0.5),
         default_bin_ms=14.0)
