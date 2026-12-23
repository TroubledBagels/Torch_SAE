"""Temporal VQ-VAE for variable-length SHD rasters [batch, time, 700]."""

import snntorch as snn
import torch
from torch import nn
from torch.nn import functional as F


NUM_CHANNELS = 700


def run_lif_sequence(cell, currents):
    """Run [patch, time, neuron] currents from a fresh membrane state."""
    membrane = torch.zeros_like(currents[:, 0])
    spikes = []
    for current in currents.unbind(dim=1):
        spike, membrane = cell(current, membrane)
        spikes.append(spike)
    # Drop the cell's reference to the final membrane and its autograd graph.
    cell.mem = currents.new_empty(0)
    return torch.stack(spikes, dim=1)


class SpikeSequence(nn.Module):
    """Shared weights across the time bins of one patch, with zero initial state."""

    def __init__(self, inputs, hidden):
        super().__init__()
        self.project = nn.Linear(inputs, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.cell = snn.Leaky(beta=0.8, threshold=1., reset_mechanism="zero")

    def forward(self, x):
        currents = self.norm(self.project(x))
        return run_lif_sequence(self.cell, currents)


class TemporalVQVAE(nn.Module):
    def __init__(self, window=4, bands=7, hidden=64, features=16, codes=256):
        super().__init__()
        if min(window, bands, hidden, features, codes) < 1 or NUM_CHANNELS % bands:
            raise ValueError("Dimensions must be positive and bands must divide 700")
        self.window, self.bands, self.features = window, bands, features
        self.channels_per_band = NUM_CHANNELS // bands
        self.encoder = SpikeSequence(self.channels_per_band, hidden)
        self.pre_vq = nn.Linear(hidden, features)
        self.codebook = nn.Embedding(codes, window * features)
        nn.init.uniform_(self.codebook.weight, -0.2, 0.2)
        self.decoder = SpikeSequence(features, hidden)
        self.readout = nn.Linear(hidden, self.channels_per_band)

    def unpack(self, trajectories, batch, blocks):
        """Decode patches and restore [batch, time, channel] ordering."""
        window = trajectories.size(1)
        logits = self.readout(self.decoder(trajectories))
        band_logits = logits.reshape(
            batch, blocks, self.bands, window, self.channels_per_band
        )
        return band_logits.transpose(2, 3).reshape(
            batch, blocks * window, NUM_CHANNELS
        )

    def window_bins(self, time_bins):
        """Return the number of timesteps processed as one sequence."""
        return self.window

    def _encode_patches(self, raster, lengths):
        """Encode each window and band as an independent time sequence."""
        if raster.ndim != 3 or raster.size(-1) != NUM_CHANNELS or raster.size(1) < 1:
            raise ValueError("Expected [batch, time, 700]")

        batch_size, time_bins, _ = raster.shape
        lengths = lengths.to(raster.device)
        if (
            lengths.shape != (batch_size,)
            or (lengths < 0).any()
            or (lengths > time_bins).any()
            or not lengths.any()
        ):
            raise ValueError("Invalid recording lengths")

        window = self.window_bins(time_bins)
        blocks = (time_bins + window - 1) // window
        padded = F.pad(raster, (0, 0, 0, blocks * window - time_bins))
        # Flatten batch, window index and band. Each row is one LIF sequence.
        windows = padded.reshape(
            batch_size, blocks, window, self.bands, self.channels_per_band
        )
        patches = windows.transpose(2, 3).reshape(-1, window, self.channels_per_band)
        return self.pre_vq(self.encoder(patches)), blocks, lengths

    def forward(self, x, lengths):
        encoded, blocks, lengths = self._encode_patches(x, lengths)
        batch_size, time_bins, _ = x.shape
        window = self.window

        valid_frames = torch.arange(blocks * window, device=x.device)[None, :] < lengths[:, None]
        valid = (
            valid_frames.reshape(batch_size, blocks, 1, window)
            .expand(-1, -1, self.bands, -1)
            .reshape(-1, window, 1)
        )
        codebook = self.codebook.weight
        # Compare only observed frames, including those in partial windows.
        # The squared norm of the encoding is common to every candidate.
        with torch.no_grad():
            code_energy = codebook.reshape(-1, window, self.features).square().sum(-1)
            valid_energy = valid.squeeze(-1).to(encoded.dtype) @ code_energy.T
            cross_term = 2 * (encoded * valid).flatten(1) @ codebook.T
            code_indices = (valid_energy - cross_term).argmin(dim=1)

        chosen = self.codebook(code_indices).reshape_as(encoded)
        observed_features = valid.sum() * self.features
        code_loss = ((chosen - encoded.detach()).square() * valid).sum() / observed_features
        commitment = ((encoded - chosen.detach()).square() * valid).sum() / observed_features

        straight_through = encoded + (chosen - encoded).detach()
        logits = self.unpack(straight_through, batch_size, blocks)[:, :time_bins]
        padding = ~valid.any(dim=1).squeeze(-1)
        ids = code_indices.masked_fill(padding, -1).reshape(batch_size, blocks, self.bands)
        return logits, ids, code_loss, commitment

    def decode_codes(self, ids):
        """Decode complete grids of code IDs to logits; trim the last window as needed."""
        batch, blocks, bands = ids.shape
        if bands != self.bands or (ids < 0).any():
            raise ValueError("Expected a complete token grid with no padding IDs")
        trajectories = self.codebook(ids).reshape(-1, self.window, self.features)
        return self.unpack(trajectories, batch, blocks)


def objective(logits, x, lengths, code_loss, commitment):
    valid = torch.arange(x.size(1), device=x.device)[None, :] < lengths.to(x.device)[:, None]
    cells = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
    reconstruction = (cells.mean(-1) * valid).sum() / valid.sum()
    return reconstruction + code_loss + 0.25 * commitment
