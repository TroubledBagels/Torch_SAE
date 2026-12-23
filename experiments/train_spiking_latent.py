"""Spiking latent ablation: replace the continuous bottleneck with 16 LIF neurons.

No vector quantisation or VQ loss is used. The encoder, decoder, patch layout,
training objective and shared initial weights match train_continuous.py.

Run: uv run -m experiments.train_spiking_latent
"""

import snntorch as snn
from torch import nn

from temporal_vq_shd.model import run_lif_sequence

from .train_continuous import ContinuousTemporalAE
from .shd_runner import main


class SpikingLatentProjection(nn.Module):
    """Linear synaptic projection, normalised currents and a binary LIF output."""

    def __init__(self, project):
        super().__init__()
        # Reuse the already-initialised 64 -> 16 projection, so the weights of
        # the shared layers are identical to the continuous ablation at seed 42.
        self.project = project
        self.norm = nn.LayerNorm(project.out_features)
        self.cell = snn.Leaky(beta=0.8, threshold=1., reset_mechanism="zero")
        self.last_spikes = None

    def forward(self, x):
        currents = self.norm(self.project(x))
        spikes = run_lif_sequence(self.cell, currents)
        self.last_spikes = spikes.detach()
        return spikes


class SpikingLatentAE(ContinuousTemporalAE):
    """Encode each patch as a binary [window, features] spike trajectory."""

    spiking_latent = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pre_vq = SpikingLatentProjection(self.pre_vq)


if __name__ == "__main__":
    main(model_type=SpikingLatentAE, quantized=False,
         run_name="spiking-latent", description=__doc__)
