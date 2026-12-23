"""Experiment 5: train the same temporal autoencoder without vector quantisation.

Run with the same arguments and seed as train_vq_diagnostics.py to compare F1,
precision, recall and reconstruction loss. The unused codebook is retained
and frozen so all shared layers have identical initialisation.
"""

from temporal_vq_shd.model import TemporalVQVAE
from .shd_runner import main


class ContinuousTemporalAE(TemporalVQVAE):
    """Same patch encoder and decoder, but directly decode continuous features."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.codebook.requires_grad_(False)

    def forward(self, x, lengths):
        continuous, blocks, _ = self._encode_patches(x, lengths)
        batch_size, time_bins, _ = x.shape
        logits = self.unpack(continuous, batch_size, blocks)[:, :time_bins]
        # Maintain the training interface; no discrete IDs or auxiliary VQ loss.
        zero = logits.new_zeros(())
        return logits, None, zero, zero

    def decode_codes(self, ids):
        raise NotImplementedError("The continuous ablation does not learn a discrete codebook.")


if __name__ == "__main__":
    main(model_type=ContinuousTemporalAE, quantized=False)
