"""Globally connected spiking autoencoder for SHD.

Treat all 700 cochlear channels as one band. Use 896 encoder LIF neurons,
224 binary latent LIF neurons and 896 decoder LIF neurons. No vector
quantisation is performed. Use 1 ms bins and eight-bin (8 ms) windows by
default. The previous 5 ms, 112-neuron experiment remains in its own directory.

Run: uv run -m experiments.train_global_spiking
"""

from .train_spiking_latent import SpikingLatentAE
from .shd_runner import main


GLOBAL_CONFIG = dict(window=8, bands=1, hidden=896, features=224)


class GlobalSpikingAE(SpikingLatentAE):
    """Fully connected across channels, with a binary spiking bottleneck."""

    def __init__(self, window=8, bands=1, hidden=896, features=224):
        if bands != 1:
            raise ValueError("GlobalSpikingAE must process all 700 channels as one band")
        # The parent constructs a codebook for the VQ interface; this model
        # never needs it. Remove even the frozen placeholder from its state.
        super().__init__(window=window, bands=bands, hidden=hidden, features=features, codes=1)
        del self.codebook


if __name__ == "__main__":
    main(model_type=GlobalSpikingAE, quantized=False,
         run_name="global-spiking-1ms-224", description=__doc__, model_config=GLOBAL_CONFIG,
         default_bin_ms=1.0)
