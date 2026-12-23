"""Global spiking autoencoder with a genuine binary spike readout at 1 ms.

Same 700 -> 896 -> 224 -> 896 -> 700 architecture and eight-bin windows as
train_global_spiking.py, but the output layer is now LIF rather than logits.
Train on exact-bin spikes with a class-balanced MSE + differentiable F1 loss.
No sigmoid, vector quantisation, probability threshold, or density schedule.
"""

from torch import nn

from .losses import spike_reconstruction_loss

from .train_global_spiking import GlobalSpikingAE, GLOBAL_CONFIG
from .train_spiking_latent import SpikingLatentProjection
from .shd_runner import main


class GlobalSpikingReadoutAE(GlobalSpikingAE):
    """LIF output neurons produce the reconstruction directly."""

    spiking_readout = True
    recon_loss_name = "balanced_spike_mse_plus_f1"
    reconstruction_loss = staticmethod(spike_reconstruction_loss)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Preserve the synaptic weights of the original linear readout, but
        # turn its currents into binary LIF spikes. Avoid output LayerNorm:
        # the output must be free to remain entirely silent.
        self.readout = SpikingLatentProjection(self.readout)
        self.readout.norm = nn.Identity()


if __name__ == "__main__":
    main(model_type=GlobalSpikingReadoutAE, quantized=False,
         run_name="global-spiking-readout-1ms-224", description=__doc__,
         model_config=GLOBAL_CONFIG, default_bin_ms=1.0)
