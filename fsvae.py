"""snnTorch port of Kamata et al., Fully Spiking Variational Autoencoder.

Adapted from https://github.com/kamata1729/FullySpikingVAE (MIT, see LICENSE).
Public tensors use upstream's time-last convention.
"""
import random

import snntorch as snn
import torch
from torch import nn
from torch.nn import functional as F


class _Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, overdrive):
        ctx.save_for_backward(overdrive)
        return (overdrive > 0).to(overdrive.dtype)

    @staticmethod
    def backward(ctx, grad):
        (overdrive,) = ctx.saved_tensors
        # Upstream centers its rectangular gradient on membrane voltage zero.
        return grad * ((overdrive + 0.2).abs() < 0.5)


class SpikeSequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = snn.Leaky(beta=0.25, threshold=0.2, reset_mechanism="none",
                              spike_grad=_Spike.apply)
        # Fixed snnTorch constants are reconstructed by __init__. This keeps
        # the state dict compatible with the authors' pretrained weights.
        for name, _ in self.cell.named_buffers(recurse=False):
            self.cell._non_persistent_buffers_set.add(name)

    def forward(self, x):
        membrane = torch.zeros_like(x[..., 0])
        spikes = []
        for current in x.unbind(-1):
            spike, membrane = self.cell(current, membrane)
            spikes.append(spike)
            # Explicit reset preserves the upstream gradient through the spike.
            membrane = membrane * (1 - spike)
        self.cell.mem = x.new_empty(0)
        return torch.stack(spikes, dim=-1)


class TemporalBN(nn.BatchNorm2d):
    """Channel normalization across batch, space and time, scaled before affine."""

    def __init__(self, channels, alpha=1):
        super().__init__(channels)
        self.scale = alpha * 0.2

    def forward(self, x):
        axes = (0, *range(2, x.ndim))
        shape = (1, -1, *([1] * (x.ndim - 2)))
        if self.training:
            mean = x.mean(axes)
            var = x.var(axes, unbiased=False)
            count = x.numel() // x.size(1)
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                self.running_mean.lerp_(mean.detach(), self.momentum)
                if count > 1:
                    self.running_var.lerp_(var.detach() * (count / (count - 1)), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        y = self.scale * (x - mean.view(shape)) / (var.view(shape) + self.eps).sqrt()
        return y * self.weight.view(shape) + self.bias.view(shape)


class SpikeLinear(nn.Linear):
    def __init__(self, inputs, outputs, alpha=1):
        super().__init__(inputs, outputs)
        self.bn = TemporalBN(outputs, alpha)
        self.spike = SpikeSequence()

    def forward(self, x):
        y = super().forward(x.transpose(1, 2)).transpose(1, 2)
        return self.spike(self.bn(y))


class Down(nn.Conv3d):
    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs, (3, 3, 1), (2, 2, 1), (1, 1, 0))
        self.bn = TemporalBN(outputs)
        self.spike = SpikeSequence()

    def forward(self, x):
        return self.spike(self.bn(super().forward(x)))


class Up(nn.ConvTranspose3d):
    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs, (3, 3, 1), (2, 2, 1), (1, 1, 0), (1, 1, 0))
        self.bn = TemporalBN(outputs)
        self.spike = SpikeSequence()

    def forward(self, x):
        return self.spike(self.bn(super().forward(x)))


class BernoulliNetwork(nn.Module):
    def __init__(self, inputs, latent, k):
        super().__init__()
        self.k = k
        self.layers = nn.Sequential(
            SpikeLinear(inputs, 2 * latent, alpha=2),
            SpikeLinear(2 * latent, 4 * latent, alpha=2),
            SpikeLinear(4 * latent, latent * k, alpha=2),
        )
        self.register_buffer("initial_input", torch.zeros(1, latent, 1))

    def candidates(self, x):
        return self.layers(x).unflatten(1, (-1, self.k))  # B, latent, k, time

    def start(self, batch):
        return self.initial_input.expand(batch, -1, -1)

    def indices(self, history):
        return torch.randint(self.k, (*history.shape[:2], 1, 1), device=history.device)


class Posterior(BernoulliNetwork):
    def forward(self, x):
        history = self.start(x.size(0))
        indices = []
        # As in upstream, build a detached prefix, then replay the same choices
        # on the full sequence for temporal batch normalization and gradients.
        with torch.no_grad():
            for t in range(x.size(-1) - 1):
                q = self.candidates(torch.cat((x[..., :t + 1], history), dim=1))
                index = self.indices(history)
                indices.append(index)
                z = q[..., -1:].gather(2, index).squeeze(2)
                history = torch.cat((history, z), dim=-1)
        indices.append(self.indices(history))
        q = self.candidates(torch.cat((x, history), dim=1))
        return q.gather(2, torch.cat(indices, dim=-1)).squeeze(2), q


class Prior(BernoulliNetwork):
    def forward(self, z, probability=None):
        z = z.detach()
        history = self.start(z.size(0))
        if probability is None or not self.training:
            history = torch.cat((history, z[..., :-1]), dim=-1)
        else:
            with torch.no_grad():
                for t in range(z.size(-1) - 1):
                    if t >= 5 and random.random() < probability:
                        rate = self.candidates(history)[..., -1:].mean(2)
                        spike = (rate + 0.001 * torch.randn_like(rate) > 0.5).to(z.dtype)
                    else:
                        spike = z[..., t:t + 1]
                    history = torch.cat((history, spike), dim=-1)
        return self.candidates(history)

    def sample(self, batch, steps):
        history = self.start(batch)
        for _ in range(steps):
            p = self.candidates(history)[..., -1:]
            spike = p.gather(2, self.indices(history)).squeeze(2)
            history = torch.cat((history, spike), dim=-1)
        return history[..., 1:]


class Readout(nn.Module):
    def __init__(self, steps):
        super().__init__()
        self.register_buffer("coef", (0.8 ** torch.arange(steps - 1, -1, -1)).view(1, 1, 1, 1, -1))

    def forward(self, x):
        return (x * self.coef).sum(-1).tanh()


def psp(x):
    state = torch.zeros_like(x[..., 0])
    trace = []
    for current in x.unbind(-1):
        state = state + (current - state) / 2
        trace.append(state)
    return torch.stack(trace, dim=-1)


class FSVAE(nn.Module):
    """32x32 base or 64x64 large FS-VAE, accepting BCHW or BCHWT input."""

    def __init__(self, in_channels=3, image_size=32, latent_dim=128, n_steps=16, k=20):
        super().__init__()
        if image_size not in (32, 64) or min(in_channels, latent_dim, n_steps, k) < 1:
            raise ValueError("Use image_size 32 or 64 and positive model dimensions.")
        self.image_size = image_size
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.n_steps = n_steps
        self.k = k
        self.p = 0.0
        widths = [32, 64, 128, 256] if image_size == 32 else [32, 64, 128, 256, 512]
        self.encoder = nn.Sequential(*(Down(i, o) for i, o in zip([in_channels] + widths, widths)))
        self.before_latent_layer = SpikeLinear(4 * widths[-1], latent_dim)
        self.prior = Prior(latent_dim, latent_dim, k)
        self.posterior = Posterior(2 * latent_dim, latent_dim, k)
        self.decoder_input = SpikeLinear(latent_dim, 4 * widths[-1])
        reverse = widths[::-1]
        self.decoder = nn.Sequential(*(Up(i, o) for i, o in zip(reverse, reverse[1:])))
        self.final_layer = nn.Sequential(Up(widths[0], widths[0]), nn.ConvTranspose3d(
            widths[0], in_channels, (3, 3, 1), padding=(1, 1, 0)))
        self.membrane_output_layer = Readout(n_steps)

    def encode(self, x, scheduled=False):
        if x.ndim == 4:
            x = x.unsqueeze(-1).expand(*x.shape, self.n_steps)
        if x.shape[1:] != (self.in_channels, self.image_size, self.image_size, self.n_steps):
            raise ValueError("Expected BCHW or BCHWT matching the model's channels, size and steps.")
        features = self.before_latent_layer(self.encoder(x).flatten(1, 3))
        z, q = self.posterior(features)
        return z, q, self.prior(z, self.p if scheduled else None)

    def decode(self, z):
        if z.ndim != 3 or z.shape[1:] != (self.latent_dim, self.n_steps):
            raise ValueError("Expected latent tensor shaped [batch, latent_dim, n_steps].")
        x = self.decoder_input(z).unflatten(1, (-1, 2, 2))
        return self.membrane_output_layer(self.final_layer(self.decoder(x)))

    def forward(self, x, scheduled=False):
        z, q, p = self.encode(x, scheduled)
        return self.decode(z), q, p, z

    @torch.no_grad()
    def sample(self, batch_size=64):
        """Unconditional generation. Use model.eval() to use running BN statistics."""
        z = self.prior.sample(batch_size, self.n_steps)
        return self.decode(z), z

    def update_p(self, epoch, max_epoch):
        self.p = 0.1 + 0.2 * epoch / max_epoch

    @torch.no_grad()
    def weight_clipper(self):
        for param in self.parameters():
            param.clamp_(-4, 4)

    def loss_function_mmd(self, input_img, recons_img, q_z, p_z):
        rec = F.mse_loss(recons_img, input_img)
        dist = F.mse_loss(psp(q_z.mean(2)), psp(p_z.mean(2)))
        return {"loss": rec + dist, "Reconstruction_Loss": rec, "Distance_Loss": dist}

    def loss_function_kld(self, input_img, recons_img, q_z, p_z):
        rec = F.mse_loss(recons_img, input_img)
        q, p = q_z.mean(2), p_z.mean(2)
        kl = q * ((q + 0.01) / (p + 0.01)).log() + (1 - q) * ((1.01 - q) / (1.01 - p)).log()
        dist = kl.sum((1, 2)).mean()
        return {"loss": rec + 1e-4 * dist, "Reconstruction_Loss": rec, "Distance_Loss": dist}
