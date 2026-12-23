"""Causal snnTorch FS-VAE for binary [batch,time,700] SHD rasters."""
import math
import snntorch as snn
import torch
from torch import nn
from torch.nn import functional as F


class RectangularSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return grad * ((x + 0.2).abs() < 0.5)


class SpikingLayer(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)
        self.norm = nn.LayerNorm(outputs)
        self.cell = snn.Leaky(beta=0.25, threshold=0.2, reset_mechanism="none",
                              spike_grad=RectangularSpike.apply)

    def forward(self, x, state):
        current = 0.2 * self.norm(self.linear(x))
        if state is None:
            state = torch.zeros_like(current)
        spike, voltage = self.cell(current, state)
        self.cell.mem = current.new_empty(0)
        return spike, voltage * (1 - spike)


class SpikingStack(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.layers = nn.ModuleList(SpikingLayer(a, b) for a, b in zip(widths, widths[1:]))

    def step(self, x, states):
        next_states = []
        for i, layer in enumerate(self.layers):
            x, state = layer(x, None if states is None else states[i])
            next_states.append(state)
        return x, next_states


class SHDFSVAE(nn.Module):
    channels = 700

    def __init__(self, hidden=128, latent=32, candidates=8):
        super().__init__()
        if min(hidden, latent, candidates) < 2:
            raise ValueError("hidden, latent and candidates must each be at least two")
        self.latent, self.k = latent, candidates
        self.encoder = SpikingStack([700, hidden, latent])
        self.posterior = SpikingStack([2 * latent, 2 * latent, 4 * latent, latent * candidates])
        self.prior = SpikingStack([latent, 2 * latent, 4 * latent, latent * candidates])
        self.decoder = SpikingStack([latent, hidden])
        self.readout = nn.Linear(hidden, 700)
        nn.init.constant_(self.readout.bias, math.log(0.1 / 0.9))

    def draw(self, candidates):
        index = torch.randint(self.k, (*candidates.shape[:-1], 1), device=candidates.device)
        return candidates.gather(-1, index).squeeze(-1)

    def forward(self, x):
        if x.ndim != 3 or x.size(-1) != 700 or not x.size(1):
            raise ValueError("Expected [batch,time,700]")
        encoder_state = posterior_state = prior_state = decoder_state = None
        previous_latent = x.new_zeros(x.size(0), self.latent)
        logits = []
        posterior_steps = []
        prior_steps = []
        latent_steps = []
        for frame in x.unbind(dim=1):
            features, encoder_state = self.encoder.step(frame, encoder_state)
            posterior_input = torch.cat((features, previous_latent), dim=-1)
            posterior, posterior_state = self.posterior.step(posterior_input, posterior_state)
            prior, prior_state = self.prior.step(previous_latent, prior_state)

            posterior = posterior.unflatten(-1, (self.latent, self.k))
            prior = prior.unflatten(-1, (self.latent, self.k))
            latent = self.draw(posterior)
            hidden, decoder_state = self.decoder.step(latent, decoder_state)

            logits.append(self.readout(hidden))
            posterior_steps.append(posterior)
            prior_steps.append(prior)
            latent_steps.append(latent)
            previous_latent = latent.detach()

        return (
            torch.stack(logits, dim=1),
            torch.stack(posterior_steps, dim=1),
            torch.stack(prior_steps, dim=1),
            torch.stack(latent_steps, dim=1),
        )

    @torch.no_grad()
    def sample(self, batch_size, steps):
        """Draw latent spikes from the prior, then sample decoded events."""
        if min(batch_size, steps) < 1:
            raise ValueError("batch_size and steps must be positive")
        prior_state = decoder_state = None
        previous_latent = self.readout.weight.new_zeros(batch_size, self.latent)
        probability_steps = []
        latent_steps = []
        for _ in range(steps):
            prior, prior_state = self.prior.step(previous_latent, prior_state)
            previous_latent = self.draw(prior.unflatten(-1, (self.latent, self.k)))
            hidden, decoder_state = self.decoder.step(previous_latent, decoder_state)
            probability_steps.append(self.readout(hidden).sigmoid())
            latent_steps.append(previous_latent)

        probabilities = torch.stack(probability_steps, dim=1)
        return torch.bernoulli(probabilities), probabilities, torch.stack(latent_steps, dim=1)


class RecurrentSpikingLayer(SpikingLayer):
    """LIF layer with learned feedback from its previous output spikes."""

    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs)
        self.recurrent = nn.Linear(outputs, outputs, bias=False)
        nn.init.orthogonal_(self.recurrent.weight, gain=0.5)

    def forward(self, x, state):
        drive = self.linear(x)

        if state is None:
            membrane = torch.zeros_like(drive)
        else:
            membrane, previous_spikes = state
            drive = drive + self.recurrent(previous_spikes)

        current = 0.2 * self.norm(drive)
        spikes, voltage = self.cell(current, membrane)
        self.cell.mem = current.new_empty(0)

        next_membrane = voltage * (1 - spikes)
        return spikes, (next_membrane, spikes)


class RecurrentSHDFSVAE(SHDFSVAE):
    """SHD FS-VAE with recurrent encoder and decoder hidden layers."""

    def __init__(self, hidden=128, latent=32, candidates=8):
        super().__init__(hidden=hidden, latent=latent, candidates=candidates)

        # Encoder: 700 inputs -> recurrent hidden layer -> latent features.
        self.encoder.layers[0] = RecurrentSpikingLayer(self.channels, hidden)

        # Decoder: latent spikes -> recurrent hidden layer -> 700 output logits.
        self.decoder.layers[0] = RecurrentSpikingLayer(latent, hidden)


def loss_fn(logits, target, q, p, beta=1.0):
    reconstruction = F.binary_cross_entropy_with_logits(logits, target)
    delta = q.mean(-1) - p.mean(-1)
    trace = torch.zeros_like(delta[:, 0])
    squared = []
    for frame in delta.unbind(1):
        trace = trace + (frame - trace) / 2
        squared.append(trace.square().mean())
    distance = torch.stack(squared).mean()
    return reconstruction + beta * distance, reconstruction, distance
