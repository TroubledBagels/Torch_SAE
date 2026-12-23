"""Training-only, paired augmentation for binary 1 ms SHD rasters."""

import math
from dataclasses import dataclass

import torch

from train import collate


@dataclass(frozen=True)
class SHDAugmentation:
    probability: float = 0.5
    time_stretch: float = 0.05
    time_jitter: int = 1
    channel_shift: int = 10

    def __post_init__(self):
        if not 0 <= self.probability <= 1:
            raise ValueError("Augmentation probability must be between zero and one")
        if not math.isfinite(self.time_stretch) or not 0 <= self.time_stretch < 1:
            raise ValueError("Time stretch must be a fraction in [0, 1)")
        if self.time_jitter < 0 or self.channel_shift < 0:
            raise ValueError("Time jitter and channel shift must be nonnegative")


class AugmentedSHDCollate:
    """Transform training rasters before they are used as both inputs and targets."""

    def __init__(self, config, seed):
        self.config = config
        self.generator = torch.Generator().manual_seed(seed)

    def __call__(self, batch):
        rasters, lengths, labels = collate(batch)
        config = self.config
        selected_mask = torch.rand(len(rasters), generator=self.generator) < config.probability
        selected = selected_mask.nonzero().flatten()
        if not len(selected):
            return rasters, lengths, labels

        recording, frame, channel = rasters[selected].nonzero(as_tuple=True)
        recording_count = len(selected)
        # Draw stretch and channel shift per recording, then jitter per event.
        stretch = torch.empty(recording_count).uniform_(
            1 - config.time_stretch, 1 + config.time_stretch, generator=self.generator
        )
        channel_shift = torch.randint(
            -config.channel_shift, config.channel_shift + 1,
            (recording_count,), generator=self.generator,
        )
        jitter = torch.randint(
            -config.time_jitter, config.time_jitter + 1, frame.shape,
            generator=self.generator,
        )

        recording_lengths = lengths[selected][recording]
        shifted_frame = ((frame + 0.5) * stretch[recording]).floor().long() + jitter
        shifted_channel = channel + channel_shift[recording]
        inside = (
            (frame < recording_lengths)
            & (shifted_frame >= 0)
            & (shifted_frame < recording_lengths)
            & (shifted_channel >= 0)
            & (shifted_channel < rasters.size(2))
        )
        rasters[selected] = 0
        retained_recordings = selected[recording[inside]]
        rasters[retained_recordings, shifted_frame[inside], shifted_channel[inside]] = 1
        return rasters, lengths, labels
