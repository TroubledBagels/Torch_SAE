"""Load Spiking Heidelberg Digits recordings from an uncompressed SHD HDF5 file."""

import os
from operator import index

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


NUM_CHANNELS = 700
DEFAULT_DURATION_MS = 1370


def _format_recording(times, units, steps, bin_ms):
    times = np.asarray(times, dtype=np.float64)
    units = np.asarray(units, dtype=np.int64)

    if times.ndim != 1 or units.shape != times.shape:
        raise ValueError("Expected one channel ID per spike timestamp.")
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Spike timestamps must be finite and nonnegative.")
    if ((units < 0) | (units >= NUM_CHANNELS)).any():
        raise ValueError(f"Channel IDs must be between 0 and {NUM_CHANNELS - 1}.")

    if bin_ms is None:
        # Column 0 holds seconds. Column 1 holds channel IDs, which are
        # represented exactly in float64 and can be recovered with .long().
        events = np.column_stack((times, units))
        return torch.from_numpy(events), 0

    bins = np.floor(times * (1000.0 / bin_ms)).astype(np.int64)

    if steps is None:
        # Include the bin containing the last spike, even if it is the only one.
        steps = int(bins.max()) + 1 if bins.size else 0

    keep = bins < steps
    raster = torch.zeros((steps, NUM_CHANNELS), dtype=torch.float32)
    raster[torch.from_numpy(bins[keep]), torch.from_numpy(units[keep])] = 1.0
    cropped = int(np.count_nonzero(~keep))
    return raster, cropped


class SHD(Dataset):
    """Return a binary raster, label, and count of events outside the window.

    Bin widths are in milliseconds and HDF5 timestamps are in seconds.
    By default the window is 1370 ms, rounded to a whole number of bins.
    Set `steps` to specify the number of bins explicitly.
    """

    def __init__(self, path, steps=None, bin_ms=1.0):
        if steps is None:
            steps = round(DEFAULT_DURATION_MS / bin_ms)
        if steps is not None:
            steps = index(steps)
            if steps < 1:
                raise ValueError("steps must be a positive integer.")
            if bin_ms is None:
                raise ValueError("Specify bin_ms when requesting a fixed window.")

        if bin_ms is not None:
            bin_ms = float(bin_ms)
            if not np.isfinite(bin_ms) or bin_ms <= 0:
                raise ValueError("bin_ms must be finite and positive.")

        self.path = os.fspath(path)
        self.steps = steps
        self.bin_ms = bin_ms
        self.file = None
        self.pid = None

        with h5py.File(self.path, "r") as file:
            self.length = len(file["labels"])
            for key in ("spikes/times", "spikes/units"):
                if len(file[key]) != self.length:
                    raise ValueError(f"{key} and labels have different lengths.")

    def __len__(self):
        return self.length

    def __getstate__(self):
        # Each DataLoader worker opens its own HDF5 handle.
        return dict(self.__dict__, file=None, pid=None)

    def __getitem__(self, i):
        pid = os.getpid()
        if self.pid != pid:
            if self.file is not None:
                self.file.close()
            self.file = h5py.File(self.path, "r")
            self.pid = pid

        sample, cropped = _format_recording(
            times=self.file["spikes/times"][i],
            units=self.file["spikes/units"][i],
            steps=self.steps,
            bin_ms=self.bin_ms,
        )
        return sample, int(self.file["labels"][i]), cropped


def collate_recordings(batch):
    """Keep one tensor per recording so variable-length samples need no padding."""
    samples, labels, cropped = zip(*batch)
    return (
        list(samples),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(cropped, dtype=torch.long),
    )
