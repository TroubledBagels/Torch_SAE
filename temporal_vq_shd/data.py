"""Read the official uncompressed SHD HDF5 splits; timestamps are in seconds."""
import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def rasterize(times, units, steps, bin_ms):
    times = np.asarray(times, dtype=np.float64)
    units = np.asarray(units, dtype=np.int64)
    if times.shape != units.shape or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("Invalid spike times")
    if ((units < 0) | (units >= 700)).any():
        raise ValueError("Invalid SHD unit ID")
    bins = np.floor(times * (1000 / bin_ms)).astype(np.int64)
    if steps is None:
        steps = int(bins.max()) + 1 if bins.size else 0
    valid = bins < steps
    raster = torch.zeros(steps, 700)
    raster[bins[valid], units[valid]] = 1
    return raster, int((~valid).sum())


class SHD(Dataset):
    def __init__(self, path, steps=None, bin_ms=1.0):
        if (steps is not None and steps < 1) or not np.isfinite(bin_ms) or bin_ms <= 0:
            raise ValueError("Invalid window")
        self.path, self.steps, self.bin_ms = str(path), steps, bin_ms
        self.file = self.pid = None
        with h5py.File(path, "r") as f:
            self.length = len(f["labels"])
            if any(len(f[k]) != self.length for k in ("spikes/times", "spikes/units")):
                raise ValueError("Inconsistent lengths")

    def __len__(self):
        return self.length

    def __getstate__(self):
        return dict(self.__dict__, file=None, pid=None)

    def __getitem__(self, i):
        if self.pid != os.getpid():
            if self.file is not None:
                self.file.close()
            self.file = h5py.File(self.path, "r")
            self.pid = os.getpid()
        x, cropped = rasterize(self.file["spikes/times"][i], self.file["spikes/units"][i],
                               self.steps, self.bin_ms)
        return x, int(self.file["labels"][i]), cropped


def collate(batch):
    from torch.nn.utils.rnn import pad_sequence
    rasters, labels, _ = zip(*batch)
    lengths = torch.tensor([len(x) for x in rasters])
    if not lengths.any():
        raise ValueError("Batch has no observed time bins")
    return pad_sequence(rasters, batch_first=True), lengths, torch.tensor(labels)
