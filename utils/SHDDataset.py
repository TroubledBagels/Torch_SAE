"""In-memory SHD dataset for channel-first spiking models."""

import math

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class SHDDataset(Dataset):
    """Bin event timestamps in seconds and return float rasters with labels."""

    def __init__(self, root, transform=None, train=True, t_bin_size=0.001, transpose=True, device='cpu'):
        super(SHDDataset, self).__init__()
        self.root = root
        self.transform = transform
        self.train = train

        filename = "shd_train.h5" if train else "shd_test.h5"

        with h5py.File(root / filename, "r") as f:
            print("Keys: %s" % f.keys())
            self.times = [np.array(t) for t in f["spikes"]["times"]]
            self.units = [np.array(u) for u in f["spikes"]["units"]]
            self.labels = torch.as_tensor(np.array(list(f["labels"])))

        print(len(self.times), len(self.units), len(self.labels))

        duration = 1.369 if self.train else 1.17
        tensor_time = math.ceil(duration / t_bin_size + 1)

        self.data = torch.zeros((len(self.times), tensor_time, 700), dtype=torch.uint8)

        for i, (times, units) in enumerate(zip(self.times, self.units)):
            time_bins = np.floor(times / t_bin_size).astype(np.int64)

            # Ensure indices fall inside the tensor
            time_bins = np.clip(time_bins, 0, tensor_time - 1)

            self.data[i, time_bins, units.astype(np.int64)] = 1

        if transpose:
            self.data = self.data.permute(0, 2, 1)

        self.data = self.data.to(device)
        self.labels = self.labels.to(device)

    def __getitem__(self, idx):
        spikes = self.data[idx]
        label = self.labels[idx]

        if self.transform is not None:
            spikes = self.transform(spikes)

        return spikes.to(torch.float32), label

    def __len__(self):
        return self.data.shape[0]

    def shape(self):
        return self.data.shape


if __name__ == "__main__":
    import pathlib
    home = pathlib.Path("~").expanduser()
    local_dir = home / "data" / "shd" / "SHD"

    ds = SHDDataset(local_dir, train=True)
    print(ds.shape())

    print(torch.sum(next(iter(ds))[0]))
