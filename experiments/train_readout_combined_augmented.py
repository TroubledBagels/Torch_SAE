"""Train the 1 ms combined spiking readout with paired SHD augmentation."""

from .readout_ablations import run_ablation


if __name__ == "__main__":
    run_ablation("combined", augment=True)
