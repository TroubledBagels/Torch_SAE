"""Ablation: readout weight decay and per-neuron norm constraints."""
from .readout_ablations import run_ablation

if __name__ == "__main__":
    run_ablation("stabilised")
