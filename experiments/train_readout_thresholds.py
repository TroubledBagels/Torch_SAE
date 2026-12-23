"""Ablation: independently learn each output neuron's firing threshold."""
from .readout_ablations import run_ablation

if __name__ == "__main__":
    run_ablation("thresholds")
