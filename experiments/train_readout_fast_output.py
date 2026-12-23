"""Ablation: output membrane decay beta=0.2 rather than 0.8."""
from .readout_ablations import run_ablation

if __name__ == "__main__":
    run_ablation("fast-output")
