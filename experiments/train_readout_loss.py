"""Ablation: target-normalised spike loss instead of class-balanced MSE."""
from .readout_ablations import run_ablation

if __name__ == "__main__":
    run_ablation("loss")
