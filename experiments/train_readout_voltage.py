"""Ablation: auxiliary BCE on output membrane voltage."""
from .readout_ablations import run_ablation

if __name__ == "__main__":
    run_ablation("voltage")
