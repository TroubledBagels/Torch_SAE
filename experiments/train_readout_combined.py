"""Combined ablation: revised spike loss, voltage loss, stabilisation, learned thresholds and faster output decay."""
from .readout_ablations import run_ablation

if __name__ == "__main__":
    run_ablation("combined")
