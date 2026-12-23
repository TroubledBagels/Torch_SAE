"""Export the temporal gradient viewer for a trained combined readout."""

import argparse
from pathlib import Path

import torch
from torch import nn

from ..readout_ablations import ReadoutAblationAE
from shd_fsvae.data import SHD
from utils.GradientViewer import export_gradient_viewer


class TraceProjection(nn.Module):
    """Expose one linear call per bin to the existing viewer hooks."""

    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, patches):
        frames = patches.flatten(0, 1).split(1)
        return torch.cat([self.linear(frame) for frame in frames]).reshape(*patches.shape[:2], -1)


class ViewerAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, sample):
        lengths = torch.full((sample.size(0),), sample.size(2), device=sample.device, dtype=torch.long)
        return self.model(sample.transpose(1, 2), lengths)[0].transpose(1, 2)

    def objective(self, output, target):
        valid = torch.ones((target.size(0), target.size(2)), device=target.device, dtype=torch.bool)
        return self.model.reconstruction_loss(output.transpose(1, 2), target.transpose(1, 2), valid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("output_models/global-readout-combined-1ms-224/best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path.home() / "data/shd/SHD")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--sample", type=int, default=0, help="Index in the SHD split file")
    parser.add_argument("--bins", type=int, default=128, help="Maximum bins to trace, rounded down to complete model windows")
    parser.add_argument("--start-bin", type=int, help="Window-aligned offset. Defaults to the most active aligned crop")
    parser.add_argument("--max-nodes", type=int, default=12, help="Display up to this many neurons per layer, ranked by mean absolute gradient")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.max_nodes < 1 or args.bins < 1:
        parser.error("--bins and --max-nodes must be positive")
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    saved = torch.load(args.checkpoint.expanduser(), map_location="cpu", weights_only=True)
    model = ReadoutAblationAE(**saved["config"])
    model.load_state_dict(saved["model"])
    data = SHD(args.data_dir.expanduser() / f"shd_{args.split}.h5", steps=saved["steps"], bin_ms=saved["bin_ms"])
    if not 0 <= args.sample < len(data):
        parser.error(f"--sample must be in [0, {len(data) - 1}]")
    raster, label, _ = data[args.sample]
    window = model.window
    start = args.start_bin
    if window == -1:
        if start not in (None, 0):
            parser.error("Full-recording traces must begin at bin 0 to include the membrane history")
        start = 0
        length = min(args.bins, len(raster))
    else:
        length = min(args.bins, len(raster)) // window * window
        if not length:
            parser.error(f"Trace requires at least one complete window ({window} bins)")
        if start is None:
            counts = raster[:len(raster) // window * window].reshape(-1, window, 700).sum((1, 2))
            start = int(counts.unfold(0, length // window, 1).sum(1).argmax()) * window
        if start < 0 or start % window or start + length > len(raster):
            parser.error(f"--start-bin must be a multiple of {window} and the crop must fit in the recording")

    layers = []
    for name, projection in zip(("Encoder", "Latent", "Decoder", "Readout"),
                                ("encoder", "pre_vq", "decoder", "readout")):
        stage = getattr(model, projection)
        stage.project = TraceProjection(stage.project)
        layers.append({"name": name, "module": f"model.{projection}.project.linear",
                       "neuron": f"model.{projection}.cell"})
    adapter = ViewerAdapter(model)
    structure = {"layers": layers, "latent_stage": 2,
                 "stage_names": ["SHD input", "Encoder", "Latent", "Decoder", "Output spikes"],
                 "objective_name": model.recon_loss_name,
                 "sample_metadata": {"checkpoint": str(args.checkpoint), "epoch": saved["epoch"],
                                     "split": args.split, "sample": args.sample, "label": label,
                                     "start_bin": start, "bins": length, "bin_ms": saved["bin_ms"]}}
    out = args.out or Path("gradient_trace/global-readout-combined") / f"{args.split}-{args.sample}-bin-{start}"
    export_gradient_viewer(adapter, raster[start:start + length].T, out.expanduser(),
                           device=args.device, structure=structure, objective=adapter.objective,
                           max_nodes=args.max_nodes)


if __name__ == "__main__":
    main()
