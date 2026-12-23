import base64
import io
from html import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

if __package__:
    from .model import objective
else:
    from model import objective


def gradient_view(model, dataset, device, path, epoch, seed):
    # Differentiate the model input while treating the reconstruction target as fixed.
    model.eval()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    raster, label, cropped = dataset[0]
    x = raster.unsqueeze(0).to(device).requires_grad_()
    lengths = torch.tensor([len(raster)], device=device)
    logits, _, code_loss, commitment = model(x, lengths)
    loss = objective(logits, x.detach(), lengths, code_loss, commitment)
    loss.backward()

    save_gradient_view(model, raster, logits, x.grad, dataset.bin_ms, path, epoch, label, cropped, loss)


def save_gradient_view(model, raster, logits, input_gradient, bin_ms, path, epoch, label, cropped, loss):
    """Render the same gradient report for each trainer's objective."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), constrained_layout=True)
    panels = [
        (raster, "Input spike occupancy", "gray_r", 0, 1),
        (logits[0].detach().sigmoid(), "Reconstructed occupancy probability", "viridis", 0, 1),
        (input_gradient[0].abs(), "Absolute surrogate gradient of loss with respect to input", "magma", 0, None),
    ]
    for axis, (values, title, cmap, low, high) in zip(axes, panels):
        image = axis.imshow(values.cpu().T, aspect="auto", origin="lower", interpolation="nearest",
                            extent=(0, bin_ms * len(raster), -0.5, 699.5),
                            cmap=cmap, vmin=low, vmax=high)
        axis.set(title=title, ylabel="Cochlear channel")
        fig.colorbar(image, ax=axis, shrink=0.85)
    axes[-1].set_xlabel("Time (ms)")
    with io.BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=130)
        png = base64.b64encode(buffer.getvalue()).decode("ascii")
    plt.close(fig)

    rows = []
    for name, param in model.named_parameters():
        grad = param.grad
        stats = ("missing", "missing") if grad is None else (
            f"{grad.abs().mean().item():.4g}", f"{grad.abs().max().item():.4g}")
        rows.append(f"<tr><td>{escape(name)}</td><td>{stats[0]}</td><td>{stats[1]}</td></tr>")
    path.write_text(
        '<!doctype html><meta charset="utf-8"><title>SHD gradient view</title>'
        '<style>body{max-width:1000px;margin:2em auto;font:16px system-ui;padding:0 1em}'
        'img{width:100%}td,th{padding:.3em 1em;text-align:left}tr:nth-child(even){background:#eee}</style>'
        f'<h1>SHD gradient view</h1><p>Best validation epoch {epoch} · test example 0 · '
        f'label {label} · cropped events {cropped} · loss {loss.item():.5f}</p>'
        f'<img src="data:image/png;base64,{png}" alt="Input, reconstruction, and input gradient heatmaps">'
        '<h2>Parameter gradients</h2><p>Absolute gradients for this example, before clipping.</p>'
        '<table><tr><th>Parameter</th><th>Mean</th><th>Maximum</th></tr>'
        + ''.join(rows) + '</table>', encoding="utf-8")


def save_raster(target, prediction, label, bin_ms, title, split_f1, path):
    """Plot the observed and reconstructed spikes for one recording."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, raster, name in zip(axes, (target, prediction), ("Recorded", "Reconstructed")):
        time, channel = raster.nonzero(as_tuple=True)
        ax.scatter((time.numpy() + 0.5) * bin_ms, channel.numpy(), s=3, marker="|")
        ax.set(ylabel="Cochlear channel", title=f"{name} · {len(time)} occupied bins",
               xlim=(0, target.shape[0] * bin_ms), ylim=(-0.5, target.shape[1] - 0.5))
    axes[-1].set_xlabel("Time (ms)")
    fig.suptitle(f"{title} · first recording (label {label}) · split micro-F1 {split_f1:.4f}")
    fig.savefig(path, dpi=150)
    plt.close(fig)
