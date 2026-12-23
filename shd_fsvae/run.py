"""Train, evaluate and generate SHD spike rasters."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader
from model import SHDFSVAE, loss_fn
from data import SHD


def run_epoch(model, loader, device, beta, optimizer=None):
    model.train(optimizer is not None)
    examples = occupied = predicted = hits = cells = cropped = 0
    total_loss = total_bce = total_distance = total_probability = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for rasters, _, missed in loader:
            rasters = rasters.to(device)
            logits, posterior, prior, _ = model(rasters)
            loss, bce, distance = loss_fn(logits, rasters, posterior, prior, beta)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            batch_size = len(rasters)
            examples += batch_size
            total_loss += loss.item() * batch_size
            total_bce += bce.item() * batch_size
            total_distance += distance.item() * batch_size
            predicted_spikes = logits.detach() >= 0
            occupied += int(rasters.sum())
            predicted += int(predicted_spikes.sum())
            hits += int((predicted_spikes * rasters).sum())
            total_probability += logits.detach().sigmoid().sum().item()
            cells += rasters.numel()
            cropped += int(missed.sum())

    return dict(
        examples=examples,
        loss=total_loss / examples,
        bce=total_bce / examples,
        psp_mmd=total_distance / examples,
        target_occupancy=occupied / cells,
        mean_probability=total_probability / cells,
        f1_at_half=2 * hits / max(predicted + occupied, 1),
        cropped_events=cropped,
    )


def save_checkpoint(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd", required=True)
    train, evaluate, sample = (subs.add_parser(n) for n in ("train", "eval", "sample"))
    for sub in (train, evaluate, sample):
        sub.add_argument("--checkpoint", required=True, type=Path)
        sub.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        sub.add_argument("--batch-size", default=16, type=int)
        sub.add_argument("--seed", default=42, type=int)
    for sub in (train, evaluate):
        sub.add_argument("--data", required=True)
        sub.add_argument("--workers", default=0, type=int)
    for name, default in dict(epochs=30, steps=64, hidden=128, latent=32, candidates=8).items():
        train.add_argument("--" + name, type=int, default=default)
    train.add_argument("--bin-ms", type=float, default=25)
    train.add_argument("--beta", type=float, default=1.)
    train.add_argument("--lr", type=float, default=.001)
    sample.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.cmd == "train":
        if args.epochs < 1 or args.beta < 0 or args.lr <= 0:
            parser.error("Invalid training parameters")
        config = dict(hidden=args.hidden, latent=args.latent, candidates=args.candidates)
        model = SHDFSVAE(**config).to(args.device)
        loader = DataLoader(SHD(args.data, args.steps, args.bin_ms), batch_size=args.batch_size,
                            shuffle=True, num_workers=args.workers)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        for epoch in range(1, args.epochs + 1):
            print(json.dumps(dict(epoch=epoch, **run_epoch(model, loader, args.device, args.beta, optimizer))))
            save_checkpoint(args.checkpoint, dict(config=config, model=model.state_dict(), epoch=epoch,
                                                  steps=args.steps, bin_ms=args.bin_ms, beta=args.beta))
        return
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = SHDFSVAE(**saved["config"]).to(args.device)
    model.load_state_dict(saved["model"])
    model.eval()
    if args.cmd == "eval":
        loader = DataLoader(SHD(args.data, saved["steps"], saved["bin_ms"]), batch_size=args.batch_size,
                            num_workers=args.workers)
        print(json.dumps(run_epoch(model, loader, args.device, saved["beta"])))
    else:
        x, p, z = model.sample(args.batch_size, saved["steps"])
        torch.save(dict(spikes=x.byte().cpu(), probabilities=p.cpu(), latent=z.byte().cpu(),
                        bin_ms=saved["bin_ms"]), args.out)


if __name__ == "__main__":
    main()
