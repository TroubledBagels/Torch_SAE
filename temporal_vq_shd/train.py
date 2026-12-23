"""Train and evaluate the SHD temporal tokenizer."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm.auto import tqdm

if __package__:
    from .data import SHD, collate
    from .model import TemporalVQVAE, objective
    from .views import save_raster, gradient_view
else:
    from data import SHD, collate
    from model import TemporalVQVAE, objective
    from views import save_raster, gradient_view


def epoch_pass(model, loader, device, title, optimizer=None, raster_path=None, bin_ms=1.):
    model.train(optimizer is not None)
    total_loss = frames = true_positives = actual_count = predicted_count = 0
    used = torch.zeros(model.codebook.num_embeddings, dtype=torch.bool, device=device)
    with torch.set_grad_enabled(optimizer is not None), tqdm(loader, desc=title) as bar:
        for rasters, lengths, labels in bar:
            rasters = rasters.to(device)
            lengths = lengths.to(device)
            logits, ids, code_loss, commitment = model(rasters, lengths)
            loss = objective(logits, rasters, lengths, code_loss, commitment)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            valid = torch.arange(rasters.size(1), device=device)[None, :] < lengths[:, None]
            prediction = (logits.detach() >= 0) & valid.unsqueeze(-1)
            target = rasters.bool() & valid.unsqueeze(-1)
            if not frames and raster_path is not None:
                length = lengths[0].item()
                example = target[0, :length].cpu(), prediction[0, :length].cpu(), int(labels[0])
            true_positives += (prediction & target).sum().item()
            actual_count += target.sum().item()
            predicted_count += prediction.sum().item()
            f1 = 2 * true_positives / max(1, actual_count + predicted_count)
            used[ids[ids >= 0]] = True
            batch_frames = lengths.sum().item()
            total_loss += loss.item() * batch_frames
            frames += batch_frames
            bar.set_postfix(loss=f"{total_loss / frames:.4f}", F1=f"{f1:.4f}")
    if raster_path is not None:
        save_raster(*example, bin_ms, title, f1, raster_path)
    tqdm.write(f"{title}: loss={total_loss / frames:.5f} micro-F1={f1:.4f} used codes={used.sum().item()}")
    return total_loss / frames


def main(default_bin_ms=1.0):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("temporal_vq_results"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bin-ms", type=float, default=default_bin_ms)
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = SHD(args.data_dir / "shd_train.h5", bin_ms=args.bin_ms)
    test = SHD(args.data_dir / "shd_test.h5", bin_ms=args.bin_ms)
    if len(train) < 2 or not len(test):
        raise ValueError("Need two training recordings and one test recording")
    n_val = max(1, len(train) // 10)
    train, val = random_split(train, [len(train) - n_val, n_val], generator=torch.Generator().manual_seed(42))

    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)
    train_loader, val_loader = loader(train, True), loader(val)
    config = dict(window=args.window)
    model = TemporalVQVAE(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    args.out.mkdir(parents=True, exist_ok=True)
    validation_dir = args.out / "validation_rasters"
    validation_dir.mkdir(exist_ok=True)
    checkpoint = args.out / "best.pt"
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        epoch_pass(model, train_loader, device, f"Train {epoch}", optimizer)
        score = epoch_pass(model, val_loader, device, f"Validation {epoch}",
                           raster_path=validation_dir / f"validation_{epoch:03}.png", bin_ms=args.bin_ms)
        if score < best:
            best = score
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), config=config, epoch=epoch, bin_ms=args.bin_ms), tmp)
            tmp.replace(checkpoint)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    epoch_pass(model, loader(test), device, "Test", raster_path=args.out / "test_best.png", bin_ms=args.bin_ms)
    gradient_view(model, test, device, args.out / "gradient_view.html", saved["epoch"], 42)


if __name__ == "__main__":
    main()
