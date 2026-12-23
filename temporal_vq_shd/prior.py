"""Second stage: fit a causal spiking prior to a frozen tokenizer and generate SHD rasters."""
import argparse
from pathlib import Path
import torch
import snntorch as snn
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from data import SHD, collate
from model import TemporalVQVAE


class TokenPrior(nn.Module):
    """Predict the band IDs of the next window from preceding complete windows."""

    def __init__(self, bands, codes, hidden=128):
        super().__init__()
        self.codes, self.bands = codes, bands
        self.embedding = nn.Embedding(codes + 1, 16)
        self.input = nn.Linear(bands * 16, hidden)
        self.feedback = nn.Linear(hidden, hidden, bias=False)
        self.cell = snn.Leaky(beta=.8, reset_mechanism="zero")
        self.head = nn.Linear(hidden, bands * codes)

    def step(self, previous, state):
        current = self.input(self.embedding(previous).flatten(1))
        if state is None:
            mem = torch.zeros_like(current)
        else:
            mem, spike = state
            current = current + self.feedback(spike)
        spike, mem = self.cell(current, mem)
        self.cell.mem = current.new_empty(0)
        return self.head(spike).unflatten(-1, (self.bands, self.codes)), (mem, spike)

    def forward(self, ids):
        previous = torch.full_like(ids[:, 0], self.codes)
        state = None
        outputs = []
        for target in ids.unbind(1):
            logits, state = self.step(previous, state)
            outputs.append(logits)
            previous = target.masked_fill(target < 0, self.codes)
        return torch.stack(outputs, 1)

    @torch.no_grad()
    def sample(self, batch, blocks):
        previous = self.head.weight.new_full((batch, self.bands), self.codes, dtype=torch.long)
        state = None
        tokens = []
        for _ in range(blocks):
            logits, state = self.step(previous, state)
            previous = torch.distributions.Categorical(logits=logits).sample()
            tokens.append(previous)
        return torch.stack(tokens, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sample-steps", type=int, default=700)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.sample_steps) < 1:
        parser.error("epochs, batch size and sample steps must be positive")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.tokenizer, map_location=device, weights_only=True)
    tokenizer = TemporalVQVAE(**saved["config"]).to(device).eval()
    tokenizer.load_state_dict(saved["model"])
    prior = TokenPrior(tokenizer.bands, tokenizer.codebook.num_embeddings).to(device)
    loader = DataLoader(SHD(args.data_dir / "shd_train.h5", bin_ms=saved["bin_ms"]),
                        batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.Adam(prior.parameters(), lr=.001)
    for epoch in range(1, args.epochs + 1):
        with tqdm(loader, desc=f"Prior {epoch}") as bar:
            for x, lengths, _ in bar:
                with torch.no_grad():
                    _, ids, _, _ = tokenizer(x.to(device), lengths)
                logits = prior(ids)
                loss = F.cross_entropy(logits.flatten(0, 2), ids.flatten(), ignore_index=-1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                bar.set_postfix(CE=f"{loss.item():.3f}")
    out = args.tokenizer.parent
    torch.save(prior.state_dict(), out / "prior.pt")
    prior.eval()
    with torch.no_grad():
        blocks = (args.sample_steps + tokenizer.window - 1) // tokenizer.window
        ids = prior.sample(args.batch_size, blocks)
        prob = tokenizer.decode_codes(ids)[:, :args.sample_steps].sigmoid()
        torch.save(dict(ids=ids.cpu(), probabilities=prob.cpu(), spikes=torch.bernoulli(prob).byte().cpu(),
                        bin_ms=saved["bin_ms"]), out / "generated.pt")


if __name__ == "__main__":
    main()
