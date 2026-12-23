"""Run the shared temporal tokenizer trainer with 5 ms bins by default."""

from temporal_vq_shd.train import main as train_tokenizer


def main():
    train_tokenizer(default_bin_ms=5.0)


if __name__ == "__main__":
    main()
