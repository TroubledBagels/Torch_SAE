"""Train the SHD VQ baseline and report codebook and spike diagnostics."""

from .shd_runner import main


if __name__ == "__main__":
    main(description=__doc__)
