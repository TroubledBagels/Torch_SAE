# Spiking Heidelberg Digits FS-VAE

Install requirements from this folder and download the official shd_train.h5.gz and shd_test.h5.gz from https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/. Decompress each with gzip -dk. Run:

    python -m pip install -r requirements.txt
    python run.py train --data shd_train.h5 --checkpoint shd.pt --epochs 30
    python run.py eval --data shd_test.h5 --checkpoint shd.pt
    python run.py sample --checkpoint shd.pt --batch-size 8 --out generated.pt

Each example is a binary [time,700] raster. Defaults are 64 bins of 25 ms starting at zero; simultaneous events from the same unit in one bin merge. Events after the half-open window are counted in cropped_events. Change --bin-ms and --steps together. The checkpoint stores both settings. The model is unconditional; labels are returned by the loader for analysis.

The encoder projects 700 inputs through 128 spiking hidden units to 32 features. The autoregressive prior and posterior produce eight binary candidates for each latent dimension. A uniformly selected candidate supplies each latent spike. During reconstruction the prior receives detached posterior history. Generation uses the prior's own sampled history. A spiking decoder feeds 700 continuous occupancy logits per bin. Generation samples binary output from these probabilities. Training minimizes binary cross-entropy plus a PSP-filtered discrepancy between the candidate rates. The evaluation reports BCE, PSP loss, mean predicted and observed occupancy, and F1 at a threshold of 0.5.

Generated files contain spikes, probabilities, latent and bin_ms. Use torch.load with weights_only=True to open them. No datasets or pretrained SHD weights are bundled. Upstream FS-VAE license included.
