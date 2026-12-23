# Temporal VQ-VAE for SHD in snnTorch

An SHD adaptation of the temporal codebook in Feng et al., https://arxiv.org/abs/2405.14474. Source architecture: https://github.com/Caelum2000/tts_vqvae. This implementation uses acoustic windows and cochlear frequency bands, spiking dense layers, a Bernoulli raster readout, and a separate causal spiking recurrent prior. It does not load the image model's weights.

## Train
Install PyTorch for your CPU or GPU and run these commands from the extracted folder. Place the decompressed official shd_train.h5 and shd_test.h5 in the data directory.

    python -m pip install -r requirements.txt
    python train.py --data-dir /path/to/shd --epochs 30 --out results

The default raster covers each recording through its last spike with 1 ms binary bins. Coincident spikes in one channel/bin are merged. The loader pads each batch to its longest recording. The model masks padding in nearest-code assignment, VQ losses, reconstruction loss, and F1. Use --bin-ms to change time resolution and --window to change the code trajectory length in bins. Lower --batch-size if memory is limited.

## What one token represents
Each 8-bin window is split into 7 contiguous frequency bands of 100 input channels. A shared 100→64 LIF encoder and a 64→16 projection produce eight 16-dimensional feature vectors per band. Nearest-neighbour lookup compares the whole 128-dimensional trajectory to 256 learned codebook entries. A final partial window compares only observed positions. Each band gets one integer ID. The decoder retrieves each trajectory, applies a 16→64 LIF layer and a 64→100 linear occupancy readout, then reassembles the 700-channel raster. Membrane state restarts at each window in this tokenizer. The layers share weights across bands. This design limits tokenizer context to one band and window and uses real-valued codebook entries and output logits.

The training loss is binary cross-entropy plus codebook MSE plus 0.25 times commitment MSE. Straight-through gradients train the encoder and a separate codebook loss updates the embeddings. The tqdm loop reports exact-bin micro-F1 with threshold 0.5; epoch summaries include the number of distinct code IDs used. After each validation pass it saves a recorded/reconstructed raster in `validation_rasters/` inside the output directory. The best validation-loss checkpoint is used for final test F1, test_best.png and gradient_view.html. Gradient views use the masked total training objective on one test recording, with fixed targets.

## Generate
After tokenizer training, fit a causal prior over its token grids:

    python prior.py --tokenizer results/best.pt --data-dir /path/to/shd --epochs 10 --sample-steps 700

The second stage freezes the tokenizer. It uses a learned start embedding, a recurrent LIF layer and categorical predictions for all bands of the next window, conditional on previous windows. Band IDs within one window are sampled independently given that history. The run saves prior.pt and generated.pt beside the tokenizer. The latter contains binary spikes and probabilities shaped [batch, sample_steps, 700], code IDs and bin width. Duration is controlled by --sample-steps. Restore a prior with TokenPrior(tokenizer.bands, tokenizer.codebook.num_embeddings) and load its state dictionary alongside the matching tokenizer.

## Tokenizer API

    logits, ids, codebook_loss, commitment_loss = model(x, lengths)

Inputs are [batch,time,700] floats and integer lengths in bins. IDs are [batch,ceil(time/window),bands]; -1 marks wholly padded windows. To decode an individual example:

    n = int(lengths[i])
    blocks = (n + model.window - 1) // model.window
    probs = model.decode_codes(ids[i:i+1, :blocks])[:, :n].sigmoid()

## Verification
Tested end-to-end on CPU with 12 real SHD train-file recordings (11 training, 1 validation), 4 test-file recordings, and one epoch per stage. Verified masking, token-to-logit round trip, nonzero gradients, causality of the prior, checkpoint reload, report creation and sampling. Full-dataset convergence and GPU throughput have not been measured.
