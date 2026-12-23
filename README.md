# Torch SAE

A research project for developing and comparing spiking autoencoders (SAEs) in PyTorch and snnTorch. The aim is to reconstruct temporal spike patterns from compressed latent representations and investigate how network architecture, recurrence and learning strategy affect reconstruction quality.

The project includes deterministic spiking autoencoders, fully spiking variational autoencoders (FS-VAEs), and temporal vector-quantized autoencoders (VQ-VAEs), with experiments on auditory spike data.

## Installation

The project requires Python 3.11. Dependencies are defined in `pyproject.toml` and locked in `uv.lock`.

```bash
uv sync
```

The main training scripts use CUDA when available and otherwise use the CPU. Run the following commands from the repository root.

## Datasets

### Spiking Heidelberg Digits (SHD)

The main training pipeline operates on SHD, an event-based auditory dataset with 700 input channels. Download and decompress the training and test files from the [official SHD dataset page](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).

Place the files in a directory such as the default `~/data/shd/SHD`:

```text
SHD/
├── shd_train.h5
└── shd_test.h5
```

Events are converted to binary spike rasters of shape `[batch, time, 700]` in the unified trainer. Multiple spikes in the same channel and time bin merge into one. Digit labels are retained for analysis; reconstruction is unsupervised.

### Environmental audio and synthetic data

`EDDataset.py` provides loaders for URBAN-SED, TUT and DataSED, along with audio preprocessing and spike-encoding transforms using `speech2spikes`. The legacy URBAN-SED experiment expects `~/data/URBAN-SED`, containing `audio/` and `annotations/` directories organized by split.

Synthetic sine-wave data for small experiments is available in `utils/GenData.py`.

## Train an SHD autoencoder

`train.py` is the unified entry point for SHD variational and vector-quantized models.

```bash
uv run train.py --data-dir /path/to/SHD --model temporal-vqvae
```

| Model (`--model`) | Architecture | Latent representation |
| --- | --- | --- |
| `fsvae` | Spiking encoder and decoder with autoregressive prior and posterior | 32 sampled binary latent units per timestep, with 8 candidates per unit |
| `recurrent-fsvae` | FS-VAE with learned recurrent feedback in encoder and decoder hidden layers | 32 sampled binary latent units per timestep |
| `temporal-vqvae` (default) | Shared spiking encoder/decoder across frequency bands and temporal windows | Discrete IDs from a 256-entry codebook |

The temporal VQ-VAE divides the 700 channels into seven 100-channel bands. Each eight-bin window in each band is encoded into a sequence of 16-dimensional features, quantized to one codebook entry, and decoded into spike occupancy logits.

### Training options

| Option | Default | Description |
| --- | --- | --- |
| `--data-dir` | `~/data/shd/SHD` | Directory containing both SHD HDF5 splits |
| `--output-dir` | `output_models` | Parent directory for model outputs |
| `--epochs` | `30` | Number of training epochs |
| `--batch-size` | `4` | Recordings per batch |
| `--lr` | `0.001` | Adam learning rate |
| `--bin-ms` | `5.0` | Time-bin width in milliseconds |
| `--steps` | omitted | Override the recording window with a fixed number of bins |
| `--loss-patience` | `5` | Validation density-gap plateau patience before reducing extra loss weighting |

When `--steps` is omitted, the current `shd_fsvae.data.SHD` loader uses a fixed 1,370 ms window (274 bins at the default resolution), despite the CLI help describing a window ending at the last spike. The separate tokenizer pipeline below uses variable-length recordings instead.

### Training objective and evaluation

- **FS-VAE:** binary cross-entropy reconstruction loss plus a PSP-filtered discrepancy between posterior and prior candidate spike rates.
- **Temporal VQ-VAE:** reconstruction MSE on sigmoid probabilities by default, plus codebook loss and commitment loss weighted by 0.25. The `VQ_RECON_LOSS` constant in `train.py` also supports L1 and BCE.
- **Density weighting:** reconstruction errors are reweighted per recording according to the mismatch between predicted and target spike counts. Extra weighting is halved when validation density-gap improvement stalls. Validation uses fixed weighting for comparable checkpoint selection.

The trainer uses a seeded, approximately 90/10 training/validation split, masks padded bins, and selects the checkpoint with the lowest validation loss. It then evaluates that checkpoint on the official test split. Metrics include exact-bin micro-F1 at a probability threshold of 0.5 and predicted versus target spike density.

Each run writes the following under `<output-dir>/<model>/`:

| Output | Contents |
| --- | --- |
| `best.pt` | Model state dictionary, architecture configuration, binning settings and validation metrics |
| `validation_rasters/validation_epoch_*.png` | Input and reconstructed spike rasters for each validation epoch |
| `test_best.png` | Test reconstruction from the best checkpoint |
| `gradient_view.html` | Gradient diagnostics for a test recording |

Use a different `--output-dir` for separate runs of the same model to avoid overwriting these outputs.

## Generative models and standalone trainers

The [temporal VQ-VAE subproject](temporal_vq_shd/README.md) provides a standalone tokenizer workflow using variable-length rasters, masked binary cross-entropy, codebook loss, and commitment loss. This trainer additionally reports codebook usage.

```bash
uv run temporal_vq_shd/train.py --data-dir /path/to/SHD --out temporal_vq_results --bin-ms 5
```

After training, fit a separate causal spiking prior over the tokenizer's discrete code grids and generate new spike sequences:

```bash
uv run temporal_vq_shd/prior.py --tokenizer temporal_vq_results/best.pt --data-dir /path/to/SHD --epochs 10 --sample-steps 700
```

The tokenizer is frozen during prior training. The prior predicts code IDs for the next temporal window given previous windows. Generated samples, probabilities and code IDs are saved in `generated.pt` beside `prior.pt` and the tokenizer checkpoint.

The experimental tokenizer trainer defaults to 5 ms bins. Run it with `uv run -m experiments.train_vqvae`.

The [SHD FS-VAE subproject](shd_fsvae/README.md) separately supports training, checkpoint evaluation and unconditional sampling via `shd_fsvae/run.py`.

## Deterministic autoencoder experiments

The original experimental pipeline, `experiments/legacy/train_auto.py`, supports SHD and URBAN-SED. It currently defaults to a recurrent spiking autoencoder with 700 input channels, a 140-unit recurrent bottleneck, and 313-unit encoder and decoder hidden layers.

```bash
uv run -m experiments.legacy.train_auto -shd
```

This is a script-configured experiment rather than a general model-selection CLI. To switch architectures or training methods, edit the `net` definition and configuration flags in the script. For URBAN-SED (`-urban`), choose a network matching its 20-channel spike encoding before running. The legacy SHD CUDA branch currently loads the training split for both loaders; use the unified trainer for held-out test evaluation or correct that branch before comparing results.

Available architectures and learning strategies include:

- Single-layer and multilayer spiking autoencoders, including trainable neuron parameters.
- Recurrent spiking, tanh and threshold-step autoencoders, and a spiking U-Net with skip connections.
- End-to-end surrogate-gradient training and layer-freezing strategies (`FreezeTrain.py`).
- Progressive symmetric and tree-based layerwise training (`utils/SymmetricTrainer.py`, `utils/TreeTrainer.py`).
- Local DECOLLE-style learning with detached states and local readouts (`utils/DECOLLE.py`).
- Mixed evolutionary optimization and gradient-based learning using CMA-ES (`MixedTrain.py`, `utils/CMAES.py`), with a synthetic-data example in `experiments/legacy/train_mixed.py`.

The deterministic experiments support Van Rossum and spike-count losses, delayed target alignment, and exact or temporally tolerant spike matching metrics. Saved NumPy layer weights in `pretrained_weights/` can initialize compatible deterministic networks.

## Experiments and analysis

Run experiment modules from the repository root. Checkpoint and output paths are relative to that directory.

| Workflow | Command |
| --- | --- |
| VQ baseline and codebook diagnostics | `uv run -m experiments.train_vq_diagnostics` |
| Continuous bottleneck | `uv run -m experiments.train_continuous` |
| Banded spiking bottleneck | `uv run -m experiments.train_spiking_latent` |
| Global spiking bottleneck | `uv run -m experiments.train_global_spiking` |
| Global spiking readout | `uv run -m experiments.train_global_spiking_readout` |
| Poster-inspired 14 ms model | `uv run -m experiments.train_poster_shd` |
| Poster reproduction with augmentation and BCE | `uv run -m experiments.train_poster_shd_reproduction` |
| Saved poster model similarity metrics | `uv run -m experiments.analysis.evaluate_poster_similarity` |
| Poster threshold sweep and rasters | `uv run -m experiments.analysis.plot_poster_thresholds` |
| Combined readout gradient viewer | `uv run -m experiments.analysis.view_global_readout_combined` |
| Codebook diagnostic plots | `uv run -m experiments.analysis.visualise_codebook` |

See the [readout ablation guide](docs/READOUT_ABLATIONS.md) for the six readout variants and [SHD comparisons](docs/COMPARISONS.md) for benchmark context.

## Repository layout

| Path | Purpose |
| --- | --- |
| `train.py` | Unified SHD autoencoder training and evaluation |
| `shd_fsvae/` | Auditory FS-VAE models, SHD loader and sampling CLI |
| `temporal_vq_shd/` | Temporal tokenizer, causal prior, variable-length loader and visualizations |
| `fsvae.py` | Separate convolutional FS-VAE port for 32×32 or 64×64 images |
| `experiments/` | SHD experiment entry points, shared runner and loss functions |
| `experiments/analysis/` | Checkpoint evaluation, gradient export and research figures |
| `experiments/legacy/` | Deterministic autoencoder and synthetic-data demonstrations |
| `docs/` | Experiment guides and literature comparisons |
| `utils/Network.py` | Reusable deterministic spiking autoencoder architectures |
| `FreezeTrain.py`, `MixedTrain.py`, `utils/` | Training strategies, loss functions and supporting utilities |
| `EDDataset.py`, `utils/SHDDataset.py` | Legacy audio and SHD dataset pipelines |
| `utils/GradientViewer.py` | Interactive HTML and CSV diagnostics of temporal activation and gradient flow |
| `utils/LatentAnalysis.py` | Dash dashboard for latent spikes, membrane activity, PCA and class-separability analysis |
| `pretrained_weights/` | NumPy weights from previous deterministic autoencoder experiments |
| `output_models/`, `gradient_trace/` | Local generated checkpoints and diagnostic exports (git-ignored) |

For further implementation details and original model references, see the [SHD FS-VAE](shd_fsvae/README.md) and [temporal VQ-VAE](temporal_vq_shd/README.md) documentation.
