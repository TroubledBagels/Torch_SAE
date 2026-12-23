# Global spiking readout ablation experiments

The original `train_global_spiking_readout.py` is the control. It reconstructs SHD at 1 ms resolution, using a 700 → 896 → 224 → 896 → 700 network with LIF neurons in all four trainable stages. All experiments retain eight-bin windows, the same initial synaptic weights for a given seed, dataset splits, training epochs, batch size and default Adam learning rate. They differ only in the intervention listed below.

| Run command | Change relative to control |
| --- | --- |
| `uv run -m experiments.train_readout_loss` | Replace class-balanced MSE with target-count-normalised spike MSE, retaining F1 loss. |
| `uv run -m experiments.train_readout_voltage` | Add 0.5 × masked voltage BCE (positive weight 4) to the original spike objective. |
| `uv run -m experiments.train_readout_stabilised` | Apply L2 weight decay of 0.001 to output weights, constrain each output weight vector to norm ≤ 1.5, and clamp output biases to [−3, 3]. |
| `uv run -m experiments.train_readout_thresholds` | Learn one output LIF firing threshold per channel, initially 1.0, with 0.1 × the base learning rate and bounds [0.1, 5]. |
| `uv run -m experiments.train_readout_fast_output` | Change only the output membrane decay from 0.8 to 0.2. |
| `uv run -m experiments.train_readout_combined` | Enable all five interventions. |

The shared implementation is in `readout_ablations.py`. The original control is unchanged. Each ablation saves its own checkpoints, metrics and validation rasters under `output_models/global-readout-<name>-1ms-224/`. Use `--out` to repeat a run in a fresh directory. The real output is always a binary spike train: voltage BCE is solely a training term, not a probabilistic decoder used at inference.

## Revised spike loss

For a batch containing at least one target spike, the revised objective is:

\[
L_s = \frac{1}{2}\frac{FP+FN}{N_{\text{target}}} + \frac{1}{2}(1-F_1).
\]

The first term is computed as differentiable squared error on binary spikes, which assigns an equal forward cost to each false positive and false negative. This avoids the original class-balanced MSE's very large per-event false-negative weight at sparse target densities. Entirely silent batches use mean squared spike error instead. Padding is excluded. Raw losses across experiments are not comparable; compare validation/test F1, precision and recall instead.

## Voltage supervision

The voltage experiment uses `u - threshold` as the BCE logit at each output neuron and timestep, with `u` taken from the membrane potential used to make the firing decision. Unlike a purely spike-based surrogate objective, BCE provides a direct voltage gradient even when the membrane is far from threshold. The spike output and evaluation remain binary.

## Additional diagnostic CSV fields

All six experiments record their standard reconstruction and latent metrics plus:

| Field | Meaning |
| --- | --- |
| `spike_loss`, `voltage_loss` | Separate, unweighted loss components (voltage loss is zero when disabled). |
| `voltage_margin_abs_mean` | Average absolute distance of output membrane potential from its firing threshold. |
| `voltage_far_fraction` | Fraction of valid output cells with absolute voltage margin above 5. |
| `current_abs_mean` | Mean absolute input current to the output LIF layer. |
| `readout_weight_std`, `readout_row_norm_max` | Output weight dispersion and maximum output-neuron weight-vector norm at epoch end. |
| `threshold_mean`, `threshold_min`, `threshold_max` | Firing threshold statistics at epoch end. |
| `readout_grad_norm` | Mean pre-clipping readout weight gradient norm per training batch (empty for evaluation). |

Use the same epoch budget and seed for comparisons. The voltage and stabilisation ablations are particularly relevant to the previously observed saturated output currents; learnable thresholds may help but cannot by themselves compensate for extremely large current magnitudes. The combined experiment tests their interaction, and the independent experiments identify which interventions actually help.

## Paired training augmentation for the combined readout

Run `uv run -m experiments.train_readout_combined_augmented --f1-patience 5` for the same 1 ms model and split with training augmentation. By default, each training recording has a 50% chance of a transform. The transform scales its timestamps by a factor between 0.95 and 1.05, adds independent timing jitter up to 1 ms per spike, and shifts all spikes in the recording by one signed offset of up to 10 cochlear channels. Events that move outside the recording or channel range are discarded. Multiple events that land in one cell become one binary spike.

The autoencoder receives the transformed raster and reconstructs that same raster. The time stretch and jitter use milder settings than the poster reproduction at 14 ms. The channel shift is motivated by published SHD classification augmentation. Validation and test use the original recordings and the augmented run saves its settings in each checkpoint. Use `--help` for the augmentation controls. [SHD channel-shift study](https://arxiv.org/abs/2407.18838)

Run `uv run -m experiments.compare_readout_augmentation` to train the unaugmented baseline and all seven nonempty combinations of stretch, jitter, and channel shift. The sweep uses the same starting weights and split for every run and stops each after five epochs without a validation F1 gain. Compare variants using validation F1, and use the official test scores for reporting. The sweep saves a CSV, a comparison plot, and the individual runs under `output_models/readout-augmentation-ablation/`. Pass `--variants stretch jitter shift all` to run only the baseline, individual transforms, and the full combination.

## Overnight combined readout sweep

On macOS run `caffeinate -i uv run -m experiments.overnight_readout --hours 10` from the project root. Repeat the command to continue, or omit `--hours` to run until completion. Keep the Mac plugged in with the lid open. The time limit is checked before each training epoch, so an epoch and final test can finish after the deadline. Use `--dry-run` to inspect the queue. Run only one process per output directory.

To run a custom JSON queue, use `uv run -m experiments.overnight_readout --queue experiments/overnight_readout_queue.json --out output_models/overnight-readout-fast-both`. The runner processes the trials in file order for each seed. Omitted training settings use the built-in defaults, and explicit command-line settings override the JSON values. Repeat the command with the same settings to resume, or pass the output directory's `run.json` as the queue file.

Set `"window": -1` in a trial to process each recording as one sequence. All layers start with fresh membrane state at the beginning of each recording and carry it across the 1 ms bins according to their configured decay and spike resets. Gradients propagate across the full sequence, which can make these runs slower. The example `experiments/overnight_readout_full_recording.json` uses the same loss and decay settings as the 128 ms fast-latent trial.

The default queue runs 17 experiments for each of seeds 42, 43 and 44, keeping the validation split fixed at seed 42. Each run trains for 30–100 epochs with patience 10 measured from the best validation F1, including improvements during the first 30 epochs. The official test set is evaluated once per completed run at its best validation checkpoint.

- Compare 1 ms windows without augmentation, with channel shift, and with stretch plus shift. Compare 8 ms windows without augmentation and with stretch plus shift. Training uses 50% probability, ±10 channels and up to ±5% stretch where enabled. All runs use 1 ms bins and no jitter.
- Against the unaugmented 1 ms control, vary one loss weight at a time. Voltage BCE positive weights are 4, 6, 8 and 12. Voltage coefficients are 0.5, 0.25 and 1. False-negative weights in the squared spike error are 1, 1.25, 1.5 and 2. The first value in each list is the control. For all 48 combinations use `--grid --out output_models/overnight-grid` from the start.
- Against the unaugmented 8 ms control, learn a separate decay per layer, lower encoder and decoder decay to 0.2, lower bottleneck decay to 0.2, or set readout decay to zero. All variants emit binary spikes.

Under `output_models/overnight-readout`, inspect `summary.csv` for individual runs and `ranking.csv` and `ranking.png` for validation-ranked means with sample standard deviations. Compare equal seed counts. Each seed and trial directory contains `metrics.csv`, `best_f1.pt`, a test raster and final scores. The temporary `latest.pt` restores the last completed epoch and is removed after evaluation. Changes to the experiment settings require a fresh output directory. This sweep measures reconstruction, not classifier accuracy.

Run `uv run -m experiments.analysis.plot_readout_sweep` for grouped test F1 bars with the matching controls. The labels give the mean, sample standard deviation, and completed seed count. Use `--category loss` for one panel or `--metric validation_f1` for the scores used to rank the runs.
