# SHD autoencoder reconstruction: literature comparisons

Literature search updated 7 December 2026. Scope: reconstruction of the **Spiking Heidelberg Digits (SHD)** auditory event representation, rather than digit classification from original inputs or reconstruction of the non-spiking Heidelberg audio waveforms.

## 1. Spiking autoencoders

| Reference | Architecture | SHD reconstruction result | Compression | Evidence |
| --- | --- | --- | --- | --- |
| Walters et al. (2025) [1] | STDP encoder, spike-timing decoder | SHD reconstructions demonstrated; numerical SHD fidelity not verified from accessible abstract | Spike count optimised | ISCAS conference paper |
| Walters et al. (2026) [2] | Shallow STDP-based SAE with modified LIF decoder | **75.3%** peak accuracy when a CNN classifies reconstructed SHD, versus **81.8%** using original SHD; test MSE plotted in Fig. 9(a) | Tunable hidden-layer activity | Peer-reviewed journal article |
| Bhandari (2026) [3] | Deep LIF SAE, 700 → 512 → 256 → 64 → 256 → 512 → 700 | **91.34% spike-train similarity** (definition and split not specified in accessible abstract) | **10.9×** structural compression; 8% latent sparsity constraint | University research symposium poster/abstract |

### Walters et al. (2025, 2026)

The journal article [2] is the most directly relevant peer-reviewed reference located. The authors use a single hidden layer and learn to reconstruct temporal events with a modified integrate-and-fire decoder. For SHD the latent neurons can emit multiple spikes, unlike their single-spike experiments on static images.

Their SHD evaluation conveys two different types of fidelity:

- Fig. 9(a) reports average framewise test-set MSE for a sweep of the activity-control parameter. The individual numerical MSE values are embedded in the figure and could not be verified from the accessible text; do not substitute the paper's MNIST or Fashion-MNIST MSE values.
- A three-layer CNN trained and tested on reconstructed examples achieves 75.3% at the best setting. The equivalent CNN trained and tested on intact data reaches 81.8%, a reduction of **6.5 percentage points**, or approximately 92.1% of the original classification accuracy.

The paper identifies sensitivity to small event-time offsets as a limitation of the framewise error measure. Its shallow architecture also motivates investigating recurrence, deeper networks and heterogeneous neuron time constants. The 2025 conference work [1] is from the same research group and should not be counted as an independent replication.

### Bhandari (2026)

The poster [3] reports a substantially narrower 64-neuron bottleneck and trainable membrane and synaptic decay parameters. Layer normalisation and dropout are used. This is particularly relevant to the global spiking models in this repository.

The reported similarity score is promising, but its formula, temporal resolution, threshold, evaluation split and variance are not available in the abstract. The linked full poster could not be retrieved during the search. It is therefore **not established that 91.34% is event F1, precision, recall, cosine similarity, or binary raster accuracy**. The 10.9× figure refers to the ratio of input to latent widths (700/64), not necessarily the actual ratio of compressed bits to original bits.

## 2. Conventional (non-spiking) autoencoders

No independently verifiable numerical reconstruction benchmark for a conventional MLP, CNN, LSTM, Transformer AE, VAE or VQ-VAE trained to reconstruct SHD itself was located in the literature searched. This is an evidence gap, not proof that no such work exists.

| Model family | Verified published SHD AE reconstruction result |
| --- | --- |
| MLP / dense AE | Not located |
| CNN AE | Not located |
| LSTM / recurrent AE | Not located |
| Conventional VAE / VQ-VAE | Not located |

Conventional classifiers evaluated on original SHD do not fill this gap. In particular, the 81.8% CNN figure from [2] is an original-input classification control, **not a conventional autoencoder reconstruction result**.

The best way to obtain a defensible conventional AE comparison is to train matched non-spiking baselines on the same SHD rasters and splits as the repository's spiking models. See Section 5.

## 3. Related compression and reconstruction literature (not ordinary AEs)

Fang, Liu and Ye (2026) [4] investigate a learned measurement encoder and decoder for neuromorphic compressive sensing under noisy communications channels. Their spiking LISTA receiver also includes a continuous correction/readout, and the training incorporates downstream task supervision. The accessible indexed manuscript text reports the following setting:

| Model | Channel | Reconstruction NMSE | Downstream SHD accuracy | Transmitted bits |
| --- | --- | ---: | ---: | ---: |
| S-LISTA (hybrid spiking compressive sensing) | Rayleigh fading, SNR 20 dB | −16.66 dB | 89.76% | 6,400 |

The article compares S-LISTA with conventional ANN-LISTA and ANN-LSTM receivers, and a vanilla SNN. These provide a useful adjacent comparison of spiking and continuous neural reconstruction, but are not directly equivalent to unsupervised AEs on clean binary rasters. The exact conventional-receiver SHD values could not be verified from the accessible indexed text, and the full preprint could not be opened during the search. Treat the values above as provisional until checked against the paper.

Other screened papers were excluded from the reconstruction tables:

- Chakraborty and Mukhopadhyay (2024) [5] reinterpret recurrent SNNs as feedforward autoencoder-like networks to analyse hidden representations. Their SHD results concern classification and representation topology, not input spike-raster fidelity.
- *A multisynaptic spiking neuron for simultaneously encoding spatiotemporal dynamics* [6] evaluates an SAE on separate reconstruction tasks, while SHD is a speech-recognition benchmark. Do not attribute its reconstruction MSE to SHD.
- The original SHD dataset paper [7] establishes classification baselines rather than an autoencoder reconstruction benchmark.

## 4. What counts as reconstruction performance?

SHD contains 700 event channels and 20 digit/language classes, with 8,156 training and 2,264 test recordings [7]. Autoencoders can preserve class-discriminative information without reproducing exact spike times, so several complementary metrics are needed.

| Metric | Definition / interpretation | Comparability requirements |
| --- | --- | --- |
| Precision | TP / (TP + FP) | Binary predictions, same bin width and threshold policy |
| Recall | TP / (TP + FN) | Same temporal and channel resolution |
| Micro-F1 | 2TP / (2TP + FP + FN) | Aggregate counts across valid bins; same binning |
| PR-AUC / average precision | Threshold-independent evaluation of probabilistic outputs | Same positive class definition and averaging convention |
| Binary raster MSE | (FP + FN) / valid cells, when both input and output are binary | Same binning, mask and reduction; not the same as probability MSE |
| Probability MSE / BCE | Error on decoder probabilities before thresholding | Same targets, masking and weighting; report unweighted evaluation loss |
| Tolerance-based event F1 | One-to-one event matching within a specified time tolerance on the same channel | Same tolerance in milliseconds and event matching algorithm |
| NMSE | Squared error relative to target signal energy; often given as 10 log10(NMSE) | Same input representations and normalisation convention |
| Reconstruction classification accuracy | Digit recognition when given decoded inputs | Same classifier architecture, training protocol and original-input control |
| Compression ratio | Original representation size divided by latent representation size | Specify whether measured in dimensions, spikes or actual encoded bits |

For sparse rasters, all-zero predictions can appear successful by accuracy and mean squared error. If 1% of valid cells contain spikes, a silent decoder achieves 99% bin accuracy and binary MSE 0.01, but recall and F1 are zero. This is why neither overall raster accuracy nor an undefined similarity percentage can be compared directly with event F1.

Temporal resolution is particularly important: a reconstruction shifted by 1 ms can be entirely wrong under exact-bin evaluation at 1 ms, while still accurately capturing the temporal structure needed for speech recognition. Report both exact-bin and tolerance-based measures rather than silently relaxing the matching criterion.

## 5. Recommended matched baselines for Torch SAE

The current global spiking readout experiment uses 1 ms bins and a 700 → 896 → 224 → 896 → 700 topology, with LIF neurons including the output layer (see [READOUT_ABLATIONS.md](READOUT_ABLATIONS.md)). Its structural compression is 3.125×, irrespective of latent spike sparsity. The continuous-bottleneck experiment in `train_continuous.py` still contains spiking stages and should be classified as hybrid, not as a conventional AE.

Proposed comparisons (not literature results):

| Baseline | Encoder | Bottleneck | Decoder | Purpose |
| --- | --- | --- | --- | --- |
| Conventional dense AE | Linear + ReLU | 224 continuous values | Linear + ReLU, sigmoid output | Isolate spiking dynamics at matched layer widths |
| Conventional recurrent AE | GRU or LSTM | 224-dimensional recurrent state | Recurrent, sigmoid output | Evaluate temporal modelling without spiking |
| Global hybrid SAE | LIF | Continuous or spiking latent | Continuous probabilistic output | Isolate limitations introduced by a hard spiking readout |
| Global fully spiking SAE | LIF | 224 spiking units | LIF, binary output | Matched fully event-based control |
| VQ variant | Matched encoder | Discrete codebook indices | Matched decoder | Isolate quantisation cost |

For each baseline:

1. Use the official held-out SHD test set and the same seeded training/validation partition, channel mapping, duration and padding mask. Train with 1 ms bins; optionally repeat at 5 ms for sensitivity analysis.
2. Keep bottleneck widths, parameter counts, temporal context and training budgets as comparable as practical. Report the differences and run several seeds.
3. Report exact-bin precision, recall, F1, binary MSE, predicted/target density and event F1 at ±1, ±2 and ±5 ms (one-to-one matches). Report average precision for probabilistic decoders.
4. Choose probability thresholds on validation data only. A spiking decoder uses its actual firing decisions; do not substitute membrane probabilities when reporting fully spiking performance.
5. Train the same three-layer CNN separately on original and reconstructed training rasters, then test each on its corresponding held-out set, mirroring [2]. Optionally also test a frozen original-trained CNN on reconstructions, labelled as a separate protocol.
6. Report latent spike activity, structural compression and actual encoded bits per recording separately. Continuous and spiking latent vectors of equal width do not necessarily have equal storage cost.
7. Include silent-output and identity-reconstruction metric checks. The latter has no compression and is only a fidelity ceiling.

**Conclusion:** 75.3% downstream recognition accuracy and 91.34% unspecified spike similarity are useful external reference points, but neither is a verified exact-bin F1 benchmark. A rigorous, matched ANN-versus-SNN comparison on SHD at 1 ms resolution would address a gap in the results located by this review.

## References and search notes

1. Walters, B., Bethi, Y., Kalatehbali, H. R., Afshar, S., Amirsoleimani, A., & Rahimi Azghadi, M. (2025). *Spiking Auto-Encoder for Static and Spatio-Temporal Neuromorphic Pattern Reconstruction*. IEEE ISCAS. [DOI: 10.1109/ISCAS56072.2025.11043947](https://doi.org/10.1109/ISCAS56072.2025.11043947); [institutional abstract](https://researchonline.jcu.edu.au/88534/).
2. Walters, B., et al. (2026). *Single-spike spatial learning and spatio-temporal reconstruction optimisation in spiking autoencoders*. Neurocomputing, 689, 133759. [DOI: 10.1016/j.neucom.2026.133759](https://doi.org/10.1016/j.neucom.2026.133759). See Figs. 8–9 and Section 5.2. Numeric classification results verified in indexed publisher text; figure insets not accessible.
3. Bhandari, S. (2026). *Deep Spiking Neural Network Autoencoders for Efficient Temporal Data Compression*. ATU Scholars Symposium, presentation 58. [Institutional poster abstract](https://orc.library.atu.edu/atu_rs/2026/2026/58/).
4. Fang, Z., Liu, Y., & Ye, G. (2026). *Event-driven signal reconstruction through neuromorphic compressive sensing*. [arXiv:2609.28063](https://arxiv.org/abs/2609.28063). Preprint; results obtained from indexed manuscript excerpts.
5. Chakraborty, B., & Mukhopadhyay, S. (2024). *Topological Representations of Heterogeneous Learning Dynamics of Recurrent Spiking Neural Networks*. [arXiv:2403.12462](https://arxiv.org/abs/2403.12462).
6. *A multisynaptic spiking neuron for simultaneously encoding spatiotemporal dynamics* (2025). Nature Communications. [DOI: 10.1038/s41467-025-62251-6](https://doi.org/10.1038/s41467-025-62251-6).
7. Cramer, B., Stradmann, Y., Schemmel, J., & Zenke, F. (2022). *The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks*. IEEE Transactions on Neural Networks and Learning Systems, 33(7), 2744–2757. [arXiv:1910.07407](https://arxiv.org/abs/1910.07407); [official dataset](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/).

Search approach: public web and arXiv full-text literature searches using combinations of `Spiking Heidelberg Digits`, `SHD`, `Heidelberg Digits`, `autoencoder`, `auto-encoder`, `reconstruction`, `compression`, `spike train`, `MSE`, `F1`, `variational`, `CNN`, `LSTM` and `conventional`. Included direct SHD reconstruction studies and labelled adjacent work separately. This is a targeted narrative search rather than a systematic review; unindexed papers or inaccessible figures may contain additional results.
