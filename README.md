# E000039 — Do alternative head layers cost more joules per sample than the dense head? Measured GPU energy of Walsh-Hadamard, ternary, max-plus and hybrid layers

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000039 |
| Techniques | GPU power sampling with nvidia-smi (10 Hz), idle-power subtraction, interleaved randomised measurement windows, Walsh-Hadamard, ternary and max-plus layers, paired one-sided tests on log energy ratios with Holm |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Pre-registered protocol, GPU used by the measuring process alone, 10 rounds with the 12 windows in a random order and idle windows around each round, paired ratios with tight intervals (about 3% wide at 3x, 4% at 100x), idle power measured (17.9 W) and gross energies reported; First measurement in this repository of the energy of the layers it has been proposing: parameter and operation counts of E000002, E000013 and E000014-r2 are shown not to predict joules; Separates the layers clearly: ternary in float costs the same as dense (1.05x), Walsh-Hadamard as a matmul 3 to 4 times, max-plus about 100 times / − The ratios are for these PyTorch implementations on one RTX 3060 (a Hadamard matmul, ternary in float, max-plus as a broadcast of size batch x 256 x 256); fused kernels, a fast Walsh-Hadamard transform or integer hardware would change them; Head only, batch 4096, no CUDA graph: the dense head ran at 36% GPU utilization, so launch overhead is part of its measured energy; power read at 10 Hz and averaged over 12 s windows; The pre-registered text said four of the five alternatives have fewer parameters than dense; only the two Walsh-Hadamard heads do; joules per accuracy is described, not measured, with the accuracies of other experiments |
| Potential benefits | A measured warning that parameter count and analytic operation count are poor predictors of GPU energy for these layers: the Walsh-Hadamard head with 20 times fewer parameters costs 3.5 times the energy of the dense head when run as a matmul, and the max-plus layer about 100 times, while ternary weights in float are free; any claim of efficiency for such layers needs a kernel that exploits the structure |
| Processing time | 00:42:36 |
| Conclusion | H1 is not supported: on an RTX 3060 used by the measuring process alone (idle 17.9 W), the net GPU energy per training sample of the two-layer head (128-256-256 plus classifier, batch 4096, bf16, 10 interleaved rounds, paired) is more than 1.2 times that of the dense head for four of the five alternatives but not for the ternary dense head: Walsh-Hadamard 3.48 times [3.36, 3.60], ternary Walsh-Hadamard 3.82 [3.66, 3.98], max-plus 105 [101, 109], parallel dense+max-plus 107 [103, 112] (Holm p < 1e-12), and ternary dense 1.05 [1.02, 1.08] (Holm p = 1). Net energy per training sample (microjoules): dense 17.2, wht 59.8, dense_tern 18.1, wht_tern 65.6, tropical 1811, dense+tropical 1845. Parameters: 102 410 for dense, ternary dense and max-plus, 5 130 for the two Walsh-Hadamard heads (20 times fewer) and 202 250 for the hybrid; so fewer parameters did not mean fewer joules: the Walsh-Hadamard heads use 3 to 4 times the energy of the dense head, and the pre-registered sentence that four of the five alternatives have fewer parameters than dense was wrong (only the two Walsh-Hadamard ones do). Exploratory: for inference the ratios are 2.49 (wht), 0.86 (dense_tern, faster and 14% less energy than dense), 3.41 (wht_tern), 55 (tropical) and 56 (hybrid). Limits: these are PyTorch implementations (the Hadamard matrix as a matmul, ternary in float, max-plus as a broadcast), one GPU, the head only at batch 4096 without CUDA graphs (GPU utilization 36% for dense, so the cheap arms are partly launch-bound), power read at 10 Hz; the numbers say nothing about dedicated hardware. |
| Concluded on | 2026-12-28 |
| Fields that may benefit | efficient neural networks, GPU energy measurement, structured and low-bit layers |
| Relevance at conclusion | 2.35N 2 · E 3 · R 2.5 · T 1.25 · A 2 · C 3 |
| Relevance at last commit | 2.35N 2 · E 3 · R 2.5 · T 1.25 · A 2 · C 3 |
| DOI (Zenodo) | [10.5281/zenodo.25733268](https://doi.org/10.5281/zenodo.25733268) (all versions); v1.0.0: [10.5281/zenodo.25733269](https://doi.org/10.5281/zenodo.25733269) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000039](https://huggingface.co/datasets/Vigomba/experimentsAI-E000039) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-28 · ERS at conclusion: 2.35 · ERS at last commit: 2.35 · Total processing time: 00:42:35 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-24 · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000039` before the first measurement. `derived_from`: E000013 (also E000002, E000007, E000014-r2, E000001).

## 1. Intention and hypothesis

The layers of this repository (Walsh-Hadamard, ternary, max-plus) were compared with the dense head by accuracy, parameter count and analytic operation counts; none of the experiments measured energy. Parameters and operations are not joules: a Walsh-Hadamard layer is executed here as a matrix multiplication with a fixed matrix, a ternary layer as a float multiplication plus quantization, and a max-plus layer as a large broadcast-and-reduce. This experiment measures the energy the GPU draws for each layer type, with the process alone on the GPU.

- **What is measured:** the two-layer head of E000002, E000013 and E000014-r2 (128 -> 256 -> 256 with BatchNorm and ReLU, plus a linear 10-way classifier), on random inputs of batch 4096, bf16 autocast, in two modes: a training step (forward, backward, AdamW update) and inference (forward only, no gradient). The convolutional trunk is not included: it is the same for every arm, and the head is what the layers replace.
- **Arms (six):** `dense` (reference), `wht` (D2 H D1 with a fixed Hadamard matrix as a matmul, E000002), `dense_tern` (absmean ternary weights with straight-through estimator, executed in float, E000007), `wht_tern` (E000013), `tropical` (max-plus layers, E000001), `dense+tropical` (parallel residual layer, E000014-r2).
- **Protocol (`configs/protocol.yaml`, fixed before the first measurement):** 10 rounds; in each round the 12 (arm, mode) windows run in a random order (seeded), each window is 3 s of warm-up (not measured) and 12 s measured, with 2 s of cooldown before it; two idle windows of 10 s (before and after the 12 windows) give the idle power of the round. Power is `nvidia-smi --query-gpu=power.draw.instant` at 10 Hz (this GPU has no energy counter field under WSL2). Net energy per sample = (mean window power - mean idle power of the round) x window seconds / samples processed. The GPU is used by this process only: I start it when no other experiment is running (checked with nvidia-smi before the run).
- **Confirmatory (family of 5, Holm):** for each alternative, the ratio of the net TRAINING energy per sample to that of the dense head, taken in the same round (paired over the 10 rounds): one-sided paired t test on the log ratio, H0 'ratio <= 1.2'. **H1** = all five confirmed (each more than 1.2 times the dense head).
- **Exploratory (uncorrected):** the same ratios for inference, gross energies, samples per second, mean GPU utilization, parameter counts. "Joules per accuracy" is described with the accuracies of the parent experiments (CIFAR-10, same head sizes, other protocols), not re-measured.
- **Adaptation of the queue entry:** the entry also lists CUDA graphs, several saturating batch sizes and whole-network energy; this experiment uses one batch size (4096, utilization reported), no CUDA graph and the head only, because the head is the part that differs; the cuts are logged in the approval log.
- **Expectation written before the run:** the Walsh-Hadamard layers run as an extra matmul and should cost more than dense (about 1.5 times), the ternary layers add elementwise work (about 1.1 to 1.3 times), the max-plus layers cost many times more; so the threshold 1.2 is a coin flip for the ternary dense arm; I put H1 at about 35%.
- **Disclosure:** the analysis script was tested on synthetic data (checking the directions); before the pre-registration commit I ran a smoke test of every (arm, mode) window while another experiment was using the GPU, only to check the plumbing, not used for any decision; I do not know the energy results.
- **Literature (two real searches, 2026-12-28):** [1], [2], [3], [4].

## 2. Methodology

### 2.1 Data
None: random normal inputs and random labels (fixed seed), so the arms process the same data.

### 2.2 Models and measurement
As described above (`src/model.py`, `src/main.py`, `configs/protocol.yaml`).

### 2.3 Reproduce
```bash
cd experiments/E000039-gpu-energy-alt-layers
uv sync --frozen && bash scripts/reproduce.sh     # needs nvidia-smi and NO other process on the GPU
```

### 2.4 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB (power limit 170 W); uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 10 rounds of 12 windows (6 arms x 2 modes) of 12 s each, between idle windows (20 idle windows, mean 17.9 W); measuring ran 12:37 to 13:19 with nothing else on the GPU. Raw windows in `results/windows.json`.

### 3.1 Net energy per sample and the confirmatory contrasts

Idle power 17.9 W (mean of 20 windows). Net energy per sample in microjoules, mean +- std over 10 rounds.

| Arm | Params | Train: net uJ/sample | Train: samples/s | Train: gross uJ/sample | Infer: net uJ/sample | Infer: samples/s | Mean utilization (%) |
|---|---|---|---|---|---|---|---|
| dense | 102410 | 17.21 +- 0.96 | 1841612 | 26.96 | 6.929 +- 0.548 | 8872107 | 36 |
| wht | 5130 | 59.81 +- 2.37 | 1410682 | 72.57 | 17.218 +- 0.737 | 6143700 | 62 |
| dense_tern | 102410 | 18.07 +- 0.85 | 1568913 | 29.47 | 5.936 +- 0.322 | 5175017 | 36 |
| wht_tern | 5130 | 65.63 +- 2.60 | 1102263 | 81.89 | 23.627 +- 1.652 | 2970690 | 43 |
| tropical | 102410 | 1810.94 +- 29.74 | 75547 | 2047.48 | 383.169 +- 3.232 | 396503 | 100 |
| dense+tropical | 202250 | 1845.41 +- 19.68 | 74823 | 2084.25 | 389.765 +- 2.931 | 389626 | 100 |

Confirmatory: training net energy per sample, ratio to the dense head (paired over rounds), one-sided test of H0 'ratio <= 1.2', Holm over 5

| Alternative | Ratio | 95% CI | p (one-sided) | p (Holm) | Confirmed (> 1.2)? |
|---|---|---|---|---|---|
| wht | 3.48 | [3.36, 3.60] | 8.02e-14 | 2.406e-13 | yes |
| dense_tern | 1.05 | [1.02, 1.08] | 1 | 1 | no |
| wht_tern | 3.82 | [3.66, 3.98] | 1.952e-13 | 3.905e-13 | yes |
| tropical | 105.33 | [101.46, 109.35] | 3.315e-19 | 1.657e-18 | yes |
| dense+tropical | 107.34 | [103.32, 111.52] | 3.786e-19 | 1.657e-18 | yes |

H1 (all five more than 1.2 times the dense head): **not supported**

Exploratory (uncorrected): inference net energy ratio to the dense head

| Alternative | Ratio | 95% CI |
|---|---|---|
| wht | 2.49 | [2.33, 2.66] |
| dense_tern | 0.86 | [0.81, 0.91] |
| wht_tern | 3.41 | [3.16, 3.69] |
| tropical | 55.47 | [52.17, 58.98] |
| dense+tropical | 56.42 | [53.06, 59.99] |


**Reading by the pre-registered rule:** four of the five alternatives are more than 1.2 times the dense head in net training energy per sample (Holm p < 1e-12); the ternary dense head is 1.05 [1.02, 1.08] and is not. **H1 is not supported** (my expectation was about 35%; I expected the ternary dense head near the threshold and the Walsh-Hadamard head near 1.5, but it cost 3.5 times).

### 3.2 Exploratory comparisons (uncorrected)
- Parameters of the head: dense 102 410, ternary dense 102 410, max-plus 102 410, Walsh-Hadamard (both) 5 130, hybrid 202 250. The pre-registered text said four of five alternatives have fewer parameters than dense; only the two Walsh-Hadamard heads do. The conclusion that fewer parameters did not mean fewer joules rests on those two.
- Inference: the ternary dense head uses 0.86 times the dense net energy (14% less) although it runs in float and takes more time per sample than dense in training (samples per second 1.57 M against 1.84 M); the net energy per sample is a power-above-idle times time quantity, so a lower power can offset a longer time.
- Gross energy per training sample (idle included) is 1.5 to 1.6 times the net for the cheap arms and 1.13 for the max-plus arms; the ratios between arms are larger in net terms.
- GPU utilization (nvidia-smi, coarse): dense 36%, ternary dense 36%, Walsh-Hadamard 62% (train and inference mean), max-plus 100%. The dense head does not saturate the GPU, so part of its energy is launch overhead.
- "Joules per accuracy" with the accuracies of the parents (CIFAR-10 conv trunk, head width 256, other protocols): Walsh-Hadamard head -0.9 pp (E000002) at 3.5 times the head energy; ternary dense -0.7 pp for a ternary trunk (E000007) and 0 pp for a ternary head with a ResNet trunk (E000046) at 1.05 times; max-plus parallel branch equivalent to dense at width 256 (E000014-r2) at about 100 times. Descriptive only.

### 3.4 Threats to validity (design, written before the runs)
- **What the rounds vary.** The 10 rounds repeat the whole protocol with a new random order of the windows; they vary the GPU temperature and clock history and the system noise; they do not vary the model initialization (one fixed initialization per arm, the energy does not depend on the weights except through zeros and denormals), the machine, the GPU or the driver, so the intervals do not cover other GPUs; the arms are paired inside each round, not independent draws; there is no train, validation or test split (random inputs) and no tuning seed (no tuning stage: the protocol and the random order seed were fixed before the first measurement).
- **Power sensor.** The sensor is read at 10 Hz and averages internally; the 12 s windows hold about 120 samples; the GPU runs near its 170 W limit with some arms, so clocks may throttle and change the speed and the energy together; idle power is measured with the GPU idle and may differ from the baseline power of a loaded GPU (the subtracted part is a convention, the gross energies are reported as well).
- **Implementation, not layer.** The result is for these PyTorch implementations (a Hadamard matmul, ternary in float, max-plus as a broadcast) on this GPU; fused kernels or integer hardware would change the ratios; the experiment does not speak for the energy of the layers on dedicated hardware.
- **Head only, batch 4096, no CUDA graph.** The head alone is small and the GPU may not be saturated for the cheap arms (utilization is reported; nvidia-smi utilization is a coarse measure); launch overhead is part of the measured energy.
- **Accuracy.** Joules per accuracy mixes energy measured here with accuracies from parent experiments of another protocol, described only.
- **Pre-registration.** Plan and protocol committed and pushed before the first measurement; hash in `experiment.yaml`.

- **Results-time caveats.** (1) The ratios belong to these implementations: the Hadamard matrix is a dense matmul (a fast Walsh-Hadamard transform would need about 8 butterfly stages instead of 256 x 256 multiplications), ternary weights run in float, max-plus materialises a batch x 256 x 256 tensor; a dedicated kernel or hardware would change them. (2) The pre-registered sentence that four of the five alternatives have fewer parameters than dense was wrong; only the Walsh-Hadamard heads do. (3) The dense arms are partly launch-bound at 36% utilization; this favours no arm by design but inflates the energy of the cheapest arms per sample relative to a saturated run. (4) One GPU, one driver, clocks and temperature uncontrolled except through interleaving.

### 3.5 Findings registered
- **F-235 (mixed):** H1 not supported; the Walsh-Hadamard, ternary Walsh-Hadamard, max-plus and hybrid heads cost 3.5, 3.8, 105 and 107 times the dense head per training sample, the ternary dense head 1.05 times.
- **F-236 (exploratory):** at inference the ternary dense head uses 14% less energy than dense, the others 2.5 to 56 times more; the dense head runs at 36% utilization.

## 4. Paper draft

**Abstract.** The layers studied in this repository (Walsh-Hadamard, ternary, max-plus) were compared with dense layers by accuracy, parameter count and operation count, never by energy. We measured the net GPU energy per sample of the two-layer head with each layer type on an RTX 3060 used by the measuring process alone (power read at 10 Hz, idle power subtracted, 10 interleaved rounds). Per training sample, relative to the dense head, the Walsh-Hadamard head cost 3.48 times [3.36, 3.60] the energy despite having 20 times fewer parameters, the ternary Walsh-Hadamard head 3.82 times, the max-plus head 105 times and the parallel dense+max-plus head 107 times; the ternary dense head cost 1.05 times [1.02, 1.08] and was 14% cheaper at inference.

**Discussion.** Parameter counts and operation counts, which this repository used to describe the layers, did not predict energy. A Walsh-Hadamard layer has a fast algorithm of order n log n additions, but executed as a multiplication by a fixed matrix on a GPU it costs more than a dense layer of 20 times more parameters; a max-plus layer has no tensor-core kernel and must build a large intermediate tensor; ternary weights in float change nothing in the arithmetic. Efficiency claims for such layers need kernels or hardware that exploit the structure.

**Conclusion.** By the pre-registered rule H1 is not supported only because the ternary dense head is as cheap as the dense head; all the other alternatives cost 3.5 to 107 times more energy per sample.



## 5. Relevance score

Both dates: 2026-12-28. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: a standard measurement method applied to layers whose energy was not found in the searches, 2.0; E: a pre-registered protocol with large effects on one GPU and these implementations, 3.0; R: pinned environment and one command, but energy values are machine-specific and no clean-clone run, 2.5; A: a practical warning for layer choice, narrow, 2.0; C: energy efficiency is a central topic, 3.0). Hand computation: 0.25*2.0 + 0.25*3.0 + 0.15*2.5 + 0.10*1.25 + 0.15*2.0 + 0.10*3.0 = 0.500 + 0.750 + 0.375 + 0.125 + 0.300 + 0.300 = 2.350. ERS = **2.35** (N 2.0, E 3.0, R 2.5, T 1.25, A 2.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-28 searches (snippet-level) found a Walsh-Hadamard method profiled with nvidia-smi in a Bayesian setting (arXiv:1905.11248), Hadamard layers counted in avoided multiplications for in-memory hardware (arXiv:2509.23103) and general GPU energy measurement methods (arXiv:2403.08151, 2402.13640); none compares the measured GPU energy per sample of Walsh-Hadamard, ternary and max-plus head layers with a dense head, though the measurement method is standard: 2.0. |
| E evidence | 3.0 | H1 is not confirmed and four of five alternatives are shown more costly by large factors: a protocol fixed in advance, the GPU used by one process, 10 interleaved paired rounds with intervals 3 to 4% wide and idle power subtracted, on one GPU, one batch size and PyTorch implementations whose speed decides the ratios, so 3.0. |
| R reproducibility | 2.5 | Pinned uv.lock, committed code and protocol, plan pushed before the first measurement (commit 2ade1d38); one-command script, but the energy values depend on the GPU, the driver, clocks and temperature and need the GPU alone, so another machine will give other joules; 00:42:35 of summed run time; no clean-clone run and no third-party reproduction: 2.5. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory measurement on one consumer GPU; no application. |
| A applicability | 2.0 | A direct practical warning for anyone choosing layers for GPU efficiency: parameter counts and operation counts of these layers do not predict energy, and the naive implementations cost 3.5 to 105 times the dense head; narrowed to a small head on one GPU: 2.0. |
| C timeliness | 3.0 | Energy and efficiency of neural networks are a central 2025 and 2026 topic (both searches returned recent measurement papers) and measured numbers for structured and tropical layers are asked for: 3.0. |

Search queries: "measured GPU energy per sample alternative neural network layers Walsh-Hadamard ternary tropical versus dense nvidia-smi power measurement fewer parameters"; "GPU energy measurement methodology deep learning layers idle power subtraction repeated measurements parameter count is a poor proxy for energy".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: PASS

`tools/validate_ers.py` run on 2026-12-28: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000034 | 2.0 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 1.98 |
| E000035 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000036 | 2.5 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 2.0 | 2.18 |
| E000037 | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.28 |
| E000038 | 2.5 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.48 |
| **E000039 (this)** | 2.0 | 3.0 | 2.5 | 3 | 1.25 | 2.0 | 3.0 | 2.35 |

No failure and no warning.

<!-- END:ers-validation -->

## 6. References
1. Walsh-Hadamard Variational Inference for Bayesian Deep Learning (arXiv:1905.11248).
2. HTMA-Net: Towards Multiplication-Avoiding Neural Networks via Hadamard Transform and In-Memory Computing (arXiv:2509.23103).
3. Measuring the Energy Consumption and Efficiency of Deep Neural Networks: An Empirical Analysis and Design Recommendations (arXiv:2403.08151).
4. Green AI: A Preliminary Empirical Study on Energy Consumption in DL Models Across Different Runtime Infrastructures (arXiv:2402.13640).
5. E000002, E000007, E000013, E000014-r2 and E000001 (this repository).
