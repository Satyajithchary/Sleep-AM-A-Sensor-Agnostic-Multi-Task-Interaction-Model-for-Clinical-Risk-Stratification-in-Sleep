# Sleep-AM

**A Sensor-Agnostic Multi-Task Interaction Model for Cross-Configuration Physiological Inference and Clinical Risk Stratification in Sleep**

📄 Accepted at **IEEE EMBS International Conference on Biomedical and Health Informatics (BHI) 2026**

Sleep-AM is a single, sensor-agnostic model that jointly estimates **apnea burden (AHI)**, **physiological age**, **per-token respiratory events**, and **cardiovascular survival** from overnight physiology — and degrades gracefully as channels are stripped away toward consumer wearable configurations.

<p align="center">
  <img src="assets/fig1_architecture.png" alt="Sleep-AM architecture" width="100%">
</p>

<p align="center"><em>
Fig. 1 — Multi-hub 1D-ResNet encoders (A, B) produce a unified per-token grid at each subsystem's native sampling rate;
a weight-shared latent buffer of L = 64 units performs N = 3 recursive cross-/self-attention passes over it (C);
four task heads read off the refined latent state (D).
</em></p>

---

## Headline results

Across **7 cohorts / 6,853 recordings / 65,223 windows**, averaged over 3 seeds, with a **1.04M-parameter** model:

| Task | Metric | Result |
|---|---|---|
| Apnea burden (AHI) | Pearson *r* | **0.42** ± 0.01 |
| Physiological age | Pearson *r* (MAE) | **0.73** ± 0.00 (6.86 yr) |
| Respiratory events | AUROC | **0.71** ± 0.01 |
| Survival (mean, 4 endpoints) | Harrell C-index | **0.833** ± 0.003 |
| Myocardial infarction | C-index | **0.842** ± 0.055 |

Myocardial-infarction concordance exceeds the 0.75–0.77 reported for a state-of-the-art multimodal foundation model at roughly **one quarter of the parameters**, and identical-split linear probes of that model and of a biosignal transformer are outperformed by 28–54%.

> **⚠️ Data-leakage fix (this version):** an earlier version of `split_dataset` split at the **window** level, which let windows from the same recording/subject appear in both train and test. The pipeline now performs a **subject-level 70/15/15 split** (`src/datasets.py::split_dataset`), grouping every window by its underlying subject/recording key before splitting, so no subject leaks across partitions. Re-run evaluation after pulling this version — reported numbers above are from the paper's original (pre-fix) run and should be treated as an upper bound until reproduced under the corrected split.

---

## Repository structure

This repo is a modular refactor of the original single-file research prototype into a proper Python package, so each concern (data, model, training, evaluation, plotting) is independently readable and testable.

```
sleep-am/
├── main.py                  # entry point: two-stage train + test-time eval (see Usage)
├── baselines.py             # parameter-matched baselines (mean/linear/MLP/CNN/LSTM/ResNet/Transformer) — Table V
├── foundation_probe.py      # frozen-embedding linear probes of SleepFM / BIOT on identical splits — Table IV
├── requirements.txt
├── src/
│   ├── config.py             # optional-lib probing, clinical vocabulary, Paths/Config dataclasses, seeding
│   ├── signal_utils.py       # resampling, z-score, label-store lookup, DataLoader collation
│   ├── label_parsers.py      # cohort-specific label/annotation parsing (OMOP, NSRR, CAISR)
│   ├── datasets.py           # per-cohort PyTorch Datasets + build_datasets + split_dataset (subject-level)
│   ├── caching.py            # on-disk window cache + parsed-annotation cache
│   ├── models.py             # SleepAM architecture, Cox/multi-task/MSM losses
│   ├── metrics.py            # Pearson r, ROC-AUC, Harrell C-index, bootstrap CI, Kaplan-Meier
│   ├── train.py              # pretrain / fine-tune loops + evaluate() with bootstrap + device tiers
│   ├── checkpoint.py         # save / load / prune checkpoints (full resumability)
│   ├── visualize.py          # Fig. 2 (apnea transfer), Fig. 3/5 (KM, forest), ablation plot
│   ├── preprocessing.py      # --inspect folder auto-discovery diagnostics
│   ├── reporting.py          # dataset coverage summaries
│   └── experiments.py        # crossdevice_eval (Table VII/VIII) + run_ablations (Table VI)
└── assets/                   # paper figures used in this README
```

`src/__init__.py` re-exports the package's flat surface (`import src as so`) so `baselines.py` and `foundation_probe.py` — which train/evaluate against the exact same data layer, splits, and metrics as `main.py` for apples-to-apples comparison — need only one import line.

---

## Installation

```bash
git clone <this-repo-url>
cd sleep-am
pip install -r requirements.txt
```

`mne`, `h5py`, `scikit-survival`, and `matplotlib` are optional: the pipeline detects their absence at startup, logs a warning, and skips only the cohorts/features that need them (e.g. no `mne` → EDF cohorts are skipped; no `scikit-survival` → a pure-numpy C-index fallback is used).

## Quick start

```bash
# 1. Validate the whole pipeline in seconds, no data needed (synthetic windows):
python main.py --smoke

# 2. See what the auto-discovery finds in your data folders, without training:
python main.py --inspect --base /path/to/Sparse_SleepFM

# 3. Full run, all cohorts, both stages, final bootstrap test evaluation:
python main.py --base /path/to/Sparse_SleepFM --cache_dir /path/to/fast_ssd_cache

# 4. Ablation study (Table VI) and cross-device evaluation (Table VII/VIII, Fig. 2/3):
python main.py --base /path/to/Sparse_SleepFM --ablation
python main.py --base /path/to/Sparse_SleepFM --resume runs/default/best.pt --crossdevice_eval

# 5. Parameter-matched baselines (Table V):
python baselines.py --base /path/to/Sparse_SleepFM --models mean,linear,mlp,cnn,lstm,resnet,transformer

# 6. Foundation-model probes (Table IV) — requires the SleepFM/BIOT repos + checkpoints:
python foundation_probe.py --backbone biot --biot_repo /path/to/BIOT --biot_weights /path/to/ckpt --base /path/to/Sparse_SleepFM
```

Run `python main.py --help` for the full flag list (path overrides per cohort, resume/checkpointing, architecture and training hyperparameters).

### Checkpointing & resume

Every stage writes a rolling `*_last.pt` checkpoint (model + optimizer + RNG state) after each epoch, so a killed job resumes exactly where it left off by default. Use `--fresh` to ignore all existing checkpoints, `--force_pretrain` to redo Stage 1 only, and `--ckpt_every N` / `--keep_last K` for periodic numbered snapshots during fine-tuning.

---

## Method summary

* **Multi-hub encoding** — brain (4 ch @ 100 Hz), cardiac (1 ch @ 100 Hz), respiratory (2 ch @ 10 Hz), and neuromuscular (3 ch @ 10 Hz) signals are each encoded at their **native rate** by a subsystem-specific 1D-ResNet into a synchronized token grid; absent hubs are substituted by a learned missing-modality token, which is what later permits inference on partial (wearable) configurations.
* **Latent interaction buffer** — a Perceiver-style workspace of `L = 64` latent units performs `N = 3` weight-shared cross-attention + self-attention passes over the token grid, decoupling integration cost from token count.
* **Multi-task heads** — apnea (smooth-L1) and age (L1) regressors, a per-token respiratory event classifier (cross-entropy), and a per-disease Cox proportional-hazards survival head, jointly trained with a label-availability-masked loss (Eq. 5) so cohorts with heterogeneous annotations all contribute.
* **Masked pretraining + modality dropout** — Stage 1 pretrains with a data2vec-style masked-signal-modeling loss across every cohort (even unlabeled ones); Stage 2 fine-tunes with stochastic modality dropout (`ρ = 0.3`), which Table VII shows is the specific mechanism (not the architecture alone) responsible for retaining >2× the correlation under reduced-channel (wearable-like) configurations.

---

## Results

### Table II — Multi-task test performance (mean over 3 seeds)

| Task | Metric | Mean ± sd (95% CI) |
|---|---|---|
| Apnea burden | Pearson *r* | 0.42 ± 0.01 (0.36, 0.48) |
| Apnea burden | MAE (events/h) | 14.6 |
| Physiological age | Pearson *r* | 0.73 ± 0.00 (0.71, 0.75) |
| Physiological age | MAE (years) | 6.86 |
| Respiratory events | AUROC | 0.71 ± 0.01 (0.71, 0.72) |
| Survival (mean) | C-index | 0.833 ± 0.003 |

### Table III — Per-disease survival concordance

| Endpoint | C-index (mean ± sd) | Incident test events |
|---|---|---|
| Congestive heart failure | 0.880 ± 0.012 | 29 |
| Myocardial infarction | 0.842 ± 0.055 | 39 |
| Stroke | 0.819 ± 0.058 | 11 |
| All-cause mortality | 0.787 ± 0.004 | 248 |
| **Mean** | **0.833 ± 0.003** | — |

### Table IV — Comparison with foundation models (identical-split linear probes)

| Endpoint / task | SleepFM (reported) | SleepFM (probe) | BIOT (probe) | **Sleep-AM** |
|---|---|---|---|---|
| Heart failure (C-index) | 0.80–0.83 | 0.748 | 0.605 | **0.880** |
| Myocardial inf. (C-index) | 0.75–0.77 | 0.623 | 0.606 | **0.842** |
| Stroke (C-index) | 0.78–0.81 | 0.603 | 0.650 | **0.819** |
| Mortality (C-index) | 0.84 | 0.633 | 0.575 | **0.787** |
| Survival mean (C-index) | — | 0.652 | 0.609 | **0.833** |
| Age (Pearson *r*) | 0.88 | 0.550 | 0.548 | 0.73 |
| Age (MAE, yr) | 7.33 | — | — | **6.86** |
| AHI (Pearson *r*) | n/r | 0.274 | 0.246 | **0.42** |
| Events (AUROC) | n/r | n/a | n/a | **0.71** |
| Parameters | 4.44 M | — | — | **1.04 M** |

### Table V — Parameter-matched supervised baselines

| Model | AHI *r* | Age *r* | Event AUROC | C-index |
|---|---|---|---|---|
| Mean (prior) | — | — | 0.500 | 0.500 |
| Linear | 0.048 | 0.281 | 0.503 | 0.594 |
| MLP | 0.272 | 0.492 | 0.551 | 0.560 |
| BiLSTM | 0.162 | 0.467 | 0.569 | 0.573 |
| Temporal CNN | 0.305 | 0.306 | 0.591 | 0.582 |
| ResNet-1D | 0.292 | 0.514 | 0.591 | 0.575 |
| Transformer | 0.289 | 0.502 | 0.606 | 0.583 |
| **Sleep-AM (proposed)** | **0.42** | **0.73** | **0.71** | **0.833** |

### Table VI — Ablation of core components

| Variant | AHI *r* | Age *r* | Event AUROC | C-index |
|---|---|---|---|---|
| Full model | 0.420 | 0.730 | 0.710 | 0.833 |
| w/o pretraining | 0.359 | 0.659 | 0.700 | 0.722 |
| w/o modality dropout | 0.379 | 0.706 | 0.722 | 0.804 |
| Single buffer pass | 0.365 | 0.657 | 0.706 | 0.740 |
| Single-task heads | 0.356 | 0.622 | 0.764 | 0.778 |
| Single cohort | 0.252 | 0.477 | 0.619 | 0.802 |

### Table VII — Apnea correlation as channels are withdrawn (with vs. without modality dropout)

| Configuration | With dropout | Without | Δ |
|---|---|---|---|
| PSG (all channels) | 0.410 | 0.454 | −0.044 |
| No-EEG band | 0.393 | 0.413 | −0.020 |
| HR + respiration | 0.378 | 0.266 | +0.112 |
| HR only (watch-like) | 0.307 | 0.133 | +0.174 |
| Respiration only | 0.281 | 0.114 | +0.167 |

<p align="center">
  <img src="assets/fig2_apnea_transfer.png" alt="Apnea correlation as channels are withdrawn" width="60%">
</p>

### Table VIII — Survival concordance under reduced sensor configurations

| Configuration | MI | HF | Mortality | Mean |
|---|---|---|---|---|
| PSG (all channels) | 0.901 | 0.884 | 0.785 | 0.837 |
| No-EEG band | 0.727 | 0.724 | 0.673 | 0.693 |
| HR + respiration | 0.707 | 0.748 | 0.651 | 0.685 |
| HR only (watch-like) | 0.515 | 0.647 | 0.602 | 0.593 |
| Respiration only | 0.714 | 0.715 | 0.627 | 0.657 |

<p align="center">
  <img src="assets/fig3_cardio_transfer.png" alt="Cardiovascular concordance as channels are withdrawn" width="60%">
</p>

### Risk stratification and survival curves

<p align="center">
  <img src="assets/fig4_forest_plot.png" alt="Per-disease concordance forest plot" width="47%">
  <img src="assets/fig5_kaplan_meier.png" alt="Kaplan-Meier mortality curves" width="47%">
</p>

<p align="center"><em>
Left: per-disease concordance with 95% bootstrap intervals; every endpoint's lower bound exceeds chance (0.5).
Right: Kaplan-Meier curves for all-cause mortality, stratified by median predicted risk.
</em></p>

---

## Datasets

| Dataset | Tier | Recordings | Windows | Age | Events | Diseases |
|---|---|---|---|---|---|---|
| Stanford PSG | PSG | 4,160 | 49,583 | 4,132 | 4,132 | 113 |
| SHHS | PSG | 647 | 7,764 | 647 | 647 | 647 |
| MESA | PSG | 321 | 3,852 | 321 | 321 | 0 |
| MrOS | PSG | 209 | 2,508 | 209 | 209 | 0 |
| Dreem | Headband | 81 | 81 | 0 | 0 | 0 |
| Michigan Watch | Watch | 31 | 31 | 0 | 0 | 0 |
| MESA-Actigraphy | Watch | 1,404 | 1,404 | 1,403 | 0 | 0 |
| **Total** | | **6,853** | **65,223** | **2,693** | **5,309** | **760** |

Clinical PSG cohorts (SHHS, MESA, MrOS) are obtained through the National Sleep Research Resource. This repository does **not** distribute any dataset — point `--base` (or the per-cohort `--stanford_psg`, `--shhs`, `--mesa`, `--mros`, `--dreem`, `--michigan` flags) at your own local copies, each under the appropriate data-use agreement.

---

## Limitations

* The reduced-configuration tiers are produced by **masking channels of laboratory PSG recordings**, which approximates but does not replace acquisition on a physical wearable device.
* Survival concordance may partly reflect the correlation between physiological age and mortality; a fully age-adjusted survival analysis is left for future work.
* AHI labels are unavailable in the heart-rate-only wearable cohort, which constrains direct on-device validation for apnea burden.

---

## Citation

```bibtex
@inproceedings{sleepam2026,
  title     = {Sleep-AM: A Sensor-Agnostic Multi-Task Interaction Model for
               Cross-Configuration Physiological Inference and Clinical Risk
               Stratification in Sleep},
  booktitle = {IEEE EMBS International Conference on Biomedical and Health
               Informatics (BHI)},
  year      = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
