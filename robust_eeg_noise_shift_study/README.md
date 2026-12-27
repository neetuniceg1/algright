# Robust EEG Denoising Under Noise Distribution Shift — Experimental Program

Self-contained program for the *Robust EEG Denoising Under Noise Distribution
Shift* manuscript. Only the experimental/computational part lives here;
references, figures and manuscript text rebuild are intentionally deferred.

This folder is fully self-contained: all computational primitives live in
`_core/`, `ShiftConfig` in `shift_config.py` is a standalone dataclass (no
inheritance from the signal-fidelity study), and nothing in the repository root
or `signal_fidelity_study/` is modified or imported except the shared root
noise model `synthetic/eeg_generator.py:inject_noise` (used by design). Only
`runs/` and `tables/` outputs are written here.

## Experimental design

- **Datasets:** the ten MOABB datasets from the manuscript Table 1, first
  three available subjects each (`prefilter=False`, genuinely unfiltered EEG).
- **Sampling rate:** recordings above `max_sfreq` (default 250 Hz) are
  anti-aliased downsampled by an integer factor before noise injection. This
  keeps the 0.5–50 Hz bandpass and 50 Hz notch valid (Nyquist >= 125 Hz),
  preserves the 50 Hz injected powerline component, and bounds RAM on 1000 Hz
  datasets such as OpenBMI. Native and computation rates are both recorded in
  `dataset_metadata.csv`.
- **Noise model:** exact `synthetic/eeg_generator.py:inject_noise`
  (`noise_type="all"`: 50 Hz powerline, high-pass EMG, EOG blinks, spatially
  correlated common-mode source), drawn with a private seeded RNG.
- **Noise levels:** reference `-5.0 dB` (training split and reference test),
  shifted `-8.0 dB` (`shift_db=3.0` extra noise, i.e. 3 dB lower SNR on the
  *same* held-out test trials with an independent noise realization). This
  matches root `config.py` (`noise_snr_db=-5.0`, `test_noise_shift_db=3.0`,
  `run_pipeline.py:226 test_snr = noise_snr_db - test_noise_shift_db`) and is
  fully configurable via CLI. Both levels are overridable.
- **Clean ground truth:** because noise is injected onto clean real EEG, the
  pre-injection real trials are a genuine clean reference for Pearson
  correlation and SNR improvement. No clean ground truth is claimed for
  un-injected real recordings.
- **Splits:** `within_subject` stratified 80/20 train/test, train-only
  artifact rejection. DAE (30 pretrain epochs, best internal validation
  checkpoint, teacher = Bandpass+Notch, blend alpha = 0.8) and all CSP/scaler/
  SVM parameters are fitted strictly on the noisy training split at reference
  SNR; held-out test is never used for fitting.
- **Four conditions (common CAR):**
  1. `Noisy EEG` — CAR only (unprocessed noisy baseline).
  2. `Bandpass+Notch` — CAR + 0.5–50 Hz Butterworth order 5 + 50 Hz notch Q=30
     (matches the injected 50 Hz powerline component).
  3. `LMS` — Bandpass+Notch + 50 Hz sin/cos LMS canceller (`mu=0.02`, padasip).
  4. `DAE` — CAR + DAE teacher-distillation blend (`alpha=0.8`, latent dim 32,
     batch 64, lr 0.001).
- **Downstream evaluation:** FBCSP (8–12 Hz, 13–30 Hz; 8 CSP components per
  band) + StandardScaler + SVM-RBF with nested CV (`C` in {0.1, 1, 10},
  gamma="scale") trained on the train split; the identical fitted classifier
  predicts both test noise conditions. `classifier_identity_check.csv`
  verifies that the train-side CV scores and configuration are identical.
- **Metrics:** held-out accuracy, balanced accuracy, F1-macro, CV accuracy,
  `Delta Accuracy = P_shifted - P_reference`, relative Delta Accuracy (%),
  clean-reference Pearson correlation (`pearson_r`), SNR improvement and PSD
  fidelity.

## Usage

```powershell
py robust_eeg_noise_shift_study/runner.py --smoke
py robust_eeg_noise_shift_study/runner.py --datasets bci4 zhou2016
py robust_eeg_noise_shift_study/runner.py --all-paper-datasets
```

Options: `--reference-snr-db` (default `-5.0`), `--shift-db` (default `3.0`),
`--noise-type` (`all|powerline|emg|eog|common`), `--max-sfreq` (default `250.0`),
`--notch-freq` (default `50.0`, notch and LMS reference frequency),
`--subjects-per-dataset` (default `3`), `--subjects`, `--seed`, `--dae-epochs`,
`--cv-folds`, `--output-dir`.

## Outputs and validation

Each run creates `robust_eeg_noise_shift_study/runs/<timestamp>_shift/` with:

- per-dataset folders: `subject_level.csv`, `robustness_by_subject.csv`,
  `robustness_by_dataset.csv`, `fidelity_by_method.csv`, `predictions.csv`,
  `feature_classifier_config.csv`, `split_assignments.csv`,
  `leakage_check.csv`, `exclusions.csv`, `dataset_metadata.csv`,
  `noise_diagnostics.json`, `condition_config.json`, `dae_losses.csv`,
  `dae_best_checkpoint.pt`, `dae_training_summary.json`, `lms_convergence.csv`;
- run-level CSVs: `subject_level.csv`, `dataset_level.csv`,
  `robustness_by_subject.csv`, `robustness_by_dataset.csv`,
  `summary_by_condition.csv`, `fidelity_by_method.csv`, `predictions.csv`,
  `noise_diagnostics.json`, `config.json`, `environment.json`,
  `run_summary.json`, `console.log`;
- `tables/`: `table2_reference_accuracy`, `table3_shifted_accuracy_delta`,
  `table4_fidelity_robustness_summary` (CSV + Markdown) and
  `table_validation_report.csv` / `table_validation_summary.json`.

`table_generator.py` recomputes every table and every validation check strictly
from the saved CSV/JSON files (dataset/condition/noise coverage, subject count,
Delta Accuracy and relative change, accuracies recomputed from trial-level
predictions, fidelity consistency, achieved injected SNR within 1 dB of target,
no split leakage, identical train-fitted classifier for both noise levels, zero
exclusions). The final `DONE` line reports `validation: passed/checks`.
