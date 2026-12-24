# Signal-Fidelity Study (self-contained)

This folder holds the complete, self-contained implementation for the eleven
review gaps documented in `GAP_TRACKING_REPORT.md`. Root pipeline files
(`config.py`, `run_pipeline.py`, `data_pipeline/`, `preprocessing/`,
`adaptive_filter/`, `ai_denoising/`, `classification/`, `evaluation/`) are
untouched so that the historical `results/` runs remain exactly reproducible.

Generated run folders (`runs/`), tables (`tables/`) and figures (`figures/`)
are git-ignored; only source code and reports are committed.

## Commands

```powershell
# End-to-end synthetic smoke test (true clean reference, 74 automated checks)
py signal_fidelity_study/run_expanded.py --smoke

# Full real-data study: 10 paper datasets x all eligible subjects x 4 conditions
py signal_fidelity_study/run_expanded.py --all-paper-datasets

# Single dataset / bounded subject count
py signal_fidelity_study/run_expanded.py --datasets physionet zhou2016 --max-subjects 10
```

`table_generator.generate_tables(run_dir)` is called automatically by
`run_expanded.py` and regenerates `tables/table1_datasets.csv` through
`tables/table4_fidelity.csv` plus `tables/table_validation_report.csv` from
saved subject-level CSVs. No manuscript number is entered by hand.

## Methodological decisions (approved gate)

| Topic | Decision |
|---|---|
| Raw baseline | `prefilter=False`: genuinely unfiltered time-domain EEG; CAR applied to all four conditions |
| Bandpass+Notch | 0.5–50 Hz Butterworth order 5 + uniform 60 Hz notch (Q=30, `sosfiltfilt`) |
| LMS | Synthesized sin/cos 60 Hz reference, `mu=0.02`, `filter_length=2` (line-noise canceller only, no external noise sensor) |
| DAE | Teacher-distillation blend (`alpha=0.8`), input = Raw(CAR), target = Bandpass+Notch, trained on train split only, best validation checkpoint; 30 reconstruction + 10 fine-tuning epochs |
| Fidelity reference | `Bandpass+Notch` on real data; SNR improvement only with a true clean reference (synthetic smoke test) |
| Evaluation protocol | `within_subject` (default) with train-only CSP/FBCSP + scaler + SVM tuning inside fixed CV folds; isolated held-out test; split assignments and leakage checks saved |
| Mixed sampling rates | Runs deviating from the canonical dataset `sfreq` (e.g. 18 PhysioNet EDFs at 128 Hz among 636 at 160 Hz) are resampled to canonical `sfreq` for fixed-length epochs |

## Outputs inside each `runs/<timestamp>_expanded/` folder

- `subject_level.csv`, `dataset_level.csv`, `predictions.csv`, `confusion_matrices.npz`
- `feature_classifier_config.csv`, `cv_results.csv`, `split_assignments.csv`, `leakage_check.csv`
- `fidelity_by_method.csv`, `paired_statistics.csv`, `confidence_intervals.csv`,
  `effect_sizes.csv`, `fidelity_accuracy_correlation.csv`, `discordant_cases.csv`
- `dae_config.json`, `dae_losses.csv`, `dae_training_summary.csv`,
  `lms_config.json`, `lms_convergence_summary.json`
- `dataset_metadata.csv`, `exclusions.csv`, `environment.json`, `config.json`,
  `console.log`, `study_summary.json`
- `tables/table1_datasets.csv` ... `tables/table_validation_report.csv`,
  `figures/fig_accuracy_vs_fidelity.png`

The separate UDA paper evidence track lives in `results_uda/` and
`uda_cross_subject/`; the two tracks must not be mixed.
