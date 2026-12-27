"""Controlled noise-distribution-shift experiment for the Robust EEG manuscript.

Usage:
    py robust_eeg_noise_shift_study/runner.py --smoke
    py robust_eeg_noise_shift_study/runner.py --datasets bci4 zhou2016
    py robust_eeg_noise_shift_study/runner.py --all-paper-datasets

Design (10 datasets x first 3 subjects, all four conditions):
  1. Load genuinely unfiltered real EEG (prefilter=False) for the first three
     subjects of each dataset; optionally downsample to <= max_sfreq (250 Hz)
     with anti-aliasing so 0.5-50 Hz and the 50 Hz notch stay valid and RAM
     stays bounded on 1000 Hz recordings.
  2. Split clean trials once (within-subject, stratified 80/20, train-only
     artifact rejection). All fitting uses only the train split.
  3. Inject the exact synthetic/eeg_generator.py noise model at
     reference_snr_db (-5 dB) on train and on the held-out reference test,
     and at shifted_snr_db (-8 dB) on the SAME held-out test trials with
     independent noise realizations.
  4. Apply the four verified single-factor conditions (Noisy EEG,
     Bandpass+Notch, LMS, DAE; DAE trained on train only).
  5. Fit FBCSP (8-12 Hz, 13-30 Hz; 8 CSP components) + StandardScaler +
     SVM-RBF with nested CV on the train split, then predict both held-out
     noise conditions with the identical fitted classifier.
  6. Compute clean-reference Pearson fidelity and Delta Accuracy
     (P_shifted - P_reference), relative change, and save all CSV/JSON plus a
     validation report regenerated from the saved files.

All outputs stay in ``robust_eeg_noise_shift_study/runs/`` and
``robust_eeg_noise_shift_study/tables/``. The study is self-contained in this
folder (``_core/``); nothing in the repository root or in
``signal_fidelity_study/`` is modified or imported (except the shared root
noise generator ``synthetic/eeg_generator.py:inject_noise``).
"""
import argparse
import datetime
import os
import sys
import traceback
import warnings
from collections import defaultdict

import mne
import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
mne.set_log_level("ERROR")
warnings.filterwarnings("ignore", category=FutureWarning)

from bridge import (PAPER_DATASETS, aggregate_dataset_level, compute_fidelity,
                    config_to_dict, dataset_metadata_row, eligible_subjects, environment_info,
                    evaluate_stage, fetch_subjects, make_splits, read_csv,
                    save_run_metadata, save_json, set_global_seeds,
                    start_logging, stop_logging, subject_metrics, write_csv,
                    write_json)
from conditions import build_shift_conditions
from noise_shift import build_noisy_views
from shift_config import ShiftConfig
from table_generator import generate_tables

CONDITIONS = ["Noisy EEG", "Bandpass+Notch", "LMS", "DAE"]
NOISE_LEVELS = ["reference", "shifted"]


def _make_run_dir(out_root, label="shift"):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_root, f"{stamp}_{label}")
    os.makedirs(path, exist_ok=True)
    return path


def _synthetic_dataset(config):
    """Small clean+noise synthetic dataset for an end-to-end smoke test."""
    rng = np.random.RandomState(config.seed)
    n_subj, n_trials_subj, n_ch, n_s = 3, 16, 8, int(1.0 * 250)
    sfreq = 250.0
    clean, y, subjects = [], [], []
    for s in range(1, n_subj + 1):
        for t in range(n_trials_subj):
            cls = t % 2
            sig = rng.randn(n_ch, n_s) * 10.0
            tt = np.arange(n_s) / sfreq
            mu = (3.0 if cls == 0 else 0.5) * np.sin(2 * np.pi * 10 * tt)
            sig += mu[None, :] * (1.0 + 0.2 * rng.randn(n_ch, 1))
            clean.append(sig)
            y.append(cls)
            subjects.append(s)
    return (np.asarray(clean, dtype=np.float64), np.asarray(y, dtype=int),
            {"dataset_name": "synthetic", "moabb_code": "SYNTHETIC",
             "sfreq": sfreq, "n_channels": n_ch,
             "class_labels": ["left_hand", "right_hand"],
             "n_trials": len(y), "prefilter": False,
             "subjects": np.asarray(subjects),
             "channel_names": [f"C{i}" for i in range(n_ch)]}, [])


def _downsample_if_needed(X, native_sfreq, max_sfreq):
    """Anti-aliased integer decimation to <= max_sfreq; return (X, sfreq)."""
    if native_sfreq <= max_sfreq:
        return X, float(native_sfreq)
    factor = int(round(native_sfreq / max_sfreq))
    factor = max(1, factor)
    X_ds = resample_poly(X, up=1, down=factor, axis=-1)
    return X_ds, float(native_sfreq / factor)


def _fidelity_row(clean_test, noisy_baseline, estimate, sfreq,
                  config, bands=None):
    """Clean-reference fidelity plus SNR relative to the Noisy EEG baseline."""
    bands = bands or config.fidelity_bands
    fid = compute_fidelity(clean_test, estimate, sfreq, bands=bands)
    snr = compute_fidelity(noisy_baseline, estimate, sfreq, bands=bands,
                           clean=clean_test)
    fid["snr_before_db"] = snr["snr_before_db"]
    fid["snr_after_db"] = snr["snr_after_db"]
    fid["snr_improvement_db"] = snr["snr_improvement_db"]
    return fid


def run_one_dataset(dataset_name, config, out_root, subjects=None,
                    dataset_index=0):
    """Run both noise levels and all four conditions on one dataset."""
    ds_dir = os.path.join(out_root, dataset_name)
    os.makedirs(ds_dir, exist_ok=True)
    cfg = ShiftConfig(**vars(config))
    set_global_seeds(cfg.seed)

    if dataset_name == "synthetic":
        X, y, meta, exclusions = _synthetic_dataset(cfg)
    else:
        if subjects is None:
            subjects = eligible_subjects(dataset_name)[:cfg.subjects_per_dataset]
        X, y, meta, exclusions = fetch_subjects(
            dataset_name, subjects=subjects, tmin=cfg.tmin, tmax=cfg.tmax,
            n_classes=cfg.n_classes, prefilter=False)

    native_sfreq = float(meta["sfreq"])
    X, cfg.sfreq = _downsample_if_needed(X, native_sfreq, cfg.max_sfreq)
    meta["native_sfreq_hz"] = native_sfreq
    meta["sfreq"] = cfg.sfreq
    print(f"  Computation sfreq: {cfg.sfreq:.2f} Hz "
          f"(native {native_sfreq:.2f} Hz, cap {cfg.max_sfreq:.1f} Hz)",
          flush=True)
    if cfg.notch_freq >= cfg.sfreq / 2.0:
        exclusions.append({"dataset": dataset_name, "subject": "ALL",
                           "reason": f"notch_above_nyquist_{cfg.notch_freq}"})
        return None

    splits, protocol_info, _, _ = make_splits(
        X, y, meta["subjects"], dataset_name, cfg, ds_dir)
    write_json(os.path.join(ds_dir, "protocol.json"), protocol_info)
    views = build_noisy_views(X, splits, cfg, cfg.sfreq,
                              seed=cfg.seed + 100 * (dataset_index + 1))
    write_json(os.path.join(ds_dir, "noise_diagnostics.json"),
               views["diagnostics"])

    print(f"  [{dataset_name}] building conditions...", flush=True)
    conditions, diagnostics = build_shift_conditions(views, cfg, ds_dir)
    print(f"  [{dataset_name}] conditions ready; evaluating classification...",
          flush=True)

    y_train = y[splits["train"]]
    y_test = y[splits["test"]]
    test_subjects = np.asarray(meta["subjects"])[splits["test"]]
    test_indices = np.asarray(splits["test"])

    subject_rows, fidelity_rows, feature_cfg_rows, prediction_rows = [], [], [], []
    pooled_by_cond_level = {}
    classifier_checks = []

    for cond in CONDITIONS:
        tr = conditions[cond]["train_noisy"]
        outputs = {"reference": conditions[cond]["test_ref"],
                   "shifted": conditions[cond]["test_shift"]}
        metrics_by_level = {}
        for level in NOISE_LEVELS:
            snr_db = (cfg.reference_snr_db if level == "reference"
                      else cfg.shifted_snr_db)
            te = outputs[level]
            print(f"    [{dataset_name}] {cond} / {level} "
                  f"({snr_db:.1f} dB): evaluating...", flush=True)
            metrics, feat_cfg, _ = evaluate_stage(
                tr, y_train, te, y_test, cfg, method="svm", tune=True)
            metrics_by_level[level] = metrics
            pooled_by_cond_level[(cond, level)] = metrics

            fidelity = _fidelity_row(
                views["clean_test"], conditions["Noisy EEG"][
                    "test_ref" if level == "reference" else "test_shift"],
                te, cfg.sfreq, cfg)
            pooled_fid = {"dataset": dataset_name, "condition": cond,
                          "noise_condition": level, "snr_db": snr_db, **fidelity}
            fidelity_rows.append(pooled_fid)

            feat_cfg.update({
                "dataset": dataset_name, "condition": cond,
                "noise_condition": level, "snr_db": snr_db,
                "n_train_trials": len(y_train), "n_test_trials": len(y_test),
                "cv_mean": metrics["cv_mean"], "cv_std": metrics["cv_std"],
                "test_accuracy": metrics["accuracy"],
            })
            feature_cfg_rows.append(feat_cfg)
            for i, idx in enumerate(test_indices):
                prediction_rows.append({
                    "dataset": dataset_name, "condition": cond,
                    "noise_condition": level, "snr_db": snr_db,
                    "trial_index": int(idx),
                    "subject": int(meta["subjects"][idx]),
                    "y_true": int(y_test[i]),
                    "y_pred": int(metrics["y_pred"][i]),
                })

            for subj in sorted(set(int(s) for s in test_subjects)):
                mask = test_subjects == subj
                if mask.sum() < 2 or len(np.unique(y_test[mask])) < 2:
                    continue
                sub_fid = _fidelity_row(
                    views["clean_test"][mask],
                    conditions["Noisy EEG"][
                        "test_ref" if level == "reference" else "test_shift"][mask],
                    te[mask], cfg.sfreq, cfg)
                row, _ = subject_metrics(
                    y_test[mask], metrics["y_pred"][mask], dataset_name, subj,
                    cond, fidelity=sub_fid, cv_mean=metrics["cv_mean"])
                row["noise_condition"] = level
                row["snr_db"] = snr_db
                subject_rows.append(row)

        ref_m, shift_m = metrics_by_level["reference"], metrics_by_level["shifted"]
        cfg_ref, cfg_shift = feature_cfg_rows[-2], feature_cfg_rows[-1]
        identity_keys = ("extractor", "classifier", "C", "gamma", "n_features",
                         "cv_mean", "cv_std")
        identical = (bool(np.allclose(ref_m["cv_scores"], shift_m["cv_scores"]))
                     and all(cfg_ref.get(k) == cfg_shift.get(k)
                             for k in identity_keys))
        classifier_checks.append({
            "dataset": dataset_name, "condition": cond,
            "check": "same_train_fitted_classifier_for_both_noise_levels",
            "value": int(identical), "passed": identical,
        })
        print(f"    [{dataset_name}] {cond}: ref={ref_m['accuracy']:.4f}, "
              f"shift={shift_m['accuracy']:.4f}, "
              f"delta={shift_m['accuracy'] - ref_m['accuracy']:+.4f}",
              flush=True)

    # Robustness tables recomputed from the same saved subject/pooled metrics.
    subj_index = defaultdict(dict)
    for r in subject_rows:
        subj_index[(r["dataset"], r["subject"], r["condition"])][
            r["noise_condition"]] = r
    robustness_subject = []
    for (ds, subj, cond), pair in sorted(subj_index.items()):
        a, b = pair["reference"], pair["shifted"]
        d_acc = float(b["accuracy"]) - float(a["accuracy"])
        robustness_subject.append({
            "dataset": ds, "subject": subj, "condition": cond,
            "accuracy_reference": a["accuracy"],
            "accuracy_shifted": b["accuracy"],
            "delta_accuracy": d_acc,
            "relative_delta_accuracy_pct": (
                100.0 * d_acc / float(a["accuracy"])
                if float(a["accuracy"]) > 1e-12 else 0.0),
            "f1_reference": a["f1_macro"], "f1_shifted": b["f1_macro"],
            "cv_accuracy": a["cv_mean"],
            "pearson_r_reference": a["pearson_r"],
            "pearson_r_shifted": b["pearson_r"],
            "delta_pearson_r": float(b["pearson_r"]) - float(a["pearson_r"]),
            "snr_improvement_reference_db": a["snr_improvement_db"],
            "snr_improvement_shifted_db": b["snr_improvement_db"],
        })

    robustness_dataset = []
    for cond in CONDITIONS:
        a = pooled_by_cond_level[(cond, "reference")]
        b = pooled_by_cond_level[(cond, "shifted")]
        d_acc = float(b["accuracy"]) - float(a["accuracy"])
        sub_deltas = [r["delta_accuracy"] for r in robustness_subject
                      if r["dataset"] == dataset_name and r["condition"] == cond]
        fid_ref = next(r for r in fidelity_rows
                       if r["condition"] == cond and r["noise_condition"] == "reference")
        fid_shift = next(r for r in fidelity_rows
                         if r["condition"] == cond and r["noise_condition"] == "shifted")
        robustness_dataset.append({
            "dataset": dataset_name, "condition": cond,
            "n_test_trials": int(a["n_test"]),
            "accuracy_reference": a["accuracy"],
            "accuracy_shifted": b["accuracy"],
            "delta_accuracy": d_acc,
            "relative_delta_accuracy_pct": (
                100.0 * d_acc / float(a["accuracy"])
                if float(a["accuracy"]) > 1e-12 else 0.0),
            "subject_delta_accuracy_mean": float(np.mean(sub_deltas)) if sub_deltas else 0.0,
            "f1_reference": a["f1_macro"], "f1_shifted": b["f1_macro"],
            "cv_accuracy": a["cv_mean"],
            "pearson_r_reference": fid_ref["pearson_r"],
            "pearson_r_shifted": fid_shift["pearson_r"],
            "delta_pearson_r": fid_shift["pearson_r"] - fid_ref["pearson_r"],
            "snr_improvement_reference_db": fid_ref["snr_improvement_db"],
            "snr_improvement_shifted_db": fid_shift["snr_improvement_db"],
        })

    write_csv(os.path.join(ds_dir, "subject_level.csv"), subject_rows)
    write_csv(os.path.join(ds_dir, "dataset_level.csv"),
              aggregate_dataset_level(
                  [dict(r, condition=f"{r['condition']}|{r['noise_condition']}")
                   for r in subject_rows]))
    write_csv(os.path.join(ds_dir, "robustness_by_subject.csv"),
              robustness_subject)
    write_csv(os.path.join(ds_dir, "robustness_by_dataset.csv"),
              robustness_dataset)
    write_csv(os.path.join(ds_dir, "predictions.csv"), prediction_rows)
    write_csv(os.path.join(ds_dir, "fidelity_by_method.csv"), fidelity_rows)
    write_csv(os.path.join(ds_dir, "feature_classifier_config.csv"),
              feature_cfg_rows)
    write_csv(os.path.join(ds_dir, "exclusions.csv"), exclusions)
    write_csv(os.path.join(ds_dir, "classifier_identity_check.csv"),
              classifier_checks)
    meta_row = dataset_metadata_row(dataset_name, meta, protocol_info, exclusions)
    meta_row["native_sfreq_hz"] = native_sfreq
    meta_row["computation_sfreq_hz"] = cfg.sfreq
    write_csv(os.path.join(ds_dir, "dataset_metadata.csv"), [meta_row])
    write_json(os.path.join(ds_dir, "dae_training_summary.json"),
               diagnostics.get("dae"))
    print(f"  [{dataset_name}] done: {len(subject_rows)} subject-condition rows, "
          f"{len(exclusions)} exclusions", flush=True)

    leakage_rows = read_csv(os.path.join(ds_dir, "leakage_check.csv"))
    return {
        "meta": [meta_row], "subject": subject_rows,
        "fidelity": fidelity_rows, "feature_cfg": feature_cfg_rows,
        "predictions": prediction_rows, "exclusions": exclusions,
        "leakage": leakage_rows, "classifier_check": classifier_checks,
        "robustness_subject": robustness_subject,
        "robustness_dataset": robustness_dataset,
        "noise_diagnostics": views["diagnostics"],
    }


def _summary_by_condition(robust_dataset_rows):
    out = []
    for cond in CONDITIONS:
        rows = [r for r in robust_dataset_rows if r["condition"] == cond]
        if not rows:
            continue
        col = lambda k: [float(r[k]) for r in rows]
        out.append({
            "condition": cond, "n_datasets": len(rows),
            "accuracy_reference_mean": float(np.mean(col("accuracy_reference"))),
            "accuracy_shifted_mean": float(np.mean(col("accuracy_shifted"))),
            "delta_accuracy_mean": float(np.mean(col("delta_accuracy"))),
            "delta_accuracy_median": float(np.median(col("delta_accuracy"))),
            "abs_delta_accuracy_mean": float(np.mean(np.abs(col("delta_accuracy")))),
            "relative_delta_accuracy_pct_mean": float(np.mean(col("relative_delta_accuracy_pct"))),
            "pearson_r_reference_mean": float(np.mean(col("pearson_r_reference"))),
            "pearson_r_shifted_mean": float(np.mean(col("pearson_r_shifted"))),
            "snr_improvement_reference_db_mean": float(np.mean(col("snr_improvement_reference_db"))),
            "snr_improvement_shifted_db_mean": float(np.mean(col("snr_improvement_shifted_db"))),
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--all-paper-datasets", action="store_true")
    p.add_argument("--subjects", nargs="*", type=int, default=None,
                   help="override subject IDs (applied to each dataset)")
    p.add_argument("--reference-snr-db", type=float, default=-5.0)
    p.add_argument("--shift-db", type=float, default=3.0,
                   help="extra noise on shifted test (SNR = reference - shift)")
    p.add_argument("--noise-type", default="all",
                   choices=["all", "powerline", "emg", "eog", "common"])
    p.add_argument("--max-sfreq", type=float, default=250.0)
    p.add_argument("--notch-freq", type=float, default=50.0,
                   help="notch / LMS mains frequency (matches injected 50 Hz powerline)")
    p.add_argument("--subjects-per-dataset", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dae-epochs", type=int, default=30)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--smoke", action="store_true",
                   help="synthetic end-to-end smoke test")
    args = p.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_root = args.output_dir or os.path.join(base_dir, "runs")
    run_dir = _make_run_dir(out_root, "smoke" if args.smoke else "shift")

    stdout, stderr = sys.stdout, sys.stderr
    fh = start_logging(run_dir)
    config = ShiftConfig(
        seed=args.seed, reference_snr_db=args.reference_snr_db,
        shift_db=args.shift_db, noise_type=args.noise_type,
        max_sfreq=args.max_sfreq, notch_freq=args.notch_freq,
        subjects_per_dataset=args.subjects_per_dataset,
        dae_epochs=args.dae_epochs, cv_folds=args.cv_folds)
    set_global_seeds(config.seed)
    print(f"Robust EEG noise-shift run: {run_dir}", flush=True)
    print(f"Noise: {config.noise_summary()}", flush=True)
    print(f"Config: {config_to_dict(config)}", flush=True)

    if args.smoke:
        datasets = ["synthetic"]
        subjects = None
    else:
        datasets = PAPER_DATASETS if args.all_paper_datasets else (
            args.datasets or PAPER_DATASETS)
        subjects = args.subjects

    keys = ["meta", "subject", "fidelity", "feature_cfg", "predictions",
            "exclusions", "leakage", "classifier_check",
            "robustness_subject", "robustness_dataset"]
    merged = {k: [] for k in keys}
    noise_diags = []
    try:
        for i, d in enumerate(datasets):
            print(f"\n=== {d} ===", flush=True)
            sub_list = subjects
            try:
                res = run_one_dataset(d, config, run_dir, subjects=sub_list,
                                      dataset_index=i)
                if res:
                    for k in keys:
                        merged[k].extend(res[k])
                    noise_diags.append({"dataset": d, **res["noise_diagnostics"]})
            except Exception as exc:
                msg = f"{type(exc).__name__}: {str(exc)[:300]}"
                merged["exclusions"].append({"dataset": d, "subject": "ALL",
                                             "reason": msg})
                print(f"  [{d}] FAILED: {msg}\n{traceback.format_exc()}",
                      flush=True)

        write_csv(os.path.join(run_dir, "subject_level.csv"), merged["subject"])
        write_csv(os.path.join(run_dir, "dataset_level.csv"),
                  aggregate_dataset_level(
                      [dict(r, condition=f"{r['condition']}|{r['noise_condition']}")
                       for r in merged["subject"]]))
        write_csv(os.path.join(run_dir, "robustness_by_subject.csv"),
                  merged["robustness_subject"])
        write_csv(os.path.join(run_dir, "robustness_by_dataset.csv"),
                  merged["robustness_dataset"])
        write_csv(os.path.join(run_dir, "summary_by_condition.csv"),
                  _summary_by_condition(merged["robustness_dataset"]))
        write_csv(os.path.join(run_dir, "fidelity_by_method.csv"),
                  merged["fidelity"])
        write_csv(os.path.join(run_dir, "feature_classifier_config.csv"),
                  merged["feature_cfg"])
        write_csv(os.path.join(run_dir, "predictions.csv"),
                  merged["predictions"])
        write_csv(os.path.join(run_dir, "classifier_identity_check.csv"),
                  merged["classifier_check"])
        write_csv(os.path.join(run_dir, "leakage_check.csv"), merged["leakage"])
        write_json(os.path.join(run_dir, "noise_diagnostics.json"), noise_diags)
        save_run_metadata(run_dir, config, merged["meta"], merged["exclusions"])

        # Re-write full-precision dataset_metadata (save_run_metadata only
        # receives summary dicts) and guarantee an empty exclusions CSV with a
        # header; then regenerate tables from saved CSVs.
        write_csv(os.path.join(run_dir, "dataset_metadata.csv"), merged["meta"])
        write_csv(os.path.join(run_dir, "exclusions.csv"), merged["exclusions"],
                  fieldnames=["dataset", "subject", "reason"])
        validation = generate_tables(run_dir)
        write_json(os.path.join(run_dir, "run_summary.json"), {
            "run_dir": run_dir,
            "datasets_requested": datasets,
            "datasets_completed": len(merged["meta"]),
            "n_subject_condition_rows": len(merged["subject"]),
            "n_exclusions": len(merged["exclusions"]),
            "noise": config.noise_summary(),
            "table_validation": validation,
        })
        print(f"\nDONE | datasets={len(merged['meta'])} | "
              f"subject rows={len(merged['subject'])} | "
              f"table validation: {validation['passed']}/{validation['checks']} "
              f"passed", flush=True)
        if not validation["all_passed"]:
            print("WARNING: table validation reported failures!", flush=True)
    finally:
        stop_logging(fh, stdout, stderr)


if __name__ == "__main__":
    main()
