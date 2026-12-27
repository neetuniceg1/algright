"""Run the expanded, leakage-safe signal-fidelity study.

Usage:
    py signal_fidelity_study/run_expanded.py --smoke
    py signal_fidelity_study/run_expanded.py --datasets physionet bci2a ...
    py signal_fidelity_study/run_expanded.py --all-paper-datasets

Every number written to ``tables/`` is recomputed from saved subject-level
CSVs. All new work stays inside ``signal_fidelity_study/``; root pipeline code
is untouched so historical ``results/`` runs remain reproducible.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
mne.set_log_level("ERROR")
warnings.filterwarnings("ignore", category=FutureWarning)

from dataset import PAPER_DATASETS, eligible_subjects, fetch_subjects
from features import evaluate_stage
from fidelity import compute_fidelity
from metadata import dataset_metadata_row, save_run_metadata, start_logging, stop_logging
from processing import build_conditions
from protocol import make_splits
from reporting import aggregate_dataset_level, subject_metrics, write_csv, write_json
from rq_analysis import correlate_fidelity_accuracy, discordant_cases
from paired_stats import compare_all_conditions
from study_config import StudyConfig, set_global_seeds
from table_generator import generate_tables

CONDITIONS = ["Raw", "Bandpass+Notch", "LMS", "DAE"]


def _make_run_dir(out_root, label="run"):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_root, f"{stamp}_{label}")
    os.makedirs(path, exist_ok=True)
    return path


def _synthetic_dataset(config):
    """Small synthetic clean+line-noise dataset for end-to-end smoke testing."""
    rng = np.random.RandomState(config.seed)
    n_subj, n_trials_subj, n_ch, n_s = 3, 16, 8, int(0.5 * 250)
    sfreq = 250.0
    clean, noise, y, subjects = [], [], [], []
    for s in range(1, n_subj + 1):
        for t in range(n_trials_subj):
            cls = t % 2
            sig = rng.randn(n_ch, n_s) * 10.0
            # Class-dependent mu rhythm power (8-12 Hz)
            tt = np.arange(n_s) / sfreq
            mu = (2.0 if cls == 0 else 0.5) * np.sin(2 * np.pi * 10 * tt)
            sig[:, :] += mu[None, :] * (1.0 + 0.2 * rng.randn(n_ch, 1))
            # Add 60 Hz line noise + broadband noise
            line = 5.0 * np.sin(2 * np.pi * 60 * tt + 0.3 * s)
            noisy = sig + line[None, :] + rng.randn(n_ch, n_s) * 2.0
            clean.append(sig)
            noise.append(noisy)
            y.append(cls)
            subjects.append(s)
    return (np.asarray(noise), np.asarray(y),
            {"dataset_name": "synthetic", "sfreq": sfreq,
             "n_channels": n_ch, "class_labels": ["left_hand", "right_hand"],
             "n_trials": len(y), "prefilter": False,
             "subjects": np.asarray(subjects), "channel_names": [f"C{i}" for i in range(n_ch)]},
            [])


def run_one_dataset(dataset_name, config, out_root, subjects=None):
    """Run all conditions on one dataset; return aggregated rows for pooling."""
    ds_dir = os.path.join(out_root, dataset_name)
    os.makedirs(ds_dir, exist_ok=True)
    cfg = StudyConfig(**vars(config))
    set_global_seeds(cfg.seed)

    if dataset_name == "synthetic":
        X, y, meta, exclusions = _synthetic_dataset(cfg)
    else:
        if subjects is None:
            subjects = eligible_subjects(dataset_name)
        X, y, meta, exclusions = fetch_subjects(
            dataset_name, subjects=subjects, tmin=cfg.tmin, tmax=cfg.tmax,
            n_classes=cfg.n_classes, prefilter=False)
    cfg.sfreq = float(meta["sfreq"])
    if cfg.notch_freq >= cfg.sfreq / 2.0:
        exclusions.append({"dataset": dataset_name, "subject": "ALL",
                           "reason": f"notch_above_nyquist_{cfg.notch_freq}"})
        return None

    splits, protocol_info, _, _ = make_splits(
        X, y, meta["subjects"], dataset_name, cfg, ds_dir)
    write_json(os.path.join(ds_dir, "protocol.json"), protocol_info)
    print(f"  [{dataset_name}] building conditions...", flush=True)
    conditions, diagnostics = build_conditions(X, y, cfg, splits, ds_dir)
    print(f"  [{dataset_name}] conditions ready; evaluating classification...",
          flush=True)

    y_train, y_test = y[splits["train"]], y[splits["test"]]
    test_subjects = meta["subjects"][splits["test"]]
    ref_test = conditions["Bandpass+Notch"]["test"]
    pred_map = defaultdict(dict)
    confusions = {}
    subject_rows, feature_cfg_rows, fidelity_rows = [], [], []

    for cond in CONDITIONS:
        print(f"    [{dataset_name}] {cond}: evaluating...", flush=True)
        tr, te = conditions[cond]["train"], conditions[cond]["test"]
        metrics, feat_cfg, _ = evaluate_stage(tr, y_train, te, y_test, cfg)
        print(f"    [{dataset_name}] {cond}: acc={metrics['accuracy']:.4f}, "
              f"cv={metrics['cv_mean']:.4f}", flush=True)
        feat_cfg.update({"dataset": dataset_name, "condition": cond,
                         "n_train_trials": len(y_train), "n_test_trials": len(y_test),
                         "cv_mean": metrics["cv_mean"], "cv_std": metrics["cv_std"],
                         "test_accuracy": metrics["accuracy"]})
        feature_cfg_rows.append(feat_cfg)
        confusions[cond] = metrics["confusion_matrix"]

        for i, trial in enumerate(splits["test"]):
            pred_map[cond][int(trial)] = int(metrics["y_pred"][i])

        pooled_fid = compute_fidelity(
            ref_test, te, cfg.sfreq, bands=cfg.fidelity_bands,
            clean=conditions["Raw"]["test"] if dataset_name == "synthetic" else None)
        pooled_fid["dataset"] = dataset_name
        pooled_fid["condition"] = cond
        fidelity_rows.append(pooled_fid)

        # Per-subject test metrics and per-subject fidelity
        for subj in sorted(set(int(s) for s in test_subjects)):
            mask = test_subjects == subj
            if mask.sum() < 1:
                continue
            sub_fid = compute_fidelity(
                ref_test[mask], te[mask], cfg.sfreq, bands=cfg.fidelity_bands,
                clean=conditions["Raw"]["test"][mask] if dataset_name == "synthetic" else None)
            row, _ = subject_metrics(
                y_test[mask], metrics["y_pred"][mask], dataset_name, subj, cond,
                fidelity=sub_fid, cv_mean=metrics["cv_mean"])
            row["single_class_test"] = int(len(np.unique(y_test[mask])) < 2)
            subject_rows.append(row)

    prediction_rows = []
    for cond in CONDITIONS:
        for trial, pred in sorted(pred_map[cond].items()):
            prediction_rows.append({
                "dataset": dataset_name, "condition": cond, "trial_index": trial,
                "subject": int(meta["subjects"][trial]),
                "y_true": int(y[trial]), "y_pred": pred,
            })
    np.savez(os.path.join(ds_dir, "confusion_matrices.npz"), **confusions)
    write_csv(os.path.join(ds_dir, "predictions.csv"), prediction_rows)
    write_csv(os.path.join(ds_dir, "feature_classifier_config.csv"), feature_cfg_rows)
    write_csv(os.path.join(ds_dir, "fidelity_by_method.csv"), fidelity_rows)
    write_csv(os.path.join(ds_dir, "subject_level.csv"), subject_rows)
    write_csv(os.path.join(ds_dir, "dataset_level.csv"),
              aggregate_dataset_level(subject_rows))
    write_csv(os.path.join(ds_dir, "exclusions.csv"), exclusions)
    meta_row = dataset_metadata_row(dataset_name, meta, protocol_info, exclusions)
    write_csv(os.path.join(ds_dir, "dataset_metadata.csv"), [meta_row])
    write_json(os.path.join(ds_dir, "lms_convergence_summary.json"),
               diagnostics.get("lms"))
    print(f"  [{dataset_name}] done: {len(subject_rows)} subject-condition rows, "
          f"{len(exclusions)} exclusions", flush=True)
    from reporting import read_csv
    leakage_rows = read_csv(os.path.join(ds_dir, "leakage_check.csv"))
    return {"meta": [meta_row], "subject": subject_rows, "predictions": prediction_rows,
            "feature_cfg": feature_cfg_rows, "fidelity": fidelity_rows,
            "exclusions": exclusions, "leakage": leakage_rows}


def _make_figure(dataset_level, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = [r for r in dataset_level if r.get("accuracy_mean") not in (None, "")
                and r.get("pearson_r_mean") not in (None, "")]
        if not rows:
            return None
        fig, ax = plt.subplots(figsize=(7, 5))
        for cond in CONDITIONS:
            sub = [r for r in rows if r["condition"] == cond]
            if sub:
                ax.scatter([float(r["pearson_r_mean"]) for r in sub],
                           [float(r["accuracy_mean"]) for r in sub],
                           label=cond, s=55)
        ax.set_xlabel("Pearson signal fidelity vs Bandpass+Notch reference")
        ax.set_ylabel("Held-out classification accuracy")
        ax.set_title("Signal Fidelity vs Classification Accuracy (dataset means)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig_dir = os.path.join(out_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        path = os.path.join(fig_dir, "fig_accuracy_vs_fidelity.png")
        fig.savefig(path, dpi=140)
        plt.close(fig)
        return path
    except Exception as exc:
        print(f"  [Figure] skipped: {exc}", flush=True)
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--all-paper-datasets", action="store_true")
    p.add_argument("--subjects", nargs="*", type=int, default=None,
                   help="override subject IDs (applied to each dataset)")
    p.add_argument("--max-subjects", type=int, default=None)
    p.add_argument("--protocol", choices=["within_subject", "cross_subject"],
                   default="within_subject")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dae-epochs", type=int, default=30)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--smoke", action="store_true",
                   help="synthetic end-to-end smoke test")
    args = p.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_root = args.output_dir or os.path.join(base_dir, "runs")
    run_dir = _make_run_dir(out_root, "smoke" if args.smoke else "expanded")

    stdout, stderr = sys.stdout, sys.stderr
    fh = start_logging(run_dir)
    config = StudyConfig(seed=args.seed, protocol=args.protocol,
                         dae_epochs=args.dae_epochs, cv_folds=args.cv_folds)
    set_global_seeds(config.seed)
    print(f"Study run: {run_dir}", flush=True)
    print(f"Config: {vars(config)}", flush=True)

    if args.smoke:
        datasets = ["synthetic"]
        subjects = None
    else:
        datasets = PAPER_DATASETS if args.all_paper_datasets else (
            args.datasets or PAPER_DATASETS)
        subjects = args.subjects

    merged = {"meta": [], "subject": [], "predictions": [],
              "feature_cfg": [], "fidelity": [], "exclusions": [], "leakage": []}
    try:
        for d in datasets:
            print(f"\n=== {d} ===", flush=True)
            sub_list = subjects
            if sub_list is None and args.max_subjects:
                sub_list = eligible_subjects(d)[:args.max_subjects]
            try:
                res = run_one_dataset(d, config, run_dir, subjects=sub_list)
                if res:
                    for k in merged:
                        merged[k].extend(res[k])
            except Exception as exc:
                msg = f"{type(exc).__name__}: {str(exc)[:300]}"
                merged["exclusions"].append({"dataset": d, "subject": "ALL",
                                             "reason": msg})
                print(f"  [{d}] FAILED: {msg}\n{traceback.format_exc()}", flush=True)

        subject_rows = merged["subject"]
        dataset_rows = aggregate_dataset_level(subject_rows)
        write_csv(os.path.join(run_dir, "subject_level.csv"), subject_rows)
        write_csv(os.path.join(run_dir, "dataset_level.csv"), dataset_rows)
        write_csv(os.path.join(run_dir, "predictions.csv"), merged["predictions"])
        write_csv(os.path.join(run_dir, "feature_classifier_config.csv"),
                  merged["feature_cfg"])
        write_csv(os.path.join(run_dir, "fidelity_by_method.csv"), merged["fidelity"])
        write_csv(os.path.join(run_dir, "leakage_check.csv"), merged["leakage"])
        save_run_metadata(run_dir, config, merged["meta"], merged["exclusions"])

        stat_rows = []
        for col in ["accuracy", "pearson_r", "nrmse", "psd_log_diff"]:
            stat_rows.extend(compare_all_conditions(subject_rows, col, seed=config.seed))
        write_csv(os.path.join(run_dir, "paired_statistics.csv"), stat_rows)
        write_csv(os.path.join(run_dir, "confidence_intervals.csv"),
                  [{"dataset": r["dataset"], "metric": r["metric"],
                    "condition_a": r["condition_a"], "condition_b": r["condition_b"],
                    "mean_diff": r["mean_diff"], "ci_low": r["ci_low"],
                    "ci_high": r["ci_high"]} for r in stat_rows])
        write_csv(os.path.join(run_dir, "effect_sizes.csv"),
                  [{"dataset": r["dataset"], "metric": r["metric"],
                    "condition_a": r["condition_a"], "condition_b": r["condition_b"],
                    "cohens_dz": r["cohens_dz"], "cliffs_delta": r["cliffs_delta"],
                    "test": r["test"], "p_value": r["p_value"],
                    "p_value_holm": r["p_value_holm"]} for r in stat_rows])

        corr_rows = correlate_fidelity_accuracy(subject_rows, level="subject",
                                                seed=config.seed)
        corr_rows += correlate_fidelity_accuracy(dataset_rows, level="dataset",
                                                 seed=config.seed)
        write_csv(os.path.join(run_dir, "fidelity_accuracy_correlation.csv"), corr_rows)
        write_csv(os.path.join(run_dir, "discordant_cases.csv"),
                  discordant_cases(subject_rows))

        validation = generate_tables(run_dir)
        fig = _make_figure(dataset_rows, run_dir)
        write_json(os.path.join(run_dir, "study_summary.json"), {
            "run_dir": run_dir,
            "datasets_requested": datasets,
            "datasets_completed": len(merged["meta"]),
            "n_subject_condition_rows": len(subject_rows),
            "n_exclusions": len(merged["exclusions"]),
            "figure": fig,
            "table_validation": validation,
        })
        print(f"\nDONE | datasets={len(merged['meta'])} | "
              f"subject rows={len(subject_rows)} | "
              f"table validation: {validation['passed']}/{validation['checks']} "
              f"passed", flush=True)
        if not validation["all_passed"]:
            print("WARNING: table validation reported failures!", flush=True)
    finally:
        stop_logging(fh, stdout, stderr)


if __name__ == "__main__":
    main()
