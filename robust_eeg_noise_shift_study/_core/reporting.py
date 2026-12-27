"""CSV/JSON reporting helpers for the noise-distribution-shift study."""
import csv
import json
import os

import numpy as np


def write_csv(path, rows, fieldnames=None):
    """Write a list of dicts to CSV with a stable header."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        if fieldnames:
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return path
    keys = fieldnames or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (r.get(k) if isinstance(r.get(k), (str, int, float, bool))
                            or r.get(k) is None else str(r.get(k)))
                        for k in keys})
    return path


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def subject_metrics(y_true, y_pred, dataset, subject, condition,
                    fidelity=None, cv_mean=None):
    from features import classification_metrics
    m = classification_metrics(y_true, y_pred)
    row = {
        "dataset": dataset, "subject": subject, "condition": condition,
        "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
        "precision": m["precision"], "recall": m["recall"],
        "f1_macro": m["f1_macro"], "cohen_kappa": m["cohen_kappa"],
        "n_test": m["n_test"], "cv_mean": cv_mean,
        "cv_scope": "dataset_pooled_train_cv",
        "single_class_test": bool(m.get("single_class_test", False)),
    }
    if fidelity:
        row.update(fidelity)
    return row, m["confusion_matrix"]


def aggregate_dataset_level(subject_rows):
    """Aggregate subject-level values to mean +/- std per dataset x condition."""
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in subject_rows:
        grouped[(r["dataset"], r["condition"])].append(r)
    out = []
    num_cols = ["accuracy", "balanced_accuracy", "precision", "recall",
                "f1_macro", "cohen_kappa", "cv_mean", "pearson_r", "rmse",
                "nrmse", "psd_log_diff", "psd_correlation",
                "band_power_delta_mu", "band_power_delta_beta"]
    for (dataset, cond), rs in sorted(grouped.items()):
        row = {"dataset": dataset, "condition": cond, "n_subjects": len(rs)}
        for c in num_cols:
            vals = [float(r[c]) for r in rs
                    if r.get(c) is not None and np.isfinite(float(r[c]))]
            if vals:
                row[f"{c}_mean"] = float(np.mean(vals))
                row[f"{c}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(row)
    return out
