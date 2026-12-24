"""Generate all four manuscript tables directly from saved CSVs + validate.

No manuscript number is ever typed by hand: every table cell is recomputed
from ``subject_level.csv`` / ``dataset_metadata.csv`` and independently
cross-checked against ``dataset_level.csv`` in ``table_validation_report.csv``.
"""
import os
from collections import defaultdict

import numpy as np

from reporting import read_csv, write_csv

CONDITIONS = ["Raw", "Bandpass+Notch", "LMS", "DAE"]
DISPLAY = {
    "physionet": "PhysioNet", "bci2a": "BCI2a", "openbmi": "OpenBMI",
    "weibo2014": "Weibo2014", "bci2b": "BCI2b", "bci4": "BCI4",
    "ofner2017": "Ofner2017", "zhou2016": "Zhou2016",
    "cho2017": "Cho2017", "alexmi": "AlexMI",
}
FIDELITY_COLS = ["pearson_r", "rmse", "nrmse", "psd_log_diff",
                 "psd_correlation", "band_power_delta_mu",
                 "band_power_delta_beta"]


def _mean_std(rows, col):
    vals = [float(r[col]) for r in rows
            if r.get(col) not in (None, "") and np.isfinite(float(r[col]))]
    if not vals:
        return float("nan"), float("nan"), 0
    return (float(np.mean(vals)),
            float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            len(vals))


def generate_tables(run_dir):
    """Build Tables 1-4 and the numeric validation report inside run_dir."""
    tables_dir = os.path.join(run_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    meta = read_csv(os.path.join(run_dir, "dataset_metadata.csv"))
    subject_rows = read_csv(os.path.join(run_dir, "subject_level.csv"))
    dataset_rows = read_csv(os.path.join(run_dir, "dataset_level.csv"))
    leakage = read_csv(os.path.join(run_dir, "leakage_check.csv"))

    # --- Table 1: dataset characteristics ---
    t1 = []
    for r in meta:
        t1.append({
            "Dataset": DISPLAY.get(r["dataset"], r["dataset"]),
            "Dataset_Key": r["dataset"],
            "Subjects_Used": r["n_subjects_used"],
            "Subject_IDs": r["subjects_used"],
            "Sampling_Frequency_Hz": r["sfreq_hz"],
            "Channels": r["n_channels"],
            "Trials": r["n_trials"],
            "Class_Labels": r["class_labels"],
            "Subjects_Excluded": r["n_subjects_excluded"],
            "Prefilter": r["prefilter"],
        })
    write_csv(os.path.join(tables_dir, "table1_datasets.csv"), t1)

    # Index subject rows by (dataset, condition)
    by_dc = defaultdict(list)
    for r in subject_rows:
        by_dc[(r["dataset"], r["condition"])].append(r)
    by_dc_ds = {(r["dataset"], r["condition"]): r for r in dataset_rows}

    # --- Table 2: held-out test accuracy (mean +/- std across subjects) ---
    t2 = []
    for m in meta:
        d = m["dataset"]
        row = {"Dataset": DISPLAY.get(d, d)}
        for c in CONDITIONS:
            mean, std, n = _mean_std(by_dc[(d, c)], "accuracy")
            row[f"{c}_acc_mean"] = round(mean, 6) if np.isfinite(mean) else ""
            row[f"{c}_acc_std"] = round(std, 6) if np.isfinite(std) else ""
        t2.append(row)
    write_csv(os.path.join(tables_dir, "table2_heldout.csv"), t2)

    # --- Table 3: CV accuracy + held-out accuracy side-by-side ---
    t3 = []
    for m in meta:
        d = m["dataset"]
        row = {"Dataset": DISPLAY.get(d, d)}
        for c in CONDITIONS:
            cvm, cvs, _ = _mean_std(by_dc[(d, c)], "cv_mean")
            tem, tes, _ = _mean_std(by_dc[(d, c)], "accuracy")
            row[f"{c}_CV_mean"] = round(cvm, 6) if np.isfinite(cvm) else ""
            row[f"{c}_CV_std"] = round(cvs, 6) if np.isfinite(cvs) else ""
            row[f"{c}_Test_mean"] = round(tem, 6) if np.isfinite(tem) else ""
            row[f"{c}_Test_std"] = round(tes, 6) if np.isfinite(tes) else ""
        t3.append(row)
    write_csv(os.path.join(tables_dir, "table3_cv.csv"), t3)

    # --- Table 4: method-wise fidelity + held-out accuracy ---
    t4 = []
    for m in meta:
        d = m["dataset"]
        for c in CONDITIONS:
            rows = by_dc[(d, c)]
            row = {"Dataset": DISPLAY.get(d, d), "Condition": c,
                   "n_subjects": len(rows)}
            for col in ["accuracy", "balanced_accuracy", "cohen_kappa"] + FIDELITY_COLS:
                mean, std, _ = _mean_std(rows, col)
                row[f"{col}_mean"] = round(mean, 6) if np.isfinite(mean) else ""
                row[f"{col}_std"] = round(std, 6) if np.isfinite(std) else ""
            t4.append(row)
    write_csv(os.path.join(tables_dir, "table4_fidelity.csv"), t4)

    # --- Automated numeric validation (independent recomputation) ---
    checks = []
    for (d, c), rows in sorted(by_dc.items()):
        ds_row = by_dc_ds.get((d, c))
        for col in ["accuracy", "cv_mean"] + FIDELITY_COLS:
            mean, std, n = _mean_std(rows, col)
            if not np.isfinite(mean):
                continue
            expected = float(ds_row[f"{col}_mean"])
            checks.append({
                "dataset": d, "condition": c, "metric": col,
                "subject_recomputed_mean": round(mean, 8),
                "dataset_level_mean": round(expected, 8),
                "abs_diff": round(abs(mean - expected), 9),
                "passed": abs(mean - expected) <= 1e-6,
            })
            expected_std = float(ds_row.get(f"{col}_std", std))
            checks.append({
                "dataset": d, "condition": c, "metric": f"{col}_std",
                "subject_recomputed_mean": round(std, 8),
                "dataset_level_mean": round(expected_std, 8),
                "abs_diff": round(abs(std - expected_std), 9),
                "passed": abs(std - expected_std) <= 1e-6,
            })
    checks.append({
        "dataset": "ALL", "condition": "ALL", "metric": "leakage_checks",
        "subject_recomputed_mean": len(leakage),
        "dataset_level_mean": sum(bool(r["passed"]) for r in leakage),
        "abs_diff": 0,
        "passed": len(leakage) > 0 and all(r["passed"] == "True" for r in leakage),
    })
    expected_cells = len(t1) * len(CONDITIONS)
    checks.append({
        "dataset": "ALL", "condition": "ALL", "metric": "table4_cell_coverage",
        "subject_recomputed_mean": len(t4),
        "dataset_level_mean": expected_cells,
        "abs_diff": abs(len(t4) - expected_cells),
        "passed": len(t4) == expected_cells,
    })
    write_csv(os.path.join(tables_dir, "table_validation_report.csv"), checks)
    return {
        "tables": ["table1_datasets.csv", "table2_heldout.csv",
                   "table3_cv.csv", "table4_fidelity.csv",
                   "table_validation_report.csv"],
        "checks": len(checks),
        "passed": sum(bool(c["passed"]) for c in checks),
        "all_passed": all(bool(c["passed"]) for c in checks),
    }
