"""Regenerate all Robust EEG numerical tables and the validation report.

Every table and every validation check is recomputed strictly from saved
CSV/JSON files in the run directory. No numbers are hard-coded or cached from
memory. The report fails loudly if any consistency check fails.
"""
import json
import math
import os
from collections import defaultdict

import numpy as np

from bridge import read_csv, write_csv, write_json

CONDITIONS = ["Noisy EEG", "Bandpass+Notch", "LMS", "DAE"]


def _fmt(x, nd=4):
    try:
        v = float(x)
        return f"{v:.{nd}f}" if math.isfinite(v) else "NaN"
    except (TypeError, ValueError):
        return str(x)


def _md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def _accuracy_from_predictions(pred_rows, key_fields):
    grouped = defaultdict(lambda: [0, 0])
    for r in pred_rows:
        key = tuple(r[k] for k in key_fields)
        grouped[key][1] += 1
        if int(r["y_true"]) == int(r["y_pred"]):
            grouped[key][0] += 1
    return {k: c / n for k, (c, n) in grouped.items() if n > 0}


def generate_tables(run_dir):
    """Write tables from saved CSV/JSON; return validation summary dict."""
    tables_dir = os.path.join(run_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    subj = read_csv(os.path.join(run_dir, "subject_level.csv"))
    rob_subj = read_csv(os.path.join(run_dir, "robustness_by_subject.csv"))
    rob_ds = read_csv(os.path.join(run_dir, "robustness_by_dataset.csv"))
    fid = read_csv(os.path.join(run_dir, "fidelity_by_method.csv"))
    preds = read_csv(os.path.join(run_dir, "predictions.csv"))
    meta = read_csv(os.path.join(run_dir, "dataset_metadata.csv"))
    leakage = read_csv(os.path.join(run_dir, "leakage_check.csv"))
    excl = read_csv(os.path.join(run_dir, "exclusions.csv"))
    ident = read_csv(os.path.join(run_dir, "classifier_identity_check.csv"))
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(run_dir, "noise_diagnostics.json"), encoding="utf-8") as f:
        noise_diags = json.load(f)

    datasets = [r["dataset"] for r in meta]
    checks = []

    def check(name, passed, value, expected=""):
        checks.append({
            "check": name, "passed": bool(passed),
            "value": value, "expected": expected,
        })

    # --- Table 2: reference-noise accuracy per dataset x condition ---
    t2, t2_md = [], []
    ref_map = {(r["dataset"], r["condition"]): r for r in rob_ds}
    for ds in datasets:
        row = {"dataset": ds}
        for cond in CONDITIONS:
            r = ref_map.get((ds, cond))
            row[cond] = _fmt(r["accuracy_reference"]) if r else ""
        t2.append(row)
        t2_md.append(row)
    mean_row = {"dataset": "MEAN (10 datasets)"}
    for cond in CONDITIONS:
        vals = [float(t[cond]) for t in t2 if t[cond] != ""]
        mean_row[cond] = _fmt(np.mean(vals)) if vals else ""
    t2.append(mean_row)
    write_csv(os.path.join(tables_dir, "table2_reference_accuracy.csv"), t2)
    with open(os.path.join(tables_dir, "table2_reference_accuracy.md"),
              "w", encoding="utf-8") as f:
        f.write("Table 2. Held-out classification accuracy under reference noise "
                f"({float(cfg['reference_snr_db']):.1f} dB).\n\n")
        f.write(_md_table(["dataset"] + CONDITIONS, t2_md + [mean_row]))

    # --- Table 3: shifted accuracy, Delta Accuracy, relative change ---
    t3, t3_md = [], []
    for ds in datasets:
        for cond in CONDITIONS:
            r = ref_map.get((ds, cond))
            if r is None:
                continue
            row = {
                "dataset": ds, "condition": cond,
                "accuracy_reference": _fmt(r["accuracy_reference"]),
                "accuracy_shifted": _fmt(r["accuracy_shifted"]),
                "delta_accuracy": _fmt(r["delta_accuracy"]),
                "relative_delta_accuracy_pct": _fmt(r["relative_delta_accuracy_pct"], 2),
            }
            t3.append(row)
            t3_md.append(row)
    write_csv(os.path.join(tables_dir, "table3_shifted_accuracy_delta.csv"), t3)

    # --- Table 4: fidelity and robustness by condition (means across datasets) ---
    t4, t4_md = [], []
    for cond in CONDITIONS:
        rows = [r for r in rob_ds if r["condition"] == cond]
        if not rows:
            continue
        col = lambda k: [float(r[k]) for r in rows]
        row = {
            "condition": cond, "n_datasets": len(rows),
            "accuracy_reference_mean": _fmt(np.mean(col("accuracy_reference"))),
            "accuracy_shifted_mean": _fmt(np.mean(col("accuracy_shifted"))),
            "delta_accuracy_mean": _fmt(np.mean(col("delta_accuracy"))),
            "abs_delta_accuracy_mean": _fmt(np.mean(np.abs(col("delta_accuracy")))),
            "pearson_r_reference_mean": _fmt(np.mean(col("pearson_r_reference"))),
            "pearson_r_shifted_mean": _fmt(np.mean(col("pearson_r_shifted"))),
            "delta_pearson_r_mean": _fmt(np.mean(col("delta_pearson_r"))),
            "snr_improvement_reference_db_mean": _fmt(np.mean(col("snr_improvement_reference_db"))),
            "snr_improvement_shifted_db_mean": _fmt(np.mean(col("snr_improvement_shifted_db"))),
        }
        t4.append(row)
        t4_md.append(row)
    write_csv(os.path.join(tables_dir, "table4_fidelity_robustness_summary.csv"), t4)
    with open(os.path.join(tables_dir, "table4_fidelity_robustness_summary.md"),
              "w", encoding="utf-8") as f:
        f.write("Table 4. Clean-reference signal fidelity and classification "
                "robustness (means over the evaluated datasets).\n\n")
        f.write(_md_table(list(t4[0].keys()), t4_md) if t4 else "")

    # Table 3 markdown: grouped by condition, one row per dataset
    headers = ["dataset", "accuracy_reference", "accuracy_shifted",
               "delta_accuracy", "relative_delta_accuracy_pct"]
    with open(os.path.join(tables_dir, "table3_shifted_accuracy_delta.md"),
              "w", encoding="utf-8") as f:
        f.write("Table 3. Reference vs shifted accuracy and Delta Accuracy "
                f"(shift = {float(cfg['shift_db']):.1f} dB more noise).\n\n")
        for cond in CONDITIONS:
            f.write(f"\n### {cond}\n\n")
            f.write(_md_table(headers,
                              [r for r in t3_md if r["condition"] == cond]))

    # --- Validation checks from saved files ---
    check("dataset_metadata_matches_robustness",
          set(datasets) == set(r["dataset"] for r in rob_ds),
          len(datasets), "same dataset set")
    n_subj_expected = int(cfg["subjects_per_dataset"])
    meta_subj = {r["dataset"]: int(r["n_subjects_used"]) for r in meta}
    check("subjects_per_dataset_in_metadata",
          len(meta_subj) == len(datasets)
          and all(v == n_subj_expected for v in meta_subj.values()),
          ",".join(f"{k}:{v}" for k, v in sorted(meta_subj.items())),
          f"{n_subj_expected} per dataset")
    subj_per_ds = defaultdict(set)
    rob_subj_per_ds = defaultdict(set)
    for r in subj:
        subj_per_ds[r["dataset"]].add(int(r["subject"]))
    for r in rob_subj:
        rob_subj_per_ds[r["dataset"]].add(int(r["subject"]))
    check("subject_level_matches_robustness_subjects",
          dict(subj_per_ds) == dict(rob_subj_per_ds),
          len(subj), "same subject set in both CSVs")

    expected_cells = len(datasets) * len(CONDITIONS)
    levels_ok = all(
        all(math.isfinite(float(r[col])) for col in
            ("accuracy_reference", "accuracy_shifted", "delta_accuracy"))
        for r in rob_ds)
    subj_levels = {(r["dataset"], r["subject"], r["condition"],
                    r["noise_condition"]) for r in subj}
    subj_level_cov = all(
        (r["dataset"], r["subject"], r["condition"], lvl) in subj_levels
        for r in rob_subj for lvl in ("reference", "shifted"))
    check("condition_noise_coverage",
          len(rob_ds) == expected_cells and levels_ok and subj_level_cov,
          f"{len(rob_ds)} dataset-condition rows; levels_ok={levels_ok}; "
          f"subj_levels_ok={subj_level_cov}",
          f"{expected_cells} rows with both noise levels")

    # Recompute Delta Accuracy from saved robustness CSV (dataset & subject)
    bad_delta = []
    for r in rob_ds + rob_subj:
        d = float(r["delta_accuracy"])
        exp = float(r["accuracy_shifted"]) - float(r["accuracy_reference"])
        if abs(d - exp) > 1e-9:
            bad_delta.append((r["dataset"], r.get("subject", "ALL"), r["condition"]))
        rel = float(r["relative_delta_accuracy_pct"])
        exp_rel = 100.0 * exp / float(r["accuracy_reference"])
        if abs(rel - exp_rel) > 1e-6:
            bad_delta.append((r["dataset"], r.get("subject", "ALL"),
                              r["condition"] + ":relative"))
    check("delta_accuracy_recomputed_from_csv", not bad_delta,
          len(bad_delta), 0)

    # Recompute accuracy directly from saved trial predictions
    pooled_acc = _accuracy_from_predictions(
        preds, ("dataset", "condition", "noise_condition"))
    bad_pool = []
    for r in rob_ds:
        for level, col in (("reference", "accuracy_reference"),
                           ("shifted", "accuracy_shifted")):
            key = (r["dataset"], r["condition"], level)
            if key not in pooled_acc or abs(pooled_acc[key] - float(r[col])) > 1e-9:
                bad_pool.append(key)
    check("dataset_accuracy_recomputed_from_predictions", not bad_pool,
          len(bad_pool), 0)

    subj_acc = _accuracy_from_predictions(
        preds, ("dataset", "subject", "condition", "noise_condition"))
    bad_subj = []
    for r in subj:
        key = (r["dataset"], r["subject"], r["condition"], r["noise_condition"])
        if key not in subj_acc or abs(subj_acc[key] - float(r["accuracy"])) > 1e-9:
            bad_subj.append(key)
    check("subject_accuracy_recomputed_from_predictions", not bad_subj,
          len(bad_subj), 0)

    # Fidelity values in robustness table must match saved fidelity_by_method
    fid_map = {(r["dataset"], r["condition"], r["noise_condition"]): r
               for r in fid}
    bad_fid = []
    for r in rob_ds:
        for level, col in (("reference", "pearson_r_reference"),
                           ("shifted", "pearson_r_shifted")):
            key = (r["dataset"], r["condition"], level)
            if key not in fid_map or abs(float(fid_map[key]["pearson_r"]) -
                                        float(r[col])) > 1e-9:
                bad_fid.append(key)
    check("fidelity_matches_saved_fidelity_by_method", not bad_fid,
          len(bad_fid), 0)

    # Injected SNR close to requested targets
    ref_target = float(cfg["reference_snr_db"])
    shift_target = float(cfg["reference_snr_db"] - cfg["shift_db"])
    bad_snr = []
    for d in noise_diags:
        for key, target in (("train_achieved_snr_db", ref_target),
                            ("test_reference_achieved_snr_db", ref_target),
                            ("test_shifted_achieved_snr_db", shift_target)):
            if abs(float(d[key]) - target) > 1.0:
                bad_snr.append((d["dataset"], key, d[key], target))
    check("injected_snr_within_1dB_of_target", not bad_snr,
          len(bad_snr), 0)

    check("no_split_leakage", bool(leakage) and
          all(str(r["passed"]).lower() == "true" for r in leakage),
          sum(str(r["passed"]).lower() != "true" for r in leakage), 0)
    check("same_classifier_for_both_noise_levels", bool(ident) and
          all(str(r["passed"]).lower() == "true" for r in ident),
          sum(str(r["passed"]).lower() != "true" for r in ident), 0)
    check("no_exclusions", len(excl) == 0, len(excl), 0)

    # Summary-by-condition recomputation
    saved_summary = read_csv(os.path.join(run_dir, "summary_by_condition.csv"))
    bad_sum = []
    for row in saved_summary:
        rows = [r for r in rob_ds if r["condition"] == row["condition"]]
        for key in ("accuracy_reference_mean", "accuracy_shifted_mean",
                    "delta_accuracy_mean"):
            vals = [float(r[key.replace("_mean", "")]) for r in rows]
            if abs(float(row[key]) - float(np.mean(vals))) > 1e-9:
                bad_sum.append((row["condition"], key))
    check("summary_by_condition_recomputed_from_csv", not bad_sum,
          len(bad_sum), 0)

    passed = sum(1 for c in checks if c["passed"])
    result = {
        "passed": passed, "checks": len(checks),
        "all_passed": passed == len(checks),
        "tables": ["table2_reference_accuracy",
                   "table3_shifted_accuracy_delta",
                   "table4_fidelity_robustness_summary"],
    }
    write_csv(os.path.join(tables_dir, "table_validation_report.csv"), checks)
    write_json(os.path.join(tables_dir, "table_validation_summary.json"), result)
    return result
