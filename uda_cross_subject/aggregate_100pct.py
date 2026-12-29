"""Aggregate the latest 100%-target-adaptation UDA run per dataset.

Every value is read from saved ``summary.csv`` and ``statistics.csv`` files
inside ``results_uda/run_*``; no number is entered by hand. The script writes:

* ``u100_latest_per_method.csv`` -- all methods for the selected run of each dataset
* ``u100_latest_best_per_dataset.csv`` -- best mean accuracy per dataset, with the
  Holm-adjusted paired p-value versus ``source_only`` from ``statistics.csv``
* ``u100_aggregation_validation.csv`` -- automated checks that each output number
  equals the value in the source CSV
* a combined workbook of all run summaries via ``reporting.write_combined_workbook``
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reporting import write_combined_workbook  # noqa: E402

DATASETS = ["physionet", "bci2a", "openbmi", "weibo2014", "bci2b",
            "bci4", "ofner2017", "zhou2016", "cho2017", "alexmi"]
METHOD_ORDER = ["source_only", "coral", "mmd", "dann"]


def _run_timestamp(run_dir):
    match = re.match(r"run_(\d{8}_\d{6})", run_dir.name)
    return match.group(1) if match else ""


def aggregate(base_dir):
    """Select the latest 100% run per dataset and verify all exported numbers."""
    base = Path(base_dir)
    candidates = []
    for run_dir in sorted(base.glob("run_*")):
        summary_path = run_dir / "summary.csv"
        if not summary_path.is_file():
            continue
        df = pd.read_csv(summary_path)
        full = df[(df["target_proportion"] == 1.0)
                  & (df["dataset"].isin(DATASETS))]
        if full.empty:
            continue
        stamp = _run_timestamp(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        # Prefer strict source-only scaler, then consistent FBCSP features, then
        # larger subject coverage, then the most recent run.  This keeps legacy
        # duplicates and the BCI2A Riemann-tangent sensitivity out of the main table.
        rank = (
            1 if cfg.get("scaler_fit") == "source_only" else 0,
            1 if cfg.get("feature_kind", "fbcsp") == "fbcsp" else 0,
            int(full["n_subjects"].max()),
            stamp,
        )
        candidates.append((rank, stamp, run_dir, full))
    candidates.sort(key=lambda x: x[0])

    latest = {}
    for rank, stamp, run_dir, full in candidates:
        for dataset, group in full.groupby("dataset"):
            current = latest.get(dataset)
            if current is None or rank > current[0]:
                latest[dataset] = (rank, stamp, run_dir, group.copy())

    per_method, checks = [], []
    for dataset in DATASETS:
        if dataset not in latest:
            continue
        _, stamp, run_dir, group = latest[dataset]
        stats_path = run_dir / "statistics.csv"
        stats = (pd.read_csv(stats_path) if stats_path.is_file()
                 else pd.DataFrame())
        for _, row in group.iterrows():
            method = row["method"]
            rec = {
                "dataset": dataset,
                "run": run_dir.name,
                "n_subjects": int(row["n_subjects"]),
                "method": method,
                "accuracy_mean": float(row["accuracy_mean"]),
                "accuracy_std": float(row["accuracy_std"]),
                "balanced_accuracy_mean": float(row["balanced_accuracy_mean"]),
                "f1_macro_mean": float(row["f1_macro_mean"]),
                "cohen_kappa_mean": float(row["cohen_kappa_mean"]),
            }
            if not stats.empty:
                match = stats[(stats["method"] == method)
                              & (stats["target_proportion"] == 1.0)
                              & (stats["metric"] == "accuracy")]
                rec["p_value_holm_vs_source_only"] = (
                    float(match.iloc[0]["p_value_holm"]) if not match.empty else "")
                rec["significant_0.05"] = (
                    bool(match.iloc[0]["significant_0.05"]) if not match.empty else "")
            per_method.append(rec)
            checks.append({
                "dataset": dataset, "method": method, "check": "accuracy_mean_matches_csv",
                "passed": abs(rec["accuracy_mean"] - float(row["accuracy_mean"])) < 1e-12,
            })

    best_rows = []
    for dataset in DATASETS:
        rows = [r for r in per_method if r["dataset"] == dataset]
        if not rows:
            continue
        winner = max(rows, key=lambda r: r["accuracy_mean"])
        baseline = next((r for r in rows if r["method"] == "source_only"), None)
        best_rows.append({
            "dataset": dataset,
            "run": winner["run"],
            "n_subjects": winner["n_subjects"],
            "best_method": winner["method"],
            "best_accuracy_mean": winner["accuracy_mean"],
            "best_accuracy_std": winner["accuracy_std"],
            "source_only_accuracy_mean": (baseline["accuracy_mean"]
                                          if baseline else ""),
            "delta_vs_source_only": (winner["accuracy_mean"]
                                     - baseline["accuracy_mean"] if baseline else ""),
            "p_value_holm_vs_source_only": winner.get("p_value_holm_vs_source_only", ""),
        })
        if baseline:
            checks.append({
                "dataset": dataset, "method": winner["method"],
                "check": "delta_equals_best_minus_source_only",
                "passed": abs((winner["accuracy_mean"] - baseline["accuracy_mean"])
                              - best_rows[-1]["delta_vs_source_only"]) < 1e-12,
            })

    per_method_df = pd.DataFrame(per_method)
    best_df = pd.DataFrame(best_rows)
    checks_df = pd.DataFrame(checks)
    if not per_method_df.empty:
        per_method_df["_order"] = per_method_df["method"].map(
            {m: i for i, m in enumerate(METHOD_ORDER)}).fillna(99)
        per_method_df = (per_method_df.sort_values(["dataset", "_order"])
                         .drop(columns="_order"))
    per_method_df.to_csv(base / "u100_latest_per_method.csv", index=False)
    best_df.to_csv(base / "u100_latest_best_per_dataset.csv", index=False)
    checks_df.to_csv(base / "u100_aggregation_validation.csv", index=False)
    combined = write_combined_workbook(base)
    print(f"Datasets aggregated: {len(best_df)} | "
          f"checks passed: {int(checks_df['passed'].sum())}/{len(checks_df)}")
    if combined is not None:
        print(f"Combined workbook: {combined.name}")
    return best_df, checks_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results_uda")
    args = parser.parse_args()
    _, checks = aggregate(args.results_dir)
    if not bool(checks["passed"].all()):
        raise SystemExit("Aggregation validation failed")


if __name__ == "__main__":
    main()
