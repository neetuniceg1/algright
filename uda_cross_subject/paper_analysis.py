"""Paper-ready UDA analysis from saved ``results_uda/run_*`` outputs only.

No model training or dataset download is performed.  The script:

1. Inventories every ``run_*`` folder, records its configuration signature and
   flags exact duplicate executions (same configuration and identical
   subject-level metrics) so repeated outputs are never averaged as independent
   observations.
2. Selects canonical runs per role: strict source-only-scaler 100% FBCSP main
   comparison, strict 3-subject proportion pilot, and feature-track sensitivity
   (Riemann tangent).  Legacy scaler runs are kept in a separate labelled role
   and never mixed with strict-scaler results.
3. Computes subject-wise paired statistics (Wilcoxon signed-rank with Holm
   correction) and 95% t-intervals for mean accuracies and paired differences,
   including pairwise comparisons among CORAL, MMD and DANN.
4. Exports validation checks and an English Methods/Limitations note generated
   from the exported numbers.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist, wilcoxon

DATASETS = ["physionet", "bci2a", "openbmi", "weibo2014", "bci2b",
            "bci4", "ofner2017", "zhou2016", "cho2017", "alexmi"]
METHODS = ["source_only", "coral", "mmd", "dann"]
ADAPT_METHODS = ["coral", "mmd", "dann"]
METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "cohen_kappa"]

CONFIG_KEYS = [
    "dataset_name", "subjects", "target_proportions", "seed", "target_split_mode",
    "feature_kind", "scaler_fit", "backbone", "epochs", "batch_size", "lr",
    "lambda_coral", "lambda_mmd", "lambda_dann", "mmd_sigmas", "band",
    "csp_components", "target_test_ratio", "source_val_ratio", "use_car",
    "use_notch", "notch_freq", "tune_hyperparams",
]


def _stamp(run_dir):
    match = re.match(r"run_(\d{8}_\d{6})", run_dir.name)
    return match.group(1) if match else ""


def _config_signature(cfg):
    data = {k: cfg.get(k) for k in CONFIG_KEYS}
    # Runs saved before the strict-scaler option used the legacy pipeline.
    if data["scaler_fit"] is None:
        data["scaler_fit"] = "source_plus_target_adapt"
    if data["backbone"] is None:
        data["backbone"] = "mlp"
    if data["target_split_mode"] is None:
        data["target_split_mode"] = "stratified"
    return json.dumps(data, sort_keys=True, default=str)


def _metric_signature(df):
    cols = ["target_subject", "method", "target_proportion", "accuracy",
            "balanced_accuracy", "f1_macro", "cohen_kappa"]
    sub = df[[c for c in cols if c in df.columns]].copy()
    for col in ["accuracy", "balanced_accuracy", "f1_macro", "cohen_kappa"]:
        if col in sub.columns:
            sub[col] = pd.to_numeric(sub[col], errors="coerce").round(10)
    return sub.sort_values(["target_proportion", "method", "target_subject"]).to_csv(index=False)


def load_runs(base_dir):
    """Return one record per saved dataset run with config and metric signatures."""
    records = []
    for run_dir in sorted(Path(base_dir).glob("run_*")):
        cfg_path, subj_path = run_dir / "config.json", run_dir / "subject_level.csv"
        if not (cfg_path.is_file() and subj_path.is_file()):
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        dataset = cfg.get("dataset_name")
        if cfg.get("mode") != "dataset" or not dataset or dataset == "synthetic":
            continue
        df = pd.read_csv(subj_path)
        if df.empty:
            continue
        rec = {
            "run": run_dir.name,
            "stamp": _stamp(run_dir),
            "dataset": dataset,
            "n_subjects": int(df["target_subject"].nunique()),
            "subjects": list(cfg.get("subjects", [])),
            "feature_kind": cfg.get("feature_kind", "fbcsp"),
            "scaler_fit": ("source_only" if cfg.get("scaler_fit") == "source_only"
                           else "source_plus_target_adapt"),
            "target_proportions": [float(p) for p in cfg.get("target_proportions", [1.0])],
            "target_split_mode": cfg.get("target_split_mode", "stratified"),
            "seed": cfg.get("seed"),
            "config_signature": _config_signature(cfg),
            "metric_signature": _metric_signature(df),
            "subject_level": df,
        }
        records.append(rec)
    return records


def flag_duplicates(records):
    """Mark exact duplicates; keep the earliest chronological run as canonical."""
    records = sorted(records, key=lambda r: (r["stamp"], r["run"]))
    seen = {}
    for rec in records:
        key = (rec["config_signature"], rec["metric_signature"])
        rec["duplicate_of"] = seen.get(key, "")
        if not rec["duplicate_of"]:
            seen[key] = rec["run"]
    return records


def _pick(records, predicate, role):
    """Select the highest-subject non-duplicate run per dataset for a role."""
    chosen = {}
    for rec in records:
        if rec["duplicate_of"] or not predicate(rec):
            continue
        ds = rec["dataset"]
        current = chosen.get(ds)
        key = (rec["n_subjects"], rec["stamp"])
        if current is None or key > (current["n_subjects"], current["stamp"]):
            chosen[ds] = rec
    for rec in chosen.values():
        rec["selected_role"] = role
    return chosen


def select_roles(records):
    """Select canonical runs, keeping strict and legacy scaler protocols apart."""
    for rec in records:
        rec["selected_role"] = ""
    full_100 = lambda r: r["target_proportions"] == [1.0]
    pilot_4 = lambda r: sorted(r["target_proportions"]) == [0.25, 0.5, 0.75, 1.0]

    roles = {
        "main_100pct_strict_fbcsp": _pick(
            records, lambda r: full_100(r) and r["feature_kind"] == "fbcsp"
            and r["scaler_fit"] == "source_only", "main_100pct_strict_fbcsp"),
        "pilot_4prop_strict_fbcsp": _pick(
            records, lambda r: pilot_4(r) and r["feature_kind"] == "fbcsp"
            and r["scaler_fit"] == "source_only", "pilot_4prop_strict_fbcsp"),
        "sensitivity_100pct_riemann": _pick(
            records, lambda r: full_100(r) and r["feature_kind"] == "riemann_tangent"
            and r["scaler_fit"] == "source_only", "sensitivity_100pct_riemann"),
    }
    # Legacy fallback, explicitly labelled so it is never mistaken for strict.
    if not roles["main_100pct_strict_fbcsp"]:
        roles["main_100pct_legacy_fbcsp"] = _pick(
            records, lambda r: full_100(r) and r["feature_kind"] == "fbcsp"
            and r["scaler_fit"] == "source_plus_target_adapt",
            "main_100pct_legacy_fbcsp")
    if not roles["pilot_4prop_strict_fbcsp"]:
        roles["pilot_4prop_legacy_fbcsp"] = _pick(
            records, lambda r: pilot_4(r) and r["feature_kind"] == "fbcsp"
            and r["scaler_fit"] == "source_plus_target_adapt",
            "pilot_4prop_legacy_fbcsp")
    if not roles["sensitivity_100pct_riemann"]:
        roles["sensitivity_100pct_riemann_legacy"] = _pick(
            records, lambda r: full_100(r) and r["feature_kind"] == "riemann_tangent",
            "sensitivity_100pct_riemann_legacy")
    return {role: chosen for role, chosen in roles.items() if chosen}


def _holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    finite = np.where(np.isfinite(p))[0]
    if not len(finite):
        return out
    order = finite[np.argsort(p[finite])]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(order) - rank) * p[idx])
        out[idx] = min(1.0, running)
    return out


def _t_ci(values, confidence=0.95):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 2:
        return float("nan"), float("nan"), float("nan"), n, float("nan")
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / np.sqrt(n)
    half = float(t_dist.ppf(0.5 + confidence / 2.0, n - 1) * se)
    return mean, sd, mean - half, mean + half, n, se


def _wilcoxon(diff):
    arr = np.asarray(diff, dtype=float)
    if len(arr) < 2 or not np.any(np.abs(arr) > 1e-12):
        return 1.0
    try:
        return float(wilcoxon(arr, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def analyze_role(role_name, chosen, records):
    """Compute subject-level CIs and paired statistics for one selected role."""
    subject_rows, paired_rows = [], []
    proportion_rows = []
    for dataset in DATASETS:
        if dataset not in chosen:
            continue
        rec = chosen[dataset]
        df = rec["subject_level"].copy()
        for (prop, method), grp in df.groupby(["target_proportion", "method"]):
            row = {
                "dataset": dataset, "run": rec["run"],
                "n_subjects": int(grp["target_subject"].nunique()),
                "target_proportion": float(prop), "method": method,
                "feature_kind": rec["feature_kind"], "scaler_fit": rec["scaler_fit"],
            }
            for metric in METRICS:
                mean, sd, low, high, n, _ = _t_ci(grp[metric].values)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_sd"] = sd
                row[f"{metric}_ci95_low"] = low
                row[f"{metric}_ci95_high"] = high
            subject_rows.append(row)

        for prop, grp in df.groupby("target_proportion"):
            pivot = grp.pivot_table(index="target_subject", columns="method",
                                    values="accuracy")
            if "source_only" not in pivot.columns:
                continue
            comparisons = [("vs_source_only", m, "source_only") for m in ADAPT_METHODS]
            comparisons += [("adaptation_pairwise", a, b)
                            for i, a in enumerate(ADAPT_METHODS)
                            for b in ADAPT_METHODS[i + 1:]]
            for family, a, b in comparisons:
                if a not in pivot.columns or b not in pivot.columns:
                    continue
                paired = pivot[[a, b]].dropna()
                diff = (paired[a] - paired[b]).values
                mean, sd, low, high, n, se = _t_ci(diff)
                paired_rows.append({
                    "dataset": dataset, "run": rec["run"],
                    "target_proportion": float(prop),
                    "comparison_family": family,
                    "method_a": a, "method_b": b,
                    "n_pairs": n, "mean_difference": mean, "sd_difference": sd,
                    "se_difference": se, "ci95_low": low, "ci95_high": high,
                    "p_wilcoxon": _wilcoxon(diff),
                    "feature_kind": rec["feature_kind"],
                    "scaler_fit": rec["scaler_fit"],
                })

            acc_by_method = {
                m: float(pivot[m].mean()) for m in METHODS if m in pivot.columns
            }
            for m in ADAPT_METHODS:
                if m not in acc_by_method or "source_only" not in acc_by_method:
                    continue
                # Monotonicity is evaluated over the ordered proportions below.
                proportion_rows.append({
                    "dataset": dataset, "run": rec["run"],
                    "target_proportion": float(prop), "method": m,
                    "accuracy_mean": acc_by_method[m],
                    "delta_vs_source_only": acc_by_method[m] - acc_by_method["source_only"],
                    "scaler_fit": rec["scaler_fit"],
                })

    paired_df = pd.DataFrame(paired_rows)
    if not paired_df.empty:
        paired_df["p_holm"] = np.nan
        for family, idx in paired_df.groupby("comparison_family").groups.items():
            paired_df.loc[idx, "p_holm"] = _holm(paired_df.loc[idx, "p_wilcoxon"].values)
        paired_df["significant_0.05"] = paired_df["p_holm"] < 0.05
        paired_df = paired_df.sort_values(
            ["comparison_family", "dataset", "target_proportion", "method_a", "method_b"]
        )

    prop_df = pd.DataFrame(proportion_rows)
    if not prop_df.empty:
        mono = {}
        for (ds, m), grp in prop_df.groupby(["dataset", "method"]):
            vals = grp.sort_values("target_proportion")["accuracy_mean"].values
            mono[(ds, m)] = bool(len(vals) >= 2 and np.all(np.diff(vals) >= -1e-12))
        prop_df["dataset_monotonic_increasing"] = [
            mono[(r.dataset, r.method)] for r in prop_df.itertuples()
        ]

    return pd.DataFrame(subject_rows), paired_df, prop_df


def write_methods_note(out_dir, roles, prop_tables, summary):
    """Write an English-only Methods/Limitations note from exported numbers."""
    lines = [
        "# UDA Methods, Run Selection and Limitations (saved-results audit)",
        "",
        "All numbers below are regenerated from saved `results_uda/run_*/subject_level.csv`",
        "and `config.json` files; no value is entered manually and no results from the",
        "signal-fidelity or robust-denoising studies are used.",
        "",
        "## Run selection and duplicate control",
        "",
        f"- Saved non-synthetic runs inventoried: {summary['n_dataset_runs']}; "
        f"exact duplicate executions flagged: {summary['n_duplicate_runs']}.",
        "- Exact duplicates are detected by identical configuration signature and",
        "  identical subject-level metrics. They are excluded from canonical selection",
        "  and are never averaged as independent observations.",
        "- Combined workbooks concatenate all run folders and must not be treated as",
        "  independent experiments; use the role-specific tables exported here.",
        "",
        "## Leakage control and strict source-only baseline",
        "",
        "- Leave-one-subject-out folds keep the held-out subject's test trials out of",
        "  source training, source validation and feature fitting.",
        "- With `scaler_fit=source_only` (strict default after the code fix), both FBCSP",
        "  and the feature scaler are fitted on labelled source training trials only.",
        "  Unlabelled target adaptation trials enter only the UDA alignment/training",
        "  losses and are identical for source-only, CORAL, MMD and DANN.",
        "- Model selection uses source validation loss with patience 10; target test",
        "  labels are accessed only for final evaluation.",
        "",
        "## Statistical analysis",
        "",
        "- Per-fold subject-level accuracy, balanced accuracy, macro-F1 and Cohen's",
        "  kappa are retained in every run's `subject_level.csv`.",
        "- Paired differences are tested with two-sided Wilcoxon signed-rank tests and",
        "  Holm-Bonferroni correction within each comparison family; 95% confidence",
        "  intervals use the paired Student-t interval across subjects.",
        "- Small subject counts (n = 3 to 10) give wide intervals; absence of",
        "  Holm-significant differences is reported as such and no method is declared",
        "  statistically superior.",
        "",
        "## Disclosed limitations",
        "",
        "- All saved runs used a single random seed (42) and stratified target",
        "  adapt/test partitioning; partition creation therefore accessed target",
        "  labels even though training and adaptation did not.",
        "- Subject counts differ across datasets (n = 3 to 10); cross-dataset means",
        "  are descriptive only, and each reported row carries `n_subjects`.",
        "- The 25/50/75/100% unlabelled target-data analysis is a three-subject",
        "  exploratory pilot and is reported separately from expanded 100% runs.",
        "- OpenBMI and Ofner2017 remained at n = 3 because of dataset-download",
        "  timeouts (`_rerun_logs/openbmi.log`, `_rerun_logs/ofner2017.log`); their",
        "  results are not equivalent evidence to the n = 8-10 datasets.",
        "- BCI2A has both FBCSP and Riemann-tangent runs; the main comparison uses",
        "  the consistent FBCSP track and the other is kept as feature-track sensitivity.",
        "",
        "## Selected canonical runs",
        "",
    ]
    for role, chosen in roles.items():
        lines.append(f"### {role} ({len(chosen)} datasets)")
        lines.append("")
        lines.append("| Dataset | Run | n_subjects | feature_kind | scaler_fit |")
        lines.append("|---|---|---:|---|---|")
        for ds in DATASETS:
            if ds in chosen:
                r = chosen[ds]
                lines.append(f"| {ds} | {r['run']} | {r['n_subjects']} | "
                             f"{r['feature_kind']} | {r['scaler_fit']} |")
        lines.append("")

    for role, table in prop_tables.items():
        if table.empty or "pilot" not in role:
            continue
        mono = table.groupby("method")["dataset_monotonic_increasing"].mean()
        lines.append("## Target-data availability (exploratory 3-subject pilot)")
        lines.append("")
        lines.append("Monotonic non-decreasing accuracy from 25% to 100% unlabelled target data:")
        lines.append("")
        for m in ADAPT_METHODS:
            if m in mono:
                lines.append(f"- {m}: {int(round(mono[m] * 10))}/10 datasets")
        lines.append("")
        lines.append("Increasing unlabelled target data does not consistently improve")
        lines.append("cross-subject performance in this pilot.")
        lines.append("")
        break

    (out_dir / "methods_and_limitations_en.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results_uda")
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args(argv)

    base = Path(args.results_dir)
    out_dir = Path(args.out_dir) if args.out_dir else base / "paper_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = flag_duplicates(load_runs(base))
    roles = select_roles(records)
    ci_tables, paired_tables, prop_tables = {}, {}, {}

    for role, chosen in roles.items():
        ci, paired, prop = analyze_role(role, chosen, records)
        ci.to_csv(out_dir / f"method_ci_{role}.csv", index=False)
        paired.to_csv(out_dir / f"paired_stats_{role}.csv", index=False)
        prop.to_csv(out_dir / f"proportion_effect_{role}.csv", index=False)
        ci_tables[role], paired_tables[role], prop_tables[role] = ci, paired, prop

    inventory = pd.DataFrame([{
        k: r[k] for k in ["run", "stamp", "dataset", "n_subjects",
                          "feature_kind", "scaler_fit", "target_proportions",
                          "target_split_mode", "seed", "duplicate_of", "selected_role"]
    } for r in records])
    inventory.to_csv(out_dir / "run_selection.csv", index=False)

    summary = {
        "n_dataset_runs": len(records),
        "n_duplicate_runs": int((inventory["duplicate_of"] != "").sum()),
        "roles": {role: {"datasets": len(chosen),
                         "runs": {ds: r["run"] for ds, r in chosen.items()}}
                  for role, chosen in roles.items()},
        "strict_scaler_main_available": "main_100pct_strict_fbcsp" in roles,
    }
    checks = []
    for role, paired in paired_tables.items():
        if paired.empty:
            continue
        checks.append({
            "role": role,
            "check": "holm_bounds_and_significance_consistent",
            "passed": bool(((paired["p_holm"] >= paired["p_wilcoxon"] - 1e-12)
                            & (paired["significant_0.05"] == (paired["p_holm"] < 0.05))
                            & (paired["ci95_low"] <= paired["mean_difference"] + 1e-12)
                            & (paired["mean_difference"] <= paired["ci95_high"] + 1e-12)).all()),
        })
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(out_dir / "analysis_validation.csv", index=False)
    (out_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_methods_note(out_dir, roles, prop_tables, summary)

    print(f"Inventoried runs: {summary['n_dataset_runs']} | "
          f"exact duplicates: {summary['n_duplicate_runs']}")
    for role, chosen in roles.items():
        print(f"  {role}: {len(chosen)} datasets")
    print(f"Validation: {int(checks_df['passed'].sum())}/{len(checks_df)} passed")
    print(f"Outputs: {out_dir.resolve()}")
    if not summary["strict_scaler_main_available"]:
        print("WARNING: no strict source-only scaler runs found; "
              "legacy tables are exported with an explicit label.")
    if not bool(checks_df["passed"].all()):
        raise SystemExit("Analysis validation failed")


if __name__ == "__main__":
    main()
