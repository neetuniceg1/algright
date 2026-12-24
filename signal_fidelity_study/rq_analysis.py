"""Quantitative analysis of the central research question (RQ1).

Associations between signal fidelity and held-out classification accuracy are
computed at both subject and dataset levels with Pearson/Spearman coefficients,
p-values and 95% bootstrap confidence intervals. Only associations are
reported; causal claims are explicitly excluded because preprocessing is not
randomised independently of the signal content.
"""
import numpy as np
from scipy import stats

FIDELITY_METRICS = ["pearson_r", "rmse", "nrmse", "psd_log_diff",
                    "psd_correlation", "band_power_delta_mu",
                    "band_power_delta_beta"]


def _boot_corr(x, y, method, n_boot, seed):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(x), size=len(x))
        if np.std(x[idx]) < 1e-12 or np.std(y[idx]) < 1e-12:
            continue
        fn = stats.pearsonr if method == "pearson" else stats.spearmanr
        vals.append(fn(x[idx], y[idx]).statistic)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def correlate_fidelity_accuracy(rows, level="subject", n_boot=2000, seed=42):
    """Return correlation rows for every fidelity metric at the given level.

    ``rows``: list of dicts with dataset, condition, accuracy and fidelity
    columns. For level='subject' correlations are computed within each dataset
    across subjects x conditions, plus a pooled row across all datasets.
    For level='dataset' they are computed across datasets x conditions.
    """
    out = []
    groups = {}
    for r in rows:
        key = r["dataset"] if level == "subject" else "pooled"
        groups.setdefault(key, []).append(r)

    if level == "subject":
        groups["pooled"] = rows

    for group, grows in groups.items():
        for metric in FIDELITY_METRICS:
            pairs = [(float(r[metric]), float(r["accuracy"]))
                     for r in grows
                     if r.get(metric) is not None and r.get("accuracy") is not None
                     and np.isfinite(r[metric]) and np.isfinite(r["accuracy"])]
            if len(pairs) < 4:
                continue
            x = np.array([p[0] for p in pairs])
            y = np.array([p[1] for p in pairs])
            for method in ("pearson", "spearman"):
                fn = stats.pearsonr if method == "pearson" else stats.spearmanr
                res = fn(x, y)
                lo, hi = _boot_corr(x, y, method, n_boot, seed)
                out.append({
                    "level": level, "dataset": group, "fidelity_metric": metric,
                    "method": method, "n_pairs": len(pairs),
                    "coefficient": float(res.statistic),
                    "p_value": float(res.pvalue),
                    "ci_low": lo, "ci_high": hi,
                })
    return out


def discordant_cases(rows, fidelity_metric="pearson_r", baseline="Bandpass+Notch"):
    """Identify condition pairs where fidelity and accuracy move in opposite directions."""
    from collections import defaultdict
    grouped = defaultdict(dict)
    for r in rows:
        key = (r["dataset"], r["subject"])
        grouped[key][r["condition"]] = r
    cases = []
    for (dataset, subject), by_cond in sorted(grouped.items()):
        if baseline not in by_cond:
            continue
        base = by_cond[baseline]
        for cond, r in by_cond.items():
            if cond == baseline:
                continue
            df = float(r[fidelity_metric]) - float(base[fidelity_metric])
            da = float(r["accuracy"]) - float(base["accuracy"])
            if df * da < 0:
                cases.append({
                    "dataset": dataset, "subject": subject,
                    "baseline": baseline, "condition": cond,
                    "fidelity_metric": fidelity_metric,
                    "fidelity_delta": df, "accuracy_delta": da,
                    "direction": ("fidelity_up_accuracy_down" if df > 0
                                  else "fidelity_down_accuracy_up"),
                })
    return cases
