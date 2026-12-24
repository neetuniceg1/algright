"""Paired subject-level statistics: tests, 95% bootstrap CIs, effect sizes, Holm."""
import numpy as np
from scipy import stats


def holm_adjust(p_values):
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p_values, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (n - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def cliff_delta(x, y):
    """Non-parametric effect size for paired samples in [-1, 1]."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0:
        return float("nan")
    diff = x[:, None] - y[None, :]
    return float(np.mean(np.sign(diff)))


def bootstrap_ci_mean_diff(diff, n_boot=2000, seed=42, alpha=0.05):
    """Percentile bootstrap CI for the mean paired difference."""
    diff = np.asarray(diff, float)
    if len(diff) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def paired_comparison(x, y, name_a, name_b, seed=42, n_boot=2000):
    """Compare paired subject-level measurements of two conditions."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    diff = x - y
    out = {
        "condition_a": name_a, "condition_b": name_b, "n_subjects": n,
        "mean_a": float(np.mean(x)), "mean_b": float(np.mean(y)),
        "mean_diff": float(np.mean(diff)),
    }
    if n < 3 or np.std(diff) < 1e-12:
        out.update({"test": "insufficient_variation", "statistic": float("nan"),
                    "p_value": 1.0, "ci_low": float("nan"), "ci_high": float("nan"),
                    "cohens_dz": float("nan"), "cliffs_delta": float("nan")})
        return out
    try:
        normal = stats.shapiro(diff).pvalue >= 0.05
    except Exception:
        normal = False
    if normal:
        stat, p = stats.ttest_rel(x, y)
        test = "paired_t"
    else:
        stat, p = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        test = "wilcoxon"
    out["test"] = test
    out["statistic"] = float(stat)
    out["p_value"] = float(p)
    out["ci_low"], out["ci_high"] = bootstrap_ci_mean_diff(diff, n_boot, seed)
    out["cohens_dz"] = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
    out["cliffs_delta"] = cliff_delta(x, y)
    return out


def compare_all_conditions(subject_df, value_col, group_cols=("dataset",),
                           seed=42, n_boot=2000):
    """Run all pairwise paired comparisons per dataset on subject-level data.

    ``subject_df`` is a list of dict rows with group columns, ``condition``
    and ``value_col``. Holm correction is applied within each dataset across
    all pairwise comparisons of that metric.
    """
    import itertools
    from collections import defaultdict

    grouped = defaultdict(dict)
    for row in subject_df:
        key = tuple(row[c] for c in group_cols)
        cond = row["condition"]
        grouped[key].setdefault(cond, {})[row["subject"]] = row[value_col]

    rows = []
    for key, by_cond in sorted(grouped.items()):
        conds = sorted(by_cond)
        local = []
        for a, b in itertools.combinations(conds, 2):
            subjects = sorted(set(by_cond[a]) & set(by_cond[b]))
            x = [by_cond[a][s] for s in subjects]
            y = [by_cond[b][s] for s in subjects]
            r = paired_comparison(x, y, a, b, seed=seed, n_boot=n_boot)
            for c, v in zip(group_cols, key):
                r[c] = v
            r["metric"] = value_col
            local.append(r)
        adj = holm_adjust([r["p_value"] for r in local])
        for r, pa in zip(local, adj):
            r["p_value_holm"] = float(pa)
            r["significant_holm_0.05"] = bool(pa < 0.05)
            rows.append(r)
    return rows
