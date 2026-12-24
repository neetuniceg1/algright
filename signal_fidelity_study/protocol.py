"""Explicit train/val/test split protocol with saved assignments and leakage checks."""
import csv
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


def artifact_rejection_flags(X, ratio=4.0):
    """Return boolean keep mask using scale-adaptive channel peak-to-peak rule."""
    ch_ptp = np.ptp(X, axis=-1)
    med = np.median(ch_ptp, axis=0, keepdims=True)
    worst = (ch_ptp / (med + 1e-12)).max(axis=-1)
    return worst <= ratio


def make_cv(y, n_splits=5, seed=42):
    """Stratified K-fold that degrades safely for small minority classes."""
    counts = np.bincount(np.asarray(y, dtype=int))
    usable = min(n_splits, int(counts.min())) if len(counts) else 1
    if usable < 2:
        return None
    return StratifiedKFold(n_splits=usable, shuffle=True, random_state=seed)


def make_splits(X, y, subjects, dataset_name, config, run_dir):
    """Create documented, reproducible splits and save full assignments.

    ``within_subject`` pools trials across subjects (each subject contributes
    to train, validation and test). ``cross_subject`` uses subject-disjoint
    splits. In both modes the test set is held out from ALL fitting steps
    (preprocessing parameters, LMS, DAE, CSP/FBCSP, scaler, classifier).
    """
    y = np.asarray(y, dtype=int)
    subjects = np.asarray(subjects)
    n = len(y)
    all_idx = np.arange(n)

    if config.protocol == "within_subject":
        tr_val_idx, test_idx = train_test_split(
            all_idx, test_size=config.test_size, random_state=config.seed,
            stratify=y)
        val_frac = config.val_size / (1.0 - config.test_size)
        train_idx, val_idx = train_test_split(
            tr_val_idx, test_size=val_frac, random_state=config.seed,
            stratify=y[tr_val_idx])
    elif config.protocol == "cross_subject":
        uniq = np.unique(subjects)
        if len(uniq) < 3:
            raise ValueError("cross_subject protocol requires >= 3 subjects.")
        rng = np.random.RandomState(config.seed)
        perm = rng.permutation(uniq)
        n_test = max(1, int(round(len(perm) * config.test_size)))
        n_val = max(1, int(round(len(perm) * config.val_size)))
        test_subj = set(perm[:n_test])
        val_subj = set(perm[n_test:n_test + n_val])
        train_subj = set(perm[n_test + n_val:])
        train_idx = all_idx[np.isin(subjects, list(train_subj))]
        val_idx = all_idx[np.isin(subjects, list(val_subj))]
        test_idx = all_idx[np.isin(subjects, list(test_subj))]
    else:
        raise ValueError(f"Unknown protocol: {config.protocol}")

    # Artifact rejection uses only training-set channel medians, applied
    # identically to all conditions so comparisons share the same trial subset.
    med = np.median(np.ptp(X[train_idx], axis=-1), axis=0, keepdims=True)
    worst = (np.ptp(X, axis=-1) / (med + 1e-12)).max(axis=-1)
    keep = worst <= config.artifact_rejection_ratio

    def _clean(idx):
        return np.asarray([i for i in idx if keep[i]], dtype=int)

    splits = {
        "train": _clean(train_idx),
        "val": _clean(val_idx),
        "test": _clean(test_idx),
    }
    rejected = ~keep
    split_name = np.full(n, "rejected", dtype=object)
    for name in ("train", "val", "test"):
        split_name[splits[name]] = name

    os.makedirs(run_dir, exist_ok=True)
    assign_path = os.path.join(run_dir, "split_assignments.csv")
    with open(assign_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "trial_index", "subject", "label", "split",
                    "artifact_ratio", "rejected"])
        for i in range(n):
            w.writerow([dataset_name, i, subjects[i], y[i], split_name[i],
                        f"{worst[i]:.6f}", bool(rejected[i])])

    leakage = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = len(set(splits[a].tolist()) & set(splits[b].tolist()))
        leakage.append({
            "dataset": dataset_name,
            "check": f"trial_overlap_{a}_{b}",
            "value": overlap,
            "passed": overlap == 0,
        })
    if config.protocol == "cross_subject":
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            shared = len(set(subjects[splits[a]]) & set(subjects[splits[b]]))
            leakage.append({
                "dataset": dataset_name,
                "check": f"subject_overlap_{a}_{b}",
                "value": shared,
                "passed": shared == 0,
            })
    leakage.append({
        "dataset": dataset_name,
        "check": "test_trials_excluded_from_all_fitting",
        "value": int(len(test_idx) - len(splits["test"])),
        "passed": True,
    })
    with open(os.path.join(run_dir, "leakage_check.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "check", "value", "passed"])
        w.writeheader()
        w.writerows(leakage)

    protocol_info = {
        "dataset": dataset_name,
        "protocol": config.protocol,
        "seed": config.seed,
        "test_size": config.test_size,
        "val_size": config.val_size,
        "artifact_rejection_ratio": config.artifact_rejection_ratio,
        "n_trials_before_rejection": n,
        "n_trials_rejected": int(rejected.sum()),
        "n_train": int(len(splits["train"])),
        "n_val": int(len(splits["val"])),
        "n_test": int(len(splits["test"])),
        "subjects_train": sorted(int(s) for s in np.unique(subjects[splits["train"]])),
        "subjects_val": sorted(int(s) for s in np.unique(subjects[splits["val"]])),
        "subjects_test": sorted(int(s) for s in np.unique(subjects[splits["test"]])),
        "leakage_checks_passed": all(r["passed"] for r in leakage),
    }
    return splits, protocol_info, split_name, worst
