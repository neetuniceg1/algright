"""Leakage-free CSP/FBCSP + SVM/LDA evaluation with full classification metrics.

CSP/FBCSP, StandardScaler and hyperparameter selection are fitted strictly
inside each training CV fold. The test set is used once, after all fitting,
to compute held-out metrics and predictions.

Band-pass filtering is zero-phase and has no fitted parameters (each trial
is filtered independently), so band-filtered arrays are precomputed once per
condition and sliced by CV fold indices; CSP is still refitted inside every
fold. This avoids repeating identical filtering work for hundreds of folds.
"""
import numpy as np
from mne import create_info
from mne.decoding import CSP
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from processing import apply_bandpass
from protocol import make_cv


class BandView:
    """Indexable container of precomputed bands: (n_trials, n_bands, n_ch, n_samples).

    Trial axis stays first so scikit-learn's ``indexable`` and CV slicing see
    the same number of samples as ``y``.
    """

    def __init__(self, bands):
        self.data = np.stack([np.asarray(b) for b in bands], axis=1)

    def __len__(self):
        return self.data.shape[0]

    @property
    def shape(self):
        return self.data.shape

    def __getitem__(self, idx):
        return self.data[idx]


def precompute_bands(X, bands, sfreq, order=5):
    return BandView([apply_bandpass(X, low, high, sfreq, order=order)
                     for low, high in bands])


def _estimate_channel_rank(band):
    """Compute the channel rank estimate MNE uses inside ``CSP.fit``.

    MNE estimates rank from a singular-value tolerance on the concatenated
    epochs (an expensive SVD on ~64 x 4,000,000 samples for PhysioNet).
    The rank is a property of the channel geometry (e.g. 63 for 64-channel
    CAR data) and is identical for every training fold, so it is resolved
    once per condition/band and then passed explicitly to ``CSP``.
    """
    try:
        import mne.decoding.csp as _csp_mod
        compute_rank = _csp_mod._csp_estimate.__globals__["_compute_rank_raw_array"]
        info = create_info(band.shape[1], 1000.0, "mag")
        rank = compute_rank(np.hstack(band), info, rank=None, scalings=None,
                            log_ch_type="data", on_few_samples="ignore")
        return {"mag": int(rank["mag"])}
    except Exception:
        return None


def _resolve_csp_ranks(X_view, y, n_components, reg, n_check=256):
    """Resolve per-band CSP channel ranks with an exact-equivalence check.

    For each band, fit a small reference CSP with MNE's default rank
    estimation and a fast CSP with the cached rank; use the cached rank only
    if the resulting spatial filters are bit-identical, otherwise fall back
    to MNE's default (``rank=None``).
    """
    ranks = []
    classes = np.unique(y)
    for b in range(X_view.shape[1]):
        band = X_view.data[:, b]
        rank = _estimate_channel_rank(band)
        if rank is None:
            ranks.append(None)
            continue
        rng = np.random.RandomState(0)
        per_cls = max(2, n_check // max(1, len(classes)))
        idx = np.concatenate([
            rng.choice(np.flatnonzero(y == cls),
                       size=min(per_cls, int(np.sum(y == cls))), replace=False)
            for cls in classes])
        idx.sort()
        sub, y_sub = band[idx], y[idx]
        kw = dict(n_components=n_components, reg=reg, log=True, norm_trace=False)
        ref = CSP(**kw).fit(sub, y_sub)
        fast = CSP(rank=rank, **kw).fit(sub, y_sub)
        ranks.append(rank if np.array_equal(ref.filters_, fast.filters_) else None)
    return ranks


class FBCSPTransformer(BaseEstimator, TransformerMixin):
    """FBCSP as a scikit-learn transformer (CSP fitted inside CV folds only)."""

    def __init__(self, n_components=8, sfreq=160.0,
                 bands=None, reg=0.1, bp_order=5, csp_ranks=None):
        self.n_components = n_components
        self.sfreq = sfreq
        self.bands = bands if bands is not None else [(8.0, 12.0), (13.0, 30.0)]
        self.reg = reg
        self.bp_order = bp_order
        self.csp_ranks = csp_ranks
        self.csps_ = []

    def _band_data(self, X):
        X = np.asarray(X.data if isinstance(X, BandView) else X)
        if X.ndim == 4:
            return [X[:, b] for b in range(X.shape[1])]
        if X.ndim == 3:
            return [X]
        return [apply_bandpass(X, low, high, self.sfreq, order=self.bp_order)
                for low, high in self.bands]

    def fit(self, X, y):
        self.csps_ = []
        for i, band in enumerate(self._band_data(X)):
            rank = self.csp_ranks[i] if self.csp_ranks is not None else None
            csp = CSP(n_components=self.n_components, reg=self.reg,
                      log=True, norm_trace=False, rank=rank)
            csp.fit(band, y)
            self.csps_.append(csp)
        return self

    def transform(self, X):
        feats = [csp.transform(band)
                 for band, csp in zip(self._band_data(X), self.csps_)]
        return np.hstack(feats)

    def get_config(self):
        return {
            "extractor": "FBCSP",
            "n_components_per_band": self.n_components,
            "csp_reg": self.reg,
            "csp_log": True,
            "norm_trace": False,
            "bands_hz": self.bands,
            "butter_order": self.bp_order,
            "n_features": int(self.n_components * 2 * len(self.bands)),
        }


def _pipeline(step, method, C=1.0, gamma="scale"):
    clf = (SVC(kernel="rbf", C=C, gamma=gamma)
           if method == "svm"
           else LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    return Pipeline([("features", step), ("scaler", StandardScaler()),
                     ("clf", clf)])


def classification_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_test": int(len(y_true)),
        "y_true": y_true,
        "y_pred": y_pred,
    }
    # Single-class test splits can occur after artifact rejection; compute
    # class-sensitive metrics only when defined.
    if len(np.unique(y_true)) < 2:
        out.update({
            "balanced_accuracy": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1_macro": float("nan"),
            "cohen_kappa": float("nan"),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "single_class_test": True,
        })
        return out
    out.update({
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro",
                                           zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro",
                                     zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                   zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "single_class_test": False,
    })
    return out


class _FeatureCache:
    """Cache FBCSP fits/features keyed by the exact training trial indices.

    Nested CV repeatedly fits the identical FBCSP transformer on the same
    training index sets (outer folds, inner folds, full train) for each SVM
    grid value and for the LDA candidate. Caching by exact index tuple avoids
    refitting those identical transformers while preserving leakage-free,
    fold-local fitting and bit-identical features/scores.
    """

    def __init__(self, X_view, y, n_comp, sfreq, bands, reg, bp_order, csp_ranks):
        self.X_view = X_view
        self.y = np.asarray(y, dtype=int)
        self.kw = dict(n_components=n_comp, sfreq=sfreq, bands=bands,
                       reg=reg, bp_order=bp_order, csp_ranks=csp_ranks)
        self.fits = {}
        self.transforms = {}

    @staticmethod
    def _key(indices):
        return tuple(int(i) for i in indices)

    def fit_features(self, indices):
        key = self._key(indices)
        if key not in self.fits:
            step = FBCSPTransformer(**self.kw)
            sub = self.X_view[indices]
            step.fit(sub, self.y[indices])
            self.fits[key] = (step, step.transform(sub))
        return self.fits[key]

    def transform(self, fit_indices, indices):
        fk, ik = self._key(fit_indices), self._key(indices)
        key = (fk, ik)
        if key not in self.transforms:
            step = self.fits[fk][0]
            self.transforms[key] = step.transform(self.X_view[indices])
        return self.transforms[key]


def _fit_classifier(m, cache, tr_idx, va_idx, C=1.0, gamma="scale"):
    """Fit scaler + classifier on training features and score validation."""
    f_tr = cache.fit_features(tr_idx)[1]
    f_va = cache.transform(tr_idx, va_idx)
    scaler = StandardScaler().fit(f_tr)
    clf = (SVC(kernel="rbf", C=C, gamma=gamma)
           if m == "svm"
           else LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    clf.fit(scaler.transform(f_tr), cache.y[tr_idx])
    return float(accuracy_score(cache.y[va_idx],
                                clf.predict(scaler.transform(f_va))))


def _tune_svm_C(cache, indices, folds, seed):
    """Select C by inner CV accuracy (matches GridSearchCV tie-breaking)."""
    grid = [0.1, 1.0, 10.0]
    y_sub = cache.y[indices]
    inner_cv = make_cv(y_sub, n_splits=folds, seed=seed)
    if inner_cv is None:
        return 1.0
    scores = np.zeros(len(grid), dtype=float)
    for itr, iva in inner_cv.split(np.arange(len(indices)), y_sub):
        tr, va = indices[itr], indices[iva]
        f_tr = cache.fit_features(tr)[1]
        f_va = cache.transform(tr, va)
        scaler = StandardScaler().fit(f_tr)
        X_tr, X_va = scaler.transform(f_tr), scaler.transform(f_va)
        for j, C in enumerate(grid):
            clf = SVC(kernel="rbf", C=C, gamma="scale").fit(X_tr, cache.y[tr])
            scores[j] += accuracy_score(cache.y[va], clf.predict(X_va))
    return grid[int(np.argmax(scores))]


def evaluate_stage(X_train, y_train, X_test, y_test, config,
                   method="auto", tune=True):
    """Evaluate one condition with nested, leakage-free model selection."""
    n_comp = max(1, min(config.csp_n_components, X_train.shape[1] // 2))
    X_view = precompute_bands(X_train, config.fbcsp_bands, config.sfreq,
                              order=config.bp_order)
    X_test_view = precompute_bands(X_test, config.fbcsp_bands, config.sfreq,
                                   order=config.bp_order)
    csp_ranks = _resolve_csp_ranks(
        X_view, y_train, n_comp, config.csp_reg)
    step = FBCSPTransformer(n_components=n_comp, sfreq=config.sfreq,
                            bands=config.fbcsp_bands, reg=config.csp_reg,
                            bp_order=config.bp_order, csp_ranks=csp_ranks)
    cache = _FeatureCache(X_view, y_train, n_comp, config.sfreq,
                          config.fbcsp_bands, config.csp_reg,
                          config.bp_order, csp_ranks)

    outer_cv = make_cv(y_train, n_splits=config.cv_folds, seed=config.seed)
    inner_folds = min(3, config.cv_folds)
    all_idx = np.arange(len(y_train), dtype=int)
    outer_splits = (list(outer_cv.split(all_idx, y_train))
                    if outer_cv is not None else [])

    candidates = [("svm", "svm"), ("lda", "lda")] if method == "auto" else [(method, method)]
    cv_results = {}
    best_params = {}
    for label, m in candidates:
        if m == "svm" and tune and outer_cv is not None:
            fold_scores = []
            for tr, va in outer_splits:
                tr_idx, va_idx = all_idx[tr], all_idx[va]
                C = _tune_svm_C(cache, tr_idx, inner_folds, config.seed + 1)
                fold_scores.append(_fit_classifier("svm", cache, tr_idx, va_idx, C=C))
            scores = np.asarray(fold_scores)
            C = _tune_svm_C(cache, all_idx, inner_folds, config.seed + 1)
            gamma = "scale"
            best_params["svm"] = {"C": C, "gamma": gamma}
        elif outer_cv is not None:
            scores = np.asarray([
                _fit_classifier(m, cache, all_idx[tr], all_idx[va])
                for tr, va in outer_splits])
            C, gamma = 1.0, "scale"
            best_params[m] = {"C": C, "gamma": gamma}
        else:
            scores = np.array([np.nan])
            C, gamma = 1.0, "scale"
            best_params[m] = {"C": C, "gamma": gamma}
        cv_results[label] = scores

    selected = max(cv_results, key=lambda k: float(np.nanmean(cv_results[k])))
    cv_scores = cv_results[selected]
    p = best_params.get(selected, {})
    final_step, f_train = cache.fit_features(all_idx)
    scaler = StandardScaler().fit(f_train)
    clf = (SVC(kernel="rbf", C=p.get("C", 1.0), gamma=p.get("gamma", "scale"))
           if selected == "svm"
           else LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    clf.fit(scaler.transform(f_train), y_train)
    y_pred = clf.predict(scaler.transform(final_step.transform(X_test_view)))
    metrics = classification_metrics(y_test, y_pred)
    metrics["cv_mean"] = float(np.nanmean(cv_scores))
    metrics["cv_std"] = float(np.nanstd(cv_scores))
    metrics["cv_scores"] = cv_scores.tolist()
    metrics["selected_method"] = selected
    metrics["cv_by_candidate"] = {
        k: float(np.nanmean(v)) for k, v in cv_results.items()}

    cfg = step.get_config()
    cfg.update({
        "classifier": "SVC(rbf)" if selected == "svm"
        else "LinearDiscriminantAnalysis(lsqr, shrinkage=auto)",
        "C": p.get("C", None),
        "gamma": p.get("gamma", None),
        "scaler": "StandardScaler (inside CV folds and final pipeline)",
        "model_selection": "nested CV on train split only; highest outer CV mean",
        "cv_folds": config.cv_folds,
        "seed": config.seed,
    })
    return metrics, cfg, cv_scores
