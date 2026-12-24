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


class FBCSPTransformer(BaseEstimator, TransformerMixin):
    """FBCSP as a scikit-learn transformer (CSP fitted inside CV folds only)."""

    def __init__(self, n_components=8, sfreq=160.0,
                 bands=None, reg=0.1, bp_order=5):
        self.n_components = n_components
        self.sfreq = sfreq
        self.bands = bands if bands is not None else [(8.0, 12.0), (13.0, 30.0)]
        self.reg = reg
        self.bp_order = bp_order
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
        for band in self._band_data(X):
            csp = CSP(n_components=self.n_components, reg=self.reg,
                      log=True, norm_trace=False)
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
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro",
                                           zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro",
                                     zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                   zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "n_test": int(len(y_true)),
        "y_true": np.asarray(y_true, dtype=int),
        "y_pred": np.asarray(y_pred, dtype=int),
    }


def evaluate_stage(X_train, y_train, X_test, y_test, config,
                   method="auto", tune=True):
    """Evaluate one condition with nested, leakage-free model selection."""
    n_comp = max(1, min(config.csp_n_components, X_train.shape[1] // 2))
    step = FBCSPTransformer(n_components=n_comp, sfreq=config.sfreq,
                            bands=config.fbcsp_bands, reg=config.csp_reg,
                            bp_order=config.bp_order)
    X_view = precompute_bands(X_train, config.fbcsp_bands, config.sfreq,
                              order=config.bp_order)
    X_test_view = precompute_bands(X_test, config.fbcsp_bands, config.sfreq,
                                   order=config.bp_order)

    outer_cv = make_cv(y_train, n_splits=config.cv_folds, seed=config.seed)
    inner_cv = make_cv(y_train, n_splits=min(3, config.cv_folds),
                       seed=config.seed + 1)

    candidates = [("svm", "svm"), ("lda", "lda")] if method == "auto" else [(method, method)]
    cv_results = {}
    best_params = {}
    for label, m in candidates:
        if m == "svm" and tune and inner_cv is not None and outer_cv is not None:
            grid = [{"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale"]}]
            fold_scores = []
            for tr, va in outer_cv.split(np.arange(len(y_train)), y_train):
                search = GridSearchCV(
                    _pipeline(step, "svm"), grid, cv=inner_cv,
                    scoring="accuracy", refit=True, n_jobs=1)
                search.fit(X_view[tr], y_train[tr])
                fold_scores.append(search.score(X_view[va], y_train[va]))
            scores = np.asarray(fold_scores)
            search_full = GridSearchCV(
                _pipeline(step, "svm"), grid, cv=inner_cv,
                scoring="accuracy", refit=True, n_jobs=1)
            search_full.fit(X_view, y_train)
            best_params["svm"] = {
                "C": search_full.best_params_["clf__C"],
                "gamma": search_full.best_params_["clf__gamma"],
            }
            C, gamma = (search_full.best_params_["clf__C"],
                        search_full.best_params_["clf__gamma"])
        elif outer_cv is not None:
            scores = cross_val_score(
                _pipeline(step, m), X_view, y_train,
                cv=list(outer_cv.split(np.arange(len(y_train)), y_train)),
                scoring="accuracy")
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
    final = _pipeline(step, selected, C=p.get("C", 1.0), gamma=p.get("gamma", "scale"))
    final.fit(X_view, y_train)
    y_pred = final.predict(X_test_view)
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
