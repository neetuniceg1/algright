"""Phase-1 classifier: log band power + LDA/SVM with probabilities."""

from dataclasses import dataclass

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..config import StreamConfig
from ..streaming.replay_source import LABELS, generate_training_set


def band_power_features(window: np.ndarray, sfreq: float) -> np.ndarray:
    """Return normalized log power in mu and beta bands per hemisphere."""
    n_ch = window.shape[0]
    mid = n_ch // 2
    freqs = np.fft.rfftfreq(window.shape[1], 1.0 / sfreq)
    power = np.abs(np.fft.rfft(window, axis=1)) ** 2

    def band_mask(low: float, high: float) -> np.ndarray:
        return (freqs >= low) & (freqs <= high)

    mu, beta = band_mask(8, 12), band_mask(13, 30)
    feats = [
        np.log1p(power[:mid][:, mu].mean()),
        np.log1p(power[mid:][:, mu].mean()),
        np.log1p(power[:mid][:, beta].mean()),
        np.log1p(power[mid:][:, beta].mean()),
    ]
    return np.asarray(feats, dtype=np.float64)


@dataclass
class IntentClassifier:
    """Small, explainable classifier with calibrated-style probabilities."""

    model: object
    scaler: StandardScaler
    classes: tuple[str, ...] = LABELS

    @classmethod
    def fit_synthetic(cls, cfg: StreamConfig, model_kind: str = "logreg") -> "IntentClassifier":
        X_win, y = generate_training_set(cfg)
        X = np.asarray([band_power_features(w, cfg.sfreq) for w in X_win])
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)
        if model_kind == "lda":
            model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(Xs, y)
        else:
            model = LogisticRegression(max_iter=1000).fit(Xs, y)
        return cls(model=model, scaler=scaler)

    def predict_proba(self, window: np.ndarray, sfreq: float) -> tuple[str, float, dict[str, float]]:
        x = band_power_features(window, sfreq).reshape(1, -1)
        probs = self.model.predict_proba(self.scaler.transform(x))[0]
        mapping = {name: float(prob) for name, prob in zip(self.model.classes_, probs)}
        label = max(mapping, key=mapping.get)
        return label, mapping[label], mapping
