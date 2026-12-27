"""Self-contained LMS line-noise canceller with convergence diagnostics.

Verified Padasip LMS update (padasip.filters.lms.FilterLMS):
    y(k)     = x(k)^T w(k),  w(0) ~ N(0, 0.5^2) per channel (padasip default)
    e(k)     = d(k) - y(k)
    w(k + 1) = w(k) + mu * e(k) * x(k)
    stability: |1 - mu * ||x(k)||^2| <= 1

x(k) is a synthesized sin/cos pair at notch_freq (50 Hz by default), so there is NO
external noise sensor: this is a narrowband mains canceller, not a general
adaptive noise canceller.
"""
import csv
import os

import numpy as np
import padasip as pa


class LineNoiseCanceller:
    def __init__(self, n_channels, mu=0.02, sfreq=250.0, notch_freq=50.0,
                 method="lms", filter_length=2):
        self.n_channels = int(n_channels)
        self.mu = float(mu)
        self.sfreq = float(sfreq)
        self.notch_freq = float(notch_freq)
        self.method = method.lower()
        self.requested_filter_length = int(filter_length)
        self.filter_length = 2  # sin + cos reference taps (fixed by design)
        self.filters = [self._new_filter() for _ in range(self.n_channels)]
        self.last_error_trace = None
        self.last_weight_norms = None

    def _new_filter(self):
        if self.method == "lms":
            return pa.filters.AdaptiveFilter(
                model="LMS", n=self.filter_length, mu=self.mu)
        if self.method == "rls":
            return pa.filters.AdaptiveFilter(
                model="RLS", n=self.filter_length, mu=self.mu,
                rlamb=0.98, delta=0.1)
        raise ValueError(f"Unknown method: {self.method}")

    def get_config(self):
        return {
            "method": self.method,
            "requested_filter_length": self.requested_filter_length,
            "effective_filter_length": self.filter_length,
            "reference": "synthesized_sin_cos_pair",
            "mu": self.mu,
            "notch_freq_hz": self.notch_freq,
            "sfreq_hz": self.sfreq,
            "n_channels": self.n_channels,
            "update_equation": "y=x^T w; e=d-y; w<-w+mu*e*x (w(0)=0)",
            "external_noise_reference": False,
            "scope": "narrowband mains-frequency line-noise canceller only",
        }

    def _reference(self, n_samples):
        t = np.arange(n_samples) / self.sfreq
        omega = 2.0 * np.pi * self.notch_freq * t
        return np.stack([np.sin(omega), np.cos(omega)], axis=1)

    def reset(self):
        self.filters = [self._new_filter() for _ in range(self.n_channels)]

    def filter_signal(self, data):
        """Filter a single (n_channels, n_samples) epoch; update diagnostics."""
        n_ch, n_s = data.shape
        x = self._reference(n_s)
        out = np.zeros((n_ch, n_s))
        errors = np.zeros((n_ch, n_s))
        w_norms = np.zeros((n_ch, n_s))
        for ch in range(n_ch):
            d = np.nan_to_num(data[ch], nan=0.0, posinf=0.0, neginf=0.0)
            scale = np.max(np.abs(d))
            if scale > 1e-10:
                d = d / scale
            y, e, w = self.filters[ch].run(d, x)
            e = np.nan_to_num(e, nan=0.0, posinf=0.0, neginf=0.0)
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
            out[ch] = e * scale
            errors[ch] = e
            w_norms[ch] = np.linalg.norm(w, axis=1)
        self.last_error_trace = errors
        self.last_weight_norms = w_norms
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def convergence_summary(self):
        if self.last_error_trace is None:
            return None
        n = self.last_error_trace.shape[1]
        edge = max(1, n // 10)
        early = np.sqrt(np.mean(self.last_error_trace[:, :edge] ** 2, axis=1))
        late = np.sqrt(np.mean(self.last_error_trace[:, -edge:] ** 2, axis=1))
        return {
            "method": self.method,
            "mu": self.mu,
            "notch_freq_hz": self.notch_freq,
            "sfreq_hz": self.sfreq,
            "filter_length": self.filter_length,
            "mean_early_error_rms": float(np.mean(early)),
            "mean_late_error_rms": float(np.mean(late)),
            "mean_error_reduction_ratio": float(np.mean(
                early / np.maximum(late, 1e-12))),
            "mean_weight_norm_start": float(np.mean(self.last_weight_norms[:, 0])),
            "mean_weight_norm_end": float(np.mean(self.last_weight_norms[:, -1])),
        }


def _chunk_convergence_summaries(errors, w_start, w_end, config):
    """Build the same per-trial convergence diagnostics as LineNoiseCanceller."""
    n = errors.shape[-1]
    edge = max(1, n // 10)
    early = np.sqrt(np.mean(errors[:, :, :edge] ** 2, axis=2))
    late = np.sqrt(np.mean(errors[:, :, -edge:] ** 2, axis=2))
    start_norm = np.sqrt(np.sum(w_start ** 2, axis=2))
    end_norm = np.sqrt(np.sum(w_end ** 2, axis=2))
    summaries = []
    for i in range(errors.shape[0]):
        summaries.append({
            "method": config.lms_method,
            "mu": float(config.lms_mu),
            "notch_freq_hz": float(config.notch_freq),
            "sfreq_hz": float(config.sfreq),
            "filter_length": 2,
            "mean_early_error_rms": float(np.mean(early[i])),
            "mean_late_error_rms": float(np.mean(late[i])),
            "mean_error_reduction_ratio": float(np.mean(
                early[i] / np.maximum(late[i], 1e-12))),
            "mean_weight_norm_start": float(np.mean(start_norm[i])),
            "mean_weight_norm_end": float(np.mean(end_norm[i])),
        })
    return summaries


def apply_lms(X, config, channel_axis=1, chunk_size=256):
    """Apply the exact padasip LMS update to (n_trials, n_channels, n_samples).

    Each trial/channel starts with padasip's default random initial weights
    ``w(0) ~ N(0, 0.5^2)`` drawn from the global NumPy RNG in the same order as
    ``LineNoiseCanceller.reset``, then follows ``y = x^T w; e = d - y;
    w <- w + mu * e * x`` with the same sin/cos reference and per-channel
    amplitude rescaling. Updates are vectorised across trials and channels at
    each time step and processed in bounded chunks, avoiding a per-sample
    Python loop without changing the numerical result.

    Returns (filtered_data, list_of_convergence_summaries).
    """
    Xc = np.moveaxis(X, channel_axis, 1) if channel_axis != 1 else X
    n_trials, n_ch, n_s = Xc.shape
    out = np.zeros(Xc.shape, dtype=np.float64)
    summaries = []
    omega = 2.0 * np.pi * float(config.notch_freq) * (
        np.arange(n_s, dtype=np.float64) / float(config.sfreq))
    sin_ref, cos_ref = np.sin(omega), np.cos(omega)
    mu = float(config.lms_mu)

    for start in range(0, n_trials, chunk_size):
        stop = min(start + chunk_size, n_trials)
        d = np.nan_to_num(np.asarray(Xc[start:stop], dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
        scale = np.max(np.abs(d), axis=2, keepdims=True)
        nonzero = scale > 1e-10
        d = np.where(nonzero, d / np.where(nonzero, scale, 1.0), d)
        w_init = np.random.normal(0.0, 0.5, size=(stop - start, n_ch, 2))
        w = w_init.copy()
        errors = np.empty((stop - start, n_ch, n_s), dtype=np.float64)
        w_trace_last = None
        for k in range(n_s):
            s, c = sin_ref[k], cos_ref[k]
            w_trace_last = w.copy()
            e = d[:, :, k] - (w[:, :, 0] * s + w[:, :, 1] * c)
            errors[:, :, k] = e
            w[:, :, 0] += mu * e * s
            w[:, :, 1] += mu * e * c
        out[start:stop] = np.nan_to_num(
            errors * scale, nan=0.0, posinf=0.0, neginf=0.0)
        summaries.extend(_chunk_convergence_summaries(
            errors, w_init, w_trace_last, config))

    return (np.moveaxis(out, 1, channel_axis) if channel_axis != 1 else out), summaries


def save_lms_diagnostics(run_dir, config, summaries):
    os.makedirs(run_dir, exist_ok=True)
    from shift_config import save_json
    save_json(os.path.join(run_dir, "lms_config.json"),
              LineNoiseCanceller(1, mu=config.lms_mu, sfreq=config.sfreq,
                                 notch_freq=config.notch_freq,
                                 method=config.lms_method,
                                 filter_length=config.lms_filter_length).get_config())
    rows = [s for s in summaries if s]
    with open(os.path.join(run_dir, "lms_convergence.csv"), "w", newline="",
              encoding="utf-8") as f:
        keys = ["mean_early_error_rms", "mean_late_error_rms",
                "mean_error_reduction_ratio", "mean_weight_norm_start",
                "mean_weight_norm_end"]
        w = csv.DictWriter(f, fieldnames=["trial"] + keys)
        w.writeheader()
        for i, s in enumerate(rows):
            w.writerow({"trial": i, **{k: f"{s[k]:.8f}" for k in keys}})
    return rows
