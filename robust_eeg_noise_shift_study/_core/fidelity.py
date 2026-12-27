"""Clean-reference fidelity and SNR metrics for the noise-distribution-shift study.

Because synthetic noise is injected onto clean real EEG trials, the pre-injection
trials are a genuine clean ground truth and serve as the fidelity reference.
SNR improvement is computed relative to the Noisy EEG baseline when that
baseline is passed as ``reference`` and ``clean`` is supplied.
"""
import numpy as np
from scipy.signal import welch


def _safe_corr(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    a_std, b_std = a.std(), b.std()
    if a_std < 1e-12 or b_std < 1e-12:
        # Constant vectors: identical constants are perfectly correlated;
        # otherwise correlation is undefined / no linear covariation.
        if a_std < 1e-12 and b_std < 1e-12 and np.allclose(a, b, atol=1e-12, rtol=0):
            return 1.0
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _psd(data, sfreq, nperseg=256):
    freqs, psd = welch(data, fs=sfreq, nperseg=min(nperseg, data.shape[-1]),
                       axis=-1)
    return freqs, np.maximum(psd, 1e-20)


def _band_power(psd, freqs, low, high):
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return 0.0
    return float(np.mean(psd[..., mask]))


def compute_fidelity(reference, estimate, sfreq, bands=None, clean=None):
    """Compute the full fidelity suite between reference and estimate.

    Args:
        reference: (n_trials, n_channels, n_samples) reference signal (clean EEG
            for fidelity, Noisy EEG baseline for SNR improvement)
        estimate:  same shape, condition output
        sfreq: sampling rate in Hz
        bands: dict name -> (low_hz, high_hz)
        clean: optional true clean signal; if given, SNR before/after and
            improvement (dB) are computed relative to ``reference``

    Returns:
        dict of scalar metrics
    """
    bands = bands or {"mu": (8.0, 12.0), "beta": (13.0, 30.0)}
    ref = np.asarray(reference, float)
    est = np.asarray(estimate, float)
    diff = est - ref

    corrs = [_safe_corr(ref[i, ch], est[i, ch])
             for i in range(ref.shape[0]) for ch in range(ref.shape[1])]
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    ref_rms = float(np.sqrt(np.mean(ref ** 2)))

    f_ref, p_ref = _psd(ref, sfreq)
    _, p_est = _psd(est, sfreq)
    valid = (f_ref >= 0.5) & (f_ref <= 50.0)
    psd_log_diff = np.abs(np.log10(p_est[..., valid]) - np.log10(p_ref[..., valid]))
    psd_corr = [_safe_corr(p_ref[i, ch, valid], p_est[i, ch, valid])
                for i in range(ref.shape[0]) for ch in range(ref.shape[1])]

    out = {
        "pearson_r": float(np.mean(corrs)),
        "rmse": rmse,
        "nrmse": float(rmse / (ref_rms + 1e-12)),
        "psd_log_diff": float(np.mean(psd_log_diff)),
        "psd_correlation": float(np.mean(psd_corr)),
    }
    for name, (lo, hi) in bands.items():
        p_r = _band_power(p_ref, f_ref, lo, hi)
        p_e = _band_power(p_est, f_ref, lo, hi)
        out[f"band_power_delta_{name}"] = float(abs(p_e - p_r) / (p_r + 1e-12))
        out[f"band_power_signed_delta_{name}"] = float((p_e - p_r) / (p_r + 1e-12))

    if clean is not None:
        clean = np.asarray(clean, float)
        snr_b = float(10 * np.log10(
            np.mean(clean ** 2) / (np.mean((ref - clean) ** 2) + 1e-20)))
        snr_a = float(10 * np.log10(
            np.mean(clean ** 2) / (np.mean((est - clean) ** 2) + 1e-20)))
        out["snr_before_db"] = snr_b
        out["snr_after_db"] = snr_a
        out["snr_improvement_db"] = snr_a - snr_b
    return out
