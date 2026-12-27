"""Deterministic controlled noise injection onto clean real EEG trials.

Uses the exact noise model from ``synthetic/eeg_generator.py:inject_noise``
(50 Hz powerline, high-pass EMG, EOG blinks, spatially correlated common-mode
source, scaled per trial to the requested SNR). Because ``inject_noise`` draws
from the global NumPy RNG, each call temporarily installs a dedicated seeded
state and restores the caller's state afterwards. This makes the injected noise
reproducible without perturbing LMS initial weights or DAE training.
"""
import numpy as np

from bridge import inject_noise


def deterministic_inject(data, snr_db, sfreq, noise_type="all", seed=42):
    """Inject noise with a private, reproducible NumPy RNG state."""
    saved = np.random.get_state()
    np.random.set_state(np.random.RandomState(int(seed)).get_state())
    try:
        out = inject_noise(np.asarray(data, dtype=np.float64),
                           noise_type=noise_type, snr_db=float(snr_db),
                           sfreq=float(sfreq))
    finally:
        np.random.set_state(saved)
    return out


def achieved_snr_db(clean, noisy):
    """Actual SNR (dB) of noisy relative to clean, pooled over the array."""
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    sig_power = float(np.mean(clean ** 2))
    err_power = float(np.mean((noisy - clean) ** 2))
    return float(10.0 * np.log10((sig_power + 1e-20) / (err_power + 1e-20)))


def per_trial_snr_db(clean, noisy):
    """Per-trial achieved SNR (dB), for verifying the injected distribution."""
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    sig = np.mean(clean ** 2, axis=(-2, -1))
    err = np.mean((noisy - clean) ** 2, axis=(-2, -1))
    return (10.0 * np.log10((sig + 1e-20) / (err + 1e-20))).tolist()


def build_noisy_views(X_clean, splits, config, sfreq, seed):
    """Create train (reference SNR) and two held-out test noise conditions.

    The same clean test trials are corrupted twice with independent noise
    realizations: once at ``reference_snr_db`` and once at ``shifted_snr_db``.
    This yields a paired reference-to-shift comparison on identical trials
    and labels while keeping training noise at the reference level.
    """
    tr = splits["train"]
    te = splits["test"]
    clean_train = X_clean[tr]
    clean_test = X_clean[te]

    train_noisy = deterministic_inject(
        clean_train, config.reference_snr_db, sfreq, config.noise_type, seed)
    test_ref = deterministic_inject(
        clean_test, config.reference_snr_db, sfreq, config.noise_type, seed + 1009)
    test_shift = deterministic_inject(
        clean_test, config.shifted_snr_db, sfreq, config.noise_type, seed + 2017)

    diag = {
        "noise_type": config.noise_type,
        "reference_snr_db": float(config.reference_snr_db),
        "shifted_snr_db": float(config.shifted_snr_db),
        "shift_db": float(config.shift_db),
        "sfreq_hz": float(sfreq),
        "n_train_trials": int(len(tr)),
        "n_test_trials": int(len(te)),
        "train_achieved_snr_db": achieved_snr_db(clean_train, train_noisy),
        "test_reference_achieved_snr_db": achieved_snr_db(clean_test, test_ref),
        "test_shifted_achieved_snr_db": achieved_snr_db(clean_test, test_shift),
        "test_reference_trial_snr_db": per_trial_snr_db(clean_test, test_ref),
        "test_shifted_trial_snr_db": per_trial_snr_db(clean_test, test_shift),
    }
    return {
        "clean_train": clean_train,
        "clean_test": clean_test,
        "train_noisy": train_noisy,
        "test_ref": test_ref,
        "test_shift": test_shift,
        "diagnostics": diag,
    }
