"""Self-contained configuration for the Robust EEG noise-distribution-shift study.

This study is independent of the signal-fidelity study: no config inheritance
and no imports from ``signal_fidelity_study``. The notch / LMS mains frequency
is 50 Hz, matching the 50 Hz powerline component of the shared root noise model
(``synthetic/eeg_generator.py:inject_noise``).

Noise-shift convention (matches root config.py: noise_snr_db=-5.0,
test_noise_shift_db=3.0, run_pipeline.py:226 test_snr = noise_snr_db -
test_noise_shift_db):
    reference_snr_db = -5.0  (noise injected into train and reference test)
    shift_db         =  3.0  (additional noise on the shifted test condition)
    shifted_snr_db   = -8.0  (= reference_snr_db - shift_db)

The paper text writes "a change of +3 dB relative to the reference level"; in
SNR terms a 3 dB harder noise environment means SNR drops by 3 dB (from -5 dB
to -8 dB). All levels are configurable via CLI.
"""
import json
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class ShiftConfig:
    # Reproducibility and epoch definition
    seed: int = 42
    tmin: float = 0.0
    tmax: float = 4.0
    n_classes: int = 2

    # Common preprocessing (identical for all four conditions)
    use_car: bool = True
    artifact_rejection_ratio: float = 4.0

    # Bandpass + notch stage (50 Hz notch matches injected 50 Hz powerline)
    l_freq: float = 0.5
    h_freq: float = 50.0
    bp_order: int = 5
    notch_freq: float = 50.0
    notch_quality: float = 30.0

    # LMS line-noise canceller (synthesized sin/cos reference at notch_freq)
    lms_method: str = "lms"
    lms_mu: float = 0.02
    lms_filter_length: int = 2

    # DAE teacher distillation (teacher = Bandpass+Notch, train split only)
    dae_latent_dim: int = 32
    dae_epochs: int = 30
    dae_finetune_epochs: int = 10
    dae_lr: float = 1e-3
    dae_finetune_lr: float = 1e-4
    dae_batch_size: int = 64
    dae_lambda_rec: float = 0.5
    dae_blend_alpha: float = 0.8
    dae_val_split: float = 0.15

    # Features and classification
    csp_reg: float = 0.1
    csp_n_components: int = 8
    fbcsp_bands: list = field(default_factory=lambda: [(8.0, 12.0), (13.0, 30.0)])
    cv_folds: int = 5
    tune_hyperparams: bool = True
    svm_param_grid: list = field(
        default_factory=lambda: [
            {"clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", 0.01, 0.1]}
        ]
    )

    # Evaluation protocol
    test_size: float = 0.2
    val_size: float = 0.2
    protocol: str = "within_subject"
    bootstrap_reps: int = 2000
    conditions: list = field(
        default_factory=lambda: ["Noisy EEG", "Bandpass+Notch", "LMS", "DAE"])
    fidelity_bands: dict = field(
        default_factory=lambda: {"mu": (8.0, 12.0), "beta": (13.0, 30.0)})

    # Controlled noise distribution shift
    reference_snr_db: float = -5.0
    shift_db: float = 3.0
    noise_type: str = "all"

    # Dataset / sampling cap (250 Hz keeps 0.5-50 Hz + 50 Hz notch valid and
    # bounds RAM on 1000 Hz datasets such as OpenBMI).
    subjects_per_dataset: int = 3
    max_sfreq: float = 250.0

    @property
    def shifted_snr_db(self):
        return float(self.reference_snr_db - self.shift_db)

    def noise_summary(self):
        return {
            "noise_model": "synthetic/eeg_generator.py:inject_noise",
            "noise_type": self.noise_type,
            "noise_components": ["50 Hz powerline", "high-pass EMG",
                                 "EOG blinks", "spatially correlated common-mode"],
            "notch_freq_hz": float(self.notch_freq),
            "lms_reference_freq_hz": float(self.notch_freq),
            "reference_snr_db": float(self.reference_snr_db),
            "shift_db": float(self.shift_db),
            "shifted_snr_db": self.shifted_snr_db,
            "shift_interpretation": (
                "shift_db is additional noise power on the held-out shifted "
                "test condition; SNR decreases by shift_db relative to the "
                "reference condition"),
            "clean_reference": (
                "original real EEG trials before synthetic noise injection "
                "(true clean ground truth exists by construction)"),
            "train_noise_snr_db": float(self.reference_snr_db),
            "test_reference_noise_snr_db": float(self.reference_snr_db),
            "test_shifted_noise_snr_db": self.shifted_snr_db,
            "max_sfreq_hz": float(self.max_sfreq),
            "subjects_per_dataset": int(self.subjects_per_dataset),
            "classifier": "SVM-RBF (nested CV; C selected by inner CV)",
        }


def set_global_seeds(seed=42):
    """Set deterministic seeds for Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def environment_info(seed=42):
    """Snapshot of runtime, package versions and global seed."""
    import scipy
    import sklearn
    import mne
    import moabb
    import torch
    import padasip
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": seed,
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "mne": mne.__version__,
            "moabb": moabb.__version__,
            "torch": torch.__version__,
            "padasip": getattr(padasip, "__version__", "unknown"),
        },
    }


def save_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    return path


def config_to_dict(config):
    return asdict(config) if hasattr(config, "__dataclass_fields__") else dict(config)
