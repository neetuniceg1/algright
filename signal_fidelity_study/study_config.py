"""Study configuration and reproducibility helpers (self-contained study folder)."""
import json
import os
import platform
import random
import sys
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class StudyConfig:
    seed: int = 42
    tmin: float = 0.0
    tmax: float = 4.0
    n_classes: int = 2

    # Common preprocessing (applied identically to all four conditions)
    use_car: bool = True
    artifact_rejection_ratio: float = 4.0

    # Bandpass + notch stage
    l_freq: float = 0.5
    h_freq: float = 50.0
    bp_order: int = 5
    notch_freq: float = 60.0

    # LMS line-noise canceller (synthesized sin/cos reference)
    lms_method: str = "lms"
    lms_mu: float = 0.02
    lms_filter_length: int = 2

    # DAE teacher distillation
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

    # Evaluation
    test_size: float = 0.2
    val_size: float = 0.2
    protocol: str = "within_subject"  # within_subject | cross_subject
    bootstrap_reps: int = 2000
    conditions: list = field(
        default_factory=lambda: ["Raw", "Bandpass+Notch", "LMS", "DAE"]
    )
    fidelity_bands: dict = field(
        default_factory=lambda: {"mu": (8.0, 12.0), "beta": (13.0, 30.0)}
    )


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
