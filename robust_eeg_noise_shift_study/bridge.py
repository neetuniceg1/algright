"""Self-contained bridge for the Robust EEG noise-distribution-shift study.

All audited computational primitives live in ``_core/`` inside this folder;
nothing is imported from ``signal_fidelity_study`` and nothing in that study or
in the repository root is modified. Only the root synthetic noise generator
(``synthetic/eeg_generator.py:inject_noise``) is shared with the original
pipeline by design.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_HERE, os.path.join(_HERE, "_core"), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _core  # noqa: E402,F401  (configures self-contained import paths)
import mne  # noqa: E402
mne.set_log_level("ERROR")

from synthetic.eeg_generator import inject_noise  # noqa: E402

from dataset import PAPER_DATASETS, DATASETS, eligible_subjects, fetch_subjects  # noqa: E402
from dae import denoise_batch, train_dae  # noqa: E402
from fidelity import compute_fidelity  # noqa: E402
from features import evaluate_stage  # noqa: E402
from lms import apply_lms, save_lms_diagnostics  # noqa: E402
from metadata import dataset_metadata_row, environment_info, save_run_metadata, start_logging, stop_logging  # noqa: E402
from processing import apply_bandpass, apply_car, apply_notch, clip_physiological, effective_notch_freq  # noqa: E402
from protocol import make_cv, make_splits  # noqa: E402
from reporting import aggregate_dataset_level, read_csv, subject_metrics, write_csv, write_json  # noqa: E402
from shift_config import config_to_dict, save_json, set_global_seeds  # noqa: E402

__all__ = [
    "PAPER_DATASETS", "DATASETS", "eligible_subjects", "fetch_subjects",
    "inject_noise", "train_dae", "denoise_batch", "compute_fidelity",
    "evaluate_stage", "apply_lms", "save_lms_diagnostics",
    "apply_car", "apply_bandpass", "apply_notch", "clip_physiological",
    "effective_notch_freq", "make_cv", "make_splits",
    "dataset_metadata_row", "environment_info", "save_run_metadata",
    "start_logging", "stop_logging", "aggregate_dataset_level",
    "read_csv", "subject_metrics", "write_csv", "write_json",
    "config_to_dict", "save_json", "set_global_seeds",
]
