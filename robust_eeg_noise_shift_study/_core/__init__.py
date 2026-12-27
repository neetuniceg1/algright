"""Self-contained audited primitives for the Robust EEG noise-shift study.

No module here imports from ``signal_fidelity_study``. Only the root noise
generator (``synthetic/eeg_generator.py:inject_noise``) is shared with the
original pipeline by design.
"""
import os
import sys

_CORE = os.path.dirname(os.path.abspath(__file__))
_STUDY = os.path.dirname(_CORE)
_ROOT = os.path.dirname(_STUDY)
for _p in (_STUDY, _CORE, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
