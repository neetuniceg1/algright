"""Single-factor preprocessing conditions for the signal-fidelity study.

All four conditions share the same re-referencing (common average reference,
CAR) so that differences between conditions are attributable to the temporal
filtering / denoising stage alone:

  Raw             : CAR only (genuinely unfiltered raw EEG in time domain)
  Bandpass+Notch  : CAR + 0.5-50 Hz Butterworth (order 5, zero-phase)
                    + 60 Hz notch (Q=30, zero-phase)
  LMS             : Bandpass+Notch + LMS line-noise canceller
                    (synthesized sin/cos reference at 60 Hz, mu=0.02)
  DAE             : Bandpass+Notch + DAE teacher-distillation blend (alpha=0.8)
                    trained strictly on training trials only

The reference signal for real-data fidelity metrics is explicitly
``Bandpass+Notch`` (no clean ground truth exists on real EEG).
"""
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos

from dae import denoise_batch, train_dae
from lms import apply_lms
from study_config import save_json


def apply_car(data):
    return data - np.mean(data, axis=-2, keepdims=True)


def apply_bandpass(data, lowcut, highcut, sfreq, order=5):
    nyq = sfreq / 2.0
    sos = butter(order, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def apply_notch(data, freq, sfreq, quality=30.0):
    b, a = iirnotch(freq, quality, sfreq)
    return sosfiltfilt(tf2sos(b, a), data, axis=-1)


def effective_notch_freq(sfreq, requested=60.0):
    """60 Hz uniform notch when Nyquist allows; otherwise Nyquist - 1 Hz."""
    if requested < sfreq / 2.0:
        return float(requested)
    return float(sfreq / 2.0 - 1.0)


def clip_physiological(data, clip_amp):
    return np.clip(data, -clip_amp, clip_amp)


def build_conditions(X, y, config, splits, run_dir):
    """Compute all four conditions for train/val/test with train-only fitting.

    Returns dict: condition_name -> {"train": arr, "val": arr, "test": arr}
    plus a ``diagnostics`` dict.
    """
    config.sfreq = float(config.sfreq)
    notch = effective_notch_freq(config.sfreq, config.notch_freq)
    config.notch_freq = notch
    print(f"  Notch frequency: {notch:.2f} Hz (sfreq={config.sfreq:.1f} Hz)",
          flush=True)

    def _common(data):
        out = apply_car(np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0))
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    raw = {k: _common(X[splits[k]]) for k in ("train", "val", "test")}

    def _bn(data):
        out = apply_bandpass(data, config.l_freq, config.h_freq,
                             config.sfreq, order=config.bp_order)
        return np.nan_to_num(apply_notch(out, notch, config.sfreq),
                             nan=0.0, posinf=0.0, neginf=0.0)

    bn = {k: _bn(raw[k]) for k in ("train", "val", "test")}

    # LMS: fitted per trial (no trainable parameters across trials), applied
    # identically to train/val/test; diagnostics saved for the test split.
    lms = {}
    for k in ("train", "val", "test"):
        lms[k], summaries = apply_lms(bn[k], config)
    from lms import save_lms_diagnostics
    save_lms_diagnostics(run_dir, config, summaries)

    # DAE: teacher distillation trained ONLY on train split, validated on the
    # internal validation split carved out of train (dae.py).
    dae_model, _, _, dae_summary = train_dae(
        raw["train"], bn["train"], config, run_dir, seed=config.seed)
    clip_amp = float(np.percentile(np.abs(bn["train"]), 99.5)) * 2.0 + 1e-6
    alpha = config.dae_blend_alpha
    dae = {}
    for k in ("train", "val", "test"):
        dae_out = denoise_batch(dae_model, raw[k])
        dae[k] = np.nan_to_num(clip_physiological(
            alpha * dae_out + (1.0 - alpha) * bn[k], clip_amp),
            nan=0.0, posinf=0.0, neginf=0.0)

    conditions = {"Raw": raw, "Bandpass+Notch": bn, "LMS": lms, "DAE": dae}
    condition_config = {
        "common_stage": "CAR (applied identically to all four conditions)",
        "raw": "CAR only; no temporal filtering (true raw EEG baseline)",
        "bandpass_notch": {
            "lowcut_hz": config.l_freq, "highcut_hz": config.h_freq,
            "butter_order": config.bp_order, "phase": "zero-phase (sosfiltfilt)",
            "notch_hz": notch, "notch_quality": 30.0,
        },
        "lms": {
            "input": "Bandpass+Notch", "mu": config.lms_mu,
            "filter_length": 2, "reference": "synthesized sin/cos at notch_hz",
            "external_noise_reference": False,
        },
        "dae": {
            "input": "Raw (CAR)", "target": "Bandpass+Notch (teacher distillation)",
            "blend_alpha": alpha, "clip_amp": clip_amp,
            "trained_on": "train split only", "pretrain_epochs": config.dae_epochs,
            "finetune_epochs": config.dae_finetune_epochs,
            "selection": "best internal validation checkpoint",
        },
        "fidelity_reference": "Bandpass+Notch (no clean ground truth on real EEG)",
    }
    save_json(f"{run_dir}/condition_config.json", condition_config)
    return conditions, {"dae": dae_summary, "lms": summaries[-1] if summaries else None,
                        "condition_config": condition_config}
