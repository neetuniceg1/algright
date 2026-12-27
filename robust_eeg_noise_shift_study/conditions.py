"""Four preprocessing conditions applied identically to reference and shifted noise.

Built from this study's self-contained ``_core/`` audited primitives (CAR,
Butterworth bandpass, 50 Hz notch, padasip LMS, teacher-distilled DAE with
alpha=0.8). The 50 Hz notch and LMS reference match the 50 Hz powerline
component of the injected noise model. The DAE is fitted strictly on the noisy
training split at reference SNR, then applied unchanged to both held-out noise
conditions so the reference-to-shift change reflects genuine noise distribution
shift rather than model refitting.

Condition naming follows the Robust EEG manuscript:
    Noisy EEG      = CAR only (unprocessed noisy baseline)
    Bandpass+Notch = CAR + 0.5-50 Hz Butterworth (order 5) + 50 Hz notch Q=30
    LMS            = Bandpass+Notch + sin/cos 50 Hz LMS canceller (mu=0.02)
    DAE            = CAR + DAE teacher distillation (alpha=0.8) toward
                     Bandpass+Notch, trained on train split only
"""
import numpy as np

from bridge import (apply_bandpass, apply_car, apply_lms, apply_notch,
                    clip_physiological, denoise_batch, effective_notch_freq,
                    save_json, save_lms_diagnostics, train_dae)
def build_shift_conditions(views, config, ds_dir):
    """Return condition_name -> {"train", "test_ref", "test_shift"} plus diagnostics."""
    cfg = config
    cfg.sfreq = float(config.sfreq)
    notch = effective_notch_freq(cfg.sfreq, cfg.notch_freq)
    cfg.notch_freq = notch
    print(f"  Notch frequency: {notch:.2f} Hz (sfreq={cfg.sfreq:.1f} Hz)",
          flush=True)

    def _common(data):
        out = apply_car(np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0))
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _bn(data):
        out = apply_bandpass(data, cfg.l_freq, cfg.h_freq,
                             cfg.sfreq, order=cfg.bp_order)
        return np.nan_to_num(apply_notch(out, notch, cfg.sfreq),
                             nan=0.0, posinf=0.0, neginf=0.0)

    keys = ("train_noisy", "test_ref", "test_shift")
    raw = {k: _common(views[k]) for k in keys}
    bn = {k: _bn(raw[k]) for k in keys}

    lms = {}
    summaries = {}
    for k in keys:
        lms[k], s = apply_lms(bn[k], cfg)
        summaries[k] = s
    save_lms_diagnostics(ds_dir, cfg, summaries["test_ref"])

    dae_model, _, _, dae_summary = train_dae(
        raw["train_noisy"], bn["train_noisy"], cfg, ds_dir, seed=cfg.seed)
    clip_amp = float(np.percentile(np.abs(bn["train_noisy"]), 99.5)) * 2.0 + 1e-6
    alpha = cfg.dae_blend_alpha
    dae = {}
    for k in keys:
        dae_out = denoise_batch(dae_model, raw[k])
        dae[k] = np.nan_to_num(clip_physiological(
            alpha * dae_out + (1.0 - alpha) * bn[k], clip_amp),
            nan=0.0, posinf=0.0, neginf=0.0)

    conditions = {
        "Noisy EEG": raw,
        "Bandpass+Notch": bn,
        "LMS": lms,
        "DAE": dae,
    }
    condition_config = {
        "common_stage": "CAR (applied identically to all four conditions)",
        "noisy_eeg": "CAR only; noisy EEG without additional denoising",
        "bandpass_notch": {
            "lowcut_hz": cfg.l_freq, "highcut_hz": cfg.h_freq,
            "butter_order": cfg.bp_order, "phase": "zero-phase (sosfiltfilt)",
            "notch_hz": notch, "notch_quality": 30.0,
        },
        "lms": {
            "input": "Bandpass+Notch", "mu": cfg.lms_mu,
            "filter_length": 2, "reference": "synthesized sin/cos at notch_hz",
            "external_noise_reference": False,
        },
        "dae": {
            "input": "Noisy EEG (CAR)", "target": "Bandpass+Notch",
            "blend_alpha": alpha, "clip_amp": clip_amp,
            "trained_on": "noisy train split at reference SNR only",
            "pretrain_epochs": cfg.dae_epochs,
            "finetune_epochs": cfg.dae_finetune_epochs,
            "selection": "best internal validation checkpoint",
        },
        "fidelity_reference": (
            "true clean real EEG before synthetic noise injection"),
        "identical_transforms_across_noise_conditions": True,
    }
    save_json(f"{ds_dir}/condition_config.json", condition_config)
    return conditions, {
        "dae": dae_summary,
        "lms": summaries["test_ref"][-1] if summaries["test_ref"] else None,
        "condition_config": condition_config,
    }
