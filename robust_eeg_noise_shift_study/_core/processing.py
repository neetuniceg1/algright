"""Audited single-factor preprocessing primitives for the noise-shift study.

All four conditions share the common average reference (CAR) so that differences
between conditions are attributable to the temporal filtering / denoising stage
alone:

  Noisy EEG      : CAR only (noisy baseline after synthetic noise injection)
  Bandpass+Notch : CAR + 0.5-50 Hz Butterworth (order 5, zero-phase)
                   + 50 Hz notch (Q=30, zero-phase), matching the 50 Hz
                   powerline component of the injected noise model
  LMS            : Bandpass+Notch + LMS line-noise canceller
                   (synthesized sin/cos reference at notch_freq, mu=0.02)
  DAE            : CAR + DAE teacher-distillation blend (alpha=0.8),
                   trained strictly on the noisy training split

The fidelity reference is the true clean real EEG before noise injection;
SNR improvement is computed relative to the Noisy EEG baseline.
"""
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos


def apply_car(data):
    return data - np.mean(data, axis=-2, keepdims=True)


def apply_bandpass(data, lowcut, highcut, sfreq, order=5):
    nyq = sfreq / 2.0
    sos = butter(order, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def apply_notch(data, freq, sfreq, quality=30.0):
    b, a = iirnotch(freq, quality, sfreq)
    return sosfiltfilt(tf2sos(b, a), data, axis=-1)


def effective_notch_freq(sfreq, requested=50.0):
    """Requested notch when Nyquist allows; otherwise Nyquist - 1 Hz."""
    if requested < sfreq / 2.0:
        return float(requested)
    return float(sfreq / 2.0 - 1.0)


def clip_physiological(data, clip_amp):
    return np.clip(data, -clip_amp, clip_amp)
