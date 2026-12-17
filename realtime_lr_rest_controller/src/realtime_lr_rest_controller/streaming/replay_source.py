"""Deterministic synthetic replay source for phase 1.

Phase 1 validates the full control loop without requiring an LSL headset.
The generator creates LEFT/RIGHT/REST windows with lateralized mu/beta power,
so a simple band-power classifier can be trained and evaluated.
"""

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..config import StreamConfig


LABELS = ("left", "right", "rest")


def _bandpass(data: np.ndarray, sfreq: float, low: float, high: float) -> np.ndarray:
    nyq = sfreq / 2.0
    sos = butter(4, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, data, axis=-1)


def generate_window(label: str, cfg: StreamConfig, rng: np.random.Generator) -> np.ndarray:
    """Generate one (n_channels, n_samples) EEG-like window for a label."""
    n_samples = int(cfg.window_seconds * cfg.sfreq)
    t = np.arange(n_samples) / cfg.sfreq
    data = rng.normal(0.0, 2.0, size=(cfg.n_channels, n_samples))

    left_idx = np.arange(0, cfg.n_channels // 2)
    right_idx = np.arange(cfg.n_channels // 2, cfg.n_channels)

    mu = 10.0
    beta = 20.0
    if label == "left":
        data[left_idx] += 8.0 * np.sin(2 * np.pi * mu * t)
        data[right_idx] += 5.0 * np.sin(2 * np.pi * beta * t)
    elif label == "right":
        data[right_idx] += 8.0 * np.sin(2 * np.pi * mu * t)
        data[left_idx] += 5.0 * np.sin(2 * np.pi * beta * t)

    return _bandpass(data, cfg.sfreq, 8.0, 30.0)


def generate_training_set(cfg: StreamConfig) -> tuple[np.ndarray, np.ndarray]:
    """Generate labelled windows for offline classifier fitting."""
    rng = np.random.default_rng(cfg.seed)
    windows, labels = [], []
    for label in LABELS:
        for _ in range(cfg.trials_per_class):
            windows.append(generate_window(label, cfg, rng))
            labels.append(label)
    return np.asarray(windows), np.asarray(labels)


def replay_stream(
    cfg: StreamConfig,
    n_windows: int = 40,
    label_sequence: tuple[str, ...] | None = None,
) -> Iterator[tuple[int, np.ndarray, str]]:
    """Yield (window_id, window, true_label) in a deterministic pattern."""
    rng = np.random.default_rng(cfg.seed + 1000)
    sequence = label_sequence or LABELS
    for window_id in range(n_windows):
        label = sequence[window_id % len(sequence)]
        yield window_id, generate_window(label, cfg, rng), label


@dataclass
class ReplaySource:
    """Replay source wrapper keeping the public API stable."""

    cfg: StreamConfig
    label_sequence: tuple[str, ...] | None = None

    def iter_windows(self, n_windows: int = 40) -> Iterator[tuple[int, np.ndarray, str]]:
        yield from replay_stream(self.cfg, n_windows, self.label_sequence)
