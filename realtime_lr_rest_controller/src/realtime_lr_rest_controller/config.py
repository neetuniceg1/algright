"""Configuration dataclasses for the phase-1 real-time controller."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class StreamConfig:
    """Synthetic stream settings used by the phase-1 replay source."""

    sfreq: float = 250.0
    n_channels: int = 8
    window_seconds: float = 1.0
    step_seconds: float = 0.25
    trials_per_class: int = 40
    seed: int = 42


@dataclass
class SafetyConfig:
    """Safety gate parameters.

    The controller never emits a physical command below these thresholds.
    """

    confidence_threshold: float = 0.65
    debounce_windows: int = 2
    cooldown_seconds: float = 0.5
    emergency_stop: bool = False


@dataclass
class RuntimeConfig:
    """Top-level phase-1 runtime configuration."""

    stream: StreamConfig = field(default_factory=StreamConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    output_dir: Path = field(default_factory=lambda: Path("realtime_lr_rest_controller_runs"))
    verbose: bool = True

    def validate(self) -> None:
        if self.stream.window_seconds <= 0 or self.stream.step_seconds <= 0:
            raise ValueError("window_seconds and step_seconds must be positive")
        if self.stream.step_seconds > self.stream.window_seconds:
            raise ValueError("step_seconds cannot exceed window_seconds")
        if not 0.5 <= self.safety.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0.5, 1.0]")
        if self.safety.debounce_windows < 1:
            raise ValueError("debounce_windows must be >= 1")
