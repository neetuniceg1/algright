"""Confidence-gated command policy for phase 1."""

from dataclasses import dataclass, field
import time

from ..config import SafetyConfig


NO_COMMAND = "NO_COMMAND"
COMMANDS = {"left": "LEFT", "right": "RIGHT", "rest": NO_COMMAND}


@dataclass
class SafetyGate:
    """Converts model predictions into safe commands.

    Rules:
    - no command when confidence is below threshold;
    - require N consecutive identical labels;
    - enforce a cooldown after emitted commands;
    - emergency stop overrides everything.
    """

    cfg: SafetyConfig
    _last_label: str | None = field(default=None, init=False)
    _streak: int = field(default=0, init=False)
    _last_emit_time: float = field(default=-1e9, init=False)

    def process(self, label: str, confidence: float, now: float | None = None) -> tuple[str, str]:
        """Return (command, reason)."""
        now = time.monotonic() if now is None else now
        if self.cfg.emergency_stop:
            return NO_COMMAND, "emergency_stop"

        if label not in COMMANDS or COMMANDS[label] == NO_COMMAND:
            self._last_label, self._streak = label, 0
            return NO_COMMAND, "rest_prediction"

        if confidence < self.cfg.confidence_threshold:
            self._last_label, self._streak = label, 0
            return NO_COMMAND, "low_confidence"

        if label == self._last_label:
            self._streak += 1
        else:
            self._last_label, self._streak = label, 1

        if self._streak < self.cfg.debounce_windows:
            return NO_COMMAND, "debounce"

        if now - self._last_emit_time < self.cfg.cooldown_seconds:
            return NO_COMMAND, "cooldown"

        self._last_emit_time = now
        return COMMANDS[label], "emitted"
