"""Phase-1 smoke tests for the real-time controller."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from realtime_lr_rest_controller.config import SafetyConfig, StreamConfig
from realtime_lr_rest_controller.pipeline.classifier import IntentClassifier
from realtime_lr_rest_controller.safety.gate import NO_COMMAND, SafetyGate
from realtime_lr_rest_controller.streaming.replay_source import ReplaySource


def test_synthetic_classifier_above_chance():
    cfg = StreamConfig(trials_per_class=30)
    clf = IntentClassifier.fit_synthetic(cfg)
    correct = total = 0
    for _, window, label in ReplaySource(cfg).iter_windows(30):
        pred, _, _ = clf.predict_proba(window, cfg.sfreq)
        correct += int(pred == label)
        total += 1
    assert correct / total > 0.8


def test_safety_gate_blocks_low_confidence():
    gate = SafetyGate(SafetyConfig(confidence_threshold=0.9))
    assert gate.process("left", 0.7, now=10)[0] == NO_COMMAND


def test_safety_gate_requires_debounce_and_emits():
    gate = SafetyGate(SafetyConfig(confidence_threshold=0.6, debounce_windows=2,
                                   cooldown_seconds=0.0))
    assert gate.process("left", 0.9, now=1)[0] == NO_COMMAND
    assert gate.process("left", 0.9, now=2)[0] == "LEFT"


def test_safety_gate_emergency_stop():
    gate = SafetyGate(SafetyConfig(emergency_stop=True))
    assert gate.process("left", 0.99, now=1)[0] == NO_COMMAND
