"""Phase-1 entry point: safe Left/Right/Rest replay controller.

This validates the whole control loop with synthetic replay data:
    fit classifier -> stream windows -> classify -> safety gate -> log/print.
"""

import argparse
import json
import time
from pathlib import Path

from .config import RuntimeConfig, SafetyConfig, StreamConfig
from .outputs.logger import DecisionLogger
from .pipeline.classifier import IntentClassifier
from .safety.gate import SafetyGate
from .streaming.replay_source import ReplaySource


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=40)
    parser.add_argument("--model", choices=("logreg", "lda"), default="logreg")
    parser.add_argument("--confidence", type=float, default=0.65)
    parser.add_argument("--debounce", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--label-sequence",
        default="left,left,rest,right,right,rest",
        help="Comma-separated replay labels; repeated labels let debounce emit commands.",
    )
    parser.add_argument("--output-dir", default="realtime_lr_rest_controller_runs")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = RuntimeConfig(
        stream=StreamConfig(seed=args.seed),
        safety=SafetyConfig(
            confidence_threshold=args.confidence,
            debounce_windows=args.debounce,
            cooldown_seconds=args.cooldown,
        ),
        output_dir=Path(args.output_dir),
        verbose=not args.quiet,
    )
    cfg.validate()
    label_sequence = tuple(x.strip().lower() for x in args.label_sequence.split(",") if x.strip())
    if not label_sequence or any(x not in ("left", "right", "rest") for x in label_sequence):
        raise ValueError("label_sequence must contain left/right/rest values")

    run_dir = cfg.output_dir / f"phase1_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps({
            "stream": vars(cfg.stream),
            "safety": vars(cfg.safety),
            "model": args.model,
            "windows": args.windows,
            "label_sequence": label_sequence,
        }, indent=2),
        encoding="utf-8",
    )

    classifier = IntentClassifier.fit_synthetic(cfg.stream, args.model)
    gate = SafetyGate(cfg.safety)
    source = ReplaySource(cfg.stream, label_sequence=label_sequence)

    summary = {"windows": 0, "emitted": 0, "left": 0, "right": 0, "no_command": 0}

    with DecisionLogger(run_dir / "decisions.csv") as logger:
        for window_id, window, true_label in source.iter_windows(args.windows):
            started = time.perf_counter()
            pred, conf, _ = classifier.predict_proba(window, cfg.stream.sfreq)
            command, reason = gate.process(pred, conf)
            latency_ms = (time.perf_counter() - started) * 1000.0

            logger.log(
                window_id=window_id,
                true_label=true_label,
                predicted_label=pred,
                confidence=round(conf, 4),
                command=command,
                reason=reason,
                latency_ms=round(latency_ms, 3),
            )
            summary["windows"] += 1
            if command == "LEFT":
                summary["left"] += 1
                summary["emitted"] += 1
            elif command == "RIGHT":
                summary["right"] += 1
                summary["emitted"] += 1
            else:
                summary["no_command"] += 1

            if cfg.verbose:
                print(f"[{window_id:03d}] true={true_label:<5} pred={pred:<5} "
                      f"conf={conf:.2f} -> {command:<10} ({reason})")

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPhase-1 run complete: {summary}")
    print(f"Outputs: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
