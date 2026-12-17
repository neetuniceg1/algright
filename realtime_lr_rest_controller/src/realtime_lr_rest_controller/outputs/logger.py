"""CSV decision logger for phase 1."""

import csv
from pathlib import Path

FIELDS = [
    "window_id", "true_label", "predicted_label", "confidence",
    "command", "reason", "latency_ms",
]


class DecisionLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=FIELDS)
        self._writer.writeheader()

    def log(self, **row) -> None:
        self._writer.writerow(row)

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
