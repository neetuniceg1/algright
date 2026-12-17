# Real-Time Left/Right/Rest Assistive EEG Controller

## Status
Phase 1 implemented: deterministic synthetic replay, band-power classifier, confidence-gated command policy, CSV logging, and tests.

## Phase 1 features
- `config.py`: stream, safety, and runtime configuration with validation.
- `streaming/replay_source.py`: synthetic LEFT/RIGHT/REST windows with lateralized mu/beta activity.
- `pipeline/classifier.py`: log band-power features + LogisticRegression/LDA probabilities.
- `safety/gate.py`: confidence threshold, debounce, cooldown, rest default, emergency stop.
- `outputs/logger.py`: per-window decision CSV log.
- `run_phase1.py`: end-to-end replay CLI; saves `config.json`, `decisions.csv`, and `summary.json`.

## Run Phase 1

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'realtime_lr_rest_controller\src')
py -m realtime_lr_rest_controller.run_phase1 --windows 12 --debounce 2 --cooldown 0
```

Useful flags:
- `--model logreg|lda`
- `--confidence 0.65`
- `--debounce 2`
- `--cooldown 0.5`
- `--label-sequence left,left,rest,right,right,rest`
- `--seed 42`
- `--quiet`

## Tests

```powershell
py -m pytest realtime_lr_rest_controller/tests -q
```

## Notes
- Phase 1 uses synthetic replay, not real EEG. It validates the complete control loop and safety behavior.
- The default command on uncertainty/rest/noise is always `NO_COMMAND`.
- All generated runs are saved under `realtime_lr_rest_controller/runs/` and ignored by Git.
