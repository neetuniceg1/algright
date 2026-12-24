"""Self-contained MOABB dataset loader for the signal-fidelity study.

Key methodological fix: ``prefilter=False`` by default returns genuinely
unfiltered EEG, so the Raw condition is a true raw baseline. Legacy
``data_pipeline/dataset_fetcher.py`` applied a 0.5-50 Hz FIR filter to every
Raw before epoching; this module leaves the root code untouched so historical
results stay reproducible while the new study uses true raw EEG.

Subjects are fetched one at a time (bounded RAM, robust to per-subject
network/host resets) and every exclusion is recorded with its reason.
"""
import gc
from pathlib import Path

import mne
import moabb.datasets.download as _moabb_download
import numpy as np
from moabb.datasets import (AlexMI, BNCI2014_001, BNCI2014_002, BNCI2014_004,
                            Cho2017, GrosseWentrup2009, Lee2019_MI, Ofner2017,
                            PhysionetMI, Shin2017A, Sosulski2019, Weibo2014,
                            Zhou2016)


def _sanitize_path_win(path):
    """Keep the Windows drive colon when MOABB sanitizes download paths."""
    s = str(path)
    if len(s) >= 2 and s[1] == ":":
        rest = s[2:].translate({ord(c): "-" for c in ':*?"<>|'})
        return Path(s[:2] + rest)
    return Path(s.translate({ord(c): "-" for c in ':*?"<>|'}))


_moabb_download._sanitize_path = _sanitize_path_win

# The ten datasets analysed in the manuscript.
PAPER_DATASETS = [
    "physionet", "bci2a", "openbmi", "weibo2014", "bci2b",
    "bci4", "ofner2017", "zhou2016", "cho2017", "alexmi",
]

DATASETS = {
    "physionet": PhysionetMI,        # 109 subjects, 64ch, 160 Hz
    "bci2a": BNCI2014_001,           # 9 subjects, 22ch, 250 Hz
    "openbmi": Lee2019_MI,           # 54 subjects, 62ch, 1000 Hz
    "weibo2014": Weibo2014,          # 10 subjects, 60ch, 200 Hz
    "bci2b": BNCI2014_002,           # 9 subjects, 15ch, 512 Hz
    "bci4": BNCI2014_004,            # 9 subjects, 3ch, 250 Hz
    "ofner2017": Ofner2017,          # 15 subjects, 61ch, 500 Hz
    "zhou2016": Zhou2016,            # 4 subjects, 14ch, 250 Hz
    "cho2017": Cho2017,              # 52 subjects, 64ch, 200 Hz
    "shin2017": Shin2017A,           # 29 subjects, 62ch, 200 Hz
    "alexmi": AlexMI,                # 40 subjects, 64ch, 512 Hz
    "grossewentrup2009": GrosseWentrup2009,
    "sosulski2019": Sosulski2019,    # 5 subjects, 256ch, 512 Hz
}


def eligible_subjects(dataset_name):
    """Return all subject IDs advertised by the MOABB dataset descriptor."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_name}'.")
    return list(DATASETS[dataset_name]().subject_list)


def _extract_subject(ds, subj_id, tmin, tmax, n_classes, prefilter,
                     canonical_sfreq=None, channel_names=None):
    """Extract fixed-length epochs, resampling deviating runs to canonical sfreq.

    Some datasets contain runs at mixed sampling rates (e.g. 18 of the
    PhysioNet EDF files are 128 Hz while the remaining 618 are 160 Hz).
    Resampling those runs to the canonical rate keeps every epoch at the same
    sample count and preserves the requested time window in seconds.
    """
    raw_data = ds.get_data(subjects=[subj_id])
    epochs, labels, subjects = [], [], []
    sfreq = canonical_sfreq
    ch_names = channel_names
    label_names_used = None
    n_samples_epoch = (int(round((tmax - tmin) * canonical_sfreq))
                       if canonical_sfreq else None)

    for sess_key in list(raw_data[subj_id].keys()):
        for run_key in list(raw_data[subj_id][sess_key].keys()):
            raw = raw_data[subj_id][sess_key][run_key]
            try:
                run_sfreq = float(raw.info["sfreq"])
                eeg_idx = mne.pick_types(raw.info, meg=False, eeg=True, stim=False)
                if len(eeg_idx) == 0:
                    continue
                raw.pick(eeg_idx)
                if sfreq is None:
                    sfreq = run_sfreq
                    n_samples_epoch = int(round((tmax - tmin) * sfreq))
                if ch_names is None:
                    ch_names = list(raw.ch_names)
                if abs(run_sfreq - sfreq) > 1e-6:
                    raw.resample(sfreq, npad="auto", verbose="ERROR")
                if prefilter:
                    raw.filter(l_freq=0.5, h_freq=50.0, fir_design="firwin")

                event_times, event_id_map = mne.events_from_annotations(raw)
                if len(event_id_map) < 2:
                    continue

                name_to_int = {
                    str(name): i for name, i in event_id_map.items()
                    if not isinstance(name, (int, np.integer))
                    and "rest" not in str(name).lower()
                }
                if n_classes == 2 and {"left_hand", "right_hand"}.issubset(name_to_int):
                    label_names = ["left_hand", "right_hand"]
                else:
                    label_names = sorted(name_to_int.keys())[:n_classes]
                if len(label_names) < 2:
                    continue
                label_ints = {name_to_int[n]: i for i, n in enumerate(label_names)}
                if label_names_used is None:
                    label_names_used = list(label_names)

                data = raw.get_data()
                n_samples = data.shape[1]
                for ev_row in event_times:
                    if ev_row[2] not in label_ints:
                        continue
                    start = int(round(ev_row[0] + tmin * sfreq))
                    end = start + n_samples_epoch
                    if start < 0 or end > n_samples:
                        continue
                    segment = data[:, start:end]
                    if segment.shape[1] == n_samples_epoch:
                        epochs.append(segment)
                        labels.append(label_ints[ev_row[2]])
                        subjects.append(subj_id)
            finally:
                raw_data[subj_id][sess_key][run_key] = None
                del raw
                if "data" in locals():
                    del data
                gc.collect()

    return epochs, labels, subjects, sfreq, ch_names, label_names_used


def fetch_subjects(dataset_name, subjects=None, tmin=0.0, tmax=4.0,
                   n_classes=2, prefilter=False):
    """Fetch each subject independently and return (X, y, meta, exclusions).

    Args:
        dataset_name: key in DATASETS
        subjects: subject IDs to request (None -> all eligible subjects)
        tmin/tmax: epoch window relative to cue
        n_classes: number of classes to retain
        prefilter: apply the legacy 0.5-50 Hz FIR prefilter if True (default
            False gives genuinely unfiltered raw EEG)

    Returns:
        X: (n_trials, n_channels, n_samples) float64
        y: (n_trials,) int class indices
        meta: dict with sfreq, n_channels, dataset_name, class_labels,
            n_trials, prefilter, subjects (per-trial), channel_names,
            requested_subjects
        exclusions: list of dicts {dataset, subject, reason}
    """
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. "
                         f"Choose from: {list(DATASETS)}")
    if subjects is None:
        subjects = eligible_subjects(dataset_name)

    ds = DATASETS[dataset_name]()
    all_epochs, all_labels, all_subjects = [], [], []
    exclusions = []
    sfreq, ch_names, label_names_used = None, None, None

    print(f"  Dataset: {dataset_name} ({ds.code}) | requested subjects: {len(subjects)}",
          flush=True)
    for i, subj_id in enumerate(subjects, start=1):
        try:
            ep, lb, sb, sf, ch, ln = _extract_subject(
                ds, subj_id, tmin, tmax, n_classes, prefilter,
                canonical_sfreq=sfreq, channel_names=ch_names)
            if ep and any(e.shape != ep[0].shape for e in ep):
                exclusions.append({
                    "dataset": dataset_name, "subject": subj_id,
                    "reason": f"inhomogeneous_epoch_shapes: {sorted({e.shape for e in ep})}"})
                print(f"    [{i}/{len(subjects)}] subject {subj_id}: EXCLUDED "
                      "(inhomogeneous epoch shapes)", flush=True)
                gc.collect()
                continue
            if len(ep) == 0:
                exclusions.append({"dataset": dataset_name, "subject": subj_id,
                                   "reason": "no_valid_trials"})
                print(f"    [{i}/{len(subjects)}] subject {subj_id}: no valid trials",
                      flush=True)
                continue
            all_epochs.extend(ep)
            all_labels.extend(lb)
            all_subjects.extend(sb)
            sfreq = sfreq or sf
            ch_names = ch_names or ch
            label_names_used = label_names_used or ln
            print(f"    [{i}/{len(subjects)}] subject {subj_id}: {len(ep)} trials",
                  flush=True)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {str(exc)[:200]}"
            exclusions.append({"dataset": dataset_name, "subject": subj_id,
                               "reason": reason})
            print(f"    [{i}/{len(subjects)}] subject {subj_id}: EXCLUDED ({reason})",
                  flush=True)
            gc.collect()

    if len(all_epochs) == 0:
        raise RuntimeError(f"No trials extracted for '{dataset_name}' "
                           f"(subjects {subjects}); exclusions: {exclusions}")

    X = np.asarray(all_epochs, dtype=np.float64)
    y = np.asarray(all_labels, dtype=int)
    meta = {
        "dataset_name": dataset_name,
        "moabb_code": ds.code,
        "sfreq": sfreq,
        "n_channels": int(X.shape[1]),
        "channel_names": ch_names or [],
        "class_labels": label_names_used or [],
        "n_trials": int(X.shape[0]),
        "prefilter": bool(prefilter),
        "subjects": np.asarray(all_subjects),
        "requested_subjects": list(subjects),
    }
    print(f"  Loaded: {X.shape[0]} trials | {X.shape[1]} channels | "
          f"{X.shape[2]} samples | sfreq={sfreq} | "
          f"subjects={len(np.unique(meta['subjects']))}", flush=True)
    return X, y, meta, exclusions
