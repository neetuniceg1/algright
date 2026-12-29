"""
Read-only MOABB local cache inspector for the dashboard.

Reports exact file/subject counts under MNE_DATA for each supported dataset
using the same folder layout and filename patterns as MOABB 1.5.x. No files are
downloaded or modified here; status is derived strictly from disk contents.
"""
import re
from pathlib import Path

import mne

from data_pipeline.dataset_fetcher import DATASETS

# folder under MNE_DATA, filename pattern (subject ID in group 1), expected
# files per fully cached subject.
CACHE_SPECS = {
    "physionet": ("MNE-eegbci-data", r"^S(\d{3})R\d{2}\.edf$", 6),
    "bci2a": ("MNE-bnci-data", r"^A(\d{2})[TE]\.mat$", 2),
    "bci2b": ("MNE-bnci-data", r"^S(\d{2})[TE]\.mat$", 2),
    "bci4": ("MNE-bnci-data", r"^B(\d{2})[TE]\.mat$", 2),
    "openbmi": ("MNE-lee2019-mi-data", r"^sess0[12]_subj(\d{2})_EEG_MI\.mat$", 2),
    "weibo2014": ("MNE-weibo-2014", r"^subject_(\d+)\.mat$", 1),
    "ofner2017": ("MNE-upperlimb-data", r"^motor(?:execution|imagination)_subject(\d+)_run\d+\.gdf$", 12),
    "zhou2016": ("MNE-BIDS-zhou2016", r"^sub-(\d+)_ses-\d+_task-imagery_run-\d+_desc-[a-f0-9]+_eeg\.edf$", 2),
    "cho2017": ("MNE-gigadb-data", r"^s(\d{2})\.mat$", 1),
    "alexmi": ("MNE-alexeeg-data", r"^subject(\d+)\.raw\.fif$", 1),
    "shin2017": ("MNE-eegfnirs-data", r"^S(\d{2})[A-Z]?\.mat$", 1),
    "grossewentrup2009": ("MNE-munichmi-data", r"^subject(\d+)\.(?:set|fdt)$", 2),
    "sosulski2019": ("MNE-spot-data", r"^subject(\d+)\.zip$", 1),
}

PAPER_DATASETS = [
    "physionet", "bci2a", "openbmi", "weibo2014", "bci2b",
    "bci4", "ofner2017", "zhou2016", "cho2017", "alexmi",
]


def cache_root():
    return Path(mne.get_config("MNE_DATA") or (Path.home() / "mne_data"))


def dataset_status():
    """Return {dataset_key: {status, cached_files, cached_subjects, ...}}."""
    root = cache_root()
    result = {}
    for key, cls in DATASETS.items():
        folder, pattern, per_subject = CACHE_SPECS.get(key, (None, None, 1))
        regex = re.compile(pattern) if pattern else None
        folder_path = root / folder if folder else root
        files = 0
        size = 0
        subjects = set()
        if folder_path.is_dir():
            for path in folder_path.rglob("*"):
                if not path.is_file() or path.name.startswith("."):
                    continue
                match = regex.match(path.name) if regex else None
                if regex and not match:
                    continue
                files += 1
                size += path.stat().st_size
                if match:
                    subjects.add(int(match.group(1)))
        total_subjects = len(cls().subject_list)
        # Complete only when every MOABB-advertised subject has all expected
        # files; otherwise report partial with exact counts so users can decide.
        expected_full = total_subjects * per_subject
        if files == 0:
            state = "missing"
        elif files >= expected_full:
            state = "ready"
        else:
            state = "partial"
        result[key] = {
            "dataset": key,
            "status": state,
            "cached_files": files,
            "cached_subjects": len(subjects),
            "total_subjects": total_subjects,
            "expected_files_full": expected_full,
            "cached_mb": round(size / (1024 * 1024), 1),
            "cache_dir": str(folder_path),
            "in_paper_studies": key in PAPER_DATASETS,
        }
    return result
