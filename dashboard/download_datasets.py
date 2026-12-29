"""
Allowlisted MOABB dataset pre-download CLI used by the dashboard.

Uses the exact same Windows path sanitisation and MOABB loader as the study
scripts, so downloaded files land in the same MNE_DATA cache and are picked up
immediately by the fidelity, robust and UDA runners. Each subject is fetched
individually to bound RAM and to stream honest per-subject progress.
"""
import argparse
import sys
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASHBOARD_DIR.parent
for directory in (str(REPO_ROOT), str(DASHBOARD_DIR)):
    if directory not in sys.path:
        sys.path.insert(0, directory)

import mne  # noqa: E402
from data_pipeline.dataset_fetcher import DATASETS  # noqa: E402
from dataset_status import dataset_status  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Pre-download MOABB EEG datasets into the local MNE_DATA cache.")
    parser.add_argument("--datasets", nargs="+", required=True, choices=sorted(DATASETS))
    parser.add_argument("--subjects", nargs="*", type=int, default=None,
                        help="Optional subject IDs applied to each selected dataset")
    args = parser.parse_args()

    cache_root = Path(mne.get_config("MNE_DATA") or (Path.home() / "mne_data"))
    print(f"[dashboard] MNE_DATA cache: {cache_root}", flush=True)

    failed = []
    for name in args.datasets:
        cls = DATASETS[name]
        ds = cls()
        subjects = args.subjects if args.subjects else list(ds.subject_list)
        print(f"\n=== {name} ({len(subjects)} subject(s) requested, {len(ds.subject_list)} in MOABB) ===", flush=True)
        for i, subject in enumerate(subjects, 1):
            print(f"  [{i}/{len(subjects)}] {name} subject {subject}: downloading/checking...", flush=True)
            try:
                ds.get_data(subjects=[subject])
                print(f"  [{i}/{len(subjects)}] {name} subject {subject}: OK", flush=True)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {str(exc)[:300]}"
                print(f"  [{i}/{len(subjects)}] {name} subject {subject}: FAILED ({msg})", flush=True)
                failed.append((name, subject, msg))
        status = dataset_status().get(name, {})
        print(f"  [{name}] cache now: {status.get('cached_files', 0)} files / "
              f"{status.get('cached_subjects', 0)} subjects", flush=True)

    print(f"\nDONE | datasets={len(args.datasets)} | failed_subjects={len(failed)}", flush=True)
    for name, subject, msg in failed:
        print(f"  FAILED: {name} subject {subject}: {msg}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
