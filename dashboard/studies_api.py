"""
Saved-results browser for the three independent EEG studies.

Every endpoint reads only already-validated CSV/JSON/MD files written by the
respective study. No numbers are synthesised, and files from one study are
never mixed with another study's results.
"""
import csv
import json
from pathlib import Path

from flask import Blueprint, abort, jsonify, send_file

REPO_ROOT = Path(__file__).resolve().parent.parent

studies_bp = Blueprint("studies_api", __name__)

STUDIES = {
    "fidelity": {
        "title": "Signal Fidelity Audit",
        "subtitle": "8 datasets - denoising fidelity vs held-out classification",
        "run_name": "20261226_175143_expanded",
        "run_dir": "signal_fidelity_study/runs/20261226_175143_expanded",
        "notes": [
            "Baseline is Raw with prefilter=False; Bandpass+Notch is the traditional reference, followed by Bandpass+Notch+LMS and the DAE blend.",
            "Bandpass+Notch self-comparison fidelity scores (Pearson r = 1, NRMSE = 0) are a declared tautology, not an independent ground-truth result.",
            "OpenBMI and Cho2017 are incomplete in the expanded 8-dataset run due to MemoryError; Ofner2017 has 5 subjects excluded for Zenodo download timeouts.",
        ],
        "files": {
            "summary": ("signal_fidelity_study/tables/completed_8datasets_summary.csv", "Dataset x condition means and standard deviations"),
            "dataset_level": ("signal_fidelity_study/tables/completed_8datasets_dataset_level.csv", "Extended per-dataset metrics"),
            "subject_level": ("signal_fidelity_study/tables/completed_8datasets_subject_level.csv", "Per-subject x condition records"),
            "metadata": ("signal_fidelity_study/tables/completed_8datasets_metadata.csv", "Dataset protocol and subject counts"),
            "exclusions": ("signal_fidelity_study/tables/completed_8datasets_exclusions.csv", "Excluded subjects with reasons"),
            "run_summary": ("signal_fidelity_study/runs/20261226_175143_expanded/study_summary.json", "Run provenance and validation counts"),
        },
        "summary_file": "summary",
        "validation_file": "run_summary",
    },
    "robust": {
        "title": "Robust Denoising under Noise Shift",
        "subtitle": "10 datasets - -5.0 dB reference to -8.0 dB shifted held-out test",
        "run_name": "20261226_232037_shift",
        "run_dir": "robust_eeg_noise_shift_study/runs/20261226_232037_shift",
        "notes": [
            "Held-out test noise increases by 3 dB (-5.0 -> -8.0 dB) with 50 Hz notch and 50 Hz LMS reference; 10 datasets, 3 subjects each.",
            "Clean reference is the original real EEG before synthetic noise injection; Pearson fidelity is computed prior to CAR, which is a declared caveat.",
            "All 13 run-level table validation checks passed and there were 0 subject exclusions.",
        ],
        "files": {
            "overall": ("robust_eeg_noise_shift_study/tables/robust_eeg_10datasets_overall.csv", "Condition-level dataset means"),
            "overall_compact": ("robust_eeg_noise_shift_study/tables/robust_eeg_10datasets_overall_compact.csv", "Compact condition-level view"),
            "summary": ("robust_eeg_noise_shift_study/tables/robust_eeg_10datasets_summary.csv", "Dataset x condition reference/shifted accuracy and fidelity"),
            "subject_level": ("robust_eeg_noise_shift_study/tables/robust_eeg_10datasets_subject_level.csv", "Per-subject x condition records"),
            "noise_diagnostics": ("robust_eeg_noise_shift_study/tables/robust_eeg_10datasets_noise_diagnostics.csv", "Per-subject noise diagnostics"),
            "metadata": ("robust_eeg_noise_shift_study/tables/robust_eeg_10datasets_metadata.csv", "Dataset protocol and subject counts"),
            "exclusions": ("robust_eeg_noise_shift_study/tables/robust_eeg_10datasets_exclusions.csv", "Excluded subjects (empty)"),
            "run_summary": ("robust_eeg_noise_shift_study/runs/20261226_232037_shift/run_summary.json", "Run provenance, noise protocol and validation counts"),
        },
        "summary_file": "summary",
        "validation_file": "run_summary",
    },
    "uda": {
        "title": "Unsupervised Domain Adaptation",
        "subtitle": "Cross-subject motor imagery - source_only, CORAL, MMD, DANN",
        "run_name": "results_uda/paper_analysis",
        "run_dir": "results_uda",
        "notes": [
            "Main comparison is the consistent FBCSP track. The BCI2A Riemann-tangent run is kept separate as a feature-track sensitivity check.",
            "Saved canonical runs currently carry the legacy source_plus_target_adapt scaler; the strict source_only scaler is now the code default and requires a rerun before paper-ready tables are refreshed.",
            "All 34 saved non-synthetic runs used seed=42 and stratified target splitting; 1 exact duplicate run is excluded from canonical selection. No Holm-significant differences were found in the legacy main comparison.",
        ],
        "files": {
            "best_per_dataset": ("results_uda/u100_latest_best_per_dataset.csv", "Latest 100% per-dataset best method and delta vs source_only"),
            "latest_per_method": ("results_uda/u100_latest_per_method.csv", "Latest 100% results for all four methods"),
            "aggregation_validation": ("results_uda/u100_aggregation_validation.csv", "50 aggregation consistency checks"),
            "analysis_summary": ("results_uda/paper_analysis/analysis_summary.json", "Run inventory, canonical roles and strict-scaler availability"),
            "analysis_validation": ("results_uda/paper_analysis/analysis_validation.csv", "Role-level statistical validation checks"),
            "run_selection": ("results_uda/paper_analysis/run_selection.csv", "Duplicate detection and canonical role assignment"),
            "method_ci": ("results_uda/paper_analysis/method_ci_main_100pct_legacy_fbcsp.csv", "Means, SDs and 95% t-CIs (legacy main FBCSP)"),
            "paired_stats": ("results_uda/paper_analysis/paired_stats_main_100pct_legacy_fbcsp.csv", "Wilcoxon, Holm and paired 95% CIs (legacy main FBCSP)"),
            "proportion_effect": ("results_uda/paper_analysis/proportion_effect_main_100pct_legacy_fbcsp.csv", "Target-data availability monotonicity (legacy main FBCSP)"),
            "methods_note": ("results_uda/paper_analysis/methods_and_limitations_en.md", "English methods and disclosed limitations"),
        },
        "summary_file": "best_per_dataset",
        "validation_file": "analysis_validation",
    },
}


def _coerce(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _read_table(path):
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        return [{key: _coerce(val) for key, val in row.items()} for row in reader]


def _read_text(path):
    return path.read_text(encoding="utf-8", errors="replace")


def _read_json(path):
    return json.loads(_read_text(path))


def _file_info(study, key, relpath, description):
    path = REPO_ROOT / relpath
    if not path.is_file():
        return {"key": key, "name": path.name, "description": description,
                "available": False, "bytes": 0,
                "download_url": None}
    return {
        "key": key,
        "name": path.name,
        "description": description,
        "available": True,
        "bytes": path.stat().st_size,
        "download_url": f"/api/studies/{study}/download/{key}",
    }


def _study_payload(name, include_tables=True):
    spec = STUDIES[name]
    files = {
        filekey: _file_info(name, filekey, relpath, description)
        for filekey, (relpath, description) in spec["files"].items()
    }

    provenance = sorted({
        str(row.get("source_run"))
        for filekey, info in files.items()
        if info["available"] and filekey not in ("run_summary", "analysis_summary")
        for row in _load_rows(REPO_ROOT / spec["files"][filekey][0])
        if row.get("source_run") not in (None, "")
    })
    if not provenance:
        provenance = [spec["run_name"]]

    run_summary_path = REPO_ROOT / spec["files"][spec["validation_file"]][0]
    validation = None
    if run_summary_path.suffix == ".json" and run_summary_path.is_file():
        try:
            data = _read_json(run_summary_path)
            validation = data.get("table_validation") if isinstance(data, dict) else None
        except (OSError, ValueError):
            validation = None
    elif run_summary_path.suffix == ".csv":
        rows = _load_rows(run_summary_path)
        flags = [str(r.get("passed", "")).lower() == "true" for r in rows]
        validation = {"checks": len(flags), "passed": sum(flags),
                      "all_passed": bool(flags) and all(flags),
                      "tables": [run_summary_path.name]}

    payload = {
        "study": name,
        "title": spec["title"],
        "subtitle": spec["subtitle"],
        "run_name": spec["run_name"],
        "run_dir": spec["run_dir"],
        "source_runs": provenance,
        "validation": validation,
        "notes": spec["notes"],
        "files": files,
    }
    if include_tables:
        tables = {}
        for filekey, info in files.items():
            if not info["available"]:
                continue
            path = REPO_ROOT / spec["files"][filekey][0]
            if path.suffix == ".csv":
                tables[filekey] = _read_table(path)
            elif path.suffix == ".json":
                tables[filekey] = _read_json(path)
            elif path.suffix == ".md":
                tables[filekey] = _read_text(path)
        payload["tables"] = tables
    return payload


def _load_rows(path):
    if not path.is_file() or path.suffix != ".csv":
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


@studies_bp.route("/api/studies")
def list_studies():
    catalog = []
    for name in ("fidelity", "robust", "uda"):
        payload = _study_payload(name, include_tables=False)
        summary_rows = _load_rows(REPO_ROOT / STUDIES[name]["files"][STUDIES[name]["summary_file"]][0])
        payload["row_counts"] = {
            key: len(_load_rows(REPO_ROOT / STUDIES[name]["files"][key][0]))
            for key in STUDIES[name]["files"]
            if STUDIES[name]["files"][key][0].endswith(".csv")
        }
        payload["datasets"] = sorted({str(r.get("dataset")) for r in summary_rows if r.get("dataset")})
        catalog.append(payload)
    return jsonify({"studies": catalog})


@studies_bp.route("/api/studies/<study>")
def get_study(study):
    if study not in STUDIES:
        abort(404)
    return jsonify(_study_payload(study, include_tables=True))


@studies_bp.route("/api/studies/<study>/download/<filekey>")
def download_study_file(study, filekey):
    if study not in STUDIES or filekey not in STUDIES[study]["files"]:
        abort(404)
    relpath = STUDIES[study]["files"][filekey][0]
    path = (REPO_ROOT / relpath).resolve()
    if not path.is_file() or REPO_ROOT.resolve() not in path.parents:
        abort(404)
    mimetype = "text/markdown" if path.suffix == ".md" else (
        "application/json" if path.suffix == ".json" else "text/csv"
    )
    return send_file(str(path), as_attachment=True, download_name=path.name, mimetype=mimetype)
