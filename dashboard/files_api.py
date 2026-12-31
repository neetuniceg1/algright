"""
Safe file, saved-run and data-inspection API for the dashboard.

Gives the UI terminal-equivalent access to every generated output folder while
keeping reads confined to explicitly allowlisted roots. Study folders stay
separate; no file is ever written by this blueprint (except launching the
allowlisted read-only view_data.py CLI via the shared command launcher).
"""
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from flask import Blueprint, abort, jsonify, request, send_file

import dataset_status
from data_pipeline.dataset_fetcher import DATASETS

REPO_ROOT = Path(__file__).resolve().parent.parent
files_bp = Blueprint("files_api", __name__)

ROOT_DOCS = (
    "README.md",
    "Paper_Tables_Filled.md",
    "Viva_Questions_Answers.xlsx",
    "requirements.txt",
    "config.py",
)

RUN_GROUPS = {
    "fidelity": ("signal_fidelity_study/runs", re.compile(r"^\d{8}_\d{6}_")),
    "robust": ("robust_eeg_noise_shift_study/runs", re.compile(r"^\d{8}_\d{6}_")),
    "uda": ("results_uda", re.compile(r"^run_[A-Za-z0-9_\-]+$")),
    "pipeline": ("results", re.compile(r"^run_[A-Za-z0-9_\-]+$")),
    "controller": ("realtime_lr_rest_controller/runs", re.compile(r"^phase1_[A-Za-z0-9_\-]+$")),
}

PREVIEW_EXTS = {".csv", ".json", ".md", ".txt", ".log", ".py"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif"}
RAW_EEG_EXTS = {".edf", ".bdf", ".fif", ".set", ".vhdr", ".gdf"}
MAX_PREVIEW_BYTES = 512 * 1024
MAX_PREVIEW_ROWS = 250
MAX_ENTRIES = 500


def _root_map():
    roots = {
        "results": REPO_ROOT / "results",
        "results_uda": REPO_ROOT / "results_uda",
        "fidelity": REPO_ROOT / "signal_fidelity_study",
        "robust": REPO_ROOT / "robust_eeg_noise_shift_study",
        "controller": REPO_ROOT / "realtime_lr_rest_controller",
    }
    roots["mne_data"] = dataset_status.cache_root()
    return roots


def _safe_path(raw):
    """Resolve a repo-relative path or an MNE_DATA absolute path safely."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip().replace("/", os.sep)
    parts = Path(text).parts
    if any(p in ("..", ".git") or p.startswith(".") and p != "." for p in parts):
        return None
    candidate = Path(text) if os.path.isabs(text) else (REPO_ROOT / text)
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    roots = _root_map()
    for key, root in roots.items():
        if key == "mne_data":
            try:
                root_resolved = root.resolve()
            except OSError:
                continue
            if resolved == root_resolved or root_resolved in resolved.parents:
                return resolved, key
        else:
            try:
                root_resolved = root.resolve()
            except OSError:
                continue
            if root_resolved in resolved.parents:
                return resolved, key
    if not os.path.isabs(text):
        for doc in ROOT_DOCS:
            if text == doc or (REPO_ROOT / doc).resolve() == resolved:
                return resolved, "docs"
    return None


def _display_path(path, root_key):
    if root_key in ("mne_data", "docs"):
        return str(path)
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _folder_stats(folder):
    if not folder.is_dir():
        return 0, 0
    count = 0
    size = 0
    for entry in folder.rglob("*"):
        if entry.is_file() and not entry.name.startswith("."):
            count += 1
            try:
                size += entry.stat().st_size
            except OSError:
                pass
    return count, size


@files_bp.route("/api/files/roots")
def api_files_roots():
    roots = _root_map()
    labels = {
        "results": "Original pipeline results (results/)",
        "results_uda": "UDA cross-subject results (results_uda/)",
        "fidelity": "Signal fidelity study",
        "robust": "Robust noise-shift study",
        "controller": "Real-time LR/Rest controller",
        "mne_data": "MOABB raw EEG cache (MNE_DATA)",
    }
    catalog = {}
    for key, path in roots.items():
        count, size = _folder_stats(path)
        catalog[key] = {
            "key": key,
            "label": labels[key],
            "path": str(path),
            "exists": path.is_dir(),
            "files": count,
            "mb": round(size / (1024 * 1024), 1),
        }
    catalog["docs"] = {
        "key": "docs",
        "label": "Root deliverables & configuration",
        "path": str(REPO_ROOT),
        "exists": True,
        "files": len([d for d in ROOT_DOCS if (REPO_ROOT / d).is_file()]),
        "mb": 0.0,
    }
    return jsonify({"roots": catalog, "root_docs": list(ROOT_DOCS)})


@files_bp.route("/api/files/runs")
def api_files_runs():
    group = request.args.get("group", "fidelity")
    if group not in RUN_GROUPS:
        abort(400)
    rel_dir, pattern = RUN_GROUPS[group]
    folder = REPO_ROOT / rel_dir
    runs = []
    if folder.is_dir():
        for entry in folder.iterdir():
            if not entry.is_dir() or not pattern.match(entry.name):
                continue
            count, size = _folder_stats(entry)
            try:
                mtime = datetime.fromtimestamp(entry.stat().st_mtime).isoformat(timespec="seconds")
            except OSError:
                mtime = None
            config = {}
            cfg_path = entry / "config.json"
            if cfg_path.is_file() and cfg_path.stat().st_size < MAX_PREVIEW_BYTES:
                try:
                    loaded = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(loaded, dict):
                        config = {
                            k: loaded[k] for k in
                            ("mode", "dataset", "datasets", "protocol", "scaler_fit",
                             "feature_kind", "seed", "reference_snr_db", "shift_db", "notch_freq")
                            if k in loaded
                        }
                except (OSError, ValueError):
                    config = {}
            runs.append({
                "group": group,
                "name": entry.name,
                "rel": entry.relative_to(REPO_ROOT).as_posix(),
                "files": count,
                "mb": round(size / (1024 * 1024), 2),
                "modified": mtime,
                "config": config,
            })
    runs.sort(key=lambda r: r["name"], reverse=True)
    return jsonify({"group": group, "runs": runs})


@files_bp.route("/api/files/browse")
def api_files_browse():
    root_key = request.args.get("root", "results")
    roots = _root_map()
    if root_key == "docs":
        return jsonify({
            "root": "docs",
            "sub": "",
            "dirs": [],
            "files": [
                {
                    "name": doc,
                    "rel": doc,
                    "bytes": (REPO_ROOT / doc).stat().st_size if (REPO_ROOT / doc).is_file() else 0,
                    "kind": "csv" if doc.endswith(".csv") else "json" if doc.endswith(".json") else "text",
                    "download_url": f"/api/files/download?path={doc}",
                    "preview_url": f"/api/files/preview?path={doc}",
                }
                for doc in ROOT_DOCS if (REPO_ROOT / doc).is_file()
            ],
        })
    if root_key not in roots or not roots[root_key].is_dir():
        abort(404)
    sub = request.args.get("sub", "")
    if sub:
        if root_key == "mne_data":
            candidate = (roots[root_key] / sub).resolve()
            root_resolved = roots[root_key].resolve()
            if root_resolved not in candidate.parents or not candidate.is_dir():
                abort(404)
            folder = candidate
        else:
            resolved = _safe_path(f"{root_key}/{sub}")
            if not resolved or resolved[1] != root_key or not resolved[0].is_dir():
                abort(404)
            folder = resolved[0]
    else:
        folder = roots[root_key].resolve()

    dirs = []
    files = []
    try:
        entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        abort(404)
    for entry in entries[:MAX_ENTRIES]:
        if entry.name.startswith("."):
            continue
        try:
            rel = _display_path(entry, root_key)
        except ValueError:
            continue
        if entry.is_dir():
            count, size = _folder_stats(entry)
            dirs.append({"name": entry.name, "rel": rel,
                         "files": count, "mb": round(size / (1024 * 1024), 2)})
        elif entry.is_file():
            suffix = entry.suffix.lower()
            kind = "image" if suffix in IMAGE_EXTS else (
                "table" if suffix == ".csv" else "json" if suffix == ".json" else "text")
            files.append({
                "name": entry.name,
                "rel": rel,
                "bytes": entry.stat().st_size,
                "kind": kind,
                "download_url": f"/api/files/download?path={__import__('urllib.parse', fromlist=['quote']).quote(rel, safe='')}",
                "preview_url": f"/api/files/preview?path={__import__('urllib.parse', fromlist=['quote']).quote(rel, safe='')}",
            })
    return jsonify({"root": root_key, "sub": sub, "dirs": dirs, "files": files})


@files_bp.route("/api/files/download")
def api_files_download():
    resolved = _safe_path(request.args.get("path", ""))
    if not resolved or not resolved[0].is_file():
        abort(404)
    path, _ = resolved
    return send_file(str(path), as_attachment=True, download_name=path.name)


@files_bp.route("/api/files/preview")
def api_files_preview():
    resolved = _safe_path(request.args.get("path", ""))
    if not resolved or not resolved[0].is_file():
        abort(404)
    path, _ = resolved
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTS:
        return send_file(str(path), mimetype="image/png" if suffix == ".png" else None)
    if suffix not in PREVIEW_EXTS or path.stat().st_size > MAX_PREVIEW_BYTES:
        return jsonify({"type": "binary", "name": path.name,
                        "bytes": path.stat().st_size,
                        "download_url": f"/api/files/download?path={path}"})
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".csv":
        reader = csv.DictReader(text.splitlines())
        rows = []
        for idx, row in enumerate(reader):
            if idx >= MAX_PREVIEW_ROWS:
                break
            rows.append({k: ("" if v is None else v) for k, v in row.items()})
        return jsonify({"type": "table", "name": path.name, "rows": rows,
                        "truncated": len(text.splitlines()) > MAX_PREVIEW_ROWS + 1})
    if suffix == ".json":
        try:
            data = json.loads(text)
            return jsonify({"type": "json", "name": path.name, "data": data})
        except ValueError:
            pass
    return jsonify({"type": "text", "name": path.name,
                    "text": text[:MAX_PREVIEW_BYTES],
                    "truncated": len(text) > MAX_PREVIEW_BYTES})


@files_bp.route("/api/files/cache-files")
def api_files_cache_files():
    dataset = request.args.get("dataset", "")
    if dataset not in dataset_status.CACHE_SPECS:
        abort(400)
    folder_name, pattern, _per_subject = dataset_status.CACHE_SPECS[dataset]
    folder = dataset_status.cache_root() / folder_name
    regex = re.compile(pattern)
    files = []
    if folder.is_dir():
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.name.startswith(".") or not regex.match(path.name):
                continue
            from urllib.parse import quote
            files.append({
                "name": path.name,
                "path": str(path),
                "bytes": path.stat().st_size,
                "inspectable": path.suffix.lower() in RAW_EEG_EXTS,
                "download_url": f"/api/files/download?path={quote(str(path), safe='')}",
            })
    return jsonify({"dataset": dataset, "folder": str(folder), "files": files})


def _shared_launch_command():
    """Return _launch_command from the already-loaded backend instance.

    Importing ``backend`` directly would create a second module instance when
    the server runs as ``python dashboard/backend.py``, splitting command state.
    """
    candidates = ["__main__"]
    if __package__:
        candidates.append(f"{__package__}.backend")
    candidates += ["backend", "dashboard.backend"]
    for name in candidates:
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "_launch_command"):
            return mod._launch_command
    from backend import _launch_command
    return _launch_command


@files_bp.route("/api/data-inspect/run", methods=["POST"])
def api_data_inspect_run():
    """Launch the allowlisted view_data.py inspection CLI with validated args."""
    _launch_command = _shared_launch_command()

    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "dataset")
    extra = []
    if mode == "list":
        extra = ["--list"]
        label = "Inspect datasets (--list)"
    elif mode == "dataset":
        dataset = payload.get("dataset")
        if dataset not in DATASETS:
            return jsonify({"error": "Unknown dataset"}), 400
        try:
            subject = int(payload.get("subject", 1))
            trial = int(payload.get("trial", 0))
            channel = int(payload.get("channel", 0))
        except (TypeError, ValueError):
            return jsonify({"error": "subject, trial and channel must be integers"}), 400
        if not (1 <= subject <= 200 and 0 <= trial <= 10000 and 0 <= channel <= 512):
            return jsonify({"error": "Inspection indices out of range"}), 400
        extra = ["--dataset", dataset, "--subject", str(subject),
                 "--trial", str(trial), "--channel", str(channel)]
        label = f"Inspect {dataset} subject {subject} trial {trial} ch {channel}"
    elif mode == "file":
        resolved = _safe_path(payload.get("file", ""))
        if not resolved or resolved[1] != "mne_data" or not resolved[0].is_file():
            return jsonify({"error": "Select a valid cached raw EEG file"}), 400
        path = resolved[0]
        if path.suffix.lower() not in RAW_EEG_EXTS:
            return jsonify({"error": f"Unsupported raw EEG format: {path.suffix}"}), 400
        extra = ["--file", str(path)]
        seconds = payload.get("seconds")
        if seconds not in (None, ""):
            try:
                sec = float(seconds)
            except (TypeError, ValueError):
                return jsonify({"error": "seconds must be a number"}), 400
            if not (0 < sec <= 3600):
                return jsonify({"error": "seconds must be in (0, 3600]"}), 400
            extra += ["--seconds", str(sec)]
        label = f"Inspect raw file {path.name}"
    else:
        return jsonify({"error": "Unknown inspection mode"}), 400

    cmd = [sys.executable, "view_data.py", *extra]
    result, status = _launch_command(cmd, label, "module:view_data", preset_id="view_data_custom")
    return jsonify(result), status


@files_bp.route("/api/files/open", methods=["POST"])
def api_files_open():
    """Open an allowlisted output folder/file in the OS file manager (local tool)."""
    payload = request.get_json(silent=True) or {}
    raw = payload.get("path", "")
    resolved = _safe_path(raw)
    if not resolved or not resolved[0].exists():
        abort(404)
    path = resolved[0]
    try:
        if os.name == "nt":
            os.startfile(str(path))  # noqa: S606 - local dashboard, allowlisted path only
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError as exc:
        return jsonify({"error": f"Could not open: {exc}"}), 500
    return jsonify({"opened": str(path)})
