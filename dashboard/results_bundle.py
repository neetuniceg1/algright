"""
Portable export/import of already-validated study result files.

Generated outputs are git-ignored, so another machine does not receive them via
git clone. This module packages the exact saved CSV/JSON/MD/XLSX/PNG files that
the dashboard reads (with SHA-256 checksums in a manifest) and restores them
into the same relative paths on another machine. No values are generated or
fabricated; files are copied verbatim.
"""
import hashlib
import io
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path

MANIFEST_NAME = "manifest.json"
MAX_BUNDLE_BYTES = 1024 * 1024 * 1024  # 1 GiB safety cap

# Relative roots allowed to be packed/restored. Study results stay strictly
# separated by their own folder names.
ALLOWED_ROOTS = (
    "signal_fidelity_study/tables/",
    "signal_fidelity_study/runs/",
    "robust_eeg_noise_shift_study/tables/",
    "robust_eeg_noise_shift_study/runs/",
    "results_uda/",
    "results/dashboard_last_run.json",
)

UDA_RUN_NAME_RE = re.compile(r"^run_[A-Za-z0-9_\-]+$")
UDA_FIG_NAME_RE = re.compile(r"^fig[0-9A-Za-z_\-]+\.png$")
UDA_EXCEL_NAME_RE = re.compile(r"^results_uda_summary_[0-9A-Za-z_\-]+\.xlsx$")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _allowed_relpath(relpath):
    """Return True only for dashboard-consumed result paths (no traversal)."""
    rel = Path(relpath).as_posix()
    if rel.startswith("/") or "\\" in rel or ".." in rel.split("/"):
        return False
    if rel == "results/dashboard_last_run.json":
        return True
    if not any(rel.startswith(root) for root in ALLOWED_ROOTS if root.endswith("/")):
        return False
    if rel.startswith("results_uda/"):
        parts = rel.split("/")
        name = parts[-1]
        suffix = Path(name).suffix.lower()
        if len(parts) == 2:
            return UDA_EXCEL_NAME_RE.match(name) is not None or suffix in (".csv", ".json", ".md")
        if len(parts) == 3 and UDA_RUN_NAME_RE.match(parts[1]):
            return UDA_FIG_NAME_RE.match(name) is not None or suffix in (".csv", ".json", ".xlsx")
        if len(parts) == 3 and parts[1] == "paper_analysis":
            return suffix in (".csv", ".json", ".md")
        return False
    return Path(rel).suffix.lower() in (".csv", ".json", ".md", ".xlsx", ".png")


def _candidate_paths(repo_root):
    """Collect exact validated result paths referenced by the dashboard."""
    import studies_api

    candidates = set()
    for spec in studies_api.STUDIES.values():
        for relpath, _desc in spec["files"].values():
            candidates.add(Path(relpath).as_posix())

    # Combined UDA workbooks and individual run tables/figures seen in UDA Runs.
    uda_dir = Path(repo_root) / "results_uda"
    if uda_dir.is_dir():
        for path in uda_dir.iterdir():
            if not path.is_file():
                continue
            if UDA_EXCEL_NAME_RE.match(path.name):
                candidates.add(f"results_uda/{path.name}")
        for run_dir in sorted(uda_dir.iterdir()):
            if not run_dir.is_dir() or not UDA_RUN_NAME_RE.match(run_dir.name):
                continue
            for path in run_dir.iterdir():
                if not path.is_file():
                    continue
                if UDA_FIG_NAME_RE.match(path.name) or path.suffix.lower() in (".csv", ".json", ".xlsx"):
                    candidates.add(f"results_uda/{run_dir.name}/{path.name}")

    return sorted(p for p in candidates if _allowed_relpath(p) and (Path(repo_root) / p).is_file())


def build_bundle(repo_root):
    """Return (bytes, summary) for a zip of all available validated result files."""
    repo_root = Path(repo_root)
    paths = _candidate_paths(repo_root)
    buf = io.BytesIO()
    entries = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in paths:
            data = (repo_root / rel).read_bytes()
            zf.writestr(rel, data)
            entries.append({"path": rel, "bytes": len(data), "sha256": _sha256(data)})
        manifest = {
            "format": "eeg-dashboard-results-bundle-v1",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "file_count": len(entries),
            "total_bytes": sum(e["bytes"] for e in entries),
            "files": entries,
        }
        zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2).encode("utf-8"))
    payload = buf.getvalue()
    return payload, {
        "file_count": len(entries),
        "total_bytes": len(payload),
        "raw_bytes": manifest["total_bytes"],
        "created_at": manifest["created_at"],
        "files": entries,
    }


def extract_bundle(data, repo_root):
    """Validate manifest + checksums, then restore files into repo_root."""
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError("Bundle exceeds 1 GiB limit")
    repo_root = Path(repo_root).resolve()
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ValueError("Not a valid zip bundle") from exc

    with zf:
        names = zf.namelist()
        if MANIFEST_NAME not in names:
            raise ValueError("Bundle is missing manifest.json")
        try:
            manifest = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError("Invalid manifest.json") from exc
        entries = manifest.get("files")
        if not isinstance(entries, list):
            raise ValueError("Manifest has no file list")

        # Validate every path and checksum before writing anything.
        checked = []
        for entry in entries:
            rel = entry.get("path") if isinstance(entry, dict) else None
            if not isinstance(rel, str) or not _allowed_relpath(rel):
                raise ValueError(f"Bundle contains disallowed path: {rel!r}")
            if rel in names:
                raw = zf.read(rel)
                expected = entry.get("sha256")
                if expected and _sha256(raw) != expected:
                    raise ValueError(f"Checksum mismatch: {rel}")
                checked.append((rel, raw))
        if not checked:
            raise ValueError("Bundle contains no result files")

        written = 0
        for rel, raw in checked:
            dest = (repo_root / rel).resolve()
            if repo_root not in dest.parents and dest != repo_root:
                raise ValueError(f"Path escapes repository: {rel}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            written += 1
    return {"restored_files": written, "total_bytes": sum(len(raw) for _, raw in checked)}
