"""
Portable export/import of already-validated study result files.

Generated outputs are git-ignored, so another machine does not receive them via
git clone. This module packages the exact saved CSV/JSON/MD/XLSX/PNG/LOG files
that the dashboard reads (with SHA-256 checksums in a manifest) and restores
them into the same relative paths on another machine. No values are generated or
fabricated; files are copied verbatim.

CLI:
    py -m dashboard.results_bundle export [--out results/results_bundle.zip] [--scope studies|all]
    py -m dashboard.results_bundle import results/results_bundle.zip
"""
import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from datetime import datetime
from pathlib import Path

MANIFEST_NAME = "manifest.json"
MAX_BUNDLE_BYTES = 1024 * 1024 * 1024  # 1 GiB safety cap
MAX_FILE_BYTES = 60 * 1024 * 1024  # skip oversized single files
ALLOWED_EXTS = {".csv", ".json", ".md", ".xlsx", ".png", ".log", ".txt"}

# Relative roots allowed to be packed/restored. Study results stay strictly
# separated by their own folder names.
STUDY_ROOTS = (
    "signal_fidelity_study/runs/",
    "signal_fidelity_study/tables/",
    "signal_fidelity_study/figures/",
    "robust_eeg_noise_shift_study/runs/",
    "robust_eeg_noise_shift_study/tables/",
    "robust_eeg_noise_shift_study/figures/",
    "results_uda/",
    "realtime_lr_rest_controller/runs/",
)
PIPELINE_SCOPE_ALL_ROOTS = ("results/",)
PIPELINE_SINGLE_FILES = (
    "results/dashboard_last_run.json",
    "results/metrics_stage_comparison.csv",
)

UDA_RUN_NAME_RE = re.compile(r"^run_[A-Za-z0-9_\-]+$")
UDA_FIG_NAME_RE = re.compile(r"^fig[0-9A-Za-z_\-]+\.png$")
UDA_EXCEL_NAME_RE = re.compile(r"^results_uda_summary_[0-9A-Za-z_\-]+\.xlsx$")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _allowed_relpath(relpath, scope="studies"):
    """Return True only for dashboard-readable result paths (no traversal)."""
    rel = Path(relpath).as_posix()
    if rel.startswith("/") or "\\" in rel or not rel or ".." in rel.split("/"):
        return False
    if any(part.startswith(".") for part in rel.split("/")):
        return False
    if rel in PIPELINE_SINGLE_FILES:
        return True
    if scope == "all" and any(rel.startswith(root) for root in PIPELINE_SCOPE_ALL_ROOTS):
        return Path(rel).suffix.lower() in ALLOWED_EXTS
    if rel.startswith("results/") and (
        re.fullmatch(r"results/data_preview_[A-Za-z0-9_\-]+\.png", rel)
        or re.fullmatch(r"results/results_(?:all|summary)_[0-9A-Za-z_\-]+\.xlsx", rel)
    ):
        return True
    if not any(rel.startswith(root) for root in STUDY_ROOTS):
        return False
    if Path(rel).suffix.lower() not in ALLOWED_EXTS:
        return False
    # Keep the UDA root tidy: no arbitrary scratch files.
    if rel.startswith("results_uda/"):
        parts = rel.split("/")
        if len(parts) == 2:
            return UDA_EXCEL_NAME_RE.match(parts[1]) is not None or Path(rel).suffix.lower() in (".csv", ".json", ".md", ".log")
        if len(parts) == 3 and (UDA_RUN_NAME_RE.match(parts[1]) or parts[1] == "paper_analysis"):
            return True
        return False
    return True


def _candidate_paths(repo_root, scope="studies"):
    """Collect exact saved result paths, checking canonical study files first."""
    dashboard_dir = str(Path(__file__).resolve().parent)
    if dashboard_dir not in sys.path:
        sys.path.insert(0, dashboard_dir)
    import studies_api

    repo_root = Path(repo_root)
    candidates = []
    seen = set()

    def add(rel):
        if rel in seen or not _allowed_relpath(rel, scope=scope):
            return
        path = repo_root / rel
        if path.is_file() and path.stat().st_size <= MAX_FILE_BYTES:
            seen.add(rel)
            candidates.append(rel)

    for spec in studies_api.STUDIES.values():
        for relpath, _desc in spec["files"].values():
            add(Path(relpath).as_posix())
    for rel in PIPELINE_SINGLE_FILES:
        add(rel)

    roots = list(STUDY_ROOTS) + (list(PIPELINE_SCOPE_ALL_ROOTS) if scope == "all" else [])
    for root in roots:
        folder = repo_root / root
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                add(path.relative_to(repo_root).as_posix())
    if scope == "studies":
        results_dir = repo_root / "results"
        if results_dir.is_dir():
            for path in sorted(results_dir.iterdir()):
                if path.is_file():
                    add(path.relative_to(repo_root).as_posix())

    return candidates


def build_bundle(repo_root, scope="studies"):
    """Return (bytes, summary) for a zip of all available saved result files."""
    if scope not in ("studies", "all"):
        raise ValueError("scope must be 'studies' or 'all'")
    repo_root = Path(repo_root)
    paths = _candidate_paths(repo_root, scope=scope)
    buf = io.BytesIO()
    entries = []
    total_raw = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in paths:
            data = (repo_root / rel).read_bytes()
            if total_raw + len(data) > MAX_BUNDLE_BYTES:
                continue
            zf.writestr(rel, data)
            entries.append({"path": rel, "bytes": len(data), "sha256": _sha256(data)})
            total_raw += len(data)
        manifest = {
            "format": "eeg-dashboard-results-bundle-v1",
            "scope": scope,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "file_count": len(entries),
            "total_bytes": total_raw,
            "files": entries,
        }
        zf.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2).encode("utf-8"))
    payload = buf.getvalue()
    return payload, {
        "file_count": len(entries),
        "total_bytes": len(payload),
        "raw_bytes": total_raw,
        "scope": scope,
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
            if not isinstance(rel, str) or not _allowed_relpath(rel, scope="all"):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export/import portable validated results bundles.")
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export", help="Package saved results into a zip with SHA-256 manifest")
    export.add_argument("--out", default=None, help="Output zip path (default: results/results_bundle_<stamp>.zip)")
    export.add_argument("--scope", choices=("studies", "all"), default="studies",
                        help="studies = 3 studies + controller + key pipeline outputs; all = include every results/ file")
    imp = sub.add_parser("import", help="Restore a bundle after checksum validation")
    imp.add_argument("bundle", help="Path to the .zip bundle")

    repo_root = Path(__file__).resolve().parent.parent
    args = parser.parse_args(argv)
    if args.action == "export":
        payload, summary = build_bundle(repo_root, scope=args.scope)
        out = Path(args.out) if args.out else repo_root / "results" / f"results_bundle_{datetime.now():%Y%m%d_%H%M%S}.zip"
        if not out.is_absolute():
            out = repo_root / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
        print(f"Exported {summary['file_count']} files ({len(payload)} bytes) -> {out}")
        return 0
    bundle_path = Path(args.bundle)
    if not bundle_path.is_absolute():
        bundle_path = Path.cwd() / bundle_path
    if not bundle_path.is_file():
        parser.error(f"Bundle not found: {bundle_path}")
    try:
        result = extract_bundle(bundle_path.read_bytes(), repo_root)
    except ValueError as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 1
    print(f"Imported {result['restored_files']} files ({result['total_bytes']} bytes) into {repo_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
