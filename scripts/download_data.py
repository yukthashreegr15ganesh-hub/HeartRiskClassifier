"""
Reproducible downloader for the official UCI Heart Disease (Cleveland) dataset.

Source: https://archive.ics.uci.edu/dataset/45/heart+disease
License: CC BY 4.0 (Creative Commons Attribution 4.0 International)
Creators: Andras Janosi, William Steinbrunn, Matthias Pfisterer, Robert Detrano (1988)
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

UCI_ARCHIVE_ZIP_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
UCI_CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)
UCI_NAMES_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "heart-disease.names"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_from_uci_zip(raw_dir: Path) -> list[str]:
    """Download the official UCI dataset zip archive and extract Cleveland files."""
    req = urllib.request.Request(
        UCI_ARCHIVE_ZIP_URL,
        headers={"User-Agent": "HeartRiskClassifier-Educational-Portfolio/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        zip_bytes = resp.read()

    extracted: list[str] = []
    targets = {"processed.cleveland.data", "heart-disease.names", "cleveland.data"}
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for member in zf.namelist():
            basename = Path(member).name
            if basename in targets:
                out_path = raw_dir / basename
                out_path.write_bytes(zf.read(member))
                extracted.append(basename)
    return extracted


def download_direct_files(raw_dir: Path) -> list[str]:
    """Fallback direct download from UCI ML repository endpoints."""
    downloaded: list[str] = []
    for url, filename in [
        (UCI_CLEVELAND_URL, "processed.cleveland.data"),
        (UCI_NAMES_URL, "heart-disease.names"),
    ]:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "HeartRiskClassifier-Educational-Portfolio/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            (raw_dir / filename).write_bytes(resp.read())
        downloaded.append(filename)
    return downloaded


def write_attribution(raw_dir: Path, files: list[str], method: str) -> None:
    checksums = {
        name: sha256_file(raw_dir / name)
        for name in files
        if (raw_dir / name).exists()
    }
    metadata = {
        "dataset_name": "Heart Disease (Cleveland Subset)",
        "uci_id": 45,
        "source_url": "https://archive.ics.uci.edu/dataset/45/heart+disease",
        "doi": "10.24432/C52P4X",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "creators": [
            "Andras Janosi, M.D. (Hungarian Institute of Cardiology, Budapest)",
            "William Steinbrunn, M.D. (University Hospital, Zurich, Switzerland)",
            "Matthias Pfisterer, M.D. (University Hospital, Basel, Switzerland)",
            "Robert Detrano, M.D., Ph.D. (V.A. Medical Center, Long Beach and Cleveland Clinic Foundation)",
        ],
        "download_method": method,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "files_sha256": checksums,
    }
    (raw_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    attribution_md = """# Dataset Attribution & License

- **Dataset**: Heart Disease (UCI Machine Learning Repository, ID 45)
- **Primary Subset Used**: Cleveland (`processed.cleveland.data`)
- **Source URL**: https://archive.ics.uci.edu/dataset/45/heart+disease
- **DOI**: 10.24432/C52P4X
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Citation**:
  Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.

This dataset is preserved unmodified in `data/raw/` for reproducibility and transparency.
"""
    (raw_dir / "ATTRIBUTION.md").write_text(attribution_md, encoding="utf-8")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cleveland_path = RAW_DIR / "processed.cleveland.data"
    names_path = RAW_DIR / "heart-disease.names"

    if cleveland_path.exists() and names_path.exists():
        print(f"Raw dataset already present in {RAW_DIR}")
        return

    try:
        files = download_from_uci_zip(RAW_DIR)
        method = f"uci_zip:{UCI_ARCHIVE_ZIP_URL}"
    except Exception as exc:
        print(f"ZIP download failed ({exc}); trying direct endpoints...")
        files = download_direct_files(RAW_DIR)
        method = "uci_direct_endpoints"

    if not cleveland_path.exists():
        raise RuntimeError("Failed to download processed.cleveland.data from UCI.")

    write_attribution(RAW_DIR, files, method)
    line_count = sum(1 for _ in cleveland_path.read_text(encoding="utf-8").splitlines() if _.strip())
    print(f"Downloaded {files} to {RAW_DIR} ({line_count} records in processed.cleveland.data)")


if __name__ == "__main__":
    main()
