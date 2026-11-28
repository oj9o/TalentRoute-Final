"""LAYER 1 - Download the public OULAD files and prove they are the right ones.

Source: Kuzilek, Hlosta & Zdrahal (2015), Open University Learning Analytics
Dataset, UCI Machine Learning Repository, doi:10.24432/C5KK69, CC BY 4.0.

Steps
  1. If all seven CSVs already exist in data/raw/, check their SHA-256 hashes.
  2. Otherwise download the official ZIP, check its hash, extract the CSVs and
     check each CSV hash.
A mismatch stops the pipeline, so nobody silently analyses a changed dataset.
"""

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from .paths import RAW_DIR
from .settings import load_settings


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hash of a file, reading it in 1 MB pieces."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_csv_files(expected_hashes: dict) -> None:
    """Raise an error if any raw CSV is missing or differs from its pinned hash."""
    for name, expected in expected_hashes.items():
        path = RAW_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw file: {path}")
        if sha256_of(path) != expected:
            raise ValueError(f"Checksum mismatch for {name}: the file changed")


def download_archive(url: str, target: Path, expected_hash: str) -> None:
    """Download the ZIP to a temporary name and keep it only if the hash matches."""
    partial = target.with_suffix(".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "TalentRoute course project"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if sha256_of(partial) != expected_hash:
            raise ValueError("Downloaded archive checksum does not match settings.toml")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def extract_csv_files(archive: Path, names: list[str]) -> None:
    """Copy the named CSV files out of the ZIP into data/raw/."""
    with zipfile.ZipFile(archive) as bundle:
        inside = {Path(member).name: member for member in bundle.namelist()}
        for name in names:
            with bundle.open(inside[name]) as source, (RAW_DIR / name).open("wb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)


def download_data() -> str:
    """Make sure data/raw/ holds the verified OULAD CSVs. Return a short status."""
    data_settings = load_settings()["data"]
    expected = data_settings["csv_sha256"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    already_present = all((RAW_DIR / name).is_file() for name in expected)
    if not already_present:
        archive = RAW_DIR / "oulad.zip"
        if not archive.is_file():
            download_archive(data_settings["url"], archive, data_settings["archive_sha256"])
        extract_csv_files(archive, list(expected))

    verify_csv_files(expected)

    manifest = {
        "source": data_settings["url"],
        "citation": "Kuzilek, Hlosta & Zdrahal (2015), doi:10.24432/C5KK69",
        "license": "CC BY 4.0",
        "csv_sha256": expected,
    }
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return f"Verified {len(expected)} OULAD files in {RAW_DIR}"
