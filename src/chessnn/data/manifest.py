# SPDX-License-Identifier: GPL-3.0-or-later
"""Dataset manifests and checksums."""

import hashlib
import json
from pathlib import Path

MANIFEST_NAME = "manifest.json"


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def write_manifest(folder: Path, manifest: dict) -> Path:
    path = Path(folder) / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    return path


def read_manifest(folder: Path) -> dict:
    return json.loads((Path(folder) / MANIFEST_NAME).read_text())


def verify_files(folder: Path, manifest: dict | None = None) -> list[str]:
    """Check every file listed in the manifest against its sha256. Returns problems."""
    folder = Path(folder)
    manifest = manifest or read_manifest(folder)
    problems = []
    for entry in manifest.get("files", []):
        path = folder / entry["path"]
        if not path.exists():
            problems.append(f"missing {entry['path']}")
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"checksum mismatch {entry['path']}")
    return problems
