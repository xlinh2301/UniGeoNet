"""Locked dataset manifest loading and SHA256 integrity verification."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def compute_file_sha256(path: Path) -> str:
    """Stream-compute SHA256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_load_manifest(
    manifest_path: str | Path,
    split: str,
    lock_path: str | Path | None = None,
) -> list[dict[str, str]]:
    """Verify manifest integrity against its `.lock.json` and return rows for ``split``."""
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Locked manifest CSV not found: {m_path}")

    l_path = Path(lock_path) if lock_path is not None else m_path.with_name(
        m_path.stem.replace("_manifest", "") + ".lock.json"
    )
    if not l_path.is_file():
        raise FileNotFoundError(f"Split lock file not found: {l_path}")

    lock: dict[str, Any] = json.loads(l_path.read_text(encoding="utf-8"))
    actual_sha = compute_file_sha256(m_path)
    if actual_sha != lock.get("manifest_sha256"):
        raise RuntimeError(
            f"Manifest checksum mismatch for {m_path}: {actual_sha} != {lock.get('manifest_sha256')}"
        )

    split_hashers: dict[str, Any] = defaultdict(hashlib.sha256)
    seen_active_shas: set[str] = set()
    seen_sample_ids: set[str] = set()
    rows_for_split: list[dict[str, str]] = []

    with m_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sp = row["split"]
            if "mask_sha256" in row:
                split_hashers[sp].update(
                    f"{row['sample_id']}:{row['image_sha256']}:{row['mask_sha256']}\n".encode()
                )
            else:
                split_hashers[sp].update(
                    f"{row['sample_id']}:{row['image_sha256']}\n".encode()
                )
            if sp != "excluded":
                if row["image_sha256"] in seen_active_shas:
                    raise RuntimeError(f"Duplicate image SHA256 inside active splits: {row['sample_id']}")
                if row["sample_id"] in seen_sample_ids:
                    raise RuntimeError(f"Duplicate sample_id inside active splits: {row['sample_id']}")
                seen_active_shas.add(row["image_sha256"])
                seen_sample_ids.add(row["sample_id"])
            if sp == split:
                rows_for_split.append(row)

    for sp_name, expected_h in lock.get("split_hashes", {}).items():
        got_h = split_hashers[sp_name].hexdigest()
        if got_h != expected_h:
            raise RuntimeError(f"Split lock hash mismatch for '{sp_name}': {got_h} != {expected_h}")

    if not rows_for_split:
        raise RuntimeError(f"No rows matched split='{split}' in locked manifest {m_path}")
    return rows_for_split
