from __future__ import annotations

import hashlib
import os
from pathlib import Path

from istots.llama_mmproj import DEFAULT_MIN_PIXELS

DERIVED_MMPROJ_ROOT_ENV = "ISTOTS_DERIVED_MMPROJ_DIR"
# Increment when the materialization algorithm changes.
MMPROJ_DERIVATION_VERSION = "1"


def default_derived_mmproj_root() -> Path:
    configured = os.environ.get(DERIVED_MMPROJ_ROOT_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return (cache / "istots" / "derived" / "mmproj").expanduser().resolve()


def resolve_derived_mmproj_output_path(
    *,
    base_mmproj: Path,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    derived_root: Path | None = None,
) -> Path:
    if min_pixels <= 0:
        raise ValueError("min_pixels must be positive")
    with base_mmproj.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    root = (derived_root or default_derived_mmproj_root()).expanduser().resolve()
    return (
        root
        / source_hash
        / f"v{MMPROJ_DERIVATION_VERSION}"
        / f"mmproj.minpix{min_pixels}.gguf"
    )
