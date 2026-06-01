from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path
from typing import Any


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def is_supported_image(path: Path) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def _safe_prefix(prefix: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", prefix.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "file"


def make_safe_filename(original_name: str, prefix: str = "file") -> str:
    suffix = Path(original_name).suffix.lower()
    digest = hashlib.sha256(original_name.encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{_safe_prefix(prefix)}_{digest}{suffix}"


def safe_copy_image(src_path: Path, dst_dir: Path, prefix: str = "sample") -> tuple[Path, dict[str, Any]]:
    source = Path(src_path)
    if not is_supported_image(source):
        raise ValueError(f"Unsupported image extension: {source.suffix}")

    output_dir = Path(dst_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = make_safe_filename(source.name, prefix=prefix)
    safe_path = output_dir / safe_filename
    shutil.copy2(source, safe_path)

    metadata = {
        "original_filename": source.name,
        "original_path": str(source),
        "safe_filename": safe_filename,
        "safe_path": str(safe_path),
        "extension": source.suffix.lower(),
    }
    return safe_path, metadata
