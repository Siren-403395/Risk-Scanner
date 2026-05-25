from __future__ import annotations

import uuid
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

from src.common.hashing import sha256_file
from src.common.logger import get_logger


LOGGER = get_logger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _is_valid_image(path: Path) -> tuple[bool, str | None]:
    try:
        with Image.open(path) as image:
            image.verify()
        return True, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, str(exc)


def build_star_manifest(stars_dir: str | Path, output_csv: str | Path) -> pd.DataFrame:
    stars_path = Path(stars_dir)
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    if not stars_path.exists():
        LOGGER.warning("Stars directory does not exist: %s", stars_path)
        df = pd.DataFrame(columns=["image_id", "celebrity_name", "file_path", "sha256"])
        df.to_csv(output_path, index=False)
        return df

    for image_path in sorted(stars_path.glob("*/*")):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS or not image_path.is_file():
            continue

        valid, reason = _is_valid_image(image_path)
        if not valid:
            LOGGER.warning("Skipping invalid image %s: %s", image_path, reason)
            continue

        sha256 = sha256_file(image_path)
        rows.append(
            {
                "image_id": f"star_{uuid.uuid5(uuid.NAMESPACE_URL, str(image_path.resolve()))}",
                "celebrity_name": image_path.parent.name,
                "file_path": str(image_path),
                "sha256": sha256,
            }
        )

    df = pd.DataFrame(rows, columns=["image_id", "celebrity_name", "file_path", "sha256"])
    df.to_csv(output_path, index=False)
    LOGGER.info("Wrote star manifest with %d images to %s", len(df), output_path)
    return df

