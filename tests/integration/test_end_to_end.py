from pathlib import Path

import pytest

from src.data.build_manifest import build_star_manifest


def test_end_to_end_smoke_manifest_or_skip(tmp_path: Path):
    stars_dir = Path("data/sample_subset/stars")
    if not stars_dir.exists() or not any(stars_dir.glob("*/*")):
        pytest.skip("No local celebrity sample images found; skipping MVP smoke test.")

    manifest = build_star_manifest(stars_dir, tmp_path / "star_manifest.csv")
    assert not manifest.empty
    assert {"image_id", "celebrity_name", "file_path", "sha256"}.issubset(manifest.columns)

