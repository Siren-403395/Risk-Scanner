from pathlib import Path

from src.common.hashing import sha256_file


def test_sha256_file_is_stable(tmp_path: Path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("same bytes", encoding="utf-8")

    assert sha256_file(file_path) == sha256_file(file_path)

