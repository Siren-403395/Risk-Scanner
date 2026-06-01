import csv
from pathlib import Path

from scripts.prepare_real_sample_dataset import prepare_real_sample_dataset


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_prepare_real_sample_dataset_generates_manifest_and_template(tmp_path: Path):
    input_dir = tmp_path / "anime" / "real_sample"
    output_dir = tmp_path / "anime" / "real_sample_safe"
    input_dir.mkdir(parents=True)
    (input_dir / "微信图片 01.png").write_bytes(b"png")
    (input_dir / "角色 图 02.WEBP").write_bytes(b"webp")
    (input_dir / "notes.txt").write_text("not an image", encoding="utf-8")

    stats = prepare_real_sample_dataset(input_dir, output_dir)

    manifest_path = Path(str(stats["manifest_path"]))
    opinions_path = Path(str(stats["opinions_template_path"]))
    manifest_rows = _read_csv(manifest_path)
    opinion_rows = _read_csv(opinions_path)
    copied_rows = [row for row in manifest_rows if row["status"] == "copied"]
    skipped_rows = [row for row in manifest_rows if row["status"] == "skipped"]

    assert stats["total_files"] == 3
    assert stats["copied_files"] == 2
    assert stats["skipped_files"] == 1
    assert stats["failed_files"] == 0
    assert manifest_path.name == "real_sample_safe_manifest.csv"
    assert opinions_path.name == "anime_manual_opinions_real_sample.csv"
    assert len(copied_rows) == 2
    assert len(opinion_rows) == 2
    assert skipped_rows[0]["failure_reason"] == "unsupported_extension"

    for row in copied_rows:
        safe_name = row["safe_filename"]
        assert safe_name.isascii()
        assert " " not in safe_name
        assert safe_name.startswith("real_sample_")
        assert Path(row["safe_path"]).exists()

    assert opinion_rows[0]["query_image"].startswith("real_sample_safe/")
    assert opinion_rows[0]["user_opinion"] == ""
