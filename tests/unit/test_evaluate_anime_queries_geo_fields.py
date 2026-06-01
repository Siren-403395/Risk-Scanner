import csv
from pathlib import Path

from scripts import evaluate_anime_queries


def test_output_columns_include_geo_fields():
    assert "top1_geo_attr_score" in evaluate_anime_queries.OUTPUT_COLUMNS
    assert "top1_geo_quality" in evaluate_anime_queries.OUTPUT_COLUMNS
    assert "top1_geo_branch_hit" in evaluate_anime_queries.OUTPUT_COLUMNS


def test_csv_writer_accepts_geo_fields(tmp_path: Path):
    output_csv = tmp_path / "anime_query_results.csv"
    row = {column: "" for column in evaluate_anime_queries.OUTPUT_COLUMNS}
    row.update(
        {
            "query_image": "anime.jpg",
            "top1_geo_attr_score": 0.75,
            "top1_geo_quality": "partial",
            "top1_geo_branch_hit": True,
        }
    )

    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=evaluate_anime_queries.OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerow(row)

    content = output_csv.read_text(encoding="utf-8")
    header = content.splitlines()[0].split(",")
    assert "top1_geo_attr_score" in header
    assert "top1_geo_quality" in header
    assert "top1_geo_branch_hit" in header
