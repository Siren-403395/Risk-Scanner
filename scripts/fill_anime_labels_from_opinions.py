from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


LABEL_COLUMNS = [
    "query_image",
    "style_bucket",
    "expected_candidate",
    "human_likeness_level",
    "should_review",
    "notes",
]
LOG_COLUMNS = [
    "query_image",
    "parse_status",
    "expected_candidate",
    "human_likeness_level",
    "should_review",
    "warning",
]
LOG_PATH = Path("artifacts/reports/anime_label_fill_log.csv")

CELEBRITY_KEYWORDS = [
    ("fan_bingbing", ["范冰冰"]),
    ("hou_minghao", ["侯明昊"]),
    ("song_weilong", ["宋威龙"]),
    ("yangmi", ["杨幂"]),
    ("zhang_linghe", ["张凌赫"]),
    ("zhao_liying", ["赵丽颖"]),
]


def contains_any(text: str, keywords: list[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def infer_style_bucket(query_image: str) -> str:
    lowered = query_image.lower().replace("\\", "/")
    if "semi_real_ai" in lowered or "semi_real" in lowered:
        return "semi_real_ai"
    if "anime_3d" in lowered or "3d" in lowered:
        return "anime_3d"
    if "anime_2d" in lowered or "2d" in lowered:
        return "anime_2d"
    if "hard_negative" in lowered:
        return "hard_negative"
    if "real_photo" in lowered:
        return "real_photo"
    return "unknown"


def infer_expected_candidate(opinion: str) -> tuple[str, str | None]:
    for candidate, keywords in CELEBRITY_KEYWORDS:
        if contains_any(opinion, keywords):
            return candidate, None

    if contains_any(opinion, ["不像任何明星", "无明显明星联想", "普通原创角色"]):
        return "none", None
    if "不像" in opinion and not contains_any(opinion, ["有点像", "像谁"]):
        return "none", None
    if contains_any(opinion, ["不确定", "说不准", "有点像但不知道像谁", "不知道像谁"]):
        return "unsure", None
    return "unsure", "expected_candidate requires manual confirmation"


def infer_human_likeness_level(opinion: str) -> tuple[str, str | None]:
    if contains_any(opinion, ["无法判断", "脸太小", "图太糊", "遮挡", "二次元太强", "五官信息太少", "多人脸"]):
        return "unable_to_assess", None
    if contains_any(opinion, ["明显像", "很像", "高风险", "强烈联想到"]):
        return "strong_likeness_high_risk", None
    if contains_any(opinion, ["值得复核", "灰区", "有撞脸风险", "建议复核", "人工复核", "需要复核"]):
        return "review_worthy_likeness", None
    if contains_any(opinion, ["不像任何明星", "没有明显相似", "普通原创", "可以通过"]):
        return "clear_not_similar", None
    if contains_any(opinion, ["有点像", "部分特征像", "发型像", "脸型像", "气质像", "妆造像", "眉眼"]):
        return "some_shared_traits", None
    if "不像" in opinion:
        return "clear_not_similar", None
    return "unsure", "human_likeness_level requires manual confirmation"


def infer_should_review(opinion: str, human_likeness_level: str) -> str:
    if human_likeness_level in {"strong_likeness_high_risk", "review_worthy_likeness", "unable_to_assess", "unsure"}:
        return "yes"
    if human_likeness_level == "some_shared_traits":
        if contains_any(opinion, ["风险不高", "椋庨櫓涓嶉珮"]):
            return "no"
        if contains_any(opinion, ["建议复核", "需要看", "灰区", "风险", "需要复核", "人工复核"]):
            return "yes"
        return "no"
    return "no"


def parse_opinion(query_image: str, opinion: str) -> tuple[dict[str, str], dict[str, str]]:
    expected_candidate, candidate_warning = infer_expected_candidate(opinion)
    human_likeness_level, likeness_warning = infer_human_likeness_level(opinion)
    should_review = infer_should_review(opinion, human_likeness_level)
    warnings = [warning for warning in [candidate_warning, likeness_warning] if warning]
    parse_status = "parsed_with_warning" if warnings else "parsed_successfully"
    notes = opinion.strip()
    if warnings:
        notes = f"{notes}；需要人工确认"

    row = {
        "query_image": query_image,
        "style_bucket": infer_style_bucket(query_image),
        "expected_candidate": expected_candidate,
        "human_likeness_level": human_likeness_level,
        "should_review": should_review,
        "notes": notes,
    }
    log_row = {
        "query_image": query_image,
        "parse_status": parse_status,
        "expected_candidate": expected_candidate,
        "human_likeness_level": human_likeness_level,
        "should_review": should_review,
        "warning": " | ".join(warnings),
    }
    return row, log_row


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{column: row.get(column, "") for column in columns} for row in rows])


def has_nonempty_label(row: dict[str, str]) -> bool:
    return any((row.get(column) or "").strip() for column in LABEL_COLUMNS if column != "query_image")


def merge_labels(
    opinion_rows: list[dict[str, str]],
    existing_rows: list[dict[str, str]],
    overwrite: bool,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, int]]:
    labels_by_query = {
        (row.get("query_image") or "").strip(): {column: row.get(column, "") for column in LABEL_COLUMNS}
        for row in existing_rows
        if (row.get("query_image") or "").strip()
    }
    ordered_queries = [query for query in labels_by_query]
    log_rows: list[dict[str, str]] = []
    stats = {
        "total_opinions": 0,
        "parsed_successfully": 0,
        "parsed_with_warning": 0,
        "updated_rows": 0,
        "skipped_existing_rows": 0,
    }

    for opinion_row in opinion_rows:
        query_image = (opinion_row.get("query_image") or "").strip()
        opinion = (opinion_row.get("user_opinion") or "").strip()
        if not query_image:
            continue
        stats["total_opinions"] += 1
        parsed_row, log_row = parse_opinion(query_image, opinion)
        stats[log_row["parse_status"]] += 1

        existing = labels_by_query.get(query_image)
        if existing is not None and has_nonempty_label(existing) and not overwrite:
            stats["skipped_existing_rows"] += 1
            log_row = {
                **log_row,
                "parse_status": "skipped_existing",
                "warning": "existing non-empty label kept; use --overwrite to replace",
            }
            log_rows.append(log_row)
            continue

        if query_image not in labels_by_query:
            ordered_queries.append(query_image)
        labels_by_query[query_image] = parsed_row
        stats["updated_rows"] += 1
        log_rows.append(log_row)

    merged_rows = [labels_by_query[query] for query in ordered_queries]
    return merged_rows, log_rows, stats


def fill_labels(opinions_path: str | Path, labels_path: str | Path, overwrite: bool = False) -> dict[str, int]:
    opinions = read_csv_rows(Path(opinions_path))
    existing = read_csv_rows(Path(labels_path))
    labels, logs, stats = merge_labels(opinions, existing, overwrite)
    write_csv_rows(Path(labels_path), labels, LABEL_COLUMNS)
    write_csv_rows(LOG_PATH, logs, LOG_COLUMNS)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill anime_labels.csv from manual opinion text.")
    parser.add_argument("--opinions", default="data/sample_subset/anime_manual_opinions.csv")
    parser.add_argument("--labels", default="data/sample_subset/anime_labels.csv")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing non-empty labels.")
    args = parser.parse_args()

    stats = fill_labels(args.opinions, args.labels, overwrite=args.overwrite)
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"log_path: {LOG_PATH}")


if __name__ == "__main__":
    main()
