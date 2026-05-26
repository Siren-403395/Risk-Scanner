from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.common.hashing import sha256_file
from src.retrieval.search_topk import SimilaritySearcher


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
OUTPUT_COLUMNS = [
    "query_image",
    "query_sha256",
    "style_bucket",
    "face_detected",
    "top1_celebrity",
    "top1_face_score",
    "top1_clip_face_score",
    "top1_clip_score",
    "top1_final_score",
    "top1_risk_level",
    "top1_branch_hit_count",
    "top3_candidates",
    "failure_reason",
]


def iter_images(anime_dir: str | Path) -> list[Path]:
    root = Path(anime_dir)
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def candidate_summary(candidates) -> str:
    parts = []
    for candidate in candidates[:3]:
        parts.append(
            f"{candidate.celebrity_name}:"
            f"final={candidate.final_score:.4f},"
            f"risk={candidate.risk_level},"
            f"branches={candidate.branch_hit_count}"
        )
    return " | ".join(parts)


def evaluate(config_path: str, anime_dir: str, top_k: int, style_bucket: str) -> str:
    config = load_config(config_path)
    reports_dir = Path(config["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_csv = reports_dir / "anime_query_results.csv"
    searcher = SimilaritySearcher(config_path)

    rows = []
    for image_path in iter_images(anime_dir):
        candidates = searcher.search(image_path, top_k_celebrities=top_k, style_bucket=style_bucket)
        top1 = candidates[0] if candidates else None
        rows.append(
            {
                "query_image": str(image_path),
                "query_sha256": sha256_file(image_path),
                "style_bucket": style_bucket,
                "face_detected": searcher.last_query_face_detected,
                "top1_celebrity": top1.celebrity_name if top1 else "",
                "top1_face_score": top1.face_score if top1 else "",
                "top1_clip_face_score": top1.clip_face_score if top1 else "",
                "top1_clip_score": top1.clip_score if top1 else "",
                "top1_final_score": top1.final_score if top1 else "",
                "top1_risk_level": top1.risk_level if top1 else "",
                "top1_branch_hit_count": top1.branch_hit_count if top1 else "",
                "top3_candidates": candidate_summary(candidates),
                "failure_reason": searcher.last_failure_reason if not candidates else "",
            }
        )

    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return str(output_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate anime/AI character queries against local celebrity indexes.")
    parser.add_argument("--config", default="configs/dev.yaml", help="Path to YAML config.")
    parser.add_argument("--anime-dir", default="data/sample_subset/anime", help="Directory of anime/AI query images.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K celebrities to keep per query.")
    parser.add_argument(
        "--style-bucket",
        default="anime_3d",
        choices=["real_photo", "semi_real_ai", "anime_3d", "anime_2d"],
        help="Cross-domain fusion style bucket.",
    )
    args = parser.parse_args()

    output_csv = evaluate(args.config, args.anime_dir, args.top_k, args.style_bucket)
    print(f"Wrote anime query evaluation: {output_csv}")


if __name__ == "__main__":
    main()

