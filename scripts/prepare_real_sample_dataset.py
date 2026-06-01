from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.safe_paths import is_supported_image


MANIFEST_COLUMNS = [
    "original_filename",
    "original_path",
    "safe_filename",
    "safe_path",
    "extension",
    "status",
    "failure_reason",
]
OPINION_COLUMNS = ["query_image", "user_opinion"]


def _safe_sequential_name(index: int, extension: str) -> str:
    return f"real_sample_{index:03d}{extension.lower()}"


def _relative_query_image(safe_path: Path, anime_root: Path) -> str:
    return safe_path.relative_to(anime_root).as_posix()


def prepare_real_sample_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    manifest_path: str | Path | None = None,
    opinions_template_path: str | Path | None = None,
) -> dict[str, int | str]:
    source_root = Path(input_dir)
    safe_root = Path(output_dir)
    anime_root = safe_root.parent
    manifest = Path(manifest_path) if manifest_path else anime_root / f"{safe_root.name}_manifest.csv"
    opinions_template = (
        Path(opinions_template_path)
        if opinions_template_path
        else anime_root.parent / "anime_manual_opinions_real_sample.csv"
    )

    safe_root.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    opinions_template.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    opinion_rows: list[dict[str, str]] = []
    stats = {
        "total_files": 0,
        "copied_files": 0,
        "skipped_files": 0,
        "failed_files": 0,
        "manifest_path": str(manifest),
        "opinions_template_path": str(opinions_template),
    }

    if not source_root.exists():
        stats["failed_files"] = 1
        rows.append(
            {
                "original_filename": "",
                "original_path": str(source_root),
                "safe_filename": "",
                "safe_path": "",
                "extension": "",
                "status": "failed",
                "failure_reason": "input_dir_not_found",
            }
        )
    else:
        image_index = 1
        for source_path in sorted(path for path in source_root.rglob("*") if path.is_file()):
            stats["total_files"] += 1
            extension = source_path.suffix.lower()
            base_row = {
                "original_filename": source_path.name,
                "original_path": str(source_path),
                "safe_filename": "",
                "safe_path": "",
                "extension": extension,
                "status": "",
                "failure_reason": "",
            }

            if not is_supported_image(source_path):
                stats["skipped_files"] += 1
                rows.append({**base_row, "status": "skipped", "failure_reason": "unsupported_extension"})
                continue

            safe_filename = _safe_sequential_name(image_index, extension)
            image_index += 1
            safe_path = safe_root / safe_filename
            try:
                shutil.copy2(source_path, safe_path)
            except Exception as exc:
                stats["failed_files"] += 1
                rows.append({**base_row, "safe_filename": safe_filename, "safe_path": str(safe_path), "status": "failed", "failure_reason": str(exc)})
                continue

            stats["copied_files"] += 1
            rows.append(
                {
                    **base_row,
                    "safe_filename": safe_filename,
                    "safe_path": str(safe_path),
                    "status": "copied",
                }
            )
            opinion_rows.append(
                {
                    "query_image": _relative_query_image(safe_path, anime_root),
                    "user_opinion": "",
                }
            )

    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    with opinions_template.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OPINION_COLUMNS)
        writer.writeheader()
        writer.writerows(opinion_rows)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy real_sample images to ASCII-safe filenames for evaluation.")
    parser.add_argument("--input-dir", required=True, help="Directory containing original real_sample images.")
    parser.add_argument("--output-dir", required=True, help="Directory for ASCII-safe copied images.")
    parser.add_argument("--manifest", default=None, help="Optional manifest CSV path.")
    parser.add_argument("--opinions-template", default=None, help="Optional manual opinion template CSV path.")
    args = parser.parse_args()

    stats = prepare_real_sample_dataset(
        args.input_dir,
        args.output_dir,
        manifest_path=args.manifest,
        opinions_template_path=args.opinions_template,
    )
    for key in ["total_files", "copied_files", "skipped_files", "failed_files", "manifest_path", "opinions_template_path"]:
        print(f"{key}: {stats[key]}")


if __name__ == "__main__":
    main()
