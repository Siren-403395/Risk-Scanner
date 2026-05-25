from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
OUTPUT_CSV = Path("artifacts/embeddings/star_dataset_check.csv")


def is_suspicious_filename(path: Path) -> bool:
    name = path.name
    if any(char.isspace() for char in name):
        return True
    if any(char in name for char in "()[]{}（）【】"):
        return True
    for char in name:
        if ord(char) > 127:
            return True
        if char.isalnum() or char in {"_", "-", "."}:
            continue
        return True
    return False


def verify_image(path: Path) -> tuple[bool, str | None]:
    if path.stat().st_size == 0:
        return False, "empty file"
    try:
        with Image.open(path) as image:
            image.verify()
        return True, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, str(exc)


def empty_stats(celebrity_name: str) -> dict[str, object]:
    note = ""
    if celebrity_name == "yangmi":
        note = "yangmi can be used as-is; if you want a more uniform name later, yang_mi is optional."
    return {
        "celebrity_name": celebrity_name,
        "total_images": 0,
        "supported_images": 0,
        "unsupported_files": [],
        "suspicious_filenames": [],
        "invalid_images": [],
        "warnings": [],
        "note": note,
    }


def check_star_dataset(stars_dir: str | Path, output_csv: str | Path = OUTPUT_CSV) -> list[dict[str, object]]:
    root = Path(stars_dir)
    if not root.exists():
        raise FileNotFoundError(f"Stars directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Stars path is not a directory: {root}")

    stats_by_celebrity: dict[str, dict[str, object]] = {}
    for celebrity_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        stats_by_celebrity[celebrity_dir.name] = empty_stats(celebrity_dir.name)

    for file_path in sorted(path for path in root.rglob("*") if path.is_file()):
        relative = file_path.relative_to(root)
        if len(relative.parts) < 2:
            celebrity_name = "_root"
        else:
            celebrity_name = relative.parts[0]
        stats = stats_by_celebrity.setdefault(celebrity_name, empty_stats(celebrity_name))
        stats["total_images"] = int(stats["total_images"]) + 1

        relative_text = str(relative)
        if is_suspicious_filename(file_path):
            stats["suspicious_filenames"].append(relative_text)

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            stats["unsupported_files"].append(relative_text)
            stats["warnings"].append(f"unsupported file: {relative_text}")
            continue

        valid, reason = verify_image(file_path)
        if valid:
            stats["supported_images"] = int(stats["supported_images"]) + 1
        else:
            stats["invalid_images"].append(f"{relative_text}: {reason}")
            stats["warnings"].append(f"invalid image: {relative_text}: {reason}")

    rows = []
    checked_at = datetime.now(timezone.utc).isoformat()
    for celebrity_name in sorted(stats_by_celebrity):
        stats = stats_by_celebrity[celebrity_name]
        rows.append(
            {
                "checked_at": checked_at,
                "celebrity_name": stats["celebrity_name"],
                "total_images": stats["total_images"],
                "supported_images": stats["supported_images"],
                "unsupported_files": " | ".join(stats["unsupported_files"]),
                "suspicious_filenames": " | ".join(stats["suspicious_filenames"]),
                "invalid_images": " | ".join(stats["invalid_images"]),
                "warnings": " | ".join(stats["warnings"]),
                "note": stats["note"],
            }
        )

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "checked_at",
                "celebrity_name",
                "total_images",
                "supported_images",
                "unsupported_files",
                "suspicious_filenames",
                "invalid_images",
                "warnings",
                "note",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows


def print_summary(rows: list[dict[str, object]], output_csv: Path) -> None:
    total_supported = sum(int(row["supported_images"]) for row in rows)
    print(f"Found celebrity folders: {len(rows)}")
    print(f"Supported valid images: {total_supported}")
    print(f"Wrote CSV: {output_csv}")
    print("")
    for row in rows:
        print(
            f"{row['celebrity_name']}: total_images={row['total_images']}, "
            f"supported_images={row['supported_images']}, "
            f"unsupported_files={row['unsupported_files'] or '-'}, "
            f"suspicious_filenames={row['suspicious_filenames'] or '-'}"
        )
        if row["warnings"]:
            print(f"  warning: {row['warnings']}")
        if row["note"]:
            print(f"  note: {row['note']}")
    if any(row["suspicious_filenames"] for row in rows):
        print("")
        print("Filename suggestion: use simple names such as 001.jpg or 002.jpeg when convenient.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local celebrity star dataset.")
    parser.add_argument("--stars-dir", default="data/sample_subset/stars", help="Path to celebrity folder root.")
    parser.add_argument("--output-csv", default=str(OUTPUT_CSV), help="Output CSV path.")
    args = parser.parse_args()

    rows = check_star_dataset(args.stars_dir, args.output_csv)
    print_summary(rows, Path(args.output_csv))


if __name__ == "__main__":
    main()

