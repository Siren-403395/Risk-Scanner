from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, UnidentifiedImageError


COMMONS_API = "https://commons.wikimedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
MANIFEST_PATH = Path("data/sample_subset/stars/_download_manifest.csv")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
BLOCKED_EXTENSIONS = {".svg", ".gif", ".mp4", ".webm", ".ogv", ".ogg", ".tif", ".tiff", ".pdf"}
BLOCKED_KEYWORDS = {
    "audio",
    "badge",
    "banner",
    "book",
    "cover",
    "flag",
    "icon",
    "logo",
    "map",
    "poster",
    "signature",
    "svg",
}
USER_AGENT = "AICharacterSimilarityMVP/0.1 (local prototype; contact: local@example.com)"
RATE_LIMIT_REASON = "rate_limited_429"
MANIFEST_FIELDS = [
    "celebrity_name",
    "normalized_name",
    "file_path",
    "source_url",
    "commons_file_title",
    "license",
    "author",
    "downloaded_at",
    "status",
    "failure_reason",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RateLimitedError(RuntimeError):
    pass


class RequestThrottler:
    def __init__(self, delay: float) -> None:
        self.delay = max(0.0, delay)
        self._last_request_at = 0.0

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.delay - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_request_at = time.monotonic()


def request_json(
    api_url: str,
    params: dict[str, Any],
    timeout: int,
    throttler: RequestThrottler,
    retries: int = 3,
) -> dict[str, Any]:
    query = urlencode({**params, "format": "json"})
    request = Request(f"{api_url}?{query}", headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            throttler.wait()
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 429:
                if attempt < retries:
                    print(f"[warning] HTTP 429 rate limit. Waiting 10 seconds before retry {attempt + 1}/{retries}.")
                    time.sleep(10)
                    continue
                raise RateLimitedError(RATE_LIMIT_REASON) from exc
            raise
    raise RateLimitedError(RATE_LIMIT_REASON)


def safe_text(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("value") or "")
    return str(value or "")


def append_manifest(row: dict[str, Any], manifest_path: Path = MANIFEST_PATH) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    exists = manifest_path.exists()
    with manifest_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in MANIFEST_FIELDS})


def failure_row(
    celebrity_name: str,
    normalized_name: str,
    source_url: str,
    commons_file_title: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "celebrity_name": celebrity_name,
        "normalized_name": normalized_name,
        "file_path": "",
        "source_url": source_url,
        "commons_file_title": commons_file_title,
        "license": "",
        "author": "",
        "downloaded_at": utc_now(),
        "status": "failed",
        "failure_reason": reason,
    }


def load_names(path: str | Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"celebrity_name", "normalized_name"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Names CSV must contain columns: {sorted(required)}")
        for row in reader:
            celebrity_name = (row.get("celebrity_name") or "").strip()
            normalized_name = (row.get("normalized_name") or "").strip()
            if celebrity_name and normalized_name:
                rows.append({"celebrity_name": celebrity_name, "normalized_name": normalized_name})
    return rows


def normalize_file_title(title: str) -> str:
    title = title.strip()
    if title and not title.lower().startswith("file:"):
        return f"File:{title}"
    return title


def file_extension_from_title(title: str) -> str:
    return Path(title.replace("File:", "", 1)).suffix.lower()


def is_candidate_title(title: str) -> tuple[bool, str | None]:
    lowered = title.lower()
    extension = file_extension_from_title(title)
    if extension in BLOCKED_EXTENSIONS:
        return False, f"blocked extension {extension}"
    if extension and extension not in SUPPORTED_EXTENSIONS:
        return False, f"unsupported extension {extension}"
    for keyword in BLOCKED_KEYWORDS:
        if keyword in lowered:
            return False, f"blocked keyword {keyword}"
    return True, None


def wikidata_file_candidates(celebrity_name: str, timeout: int, throttler: RequestThrottler) -> list[str]:
    titles: list[str] = []
    try:
        search = request_json(
            WIKIDATA_API,
            {
                "action": "wbsearchentities",
                "search": celebrity_name,
                "language": "en",
                "limit": 3,
            },
            timeout,
            throttler,
        )
        entity_ids = [item["id"] for item in search.get("search", []) if item.get("id")]
        if not entity_ids:
            return titles
        entities = request_json(
            WIKIDATA_API,
            {
                "action": "wbgetentities",
                "ids": "|".join(entity_ids),
                "props": "claims|sitelinks",
                "languages": "en",
            },
            timeout,
            throttler,
        )
        for entity in entities.get("entities", {}).values():
            for claim in entity.get("claims", {}).get("P18", []):
                value = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
                if value:
                    titles.append(normalize_file_title(value))

            commons_title = entity.get("sitelinks", {}).get("commonswiki", {}).get("title")
            if commons_title:
                titles.extend(commons_category_files(commons_title, timeout, throttler))

            for claim in entity.get("claims", {}).get("P373", []):
                value = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
                if value:
                    titles.extend(commons_category_files(f"Category:{value}", timeout, throttler))
    except RateLimitedError:
        print(f"[warning] Wikidata lookup rate limited for {celebrity_name}: {RATE_LIMIT_REASON}")
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
        print(f"[warning] Wikidata lookup failed for {celebrity_name}: {exc}")
    return titles


def commons_category_files(
    category_title: str,
    timeout: int,
    throttler: RequestThrottler,
    limit: int = 30,
) -> list[str]:
    if not category_title.lower().startswith("category:"):
        return []
    try:
        data = request_json(
            COMMONS_API,
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": category_title,
                "cmnamespace": 6,
                "cmlimit": limit,
            },
            timeout,
            throttler,
        )
        return [item["title"] for item in data.get("query", {}).get("categorymembers", []) if item.get("title")]
    except RateLimitedError:
        print(f"[warning] Commons category rate limited for {category_title}: {RATE_LIMIT_REASON}")
        return []
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[warning] Commons category lookup failed for {category_title}: {exc}")
        return []


def commons_search_candidates(
    celebrity_name: str,
    timeout: int,
    throttler: RequestThrottler,
    limit: int = 40,
) -> list[str]:
    titles: list[str] = []
    searches = [
        f'"{celebrity_name}"',
        f'"{celebrity_name}" portrait',
        f'"{celebrity_name}" actress actor',
    ]
    for query in searches:
        try:
            data = request_json(
                COMMONS_API,
                {
                    "action": "query",
                    "list": "search",
                    "srnamespace": 6,
                    "srsearch": query,
                    "srlimit": limit,
                },
                timeout,
                throttler,
            )
            titles.extend(item["title"] for item in data.get("query", {}).get("search", []) if item.get("title"))
        except RateLimitedError:
            print(f"[warning] Commons search rate limited for {celebrity_name}: {RATE_LIMIT_REASON}")
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"[warning] Commons search failed for {celebrity_name}: {exc}")
    return titles


def wikipedia_file_candidates(celebrity_name: str, timeout: int, throttler: RequestThrottler) -> list[str]:
    try:
        search = request_json(
            WIKIPEDIA_API,
            {
                "action": "query",
                "list": "search",
                "srsearch": celebrity_name,
                "srlimit": 1,
            },
            timeout,
            throttler,
        )
        hits = search.get("query", {}).get("search", [])
        if not hits:
            return []
        pageid = hits[0]["pageid"]
        data = request_json(
            WIKIPEDIA_API,
            {
                "action": "query",
                "pageids": pageid,
                "prop": "images",
                "imlimit": 50,
            },
            timeout,
            throttler,
        )
        page = data.get("query", {}).get("pages", {}).get(str(pageid), {})
        return [item["title"] for item in page.get("images", []) if item.get("title")]
    except RateLimitedError:
        print(f"[warning] Wikipedia lookup rate limited for {celebrity_name}: {RATE_LIMIT_REASON}")
        return []
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
        print(f"[warning] Wikipedia lookup failed for {celebrity_name}: {exc}")
        return []


def unique_titles(titles: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for title in titles:
        normalized = normalize_file_title(title)
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(normalized)
    return unique


def image_info(title: str, timeout: int, throttler: RequestThrottler) -> dict[str, Any] | None:
    try:
        data = request_json(
            COMMONS_API,
            {
                "action": "query",
                "titles": title,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime|size",
            },
            timeout,
            throttler,
        )
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if infos:
                info = infos[0]
                info["title"] = page.get("title", title)
                return info
    except RateLimitedError:
        print(f"[warning] Image info rate limited for {title}: {RATE_LIMIT_REASON}")
        return {"rate_limited": True, "title": title}
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[warning] Image info lookup failed for {title}: {exc}")
        return {"request_failed": str(exc), "title": title}
    return None


def metadata_value(info: dict[str, Any], key: str) -> str:
    return safe_text(info.get("extmetadata", {}).get(key))


def next_output_path(output_dir: Path, extension: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    used_numbers: set[int] = set()
    for path in output_dir.iterdir():
        if path.is_file() and path.stem.isdigit():
            try:
                used_numbers.add(int(path.stem))
            except ValueError:
                continue
    number = 1
    while number in used_numbers:
        number += 1
    extension = ".jpg" if extension == ".jpeg" else extension
    return output_dir / f"{number:03d}{extension}"


def validate_download(path: Path) -> tuple[bool, str | None]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            if width < 300 or height < 300:
                return False, f"image too small: {width}x{height}"
            image.verify()
        return True, None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, str(exc)


def download_file(
    url: str,
    target_path: Path,
    timeout: int,
    throttler: RequestThrottler,
    retries: int = 3,
) -> tuple[bool, str | None]:
    temp_path: Path | None = None
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            throttler.wait()
            with urlopen(request, timeout=timeout) as response:
                with tempfile.NamedTemporaryFile(delete=False, suffix=target_path.suffix) as temp:
                    shutil.copyfileobj(response, temp)
                    temp_path = Path(temp.name)
            break
        except HTTPError as exc:
            if exc.code == 429:
                if attempt < retries:
                    print(f"[warning] HTTP 429 while downloading image. Waiting 10 seconds before retry {attempt + 1}/{retries}.")
                    time.sleep(10)
                    continue
                return False, RATE_LIMIT_REASON
            return False, str(exc)
        except (URLError, TimeoutError, OSError) as exc:
            return False, str(exc)
    else:
        return False, RATE_LIMIT_REASON

    try:
        if temp_path is None:
            return False, "download produced no temp file"
        valid, reason = validate_download(temp_path)
        if not valid:
            temp_path.unlink(missing_ok=True)
            return False, reason
        if target_path.exists():
            temp_path.unlink(missing_ok=True)
            return False, f"target already exists: {target_path}"
        shutil.move(str(temp_path), target_path)
        return True, None
    except OSError as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        return False, str(exc)


def collect_for_celebrity(
    celebrity_name: str,
    normalized_name: str,
    output_root: Path,
    max_images: int,
    max_candidates: int,
    timeout: int,
    delay: float,
) -> int:
    output_dir = output_root / normalized_name
    output_dir.mkdir(parents=True, exist_ok=True)
    throttler = RequestThrottler(delay)
    titles = unique_titles(
        wikidata_file_candidates(celebrity_name, timeout, throttler)
        + wikipedia_file_candidates(celebrity_name, timeout, throttler)
        + commons_search_candidates(celebrity_name, timeout, throttler)
    )[:max(0, max_candidates)]

    if not titles:
        append_manifest(
            failure_row(
                celebrity_name,
                normalized_name,
                "",
                "",
                "no Wikimedia/Wikipedia/Wikidata image candidates found",
            )
        )
        return 0

    downloaded = 0
    attempted = 0
    for title in titles:
        if downloaded >= max_images:
            break

        allowed, reason = is_candidate_title(title)
        if not allowed:
            append_manifest(failure_row(celebrity_name, normalized_name, "", title, reason or "filtered"))
            continue

        info = image_info(title, timeout, throttler)
        if info and info.get("rate_limited"):
            append_manifest(failure_row(celebrity_name, normalized_name, "", title, RATE_LIMIT_REASON))
            continue
        if info and info.get("request_failed"):
            append_manifest(failure_row(celebrity_name, normalized_name, "", title, str(info["request_failed"])))
            continue
        if not info:
            append_manifest(failure_row(celebrity_name, normalized_name, "", title, "missing imageinfo"))
            continue

        source_url = info.get("url", "")
        if not source_url:
            append_manifest(failure_row(celebrity_name, normalized_name, "", title, "missing download url"))
            continue

        mime = str(info.get("mime", "")).lower()
        extension = file_extension_from_title(title)
        if extension == ".jpeg":
            extension = ".jpg"
        if extension not in SUPPORTED_EXTENSIONS:
            extension = ".jpg" if mime == "image/jpeg" else extension
        if extension not in SUPPORTED_EXTENSIONS:
            append_manifest(failure_row(celebrity_name, normalized_name, source_url, title, f"unsupported mime/extension: {mime}"))
            continue

        attempted += 1
        target_path = next_output_path(output_dir, extension)
        success, failure_reason = download_file(source_url, target_path, timeout, throttler)
        license_text = metadata_value(info, "LicenseShortName") or metadata_value(info, "UsageTerms")
        author = metadata_value(info, "Artist") or metadata_value(info, "Author")
        append_manifest(
            {
                "celebrity_name": celebrity_name,
                "normalized_name": normalized_name,
                "file_path": str(target_path) if success else "",
                "source_url": source_url,
                "commons_file_title": info.get("title", title),
                "license": license_text,
                "author": author,
                "downloaded_at": utc_now(),
                "status": "success" if success else "failed",
                "failure_reason": "" if success else failure_reason,
            }
        )
        if success:
            downloaded += 1

    if downloaded == 0:
        append_manifest(
            failure_row(
                celebrity_name,
                normalized_name,
                "",
                "",
                f"no suitable image downloaded from {len(titles)} candidates, {attempted} attempted downloads",
            )
        )
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect MVP celebrity test images from Wikimedia/Wikipedia public APIs.")
    parser.add_argument("--names", default="data/celebrity_names.csv", help="CSV with celebrity_name,normalized_name columns.")
    parser.add_argument("--output-dir", default="data/sample_subset/stars", help="Output root for normalized celebrity folders.")
    parser.add_argument("--max-images", type=int, default=8, help="Maximum successful downloads per celebrity.")
    parser.add_argument("--max-candidates", type=int, default=20, help="Maximum candidate files to inspect per celebrity.")
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds to wait between Wikimedia/Wikipedia requests.")
    parser.add_argument("--timeout", type=int, default=20, help="Network request timeout in seconds.")
    args = parser.parse_args()

    rows = load_names(args.names)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    print("This script is for MVP technical validation samples only and does not grant commercial authorization.")
    print(f"Using output root: {output_root}")

    summary: dict[str, int] = {}
    for row in rows:
        celebrity_name = row["celebrity_name"]
        normalized_name = row["normalized_name"]
        print(f"Collecting {celebrity_name} -> {normalized_name}")
        try:
            count = collect_for_celebrity(
                celebrity_name,
                normalized_name,
                output_root,
                max(0, args.max_images),
                max(0, args.max_candidates),
                args.timeout,
                args.delay,
            )
        except Exception as exc:
            count = 0
            append_manifest(failure_row(celebrity_name, normalized_name, "", "", f"unexpected error: {exc}"))
            print(f"[warning] {celebrity_name} failed: {exc}")
        summary[normalized_name] = count

    print("")
    print("Download summary:")
    for normalized_name, count in summary.items():
        print(f"- {normalized_name}: {count} successful downloads")
    print(f"Manifest: {MANIFEST_PATH}")
    print("Manual review is required before indexing: remove group photos, wrong people, low-quality images, posters, occlusions, and non-person images.")


if __name__ == "__main__":
    main()
