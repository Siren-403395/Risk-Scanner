from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from src.common.hashing import sha256_file
from src.common.schemas import SearchCandidate, utc_now_iso


WARNING = "This report is for internal similarity risk screening only and does not constitute a legal conclusion."
TOOL_WARNING = "This tool is for internal similarity risk screening only and does not constitute a legal conclusion."
GEO_NOTE = (
    "geo_attr_score is an experimental geometric similarity signal based on normalized facial proportions. "
    "It is not used to independently determine risk level."
)
GEO_CANDIDATE_FIELDS = {
    "geo_attr_score": None,
    "geo_quality": None,
    "geo_branch_hit": None,
}


def _as_dict(item: Any) -> dict[str, Any]:
    if hasattr(item, "model_dump"):
        data = item.model_dump()
    elif hasattr(item, "dict"):
        data = item.dict()
    else:
        data = dict(item)
    return {**GEO_CANDIDATE_FIELDS, **data}


def _overall_risk(candidates: list[SearchCandidate] | list[dict[str, Any]], failure_reason: str | None) -> str:
    if failure_reason:
        return "Unable to Assess"
    if not candidates:
        return "Low"
    first = _as_dict(candidates[0])
    if first.get("risk_level") == "Unable to Assess":
        return "Unable to Assess"
    order = {"Low": 0, "Medium": 1, "High": 2, "Unable to Assess": -1}
    top = max((_as_dict(candidate).get("risk_level", "Low") for candidate in candidates), key=lambda level: order.get(level, 0))
    return top


def create_report(
    uploaded_image_path: str | Path,
    candidates: list[SearchCandidate] | list[dict[str, Any]],
    config: dict[str, Any],
    failure_reason: str | None = None,
    style_bucket: str | None = None,
    upload_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    uploaded_path = Path(uploaded_image_path)
    top_k_results = [_as_dict(candidate) for candidate in candidates]
    top1 = top_k_results[0] if top_k_results else {}
    unable_reason = failure_reason or top1.get("unable_reason")
    report = {
        "report_id": f"report_{uuid.uuid4()}",
        "uploaded_image_path": str(uploaded_path),
        "uploaded_image_sha256": sha256_file(uploaded_path) if uploaded_path.exists() else "",
        "upload_metadata": upload_metadata or {},
        "created_at": utc_now_iso(),
        "top_k_results": top_k_results,
        "risk_level": _overall_risk(candidates, failure_reason),
        "style_bucket": style_bucket,
        "clip_face_score": top1.get("clip_face_score"),
        "branch_hit_count": top1.get("branch_hit_count"),
        "top1_top2_margin": top1.get("top1_top2_margin"),
        "unable_reason": unable_reason,
        "model_versions": {
            "face": f"insightface:{config.get('models', {}).get('face_model_name', 'buffalo_l')}",
            "clip": f"open_clip:{config.get('models', {}).get('clip_model_name', 'ViT-B-32')}:{config.get('models', {}).get('clip_pretrained', 'unknown')}",
        },
        "index_version": "local-faiss-mvp-v0.1",
        "thresholds_version": "mvp-v0.1",
        "warning": WARNING,
        "tool_warning": TOOL_WARNING,
        "geo_note": GEO_NOTE,
        "failure_reason": failure_reason,
    }
    return report


def save_report(report: dict[str, Any], reports_dir: str | Path) -> str:
    output_dir = Path(reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{report['report_id']}.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return str(output_path)
