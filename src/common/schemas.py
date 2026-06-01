from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ImageRecord(BaseModel):
    image_id: str
    file_path: str
    sha256: str
    source_type: Literal["star", "anime", "upload"]
    celebrity_name: str | None = None
    style_bucket: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FaceDetectionResult(BaseModel):
    detected: bool
    bbox: list[float] | None = None
    landmarks: list[list[float]] | None = None
    aligned_face_path: str | None = None
    quality_score: float | None = None
    failure_reason: str | None = None


class EmbeddingRecord(BaseModel):
    image_id: str
    celebrity_name: str | None = None
    embedding_type: Literal["face", "clip", "clip_face"]
    embedding_path: str | None = None
    vector_dim: int
    model_name: str
    model_version: str
    created_at: str = Field(default_factory=utc_now_iso)


class SearchCandidate(BaseModel):
    celebrity_name: str
    face_score: float | None = None
    clip_score: float | None = None
    clip_face_score: float | None = None
    geo_attr_score: float | None = None
    geo_quality: str | None = None
    geo_branch_hit: bool = False
    final_score: float
    risk_level: str
    matched_image_ids: list[str] = Field(default_factory=list)
    evidence_paths: list[str] = Field(default_factory=list)
    appeared_in_face_topk: bool = False
    appeared_in_clip_topk: bool = False
    appeared_in_clip_full_topk: bool = False
    appeared_in_clip_face_topk: bool = False
    branch_hit_count: int = 0
    top1_top2_margin: float | None = None
    unable_reason: str | None = None


class RiskReport(BaseModel):
    report_id: str
    uploaded_image_path: str
    uploaded_image_sha256: str
    created_at: str = Field(default_factory=utc_now_iso)
    top_k_results: list[SearchCandidate] = Field(default_factory=list)
    risk_level: str
    model_versions: dict[str, str] = Field(default_factory=dict)
    index_version: str
    thresholds_version: str
    warning: str
    style_bucket: str | None = None
    top1_top2_margin: float | None = None
    unable_reason: str | None = None
    failure_reason: str | None = None


class ReviewAction(BaseModel):
    report_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    reviewer_action: Literal[
        "Pass",
        "Needs Edit Review",
        "Needs Legal Review",
        "Block Redesign",
    ]
    reviewer_note: str = ""
    final_score: float
    risk_level: str
    top1_candidate: str | None = None
