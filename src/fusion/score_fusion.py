from __future__ import annotations


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def fuse_scores(
    face_score: float | None,
    clip_score: float | None,
    face_weight: float = 0.7,
    clip_weight: float = 0.3,
) -> float:
    if face_score is None and clip_score is None:
        return 0.0
    if face_score is None:
        return _clamp(float(clip_score))
    if clip_score is None:
        return _clamp(float(face_score))

    total_weight = face_weight + clip_weight
    if total_weight <= 0:
        return _clamp(face_score)

    fused = (face_weight * float(face_score) + clip_weight * float(clip_score)) / total_weight
    return _clamp(fused)


CROSS_DOMAIN_WEIGHTS = {
    "real_photo": {"face": 0.75, "clip_face": 0.15, "clip_full": 0.10},
    "semi_real_ai": {"face": 0.45, "clip_face": 0.35, "clip_full": 0.20},
    "anime_3d": {"face": 0.35, "clip_face": 0.40, "clip_full": 0.25},
    "anime_2d": {"face": 0.20, "clip_face": 0.45, "clip_full": 0.35},
}


def fuse_cross_domain_scores(
    face_score: float | None,
    clip_score: float | None,
    clip_face_score: float | None,
    style_bucket: str = "anime_3d",
) -> float:
    weights = CROSS_DOMAIN_WEIGHTS.get(style_bucket, CROSS_DOMAIN_WEIGHTS["anime_3d"])
    available = []
    if face_score is not None:
        available.append((float(face_score), weights["face"]))
    if clip_face_score is not None:
        available.append((float(clip_face_score), weights["clip_face"]))
    if clip_score is not None:
        available.append((float(clip_score), weights["clip_full"]))

    if not available:
        return 0.0

    total_weight = sum(weight for _, weight in available)
    if total_weight <= 0:
        return 0.0
    return _clamp(sum(score * weight for score, weight in available) / total_weight)
