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

