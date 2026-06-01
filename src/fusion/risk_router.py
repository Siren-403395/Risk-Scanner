from __future__ import annotations


def get_cross_domain_unable_reason(
    face_score: float | None,
    clip_face_score: float | None,
    top1_top2_margin: float | None = None,
    failure_reason: str | None = None,
) -> str | None:
    if failure_reason:
        return failure_reason
    if face_score is None and clip_face_score is None:
        return "face_score and clip_face_score are unavailable; result relies on full-image CLIP only"
    if top1_top2_margin is not None and top1_top2_margin < 0.03:
        return "top1_top2_margin is below 0.03"
    return None


def get_cross_domain_risk_level(
    final_score: float,
    face_score: float | None = None,
    clip_face_score: float | None = None,
    clip_score: float | None = None,
    branch_hit_count: int = 0,
    top1_top2_margin: float | None = None,
    failure_reason: str | None = None,
) -> str:
    """Route cross-domain matches using MVP engineering thresholds only.

    These thresholds are starting points for internal screening experiments.
    They are not legal standards, calibrated production thresholds, or
    infringement conclusions. Full-image CLIP alone is intentionally prevented
    from routing a candidate to High.
    """

    unable_reason = get_cross_domain_unable_reason(
        face_score=face_score,
        clip_face_score=clip_face_score,
        top1_top2_margin=top1_top2_margin,
        failure_reason=failure_reason,
    )
    if unable_reason:
        return "Unable to Assess"

    score = float(final_score)
    hits = int(branch_hit_count or 0)
    face = float(face_score) if face_score is not None else None
    clip_face = float(clip_face_score) if clip_face_score is not None else None
    margin = float(top1_top2_margin) if top1_top2_margin is not None else None

    if face is not None and face >= 0.55 and hits >= 1:
        return "High"
    if score >= 0.70 and hits >= 2:
        return "High"
    if clip_face is not None and clip_face >= 0.78 and hits >= 2 and margin is not None and margin >= 0.08:
        return "High"

    if score >= 0.40:
        return "Medium"
    if clip_face is not None and clip_face >= 0.65:
        return "Medium"
    if hits >= 2:
        return "Medium"
    return "Low"


def get_risk_level(
    final_score: float,
    thresholds: dict,
    face_score: float | None = None,
    clip_score: float | None = None,
    clip_face_score: float | None = None,
    branch_hit_count: int | None = None,
) -> str:
    """Route to an MVP similarity risk level.

    These thresholds are engineering starting values for MVP triage only.
    They are not legal standards and must be calibrated on an authorized
    validation set before production use.
    """

    score = float(final_score)
    if any(value is not None for value in [face_score, clip_score, clip_face_score, branch_hit_count]):
        face = float(face_score) if face_score is not None else None
        clip = float(clip_score) if clip_score is not None else None
        clip_face = float(clip_face_score) if clip_face_score is not None else None
        hits = int(branch_hit_count or 0)

        # MVP cross-domain routing rules only. These reduce CLIP-only escalation
        # and are not legal standards or calibrated production thresholds.
        if face is not None and face >= 0.52:
            return "High"
        if face is not None and score >= 0.70 and face >= 0.35:
            return "High"
        if face is not None and score >= 0.65 and hits >= 2 and face >= 0.25:
            return "High"
        if score >= 0.40:
            return "Medium"
        if clip_face is not None and clip_face >= 0.70:
            return "Medium"
        if clip is not None and face is not None and clip >= 0.75 and face >= 0.20:
            return "Medium"
        return "Low"

    low_max = float(thresholds.get("low_max", 0.35))
    medium_max = float(thresholds.get("medium_max", 0.55))
    if score < low_max:
        return "Low"
    if score < medium_max:
        return "Medium"
    return "High"


def get_recommended_action(risk_level: str) -> str:
    actions = {
        "Low": "Auto pass with log",
        "Medium": "Human edit review",
        "High": "Legal review or redesign",
        "Unable to Assess": "Manual review required",
    }
    return actions.get(risk_level, "Human review")
