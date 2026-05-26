from __future__ import annotations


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
    }
    return actions.get(risk_level, "Human review")
