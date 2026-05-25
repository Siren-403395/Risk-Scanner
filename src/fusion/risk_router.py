from __future__ import annotations


def get_risk_level(final_score: float, thresholds: dict) -> str:
    """Route to an MVP similarity risk level.

    These thresholds are engineering starting values for MVP triage only.
    They are not legal standards and must be calibrated on an authorized
    validation set before production use.
    """

    score = float(final_score)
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

