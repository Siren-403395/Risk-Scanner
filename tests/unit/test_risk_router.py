from src.fusion.risk_router import get_risk_level


THRESHOLDS = {"low_max": 0.35, "medium_max": 0.55, "high_min": 0.55}


def test_low_risk():
    assert get_risk_level(0.2, THRESHOLDS) == "Low"


def test_medium_risk():
    assert get_risk_level(0.4, THRESHOLDS) == "Medium"


def test_high_risk():
    assert get_risk_level(0.7, THRESHOLDS) == "High"


def test_clip_only_does_not_route_high():
    assert (
        get_risk_level(
            0.8,
            THRESHOLDS,
            face_score=None,
            clip_score=0.9,
            clip_face_score=0.9,
            branch_hit_count=2,
        )
        == "Medium"
    )
