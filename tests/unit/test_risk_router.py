from src.fusion.risk_router import get_cross_domain_risk_level, get_risk_level


THRESHOLDS = {"low_max": 0.35, "medium_max": 0.55, "high_min": 0.55}


def test_low_risk():
    assert get_risk_level(0.2, THRESHOLDS) == "Low"


def test_medium_risk():
    assert get_risk_level(0.4, THRESHOLDS) == "Medium"


def test_high_risk():
    assert get_risk_level(0.7, THRESHOLDS) == "High"


def test_clip_only_does_not_route_high():
    assert (
        get_cross_domain_risk_level(
            0.8,
            face_score=None,
            clip_score=0.9,
            clip_face_score=None,
            branch_hit_count=1,
            top1_top2_margin=0.1,
        )
        == "Unable to Assess"
    )


def test_branch_hit_count_can_route_medium():
    assert (
        get_cross_domain_risk_level(
            0.35,
            face_score=0.2,
            clip_face_score=0.3,
            clip_score=0.2,
            branch_hit_count=2,
            top1_top2_margin=0.1,
        )
        == "Medium"
    )


def test_small_margin_routes_unable():
    assert (
        get_cross_domain_risk_level(
            0.9,
            face_score=0.8,
            clip_face_score=0.8,
            clip_score=0.8,
            branch_hit_count=3,
            top1_top2_margin=0.02,
        )
        == "Unable to Assess"
    )


def test_high_face_score_routes_high():
    assert (
        get_cross_domain_risk_level(
            0.6,
            face_score=0.56,
            clip_face_score=0.4,
            clip_score=0.4,
            branch_hit_count=1,
            top1_top2_margin=0.1,
        )
        == "High"
    )
