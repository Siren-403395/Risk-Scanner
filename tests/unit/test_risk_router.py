from src.fusion.risk_router import get_risk_level


THRESHOLDS = {"low_max": 0.35, "medium_max": 0.55, "high_min": 0.55}


def test_low_risk():
    assert get_risk_level(0.2, THRESHOLDS) == "Low"


def test_medium_risk():
    assert get_risk_level(0.4, THRESHOLDS) == "Medium"


def test_high_risk():
    assert get_risk_level(0.7, THRESHOLDS) == "High"

