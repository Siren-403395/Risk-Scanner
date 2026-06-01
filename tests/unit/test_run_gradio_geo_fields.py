from src.common.schemas import SearchCandidate
from scripts.run_gradio import CANDIDATE_TABLE_COLUMNS, GEO_HELP_TEXT, _candidate_rows


def test_candidate_table_columns_include_geo_fields():
    assert "geo_attr_score" in CANDIDATE_TABLE_COLUMNS
    assert "geo_quality" in CANDIDATE_TABLE_COLUMNS
    assert "geo_branch_hit" in CANDIDATE_TABLE_COLUMNS


def test_candidate_rows_handles_geo_fields_and_none_values():
    candidate = SearchCandidate(
        celebrity_name="example_star",
        face_score=0.4,
        clip_score=None,
        clip_face_score=0.6,
        geo_attr_score=None,
        geo_quality="partial",
        geo_branch_hit=False,
        final_score=0.5,
        risk_level="Medium",
        branch_hit_count=2,
    )

    rows = _candidate_rows([candidate])

    assert list(rows.columns) == CANDIDATE_TABLE_COLUMNS
    assert rows.iloc[0]["geo_attr_score"] is None
    assert rows.iloc[0]["geo_quality"] == "partial"
    assert rows.iloc[0]["geo_branch_hit"] == False
    assert rows.iloc[0]["final_score"] == 0.5
    assert rows.iloc[0]["risk_level"] == "Medium"


def test_geo_help_text_preserves_non_decision_boundary():
    assert "does not independently determine final_score" in GEO_HELP_TEXT
    assert "risk_level" in GEO_HELP_TEXT
    assert "legal conclusion" in GEO_HELP_TEXT
