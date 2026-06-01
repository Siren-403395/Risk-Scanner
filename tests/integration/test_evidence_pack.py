import json
from pathlib import Path

from src.common.schemas import SearchCandidate
from src.evidence.build_evidence_pack import GEO_NOTE, WARNING, create_report, save_report


def test_create_and_save_report(tmp_path: Path):
    upload = tmp_path / "upload.png"
    upload.write_bytes(b"fake image bytes")
    config = {
        "models": {
            "face_model_name": "buffalo_l",
            "clip_model_name": "ViT-B-32",
            "clip_pretrained": "test",
        }
    }
    candidates = [
        SearchCandidate(
            celebrity_name="example_star",
            face_score=0.7,
            clip_score=0.3,
            geo_attr_score=0.42,
            geo_quality="partial",
            geo_branch_hit=True,
            final_score=0.58,
            risk_level="High",
            matched_image_ids=["img1"],
            evidence_paths=["ref.jpg"],
        )
    ]

    report = create_report(upload, candidates, config)
    report_path = save_report(report, tmp_path / "reports")

    loaded = json.loads(Path(report_path).read_text(encoding="utf-8"))
    required = {
        "report_id",
        "uploaded_image_path",
        "uploaded_image_sha256",
        "created_at",
        "top_k_results",
        "risk_level",
        "model_versions",
        "index_version",
        "thresholds_version",
        "warning",
        "geo_note",
        "failure_reason",
    }
    assert required.issubset(loaded)
    assert loaded["warning"] == WARNING
    assert loaded["geo_note"] == GEO_NOTE
    assert loaded["risk_level"] == "High"
    assert loaded["top_k_results"][0]["geo_attr_score"] == 0.42
    assert loaded["top_k_results"][0]["geo_quality"] == "partial"
    assert loaded["top_k_results"][0]["geo_branch_hit"] is True


def test_report_backfills_missing_geo_fields_for_plain_dict(tmp_path: Path):
    upload = tmp_path / "upload.png"
    upload.write_bytes(b"fake image bytes")
    candidates = [
        {
            "celebrity_name": "legacy_star",
            "face_score": 0.2,
            "clip_score": None,
            "clip_face_score": None,
            "final_score": 0.2,
            "risk_level": "Low",
        }
    ]

    report = create_report(upload, candidates, {"models": {}})
    top1 = report["top_k_results"][0]

    assert top1["geo_attr_score"] is None
    assert top1["geo_quality"] is None
    assert top1["geo_branch_hit"] is None
