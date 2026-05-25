import json
from pathlib import Path

from src.common.schemas import SearchCandidate
from src.evidence.build_evidence_pack import WARNING, create_report, save_report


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
        "failure_reason",
    }
    assert required.issubset(loaded)
    assert loaded["warning"] == WARNING
    assert loaded["risk_level"] == "High"

