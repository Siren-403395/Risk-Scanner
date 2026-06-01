from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.schemas import FaceDetectionResult
from src.retrieval import search_topk


def _write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "paths:",
                f"  index_dir: {tmp_path / 'indexes'}",
                f"  aligned_faces_dir: {tmp_path / 'aligned_faces'}",
                "models:",
                "  face_model_name: fake_face",
                "  face_provider: CPUExecutionProvider",
                "  enable_clip: false",
                "retrieval:",
                "  top_k_images: 20",
                "  top_k_celebrities: 5",
                "  faiss_metric: inner_product",
                "risk:",
                "  low_max: 0.35",
                "  medium_max: 0.55",
                "  high_min: 0.55",
                "app:",
                "  gradio_host: 127.0.0.1",
                "  gradio_port: 7860",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


class FakeDetector:
    def __init__(self, *args, **kwargs):
        pass

    def detect_and_align(self, image_path, output_dir):
        return FaceDetectionResult(
            detected=True,
            aligned_face_path=str(Path(output_dir) / "query_aligned.jpg"),
            landmarks=[
                [30.0, 40.0],
                [70.0, 40.0],
                [50.0, 60.0],
                [38.0, 80.0],
                [62.0, 80.0],
            ],
        )


class FakeFaceEmbedder:
    model_name = "fake_face"
    model_version = "fake_face:v1"
    last_error = None

    def __init__(self, *args, **kwargs):
        pass

    def get_embedding(self, image_path):
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)


class FakeGeoIndex:
    def search(self, query, top_k):
        return np.asarray([[0.82]], dtype=np.float32), np.asarray([[0]], dtype=np.int64)


def _face_hit():
    return [
        {
            "image_id": "star_face",
            "celebrity_name": "example_star",
            "file_path": "ref.jpg",
            "score": 0.5,
        }
    ]


def _patch_common(monkeypatch):
    monkeypatch.setattr(search_topk, "FaceDetector", FakeDetector)
    monkeypatch.setattr(search_topk, "FaceEmbedder", FakeFaceEmbedder)
    monkeypatch.setattr(
        search_topk.SimilaritySearcher,
        "_query_branch",
        lambda self, embedding, index_name, metadata_name, top_k_images: _face_hit() if index_name == "face.index" else [],
    )


def test_geo_index_missing_keeps_search_working_with_none_score(tmp_path, monkeypatch):
    _patch_common(monkeypatch)
    searcher = search_topk.SimilaritySearcher(_write_config(tmp_path))

    candidates = searcher.search(tmp_path / "query.jpg")

    assert len(candidates) == 1
    assert candidates[0].geo_attr_score is None
    assert candidates[0].geo_branch_hit is False
    assert candidates[0].geo_quality in {"partial", "good"}


def test_geo_branch_score_is_returned_without_changing_core_scores(tmp_path, monkeypatch):
    _patch_common(monkeypatch)
    original_final_score = search_topk.fuse_cross_domain_scores(0.5, None, None, style_bucket="anime_3d")

    monkeypatch.setattr(
        search_topk.SimilaritySearcher,
        "_load_index",
        staticmethod(lambda path: FakeGeoIndex() if Path(path).name == "geo.index" else None),
    )
    monkeypatch.setattr(
        search_topk.SimilaritySearcher,
        "_load_metadata",
        staticmethod(
            lambda path: pd.DataFrame(
                [
                    {
                        "image_id": "star_geo",
                        "celebrity_name": "example_star",
                        "file_path": "ref.jpg",
                        "geo_quality": "partial",
                    }
                ]
            )
            if Path(path).name == "geo_metadata.csv"
            else pd.DataFrame()
        ),
    )
    searcher = search_topk.SimilaritySearcher(_write_config(tmp_path))

    candidates = searcher.search(tmp_path / "query.jpg")
    candidate = candidates[0]

    assert candidate.geo_attr_score == pytest.approx(0.82)
    assert candidate.geo_branch_hit is True
    assert candidate.branch_hit_count == 1
    assert candidate.final_score == original_final_score
    assert candidate.risk_level == "Medium"


def test_geo_branch_hit_does_not_create_geo_only_candidates(tmp_path, monkeypatch):
    _patch_common(monkeypatch)
    monkeypatch.setattr(
        search_topk.SimilaritySearcher,
        "_query_branch",
        lambda self, embedding, index_name, metadata_name, top_k_images: [],
    )
    monkeypatch.setattr(
        search_topk.SimilaritySearcher,
        "_load_index",
        staticmethod(lambda path: FakeGeoIndex() if Path(path).name == "geo.index" else None),
    )
    monkeypatch.setattr(
        search_topk.SimilaritySearcher,
        "_load_metadata",
        staticmethod(
            lambda path: pd.DataFrame(
                [{"image_id": "star_geo", "celebrity_name": "geo_only_star", "file_path": "geo_ref.jpg"}]
            )
            if Path(path).name == "geo_metadata.csv"
            else pd.DataFrame()
        ),
    )
    searcher = search_topk.SimilaritySearcher(_write_config(tmp_path))

    candidates = searcher.search(tmp_path / "query.jpg")

    assert candidates == []
