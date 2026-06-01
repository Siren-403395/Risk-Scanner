from pathlib import Path

import numpy as np
import pandas as pd

from src.common.schemas import FaceDetectionResult
from src.retrieval import build_faiss_index


def _write_config(tmp_path: Path, enable_clip: bool = False) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "paths:",
                f"  index_dir: {tmp_path / 'indexes'}",
                f"  embeddings_dir: {tmp_path / 'embeddings'}",
                f"  aligned_faces_dir: {tmp_path / 'aligned_faces'}",
                "models:",
                "  face_model_name: fake_face",
                "  face_provider: CPUExecutionProvider",
                f"  enable_clip: {str(enable_clip).lower()}",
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


def _write_manifest(tmp_path: Path) -> None:
    embeddings_dir = tmp_path / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "image_id": "star_ok",
                "celebrity_name": "example_star",
                "file_path": str(tmp_path / "ok.jpg"),
                "sha256": "okhash",
            },
            {
                "image_id": "star_bad_geo",
                "celebrity_name": "example_star",
                "file_path": str(tmp_path / "bad.jpg"),
                "sha256": "badhash",
            },
        ]
    ).to_csv(embeddings_dir / "star_manifest.csv", index=False)


class FakeDetector:
    def __init__(self, *args, **kwargs):
        pass

    def detect_and_align(self, image_path, output_dir):
        if Path(image_path).name == "bad.jpg":
            return FaceDetectionResult(detected=True, aligned_face_path=str(Path(output_dir) / "bad_aligned.jpg"), landmarks=[[1, 2]])
        return FaceDetectionResult(
            detected=True,
            aligned_face_path=str(Path(output_dir) / "ok_aligned.jpg"),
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


def test_build_indexes_writes_geo_metadata_and_summary(tmp_path, monkeypatch):
    config_path = _write_config(tmp_path)
    _write_manifest(tmp_path)
    written_indexes = []

    monkeypatch.setattr(build_faiss_index, "FaceDetector", FakeDetector)
    monkeypatch.setattr(build_faiss_index, "FaceEmbedder", FakeFaceEmbedder)
    monkeypatch.setattr(build_faiss_index, "_write_index", lambda vectors, output_path: written_indexes.append(Path(output_path).name))

    stats = build_faiss_index.build_indexes(config_path)

    geo_metadata = pd.read_csv(tmp_path / "indexes" / "geo_metadata.csv")
    failed = pd.read_csv(tmp_path / "indexes" / "failed_images.csv")

    assert "geo.index" in written_indexes
    assert stats["indexed_geo_images"] == 1
    assert stats["failed_images"] == 1
    assert set(build_faiss_index.GEO_METADATA_COLUMNS).issubset(geo_metadata.columns)
    assert geo_metadata.iloc[0]["embedding_type"] == "geo"
    assert geo_metadata.iloc[0]["model_name"] == "geometric_ratio_v0.3"
    assert "face_aspect_ratio" in geo_metadata.iloc[0]["feature_names"]
    assert "geo_feature_failed" in set(failed["failure_reason"])


def test_empty_manifest_summary_includes_geo_count(tmp_path):
    config_path = _write_config(tmp_path)
    embeddings_dir = tmp_path / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["image_id", "celebrity_name", "file_path", "sha256"]).to_csv(
        embeddings_dir / "star_manifest.csv",
        index=False,
    )

    stats = build_faiss_index.build_indexes(config_path)
    geo_metadata = pd.read_csv(tmp_path / "indexes" / "geo_metadata.csv")

    assert stats["indexed_geo_images"] == 0
    assert list(geo_metadata.columns) == build_faiss_index.GEO_METADATA_COLUMNS
