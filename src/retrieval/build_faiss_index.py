from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable, **_: object):
        return iterable

from src.common.config import load_config
from src.common.logger import get_logger
from src.inference.detect_align import FaceDetector
from src.inference.embed_face import FaceEmbedder
from src.inference.extract_geometry import (
    extract_geo_features_from_landmarks,
    geo_feature_dict_to_vector,
    get_geo_feature_names,
)
from src.inference.extract_style import ClipStyleExtractor


LOGGER = get_logger(__name__)
METADATA_COLUMNS = [
    "image_id",
    "celebrity_name",
    "file_path",
    "aligned_face_path",
    "sha256",
    "embedding_type",
    "model_name",
    "model_version",
]
GEO_METADATA_COLUMNS = [
    "image_id",
    "celebrity_name",
    "file_path",
    "aligned_face_path",
    "embedding_type",
    "geo_quality",
    "model_name",
    "model_version",
    "feature_names",
    "missing_features",
]
FAILED_COLUMNS = ["image_id", "celebrity_name", "file_path", "failure_reason"]
GEO_MODEL_NAME = "geometric_ratio_v0.3"
GEO_MODEL_VERSION = "v0.3-B"


def _empty_metadata(path: Path, columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=columns or METADATA_COLUMNS).to_csv(path, index=False)


def _write_index(vectors: list[np.ndarray], output_path: Path) -> None:
    if not vectors:
        return
    try:
        import faiss
    except Exception as exc:
        raise RuntimeError(
            "faiss-cpu is required to build indexes. On Windows, try conda install -c conda-forge faiss-cpu."
        ) from exc

    matrix = np.vstack(vectors).astype("float32")
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_path))


def _prepare_geo_vector(vector: np.ndarray | None) -> np.ndarray | None:
    if vector is None:
        return None
    prepared = np.nan_to_num(np.asarray(vector, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(prepared)
    if not np.isfinite(norm) or norm <= 0:
        return None
    return prepared / norm


def build_indexes(config_path: str | Path = "configs/dev.yaml") -> dict[str, Any]:
    config = load_config(config_path)
    paths = config["paths"]
    models = config["models"]

    embeddings_dir = Path(paths["embeddings_dir"])
    index_dir = Path(paths["index_dir"])
    manifest_path = embeddings_dir / "star_manifest.csv"
    failed_path = index_dir / "failed_images.csv"
    face_metadata_path = index_dir / "face_metadata.csv"
    clip_metadata_path = index_dir / "clip_metadata.csv"
    clip_face_metadata_path = index_dir / "clip_face_metadata.csv"
    geo_metadata_path = index_dir / "geo_metadata.csv"

    index_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Star manifest not found: {manifest_path}. Run build_star_manifest before build_indexes."
        )

    manifest = pd.read_csv(manifest_path)
    if manifest.empty:
        _empty_metadata(face_metadata_path)
        _empty_metadata(clip_metadata_path)
        _empty_metadata(clip_face_metadata_path)
        _empty_metadata(geo_metadata_path, GEO_METADATA_COLUMNS)
        pd.DataFrame(columns=FAILED_COLUMNS).to_csv(failed_path, index=False)
        LOGGER.warning("Manifest is empty; no indexes were built.")
        return {
            "total_images": 0,
            "indexed_face_images": 0,
            "indexed_clip_images": 0,
            "indexed_clip_face_images": 0,
            "indexed_geo_images": 0,
            "failed_images": 0,
        }

    face_detector = FaceDetector(
        model_name=models.get("face_model_name", "buffalo_l"),
        provider=models.get("face_provider", "CPUExecutionProvider"),
    )
    face_embedder = FaceEmbedder(
        model_name=models.get("face_model_name", "buffalo_l"),
        provider=models.get("face_provider", "CPUExecutionProvider"),
    )
    clip_enabled = bool(models.get("enable_clip", True))
    clip_extractor = (
        ClipStyleExtractor(
            model_name=models.get("clip_model_name", "ViT-B-32"),
            pretrained=models.get("clip_pretrained", "laion2b_s34b_b79k"),
        )
        if clip_enabled
        else None
    )

    face_vectors: list[np.ndarray] = []
    clip_vectors: list[np.ndarray] = []
    clip_face_vectors: list[np.ndarray] = []
    geo_vectors: list[np.ndarray] = []
    face_rows: list[dict[str, Any]] = []
    clip_rows: list[dict[str, Any]] = []
    clip_face_rows: list[dict[str, Any]] = []
    geo_rows: list[dict[str, Any]] = []
    failed_rows: list[dict[str, str]] = []
    geo_feature_names = get_geo_feature_names()

    for row in tqdm(manifest.to_dict("records"), desc="Indexing celebrity images"):
        image_path = Path(row["file_path"])
        detection = face_detector.detect_and_align(image_path, paths["aligned_faces_dir"])
        aligned_face_path = detection.aligned_face_path if detection.detected else ""

        geo_features = extract_geo_features_from_landmarks(detection.landmarks)
        geo_vector = _prepare_geo_vector(geo_feature_dict_to_vector(geo_features))
        if geo_vector is None:
            LOGGER.warning("Skipping geo features for %s: geo_feature_failed", image_path)
            failed_rows.append(
                {
                    "image_id": row["image_id"],
                    "celebrity_name": row["celebrity_name"],
                    "file_path": str(image_path),
                    "failure_reason": "geo_feature_failed",
                }
            )
        else:
            geo_vectors.append(geo_vector)
            geo_rows.append(
                {
                    "image_id": row["image_id"],
                    "celebrity_name": row["celebrity_name"],
                    "file_path": row["file_path"],
                    "aligned_face_path": aligned_face_path,
                    "embedding_type": "geo",
                    "geo_quality": geo_features.get("geo_quality", ""),
                    "model_name": GEO_MODEL_NAME,
                    "model_version": GEO_MODEL_VERSION,
                    "feature_names": ";".join(geo_feature_names),
                    "missing_features": ";".join(geo_features.get("missing_features", [])),
                }
            )

        face_embedding = face_embedder.get_embedding(image_path)
        if face_embedding is None:
            failed_rows.append(
                {
                    "image_id": row["image_id"],
                    "celebrity_name": row["celebrity_name"],
                    "file_path": str(image_path),
                    "failure_reason": face_embedder.last_error or detection.failure_reason or "Face embedding unavailable",
                }
            )
        else:
            embedding_path = embeddings_dir / f"{row['image_id']}_face.npy"
            np.save(embedding_path, face_embedding)
            face_vectors.append(face_embedding)
            face_rows.append(
                {
                    "image_id": row["image_id"],
                    "celebrity_name": row["celebrity_name"],
                    "file_path": row["file_path"],
                    "aligned_face_path": aligned_face_path,
                    "sha256": row["sha256"],
                    "embedding_type": "face",
                    "model_name": face_embedder.model_name,
                    "model_version": face_embedder.model_version,
                }
            )

        if clip_extractor is not None:
            clip_embedding = clip_extractor.get_clip_embedding(image_path)
            if clip_embedding is not None:
                embedding_path = embeddings_dir / f"{row['image_id']}_clip.npy"
                np.save(embedding_path, clip_embedding)
                clip_vectors.append(clip_embedding)
                clip_rows.append(
                    {
                        "image_id": row["image_id"],
                        "celebrity_name": row["celebrity_name"],
                        "file_path": row["file_path"],
                        "aligned_face_path": aligned_face_path,
                        "sha256": row["sha256"],
                        "embedding_type": "clip",
                        "model_name": clip_extractor.model_name,
                        "model_version": clip_extractor.model_version,
                    }
                )

            if aligned_face_path:
                clip_face_embedding = clip_extractor.get_clip_embedding(aligned_face_path)
                if clip_face_embedding is not None:
                    embedding_path = embeddings_dir / f"{row['image_id']}_clip_face.npy"
                    np.save(embedding_path, clip_face_embedding)
                    clip_face_vectors.append(clip_face_embedding)
                    clip_face_rows.append(
                        {
                            "image_id": row["image_id"],
                            "celebrity_name": row["celebrity_name"],
                            "file_path": row["file_path"],
                            "aligned_face_path": aligned_face_path,
                            "sha256": row["sha256"],
                            "embedding_type": "clip_face",
                            "model_name": clip_extractor.model_name,
                            "model_version": clip_extractor.model_version,
                        }
                    )
                else:
                    LOGGER.warning("Skipping clip_face embedding for %s: %s", image_path, clip_extractor.last_error)
            elif face_embedding is not None:
                reason = detection.failure_reason or "No aligned face crop available for clip_face embedding"
                LOGGER.warning("Skipping clip_face embedding for %s: %s", image_path, reason)
                failed_rows.append(
                    {
                        "image_id": row["image_id"],
                        "celebrity_name": row["celebrity_name"],
                        "file_path": str(image_path),
                        "failure_reason": f"clip_face skipped: {reason}",
                    }
                )

    _write_index(face_vectors, index_dir / "face.index")
    if clip_vectors:
        _write_index(clip_vectors, index_dir / "clip.index")
    if clip_face_vectors:
        _write_index(clip_face_vectors, index_dir / "clip_face.index")
    if geo_vectors:
        _write_index(geo_vectors, index_dir / "geo.index")

    if face_rows:
        pd.DataFrame(face_rows, columns=METADATA_COLUMNS).to_csv(face_metadata_path, index=False)
    else:
        _empty_metadata(face_metadata_path)

    if clip_rows:
        pd.DataFrame(clip_rows, columns=METADATA_COLUMNS).to_csv(clip_metadata_path, index=False)
    else:
        _empty_metadata(clip_metadata_path)

    if clip_face_rows:
        pd.DataFrame(clip_face_rows, columns=METADATA_COLUMNS).to_csv(clip_face_metadata_path, index=False)
    else:
        _empty_metadata(clip_face_metadata_path)

    if geo_rows:
        pd.DataFrame(geo_rows, columns=GEO_METADATA_COLUMNS).to_csv(geo_metadata_path, index=False)
    else:
        _empty_metadata(geo_metadata_path, GEO_METADATA_COLUMNS)

    pd.DataFrame(failed_rows, columns=FAILED_COLUMNS).to_csv(failed_path, index=False)

    stats = {
        "total_images": int(len(manifest)),
        "indexed_face_images": int(len(face_rows)),
        "indexed_clip_images": int(len(clip_rows)),
        "indexed_clip_face_images": int(len(clip_face_rows)),
        "indexed_geo_images": int(len(geo_rows)),
        "failed_images": int(len(failed_rows)),
    }
    LOGGER.info("Index build stats: %s", stats)
    return stats
