from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.common.logger import get_logger
from src.common.schemas import SearchCandidate
from src.fusion.risk_router import get_cross_domain_risk_level, get_cross_domain_unable_reason
from src.fusion.score_fusion import fuse_cross_domain_scores
from src.inference.detect_align import FaceDetector
from src.inference.embed_face import FaceEmbedder
from src.inference.extract_geometry import extract_geo_features_from_landmarks, geo_feature_dict_to_vector
from src.inference.extract_style import ClipStyleExtractor


LOGGER = get_logger(__name__)


def _score_to_unit(score: float) -> float:
    return max(0.0, min(1.0, float(score)))


def _prepare_geo_query_vector(vector: np.ndarray | None) -> np.ndarray | None:
    if vector is None:
        return None
    prepared = np.nan_to_num(np.asarray(vector, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(prepared)
    if not np.isfinite(norm) or norm <= 0:
        return None
    return prepared / norm


class SimilaritySearcher:
    """Local Top-K searcher.

    Celebrity-level aggregation uses the maximum image-level score per
    celebrity. This is conservative for screening because one very similar
    reference image is enough to route a case for review.
    """

    def __init__(self, config_path: str | Path = "configs/dev.yaml") -> None:
        self.config = load_config(config_path)
        self.paths = self.config["paths"]
        self.models = self.config["models"]
        self.risk = self.config["risk"]
        self.retrieval = self.config["retrieval"]
        self.last_failure_reason: str | None = None
        self.last_query_face_crop_path: str | None = None
        self.last_query_face_detected: bool = False
        self.last_query_geo_quality: str | None = None

        index_dir = Path(self.paths["index_dir"])
        self.geo_index = self._load_index(index_dir / "geo.index")
        self.geo_metadata = self._load_metadata(index_dir / "geo_metadata.csv")

        self.face_detector = FaceDetector(
            model_name=self.models.get("face_model_name", "buffalo_l"),
            provider=self.models.get("face_provider", "CPUExecutionProvider"),
        )
        self.face_embedder = FaceEmbedder(
            model_name=self.models.get("face_model_name", "buffalo_l"),
            provider=self.models.get("face_provider", "CPUExecutionProvider"),
        )
        self.clip_extractor = (
            ClipStyleExtractor(
                model_name=self.models.get("clip_model_name", "ViT-B-32"),
                pretrained=self.models.get("clip_pretrained", "laion2b_s34b_b79k"),
            )
            if bool(self.models.get("enable_clip", True))
            else None
        )

    @staticmethod
    def _load_index(index_path: Path):
        if not index_path.exists():
            return None
        try:
            import faiss

            return faiss.read_index(str(index_path))
        except Exception as exc:
            LOGGER.warning("Could not load FAISS index %s: %s", index_path, exc)
            return None

    @staticmethod
    def _load_metadata(path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        return pd.read_csv(path)

    @staticmethod
    def _query_loaded_branch(
        embedding: np.ndarray | None,
        index: Any,
        metadata: pd.DataFrame,
        top_k_images: int,
    ) -> list[dict[str, Any]]:
        if embedding is None or index is None or metadata.empty:
            return []

        query = embedding.astype("float32").reshape(1, -1)
        scores, indices = index.search(query, min(top_k_images, len(metadata)))
        hits: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(metadata):
                continue
            item = metadata.iloc[int(idx)].to_dict()
            item["score"] = _score_to_unit(float(score))
            hits.append(item)
        return hits

    def _query_branch(
        self,
        embedding: np.ndarray | None,
        index_name: str,
        metadata_name: str,
        top_k_images: int,
    ) -> list[dict[str, Any]]:
        if embedding is None:
            return []

        index_dir = Path(self.paths["index_dir"])
        index = self._load_index(index_dir / index_name)
        metadata = self._load_metadata(index_dir / metadata_name)
        return self._query_loaded_branch(embedding, index, metadata, top_k_images)

    def search(
        self,
        image_path: str | Path,
        top_k_celebrities: int = 5,
        style_bucket: str = "anime_3d",
    ) -> list[SearchCandidate]:
        self.last_failure_reason = None
        self.last_query_face_crop_path = None
        self.last_query_face_detected = False
        self.last_query_geo_quality = None
        image_path = Path(image_path)
        top_k_images = int(self.retrieval.get("top_k_images", 20))

        detection = self.face_detector.detect_and_align(image_path, self.paths["aligned_faces_dir"])
        self.last_query_face_detected = detection.detected
        self.last_query_face_crop_path = detection.aligned_face_path

        geo_features = extract_geo_features_from_landmarks(detection.landmarks)
        self.last_query_geo_quality = str(geo_features.get("geo_quality") or "unavailable")
        geo_embedding = _prepare_geo_query_vector(geo_feature_dict_to_vector(geo_features))
        if geo_embedding is None and self.last_query_geo_quality != "failed":
            self.last_query_geo_quality = "unavailable"
        geo_hits = self._query_loaded_branch(geo_embedding, self.geo_index, self.geo_metadata, top_k_images)

        face_embedding = self.face_embedder.get_embedding(image_path)
        face_hits = self._query_branch(face_embedding, "face.index", "face_metadata.csv", top_k_images)

        clip_embedding = None
        clip_face_embedding = None
        clip_hits: list[dict[str, Any]] = []
        clip_face_hits: list[dict[str, Any]] = []
        if self.clip_extractor is not None:
            clip_embedding = self.clip_extractor.get_clip_embedding(image_path)
            clip_hits = self._query_branch(clip_embedding, "clip.index", "clip_metadata.csv", top_k_images)
            if detection.aligned_face_path:
                clip_face_embedding = self.clip_extractor.get_clip_embedding(detection.aligned_face_path)
                clip_face_hits = self._query_branch(
                    clip_face_embedding,
                    "clip_face.index",
                    "clip_face_metadata.csv",
                    top_k_images,
                )

        if not face_hits and not clip_hits and not clip_face_hits:
            reasons = [
                self.face_embedder.last_error,
                self.clip_extractor.last_error if self.clip_extractor is not None else None,
                detection.failure_reason,
                "No usable local indexes found or no embeddings could be extracted.",
            ]
            self.last_failure_reason = " | ".join(reason for reason in reasons if reason)
            return []

        grouped: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "face_score": None,
                "clip_score": None,
                "clip_face_score": None,
                "geo_attr_score": None,
                "geo_quality": self.last_query_geo_quality or "unavailable",
                "geo_branch_hit": False,
                "appeared_in_face_topk": False,
                "appeared_in_clip_topk": False,
                "appeared_in_clip_full_topk": False,
                "appeared_in_clip_face_topk": False,
                "matched_image_ids": set(),
                "evidence_paths": set(),
            }
        )

        for hit in face_hits:
            celebrity = hit["celebrity_name"]
            grouped[celebrity]["face_score"] = max(grouped[celebrity]["face_score"] or 0.0, hit["score"])
            grouped[celebrity]["appeared_in_face_topk"] = True
            grouped[celebrity]["matched_image_ids"].add(hit["image_id"])
            grouped[celebrity]["evidence_paths"].add(hit["file_path"])

        for hit in clip_hits:
            celebrity = hit["celebrity_name"]
            grouped[celebrity]["clip_score"] = max(grouped[celebrity]["clip_score"] or 0.0, hit["score"])
            grouped[celebrity]["appeared_in_clip_topk"] = True
            grouped[celebrity]["appeared_in_clip_full_topk"] = True
            grouped[celebrity]["matched_image_ids"].add(hit["image_id"])
            grouped[celebrity]["evidence_paths"].add(hit["file_path"])

        for hit in clip_face_hits:
            celebrity = hit["celebrity_name"]
            grouped[celebrity]["clip_face_score"] = max(grouped[celebrity]["clip_face_score"] or 0.0, hit["score"])
            grouped[celebrity]["appeared_in_clip_face_topk"] = True
            grouped[celebrity]["matched_image_ids"].add(hit["image_id"])
            grouped[celebrity]["evidence_paths"].add(hit["file_path"])

        for hit in geo_hits:
            celebrity = hit["celebrity_name"]
            if celebrity not in grouped:
                continue
            grouped[celebrity]["geo_attr_score"] = max(grouped[celebrity]["geo_attr_score"] or 0.0, hit["score"])
            grouped[celebrity]["geo_branch_hit"] = True

        candidates: list[SearchCandidate] = []
        for celebrity, values in grouped.items():
            branch_hit_count = sum(
                1
                for key in ["appeared_in_face_topk", "appeared_in_clip_topk", "appeared_in_clip_face_topk"]
                if values[key]
            )
            final_score = fuse_cross_domain_scores(
                values["face_score"],
                values["clip_face_score"],
                values["clip_score"],
                style_bucket=style_bucket,
            )
            candidates.append(
                SearchCandidate(
                    celebrity_name=celebrity,
                    face_score=values["face_score"],
                    clip_score=values["clip_score"],
                    clip_face_score=values["clip_face_score"],
                    geo_attr_score=values["geo_attr_score"],
                    geo_quality=values["geo_quality"],
                    geo_branch_hit=values["geo_branch_hit"],
                    final_score=final_score,
                    risk_level="Low",
                    matched_image_ids=sorted(values["matched_image_ids"]),
                    evidence_paths=sorted(values["evidence_paths"]),
                    appeared_in_face_topk=values["appeared_in_face_topk"],
                    appeared_in_clip_topk=values["appeared_in_clip_topk"],
                    appeared_in_clip_full_topk=values["appeared_in_clip_full_topk"],
                    appeared_in_clip_face_topk=values["appeared_in_clip_face_topk"],
                    branch_hit_count=branch_hit_count,
                )
            )

        candidates.sort(key=lambda item: item.final_score, reverse=True)
        margin = None
        if len(candidates) >= 2:
            margin = max(0.0, candidates[0].final_score - candidates[1].final_score)

        for candidate in candidates:
            unable_reason = get_cross_domain_unable_reason(
                face_score=candidate.face_score,
                clip_face_score=candidate.clip_face_score,
                top1_top2_margin=margin,
                failure_reason=None,
            )
            candidate.top1_top2_margin = margin
            candidate.unable_reason = unable_reason
            candidate.risk_level = get_cross_domain_risk_level(
                final_score=candidate.final_score,
                face_score=candidate.face_score,
                clip_face_score=candidate.clip_face_score,
                clip_score=candidate.clip_score,
                branch_hit_count=candidate.branch_hit_count,
                top1_top2_margin=margin,
                failure_reason=None,
            )

        return candidates[:top_k_celebrities]
