from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.hashing import sha256_file
from src.common.logger import get_logger
from src.common.schemas import FaceDetectionResult


LOGGER = get_logger(__name__)


class FaceDetector:
    def __init__(
        self,
        model_name: str = "buffalo_l",
        provider: str = "CPUExecutionProvider",
        ctx_id: int = -1,
    ) -> None:
        self.model_name = model_name
        self.provider = provider
        self.ctx_id = ctx_id
        self._app = None
        self.last_error: str | None = None

    @property
    def model_version(self) -> str:
        return f"insightface:{self.model_name}"

    def _load_app(self):
        if self._app is not None:
            return self._app
        try:
            from insightface.app import FaceAnalysis

            app = FaceAnalysis(name=self.model_name, providers=[self.provider])
            app.prepare(ctx_id=self.ctx_id, det_size=(640, 640))
            self._app = app
            return self._app
        except Exception as exc:
            self.last_error = f"InsightFace detector failed to initialize: {exc}"
            LOGGER.error(self.last_error)
            return None

    @staticmethod
    def _largest_face(faces):
        if not faces:
            return None
        return max(faces, key=lambda face: max(0.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])))

    @staticmethod
    def _crop_fallback(image: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        return image[y1:y2, x1:x2]

    def detect_and_align(self, image_path: str | Path, output_dir: str | Path) -> FaceDetectionResult:
        try:
            import cv2
        except Exception as exc:
            return FaceDetectionResult(detected=False, failure_reason=f"OpenCV is unavailable: {exc}")

        app = self._load_app()
        if app is None:
            return FaceDetectionResult(detected=False, failure_reason=self.last_error)

        path = Path(image_path)
        image = cv2.imread(str(path))
        if image is None:
            return FaceDetectionResult(detected=False, failure_reason=f"Could not read image: {path}")

        try:
            faces = app.get(image)
        except Exception as exc:
            reason = f"InsightFace detection failed for {path}: {exc}"
            LOGGER.warning(reason)
            return FaceDetectionResult(detected=False, failure_reason=reason)

        face = self._largest_face(faces)
        if face is None:
            return FaceDetectionResult(detected=False, failure_reason="No face detected")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        aligned_file = output_path / f"{path.stem}_{sha256_file(path)[:12]}_aligned.jpg"

        try:
            from insightface.utils import face_align

            aligned = face_align.norm_crop(image, landmark=face.kps, image_size=112)
        except Exception:
            aligned = self._crop_fallback(image, face.bbox)

        if aligned.size == 0:
            return FaceDetectionResult(detected=False, failure_reason="Aligned face crop is empty")

        cv2.imwrite(str(aligned_file), aligned)
        landmarks = face.kps.astype(float).tolist() if getattr(face, "kps", None) is not None else None
        quality_score = float(getattr(face, "det_score", 0.0))
        return FaceDetectionResult(
            detected=True,
            bbox=face.bbox.astype(float).tolist(),
            landmarks=landmarks,
            aligned_face_path=str(aligned_file),
            quality_score=quality_score,
        )


def detect_and_align(image_path: str | Path, output_dir: str | Path) -> FaceDetectionResult:
    return FaceDetector().detect_and_align(image_path, output_dir)
