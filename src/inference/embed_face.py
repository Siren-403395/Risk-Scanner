from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.logger import get_logger


LOGGER = get_logger(__name__)


class FaceEmbedder:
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
            self.last_error = f"InsightFace embedder failed to initialize: {exc}"
            LOGGER.error(self.last_error)
            return None

    @staticmethod
    def _largest_face(faces):
        if not faces:
            return None
        return max(faces, key=lambda face: max(0.0, (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])))

    def get_embedding(self, image_path: str | Path) -> np.ndarray | None:
        try:
            import cv2
        except Exception as exc:
            self.last_error = f"OpenCV is unavailable: {exc}"
            LOGGER.warning(self.last_error)
            return None

        app = self._load_app()
        if app is None:
            return None

        path = Path(image_path)
        image = cv2.imread(str(path))
        if image is None:
            self.last_error = f"Could not read image: {path}"
            LOGGER.warning(self.last_error)
            return None

        try:
            faces = app.get(image)
        except Exception as exc:
            self.last_error = f"InsightFace embedding failed for {path}: {exc}"
            LOGGER.warning(self.last_error)
            return None

        face = self._largest_face(faces)
        if face is None:
            self.last_error = "No face detected"
            return None

        vector = getattr(face, "normed_embedding", None)
        if vector is None:
            vector = getattr(face, "embedding", None)
        if vector is None:
            self.last_error = "No embedding returned by InsightFace"
            return None

        embedding = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(embedding)
        if norm <= 0:
            self.last_error = "Face embedding has zero norm"
            return None
        return embedding / norm
