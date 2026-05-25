from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.common.logger import get_logger


LOGGER = get_logger(__name__)


class ClipStyleExtractor:
    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self._model = None
        self._preprocess = None
        self.available = True
        self.last_error: str | None = None

    @property
    def model_version(self) -> str:
        return f"open_clip:{self.model_name}:{self.pretrained}"

    def _load_model(self) -> bool:
        if not self.available:
            return False
        if self._model is not None:
            return True
        try:
            import open_clip
            import torch

            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
                device=self.device,
            )
            model.eval()
            self._model = model
            self._preprocess = preprocess
            self._torch = torch
            return True
        except Exception as exc:
            self.available = False
            self.last_error = f"CLIP unavailable, falling back to face-only mode: {exc}"
            LOGGER.warning(self.last_error)
            return False

    def get_clip_embedding(self, image_path: str | Path) -> np.ndarray | None:
        if not self._load_model():
            return None

        try:
            image = Image.open(image_path).convert("RGB")
            tensor = self._preprocess(image).unsqueeze(0).to(self.device)
            with self._torch.no_grad():
                features = self._model.encode_image(tensor)
            vector = features.detach().cpu().numpy()[0].astype(np.float32)
            norm = np.linalg.norm(vector)
            if norm <= 0:
                self.last_error = "CLIP embedding has zero norm"
                return None
            return vector / norm
        except Exception as exc:
            self.last_error = f"CLIP extraction failed for {image_path}: {exc}"
            LOGGER.warning(self.last_error)
            return None
