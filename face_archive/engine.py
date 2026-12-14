"""InsightFace Adapter + image I/O. Isolates the third-party backend (DIP)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from face_archive.errors import DependencyError, EngineError
from face_archive.models import FaceDetection

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def scan_images(root: str | Path) -> Iterator[Path]:
    """Recursively yield image files under root (sorted for determinism)."""
    base = Path(root)
    if not base.is_dir():
        raise EngineError(f"Source root is not a directory: {base}")
    for dirpath, _dirnames, filenames in os.walk(base):
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix.lower() in VALID_EXTENSIONS:
                yield p


def read_image(path: str | Path) -> Optional[np.ndarray]:
    """Decode image; return None on failure (recoverable)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return img


class InsightFaceEngine:
    """Adapter over InsightFace FaceAnalysis; single GPU by default."""

    def __init__(self, model_name: str, device_id: int, det_size: tuple[int, int]) -> None:
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise DependencyError("insightface is required: pip install insightface") from exc

        if device_id >= 0:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            provider_options = [{"device_id": device_id}, {}]
        else:
            providers = ["CPUExecutionProvider"]
            provider_options = None
        try:
            self._app = FaceAnalysis(name=model_name, providers=providers,
                                     provider_options=provider_options)
            self._app.prepare(ctx_id=device_id, det_size=det_size)
        except Exception as exc:  # noqa: BLE001
            raise EngineError(f"Failed to initialize InsightFace: {exc}") from exc

    def detect(self, image: np.ndarray) -> list[FaceDetection]:
        """Return all detected faces with normalized embeddings."""
        try:
            faces = self._app.get(image)
        except Exception as exc:  # noqa: BLE001
            raise EngineError(str(exc)) from exc
        out: list[FaceDetection] = []
        for f in faces:
            bbox = tuple(float(v) for v in f.bbox)
            pose = getattr(f, "pose", None)
            pose_t = tuple(float(v) for v in pose) if pose is not None else None
            out.append(FaceDetection(
                bbox=bbox,
                det_score=float(f.det_score),
                embedding=np.asarray(f.normed_embedding, dtype=np.float32),
                kps=np.asarray(f.kps, dtype=np.float32) if getattr(f, "kps", None) is not None else None,
                pose=pose_t,
            ))
        return out