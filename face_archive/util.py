"""Pure math / CV helpers. No persistence, no backend calls."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return a float32 L2-normalized copy (zero vector safe)."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return v
    return (v / norm).astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for (assumed normalized) vectors."""
    return float(np.dot(a, b))


def running_centroid(old: np.ndarray, n_old: int, new: np.ndarray, weight: float = 1.0) -> np.ndarray:
    """Weighted running mean, re-normalized.

    Komentar: центроид храним нормализованным, чтобы inner product == cos_sim.
    Вес качества позволяет сильным лицам влиять больше, чем слабым.
    """
    n_new = n_old + weight
    merged = (old * n_old + new * weight) / max(n_new, 1e-9)
    return l2_normalize(merged)


def farthest_point_sampling(vectors: Sequence[np.ndarray], k: int) -> list[int]:
    """Greedy farthest-point selection; returns indices of up to k diverse vectors.

    Komentar: эталоны должны покрывать ракурсы/возраст/освещение, а не быть
    клонами одного удачного кадра. FPS даёт разнообразие детерминированно.
    """
    n = len(vectors)
    if n == 0:
        return []
    k = min(k, n)
    mat = np.stack([l2_normalize(v) for v in vectors]).astype(np.float32)
    selected = [0]
    min_sim = mat @ mat[0]  # similarity to the first selected point
    for _ in range(1, k):
        # выбираем точку, наименее похожую на уже выбранные (max distance)
        idx = int(np.argmin(min_sim))
        if idx in selected:
            break
        selected.append(idx)
        min_sim = np.minimum(min_sim, mat @ mat[idx])
    return selected


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def sharpness_laplacian(image: np.ndarray, bbox: Sequence[float]) -> float:
    """Variance of Laplacian on the face crop (blur proxy).

    Komentar: порог резкости зависит от разрешения источника; калибруется
    per-source, поэтому здесь только сырое измерение, без нормировки.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(max(0, min(v, lim))) for v, lim in
                      ((bbox[0], w), (bbox[1], h), (bbox[2], w), (bbox[3], h)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 0.0
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def yaw_from_kps(kps: np.ndarray) -> float:
    """Rough yaw estimate from 5-point landmarks (fallback when pose absent).

    Komentar: асимметрия расстояний нос-глаза даёт грубый proxy поворота;
    точность не критична, это только quality-gate, не метрика идентификации.
    """
    if kps is None or kps.shape[0] < 3:
        return 0.0
    left_eye, right_eye, nose = kps[0], kps[1], kps[2]
    eye_dist = float(np.linalg.norm(right_eye - left_eye)) + 1e-9
    d_left = float(np.linalg.norm(nose - left_eye))
    d_right = float(np.linalg.norm(nose - right_eye))
    asym = (d_right - d_left) / eye_dist
    return float(np.clip(asym * 90.0, -90.0, 90.0))


def composite_quality(det_score: float, size_px: float, sharpness: float, yaw_deg: float) -> float:
    """Ordering-only composite score (not a gate). Higher = better anchor."""
    size_f = min(1.0, size_px / 160.0)
    sharp_f = min(1.0, math.log1p(max(sharpness, 0.0)) / math.log1p(500.0))
    pose_f = max(0.0, 1.0 - abs(yaw_deg) / 90.0)
    return float(det_score * size_f * sharp_f * pose_f)


def encode_embedding(vec: np.ndarray) -> bytes:
    """Serialize float32 embedding to BLOB."""
    return l2_normalize(vec).tobytes(order="C")


def decode_embedding(blob: bytes) -> np.ndarray:
    """Deserialize BLOB to float32 vector."""
    return np.frombuffer(blob, dtype=np.float32).copy()