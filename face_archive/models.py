"""Domain models (dataclasses / enums). No I/O, no third-party logic here."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class FaceStatus(str, Enum):
    """Lifecycle of a face record."""

    EXTRACTED = "extracted"
    ASSIGNED = "assigned"
    DEFERRED = "deferred"
    REJECTED = "rejected"
    DUPLICATE = "duplicate"
    PENDING = "pending"


class QualityTier(str, Enum):
    """Highest quality gate passed by a face (monotone: UPDATE > ENROLL > FLOOR)."""

    REJECTED = "rejected"
    IDENTIFY_ONLY = "identify_only"
    ENROLL = "enroll"
    UPDATE = "update"


class IdentityStatus(str, Enum):
    ACTIVE = "active"
    MERGED = "merged"


@dataclass(frozen=True, slots=True)
class Gate:
    """Per-component minimum quality gate (interpretable, not a weighted sum)."""

    det_score: float
    size_px: float
    sharpness: float = 0.0
    yaw_deg: float = 180.0


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Similarity thresholds for one source profile."""

    t_match: float
    t_match_lowq: float
    t_update: float
    t_merge: float
    t_distinct: float


@dataclass(frozen=True, slots=True)
class KindProfile:
    """Resolved per-kind (data typology) configuration: thresholds + quality gates."""

    name: str
    thresholds: Thresholds
    floor: Gate
    enroll: Gate
    update: Gate


@dataclass(frozen=True, slots=True)
class FaceDetection:
    """Raw detector output for one face."""

    bbox: tuple[float, float, float, float]
    det_score: float
    embedding: np.ndarray
    kps: Optional[np.ndarray] = None
    pose: Optional[tuple[float, float, float]] = None  # (pitch, yaw, roll)


@dataclass(frozen=True, slots=True)
class QualityMetrics:
    """Per-face quality signals computed in Phase A."""

    det_score: float
    size_px: float
    sharpness: float
    yaw_deg: float
    pitch_deg: float
    score: float  # composite, used only for deterministic ordering


@dataclass(frozen=True, slots=True)
class FaceRow:
    """Persisted face record with decoded embedding."""

    id: int
    file_id: int
    source_id: int
    bbox: tuple[float, float, float, float]
    det_score: float
    size_px: float
    sharpness: float
    yaw_deg: float
    pitch_deg: float
    quality_score: float
    embedding: np.ndarray
    status: FaceStatus
    identity_id: Optional[int]


@dataclass(frozen=True, slots=True)
class IdentityRow:
    """Persisted visual identity."""

    id: int
    centroid: np.ndarray
    n_faces: int
    anchor_face_id: int
    label: Optional[str]
    status: IdentityStatus
    merged_into: Optional[int]
    sources: tuple[int, ...]
    confidence: str


@dataclass(frozen=True, slots=True)
class ExemplarRow:
    """One diverse representative vector of an identity."""

    face_id: int
    embedding: np.ndarray
    quality: float


@dataclass(frozen=True, slots=True)
class PendingRow:
    """Quarantined singleton awaiting a second match."""

    face_id: int
    source_id: int
    embedding: np.ndarray
    quality: float


@dataclass(slots=True)
class AssignmentStats:
    """Mutable counters for Phase B reporting."""

    assigned: int = 0
    promoted: int = 0
    singletons: int = 0
    pending: int = 0
    deferred: int = 0
    rejected: int = 0
    updated: int = 0
    identities: int = 0
    merges: int = 0
    deferred_assigned: int = 0
    extra: dict = field(default_factory=dict)