"""Quality gate Strategy: classify a face into the highest passed tier."""

from __future__ import annotations

from face_archive.models import FaceRow, Gate, QualityTier, SourceProfile


class QualityGate:
    """Evaluate per-component min-gates. Monotone: UPDATE implies ENROLL implies FLOOR."""

    def __init__(self, profile: SourceProfile) -> None:
        self._floor = profile.floor
        self._enroll = profile.enroll
        self._update = profile.update

    @staticmethod
    def _passes(face: FaceRow, gate: Gate) -> bool:
        return (
            face.det_score >= gate.det_score
            and face.size_px >= gate.size_px
            and face.sharpness >= gate.sharpness
            and abs(face.yaw_deg) <= gate.yaw_deg
        )

    def tier(self, face: FaceRow) -> QualityTier:
        """Return highest gate passed; REJECTED if below floor."""
        if self._passes(face, self._update):
            return QualityTier.UPDATE
        if self._passes(face, self._enroll):
            return QualityTier.ENROLL
        if self._passes(face, self._floor):
            return QualityTier.IDENTIFY_ONLY
        return QualityTier.REJECTED