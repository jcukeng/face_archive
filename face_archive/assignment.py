"""Phase B: online identify/enroll/update over persisted vectors + deferred pass.

Decomposition: Read permissive, Create strict, Update strictest (hysteresis).
Quarantine promotes singletons on second match. Gallery is fully rebuilt each
run, so threshold tuning is cheap and never re-runs detection.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from face_archive.ann import HnswIndex
from face_archive.config import AppConfig, ThresholdResolver
from face_archive.database import Repository
from face_archive.models import AssignmentStats, FaceRow, FaceStatus, QualityTier
from face_archive.quality import QualityGate
from face_archive.util import cosine_sim, l2_normalize, running_centroid

log = logging.getLogger(__name__)


class AssignmentPipeline:
    """Online gallery builder (your enrollment/probe loop + safety gates)."""

    def __init__(self, repo: Repository, resolver: ThresholdResolver, cfg: AppConfig,
                 centroid_index: HnswIndex, pending_index: HnswIndex) -> None:
        self._repo = repo
        self._resolver = resolver
        self._cfg = cfg
        self._index = centroid_index
        self._pending_index = pending_index
        self._gates: dict[int, QualityGate] = {}
        self._exemplar_cache: dict[int, list[np.ndarray]] = {}
        self.stats = AssignmentStats()

    def _gate(self, source_id: int) -> QualityGate:
        if source_id not in self._gates:
            self._gates[source_id] = QualityGate(self._resolver.profile(source_id))
        return self._gates[source_id]

    def _exemplars(self, identity_id: int) -> list[np.ndarray]:
        if identity_id not in self._exemplar_cache:
            self._exemplar_cache[identity_id] = [e.embedding for e in self._repo.get_exemplars(identity_id)]
        return self._exemplar_cache[identity_id]

    def _invalidate(self, identity_id: int) -> None:
        self._exemplar_cache.pop(identity_id, None)

    def _match_gallery(self, vec: np.ndarray, source_id: int, tier: QualityTier
                       ) -> tuple[Optional[int], float]:
        """ANN top-k over centroids -> exact max-sim re-score with exemplars.

    Komentar: ANN даёт кандидатов по центроиду; эталоны ловят ракурс/возраст,
    которые центроид усредняет. Итоговый score = max(centroid, exemplars).
    """
        th = self._resolver.thresholds(source_id)
        candidates = self._index.query(vec, self._cfg.assignment.candidate_k)
        best_id, best_sim = None, -1.0
        for label, centroid_sim in candidates:
            ident = self._repo.get_identity(label)
            if ident is None or ident.status.value != "active":
                continue
            score = centroid_sim
            for ex in self._exemplars(label):
                score = max(score, cosine_sim(vec, ex))
            if score > best_sim:
                best_id, best_sim = label, score
        # адаптивный порог: слабые лица требуют большей уверенности (компенсация шума)
        threshold = th.t_match_lowq if tier == QualityTier.IDENTIFY_ONLY else th.t_match
        if best_id is not None and best_sim >= threshold:
            return best_id, best_sim
        return None, best_sim

    def _update_identity(self, identity_id: int, face: FaceRow, sim: float) -> None:
        ident = self._repo.get_identity(identity_id)
        if ident is None:
            return
        th = self._resolver.thresholds(face.source_id)
        gate = self._gate(face.source_id)
        # гистерезис: обновляем шаблон только при высокой уверенности И качестве
        if gate.tier(face) != QualityTier.UPDATE or sim < th.t_update:
            return
        new_centroid = running_centroid(ident.centroid, ident.n_faces, face.embedding, weight=1.0)
        sources = tuple(set(ident.sources) | {face.source_id})
        self._repo.update_identity(identity_id, centroid=new_centroid,
                                   n_faces=ident.n_faces + 1, sources=sources)
        self._index.upsert(identity_id, new_centroid)
        self._maintain_exemplars(identity_id, face)
        self._invalidate(identity_id)
        self.stats.updated += 1

    def _maintain_exemplars(self, identity_id: int, face: FaceRow) -> None:
        """Keep K diverse high-quality exemplars; replace nearest if new is better.

    Komentar: новый вектор заменяет ближайший к себе эталон только если он
    качественнее — так набор остаётся разнесённым и не деградирует.
    """
        k = self._cfg.assignment.exemplars_k
        exs = self._repo.get_exemplars(identity_id)
        if len(exs) < k:
            self._repo.add_exemplar(identity_id, face.id, face.embedding, face.quality_score)
            return
        sims = [cosine_sim(face.embedding, e.embedding) for e in exs]
        nearest = int(np.argmax(sims))
        if face.quality_score >= exs[nearest].quality:
            items = [(e.face_id, e.embedding, e.quality) for e in exs]
            items[nearest] = (face.id, face.embedding, face.quality_score)
            self._repo.replace_exemplars(identity_id, items)

    def _promote(self, pending_face_id: int, pending_vec: np.ndarray, pending_source: int,
                 face: FaceRow) -> int:
        centroid = l2_normalize((pending_vec + face.embedding) / 2.0)
        sources = (pending_source, face.source_id)
        ident_id = self._repo.create_identity(centroid, anchor_face_id=pending_face_id,
                                              sources=sources, n_faces=2)
        self._repo.add_exemplar(ident_id, pending_face_id, pending_vec, 1.0)
        self._repo.add_exemplar(ident_id, face.id, face.embedding, face.quality_score)
        self._repo.set_face(pending_face_id, ident_id, FaceStatus.ASSIGNED)
        self._repo.set_face(face.id, ident_id, FaceStatus.ASSIGNED)
        self._repo.delete_pending(pending_face_id)
        self._pending_index.remove(pending_face_id)
        self._index.upsert(ident_id, centroid)
        self.stats.promoted += 1
        self.stats.assigned += 2
        return ident_id

    def run_main(self) -> AssignmentStats:
        """Full gallery rebuild + online assignment, high-quality faces first."""
        self._repo.reset_gallery()
        self._index.build([])
        self._pending_index.build([])
        self._exemplar_cache.clear()
        self.stats = AssignmentStats()

        # порядок: лучшие якоря раньше -> меньше фрагментация (смягчение order dependence)
        for face in self._repo.iter_faces_by_status(FaceStatus.EXTRACTED):
            tier = self._gate(face.source_id).tier(face)
            if tier == QualityTier.REJECTED:
                self._repo.set_face(face.id, None, FaceStatus.REJECTED)
                self.stats.rejected += 1
                continue

            ident_id, sim = self._match_gallery(face.embedding, face.source_id, tier)
            if ident_id is not None:
                self._repo.set_face(face.id, ident_id, FaceStatus.ASSIGNED)
                self.stats.assigned += 1
                self._update_identity(ident_id, face, sim)
                continue

            # ENROLL: только quality-passing; режим регистрации задаётся min_samples
            if tier in (QualityTier.ENROLL, QualityTier.UPDATE):
                if self._cfg.assignment.min_samples == 1:
                    self._register_singleton(face)
                    continue
                th = self._resolver.thresholds(face.source_id)
                pend = self._pending_index.query(face.embedding, 1)
                if pend and pend[0][1] >= th.t_match:
                    p_face_id = pend[0][0]
                    prow = next((p for p in self._repo.iter_pending() if p.face_id == p_face_id), None)
                    if prow is not None:
                        self._promote(prow.face_id, prow.embedding, prow.source_id, face)
                        continue
                self._repo.add_pending(face.id, face.source_id, face.embedding, face.quality_score)
                self._pending_index.upsert(face.id, face.embedding)
                self._repo.set_face(face.id, None, FaceStatus.PENDING)
                self.stats.pending += 1
            else:
                self._repo.set_face(face.id, None, FaceStatus.DEFERRED)
                self.stats.deferred += 1

        self.stats.identities = len(self._repo.active_identities())
        self._repo.add_audit("assignment_main", str(self.stats))
        log.info("Phase B main: %s", self.stats)
        return self.stats

    def run_deferred(self) -> int:
        """Re-match deferred faces against the mature (post-merge) gallery."""
        assigned = 0
        for face in self._repo.iter_faces_by_status(FaceStatus.DEFERRED):
            ident_id, sim = self._match_gallery(face.embedding, face.source_id, QualityTier.IDENTIFY_ONLY)
            if ident_id is not None:
                self._repo.set_face(face.id, ident_id, FaceStatus.ASSIGNED)
                assigned += 1
        self.stats.deferred_assigned = assigned
        self._repo.add_audit("deferred", f"assigned={assigned}")
        log.info("Deferred pass: assigned=%d", assigned)
        return assigned

    def _register_singleton(self, face: FaceRow) -> int:
        """Register a quality-passing unmatched face as its own identity (min_samples=1).

        Komentar: для датасетов с преобладанием уникальных лиц карантин подавлял
        бы почти весь выход; quality-gates уже отсекают мусор, поэтому одиночку
        можно регистрировать сразу без риска фантомов.
        """
        ident_id = self._repo.create_identity(
            centroid=face.embedding,
            anchor_face_id=face.id,
            sources=(face.source_id,),
            n_faces=1,
        )
        self._repo.add_exemplar(ident_id, face.id, face.embedding, face.quality_score)
        self._repo.set_face(face.id, ident_id, FaceStatus.ASSIGNED)
        self._index.upsert(ident_id, face.embedding)
        self.stats.assigned += 1
        self.stats.singletons += 1
        return ident_id