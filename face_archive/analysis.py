"""Co-occurrence analysis + threshold calibration.

cannot-link is similarity-gated: low-sim co-occurrence proves distinctness;
high-sim co-occurrence is ambiguous (twins / generation clones) => same_identity
default, no veto, no calibration negative. Calibration uses raw co-occurring
face pairs (no identities needed), breaking the chicken-and-egg with assignment.
"""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path

import numpy as np

from face_archive.config import AppConfig, ThresholdResolver
from face_archive.database import Repository
from face_archive.models import FaceStatus
from face_archive.util import bbox_iou, cosine_sim

log = logging.getLogger(__name__)


class CooccurrenceBuilder:
    """Build cannot_link / negatives / multi_instance from current assignments."""

    def __init__(self, repo: Repository, resolver: ThresholdResolver, cfg: AppConfig) -> None:
        self._repo = repo
        self._resolver = resolver
        self._cfg = cfg

    def run(self) -> dict[str, int]:
        stats = {"cannot_link": 0, "negatives": 0, "multi_instance": 0, "duplicates": 0}
        for file_id, source_id in self._repo.multi_face_files():
            faces = [f for f in self._repo.faces_for_file(file_id)
                     if f.status == FaceStatus.ASSIGNED and f.identity_id is not None]
            if len(faces) < 2:
                continue
            # дубль детекции одного физического лица: высокий IoU -> оставляем лучшее
            faces = self._dedup(faces, stats)
            if len(faces) > self._cfg.assignment.max_pairs_per_file:
                log.debug("Skip crowd file %d (%d faces)", file_id, len(faces))
                continue
            t_distinct = self._resolver.thresholds(source_id).t_distinct
            for fa, fb in itertools.combinations(faces, 2):
                ia, ib = fa.identity_id, fb.identity_id
                if ia == ib:
                    # штатный multi-instance (клон/близнецы) — info, не аномалия
                    self._repo.add_multi_instance(file_id, ia, 2, "clone_or_twin")
                    stats["multi_instance"] += 1
                    continue
                sim = cosine_sim(fa.embedding, fb.embedding)
                if sim < t_distinct:
                    self._repo.upsert_cannot_link(ia, ib, file_id)
                    self._repo.add_negative(source_id, sim)
                    stats["cannot_link"] += 1
                    stats["negatives"] += 1
                else:
                    # неоднозначность: близнецы/клоны — veto не строим
                    self._repo.add_multi_instance(file_id, ia, 2, "ambiguous_high_sim")
                    stats["multi_instance"] += 1
        self._repo.add_audit("cooccurrence", str(stats))
        log.info("Co-occurrence: %s", stats)
        return stats

    def _dedup(self, faces: list, stats: dict) -> list:
        kept: list = []
        dropped: set[int] = set()
        for i, fa in enumerate(faces):
            if fa.id in dropped:
                continue
            for fb in faces[i + 1:]:
                if fb.id in dropped:
                    continue
                if bbox_iou(fa.bbox, fb.bbox) > 0.5:
                    loser = fa if fa.quality_score < fb.quality_score else fb
                    dropped.add(loser.id)
                    self._repo.set_face(loser.id, None, FaceStatus.DUPLICATE)
                    stats["duplicates"] += 1
                    if loser.id == fa.id:
                        break
            if fa.id not in dropped:
                kept.append(fa)
        return kept


class Calibrator:
    """Suggest T_merge/T_match per source from low-sim co-occurrence negatives."""

    def __init__(self, repo: Repository, resolver: ThresholdResolver, cfg: AppConfig) -> None:
        self._repo = repo
        self._resolver = resolver
        self._cfg = cfg

    def run(self) -> dict:
        """Raw negatives from multi-face files (identities not required)."""
        per_source: dict[int, list[float]] = {}
        for file_id, source_id in self._repo.multi_face_files():
            faces = self._repo.faces_for_file(file_id)
            if len(faces) < 2 or len(faces) > self._cfg.assignment.max_pairs_per_file:
                continue
            t_distinct = self._resolver.thresholds(source_id).t_distinct
            bucket = per_source.setdefault(source_id, [])
            for fa, fb in itertools.combinations(faces, 2):
                sim = cosine_sim(fa.embedding, fb.embedding)
                # только надёжно разные пары; верхний хвост (клоны/близнецы) исключаем
                if sim < t_distinct:
                    bucket.append(sim)

        suggestions: dict[str, dict] = {}
        q = self._cfg.calibration.quantile
        margin = self._cfg.calibration.margin
        for sid, sims in per_source.items():
            profile = self._resolver.profile(sid)
            entry: dict = {"kind": profile.kind, "n_samples": len(sims)}
            if len(sims) >= self._cfg.calibration.min_samples:
                t_merge = float(np.quantile(np.asarray(sims, dtype=np.float32), q))
                t_merge = float(np.clip(t_merge, 0.0, 1.0))
                entry["T_merge_suggested"] = round(t_merge, 4)
                entry["T_match_suggested"] = round(max(0.0, t_merge - margin), 4)
                entry["quantile"] = q
            else:
                entry["note"] = "insufficient samples; keep profile defaults"
            suggestions[profile.root] = entry

        out = Path(self._cfg.calibration.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(suggestions, indent=2, ensure_ascii=False), encoding="utf-8")
        self._repo.add_audit("calibration", json.dumps(suggestions, ensure_ascii=False))
        log.info("Calibration suggestions written to %s", out)
        return suggestions