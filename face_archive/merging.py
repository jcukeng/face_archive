"""Constrained merge-pass: ANN top-k -> cannot-link veto -> exemplar confirmation.

Fixes online fragmentation without O(M^2). Co-occurrence cannot-link is
similarity-gated (twins/clones respected). Cross-source threshold = max.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from face_archive.ann import HnswIndex
from face_archive.config import AppConfig, ThresholdResolver
from face_archive.database import Repository
from face_archive.models import IdentityStatus
from face_archive.util import cosine_sim, farthest_point_sampling, l2_normalize

log = logging.getLogger(__name__)


class _UnionFind:
    def __init__(self, ids: list[int]) -> None:
        self.parent = {i: i for i in ids}
        self.members: dict[int, list[int]] = {i: [i] for i in ids}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        # survivor — корень большей группы (детерминированно по размеру)
        if len(self.members[ra]) < len(self.members[rb]):
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.members[ra].extend(self.members[rb])
        del self.members[rb]
        return ra


class MergePipeline:
    """Greedy constrained agglomeration over identity centroids."""

    def __init__(self, repo: Repository, resolver: ThresholdResolver, cfg: AppConfig,
                 index: HnswIndex) -> None:
        self._repo = repo
        self._resolver = resolver
        self._cfg = cfg
        self._index = index

    def _exemplar_confirm(self, a: int, b: int, threshold: float) -> bool:
        """Require at least one exemplar pair above threshold (evidence beyond centroid)."""
        ea = self._repo.get_exemplars(a)
        eb = self._repo.get_exemplars(b)
        if not ea or not eb:
            return False
        best = max(cosine_sim(x.embedding, y.embedding) for x in ea for y in eb)
        return best >= threshold

    def run(self) -> int:
        total_merges = 0
        must, cannot_override = self._repo.overrides()
        for pass_no in range(self._cfg.assignment.merge_passes):
            identities = self._repo.active_identities()
            if len(identities) < 2:
                break
            self._index.build([(i.id, i.centroid) for i in identities])
            by_id = {i.id: i for i in identities}
            uf = _UnionFind([i.id for i in identities])
            proposed: list[tuple[int, int, float]] = []

            for ident in identities:
                for label, sim in self._index.query(ident.centroid,
                                                    self._cfg.assignment.merge_candidate_k + 1):
                    if label == ident.id or label not in by_id:
                        continue
                    a, b = (ident.id, label) if ident.id < label else (label, ident.id)
                    if uf.find(a) == uf.find(b):
                        continue
                    pair = (a, b)
                    if pair in cannot_override:
                        continue
                    forced = pair in must
                    ga, gb = uf.members[uf.find(a)], uf.members[uf.find(b)]
                    # cannot-link veto: распространяется на все члены групп
                    if not forced and self._repo.cannot_link_between_groups(ga, gb):
                        continue
                    sa = by_id[a].sources
                    sb = by_id[b].sources
                    threshold = self._resolver.cross_source_t_merge(sa, sb)
                    if not forced:
                        if sim < threshold:
                            continue
                        if not self._exemplar_confirm(a, b, threshold):
                            continue
                    proposed.append((a, b, sim))

            # применяем предложения через union-find с повторной проверкой ограничений
            merged_this_pass = 0
            for a, b, sim in sorted(proposed, key=lambda t: -t[2]):
                ra, rb = uf.find(a), uf.find(b)
                if ra == rb:
                    continue
                ga, gb = uf.members[ra], uf.members[rb]
                pair = (min(a, b), max(a, b))
                forced = pair in must
                if not forced and self._repo.cannot_link_between_groups(ga, gb):
                    continue
                self._apply_merge(ga, gb)
                uf.union(a, b)
                merged_this_pass += 1
                self._repo.add_audit("merge", f"{gb} -> {ga} sim={sim:.4f}")
            total_merges += merged_this_pass
            log.info("Merge pass %d: %d merges", pass_no + 1, merged_this_pass)
            if merged_this_pass == 0:
                break
        return total_merges

    def _apply_merge(self, group_a: list[int], group_b: list[int]) -> None:
        """Survivor = largest identity; recompute centroid/exemplars; reassign faces."""
        idents = [self._repo.get_identity(i) for i in group_a + group_b]
        idents = [i for i in idents if i is not None]
        survivor = max(idents, key=lambda i: (i.n_faces, -i.id))
        others = [i for i in idents if i.id != survivor.id]

        total_n = sum(i.n_faces for i in idents)
        weighted = np.zeros_like(survivor.centroid)
        for i in idents:
            weighted += i.centroid * i.n_faces
        centroid = l2_normalize(weighted / max(total_n, 1))
        sources = tuple(set(s for i in idents for s in i.sources))

        # эталоны: FPS по объединению наборов, capped K
        all_ex = []
        for i in idents:
            all_ex.extend(self._repo.get_exemplars(i.id))
        k = self._cfg.assignment.exemplars_k
        if all_ex:
            idxs = farthest_point_sampling([e.embedding for e in all_ex], k)
            chosen = [(all_ex[j].face_id, all_ex[j].embedding, all_ex[j].quality) for j in idxs]
            self._repo.replace_exemplars(survivor.id, chosen)

        self._repo.update_identity(survivor.id, centroid=centroid, n_faces=total_n, sources=sources)
        for other in others:
            self._repo.reassign_faces(other.id, survivor.id)
            self._repo.update_identity(other.id, status=IdentityStatus.MERGED, merged_into=survivor.id)
            self._index.remove(other.id)
        self._index.upsert(survivor.id, centroid)