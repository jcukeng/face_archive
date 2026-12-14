"""hnswlib Adapter (Adapter pattern). Inner-product space on L2-normalized vectors.

For M up to ~100k identities brute-force GEMV becomes tens of ms per probe;
ANN keeps assignment and merge-pass interactive. distance = 1 - inner_product,
so similarity = 1 - distance.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from face_archive.errors import DependencyError, IndexError


class HnswIndex:
    """Incremental ANN index with upsert/delete and periodic rebuild."""

    def __init__(self, dim: int, capacity: int, ef: int, m: int, ef_construction: int) -> None:
        try:
            import hnswlib
        except ImportError as exc:
            raise DependencyError("hnswlib is required: pip install hnswlib") from exc
        self._hnswlib = hnswlib
        self._dim = dim
        self._ef = ef
        self._m = m
        self._efc = ef_construction
        self._capacity = max(capacity, 1024)
        self._index = hnswlib.Index(space="ip", dim=dim)
        self._index.init_index(max_elements=self._capacity, ef_construction=ef_construction, M=m)
        self._index.set_ef(ef)
        self._labels: set[int] = set()
        self._deleted = 0

    def __len__(self) -> int:
        return len(self._labels)

    def _ensure_capacity(self, extra: int) -> None:
        needed = len(self._labels) + self._deleted + extra
        if needed > self._capacity:
            self._capacity = max(needed * 2, self._capacity * 2)
            self._index.resize_index(self._capacity)

    def build(self, items: Sequence[tuple[int, np.ndarray]]) -> None:
        """Full rebuild from (label, vector) pairs."""
        self._index = self._hnswlib.Index(space="ip", dim=self._dim)
        self._capacity = max(len(items) * 2, 1024)
        self._index.init_index(max_elements=self._capacity, ef_construction=self._efc, M=self._m)
        self._index.set_ef(self._ef)
        self._labels.clear()
        self._deleted = 0
        if items:
            labels = [i for i, _ in items]
            vecs = np.stack([v for _, v in items]).astype(np.float32)
            self._index.add_items(vecs, labels)
            self._labels.update(labels)

    def upsert(self, label: int, vec: np.ndarray) -> None:
        """Insert or replace a label (mark_deleted + re-add)."""
        self._ensure_capacity(1)
        if label in self._labels:
            self._index.mark_deleted(label)
            self._deleted += 1
        self._index.add_items(np.asarray(vec, dtype=np.float32).reshape(1, -1), [label],
                              replace_deleted=True)
        self._labels.add(label)

    def remove(self, label: int) -> None:
        if label in self._labels:
            self._index.mark_deleted(label)
            self._labels.discard(label)
            self._deleted += 1

    def query(self, vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return [(label, similarity)] sorted desc; empty if index empty."""
        if not self._labels:
            return []
        k = min(k, len(self._labels))
        try:
            labels, distances = self._index.knn_query(
                np.asarray(vec, dtype=np.float32).reshape(1, -1), k=k)
        except Exception as exc:  # noqa: BLE001
            raise IndexError(str(exc)) from exc
        return [(int(l), float(1.0 - d)) for l, d in zip(labels[0], distances[0])]