"""hnswlib Adapter (Adapter pattern). Inner-product space on L2-normalized vectors.

For M up to ~100k identities brute-force GEMV becomes tens of ms per probe;
ANN keeps assignment and merge-pass interactive. distance = 1 - inner_product,
so similarity = 1 - distance.

IMPORTANT: allow_replace_deleted=True must be set at init_index time, otherwise
add_items(..., replace_deleted=True) raises
"Replacement of deleted elements is disabled in constructor".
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
        self._index = self._new_index(self._capacity)
        self._labels: set[int] = set()
        self._deleted = 0

    def _new_index(self, capacity: int):
        """Create underlying hnswlib index with replace-deleted support enabled.

        Komentar: флаг allow_replace_deleted живёт именно в init_index, а не в
        конструкторе Index и не в add_items; без него upsert через mark_deleted
        невозможен.
        """
        index = self._hnswlib.Index(space="ip", dim=self._dim)
        index.init_index(
            max_elements=capacity,
            ef_construction=self._efc,
            M=self._m,
            allow_replace_deleted=True,
        )
        index.set_ef(self._ef)
        return index

    def __len__(self) -> int:
        return len(self._labels)

    def _ensure_capacity(self, extra: int) -> None:
        needed = len(self._labels) + self._deleted + extra
        if needed > self._capacity:
            self._capacity = max(needed * 2, self._capacity * 2)
            self._index.resize_index(self._capacity)

    def build(self, items: Sequence[tuple[int, np.ndarray]]) -> None:
        """Full rebuild from (label, vector) pairs."""
        self._capacity = max(len(items) * 2, 1024)
        self._index = self._new_index(self._capacity)
        self._labels.clear()
        self._deleted = 0
        if items:
            labels = [i for i, _ in items]
            vecs = np.stack([v for _, v in items]).astype(np.float32)
            self._index.add_items(vecs, labels)
            self._labels.update(labels)

    def upsert(self, label: int, vec: np.ndarray) -> None:
        """Insert or replace a label.

        Komentar: для существующего label делаем mark_deleted и сразу переиспользуем
        слот через replace_deleted=True; чистый счётчик удалений не растёт, т.к.
        слот возвращается в работу немедленно.
        """
        self._ensure_capacity(1)
        vec = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        if label in self._labels:
            self._index.mark_deleted(label)
            self._index.add_items(vec, [label], replace_deleted=True)
        else:
            # label мог быть удалён ранее (remove) — replace_deleted переиспользует слот;
            # если label новый — добавится обычным образом.
            self._index.add_items(vec, [label], replace_deleted=True)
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