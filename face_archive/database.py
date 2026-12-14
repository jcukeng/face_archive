"""SQLite Repository (Repository pattern). WAL, batched transactions, safe resume.

Schema is the single source of truth; Phase B is a cheap full rebuild over
persisted face vectors, so threshold re-tuning never re-runs detection.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np

from face_archive.errors import DatabaseError
from face_archive.models import (
    ExemplarRow,
    FaceRow,
    FaceStatus,
    IdentityRow,
    IdentityStatus,
    PendingRow,
)
from face_archive.util import decode_embedding, encode_embedding

_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS sources(
    id INTEGER PRIMARY KEY,
    root TEXT UNIQUE NOT NULL,
    kind TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    processed_at REAL
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    bbox TEXT NOT NULL,
    det_score REAL NOT NULL,
    size_px REAL NOT NULL,
    sharpness REAL NOT NULL,
    yaw_deg REAL NOT NULL,
    pitch_deg REAL NOT NULL,
    quality_score REAL NOT NULL,
    emb BLOB NOT NULL,
    status TEXT NOT NULL,
    identity_id INTEGER
);
CREATE INDEX IF NOT EXISTS ix_faces_file ON faces(file_id);
CREATE INDEX IF NOT EXISTS ix_faces_status ON faces(status);
CREATE INDEX IF NOT EXISTS ix_faces_identity ON faces(identity_id);
CREATE INDEX IF NOT EXISTS ix_faces_quality ON faces(quality_score DESC);

CREATE TABLE IF NOT EXISTS identities(
    id INTEGER PRIMARY KEY,
    centroid BLOB NOT NULL,
    n_faces INTEGER NOT NULL,
    anchor_face_id INTEGER NOT NULL,
    label TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    merged_into INTEGER,
    sources TEXT NOT NULL DEFAULT '[]',
    confidence TEXT NOT NULL DEFAULT 'normal',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS exemplars(
    id INTEGER PRIMARY KEY,
    identity_id INTEGER NOT NULL REFERENCES identities(id) ON DELETE CASCADE,
    face_id INTEGER NOT NULL,
    emb BLOB NOT NULL,
    quality REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_exemplars_identity ON exemplars(identity_id);

CREATE TABLE IF NOT EXISTS pending(
    face_id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL,
    emb BLOB NOT NULL,
    quality REAL NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS cannot_link(
    a INTEGER NOT NULL,
    b INTEGER NOT NULL,
    n_files INTEGER NOT NULL DEFAULT 1,
    example_file_id INTEGER,
    PRIMARY KEY(a, b)
);
CREATE TABLE IF NOT EXISTS cooccur_negatives(
    id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL,
    sim REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_neg_source ON cooccur_negatives(source_id);
CREATE TABLE IF NOT EXISTS multi_instance(
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL,
    identity_id INTEGER NOT NULL,
    n_faces INTEGER NOT NULL,
    kind TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit(
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS overrides(
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,          -- 'must_link' | 'cannot_link'
    a INTEGER NOT NULL,
    b INTEGER NOT NULL,
    note TEXT
);
"""


def _pair(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


class Repository:
    """Persistence gateway. All SQL lives here (Single Responsibility)."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = str(db_path)
        Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.commit()
        self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Batched transaction; rollback on error."""
        try:
            yield self._conn
            self._conn.commit()
        except Exception as exc:  # noqa: BLE001
            self._conn.rollback()
            raise DatabaseError(str(exc)) from exc

    # ---- sources / files ----
    def upsert_source(self, root: str, kind: str) -> int:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO sources(root,kind) VALUES(?,?) "
                "ON CONFLICT(root) DO UPDATE SET kind=excluded.kind",
                (root, kind),
            )
            row = c.execute("SELECT id FROM sources WHERE root=?", (root,)).fetchone()
            return int(row["id"])

    def source_ids(self) -> dict[str, int]:
        rows = self._conn.execute("SELECT id, root FROM sources").fetchall()
        return {r["root"]: int(r["id"]) for r in rows}

    def file_key_map(self) -> dict[str, tuple[int, float, str]]:
        rows = self._conn.execute("SELECT path,size,mtime,status FROM files").fetchall()
        return {r["path"]: (int(r["size"]), float(r["mtime"]), r["status"]) for r in rows}

    def upsert_file(self, path: str, source_id: int, size: int, mtime: float,
                    status: str, error: Optional[str] = None) -> int:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO files(path,source_id,size,mtime,status,error,processed_at) "
                "VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(path) DO UPDATE SET source_id=excluded.source_id,size=excluded.size,"
                "mtime=excluded.mtime,status=excluded.status,error=excluded.error,processed_at=excluded.processed_at",
                (path, source_id, size, mtime, status, error, time.time()),
            )
            row = c.execute("SELECT id FROM files WHERE path=?", (path,)).fetchone()
            return int(row["id"])

    def delete_faces_for_file(self, file_id: int) -> None:
        with self.transaction() as c:
            c.execute(
                "DELETE FROM pending WHERE face_id IN (SELECT id FROM faces WHERE file_id=?)",
                (file_id,),
            )
            c.execute("DELETE FROM faces WHERE file_id=?", (file_id,))

    def insert_faces(self, rows: Sequence[dict]) -> None:
        if not rows:
            return
        with self.transaction() as c:
            c.executemany(
                "INSERT INTO faces(file_id,source_id,bbox,det_score,size_px,sharpness,yaw_deg,"
                "pitch_deg,quality_score,emb,status,identity_id) "
                "VALUES(:file_id,:source_id,:bbox,:det_score,:size_px,:sharpness,:yaw_deg,"
                ":pitch_deg,:quality_score,:emb,:status,NULL)",
                rows,
            )

    # ---- face iteration ----
    def _to_face(self, r: sqlite3.Row) -> FaceRow:
        return FaceRow(
            id=int(r["id"]), file_id=int(r["file_id"]), source_id=int(r["source_id"]),
            bbox=tuple(json.loads(r["bbox"])), det_score=float(r["det_score"]),
            size_px=float(r["size_px"]), sharpness=float(r["sharpness"]),
            yaw_deg=float(r["yaw_deg"]), pitch_deg=float(r["pitch_deg"]),
            quality_score=float(r["quality_score"]), embedding=decode_embedding(r["emb"]),
            status=FaceStatus(r["status"]),
            identity_id=int(r["identity_id"]) if r["identity_id"] is not None else None,
        )

    def iter_faces_by_status(self, status: FaceStatus) -> Iterator[FaceRow]:
        cur = self._conn.execute(
            "SELECT * FROM faces WHERE status=? ORDER BY quality_score DESC, id", (status.value,)
        )
        for r in cur:
            yield self._to_face(r)

    def faces_for_file(self, file_id: int) -> list[FaceRow]:
        rows = self._conn.execute("SELECT * FROM faces WHERE file_id=?", (file_id,)).fetchall()
        return [self._to_face(r) for r in rows]

    def multi_face_files(self) -> list[tuple[int, int]]:
        rows = self._conn.execute(
            "SELECT file_id, source_id FROM faces GROUP BY file_id HAVING COUNT(*)>=2"
        ).fetchall()
        return [(int(r["file_id"]), int(r["source_id"])) for r in rows]

    def set_face(self, face_id: int, identity_id: Optional[int], status: FaceStatus) -> None:
        with self.transaction() as c:
            c.execute("UPDATE faces SET identity_id=?, status=? WHERE id=?",
                      (identity_id, status.value, face_id))

    def bulk_set_face_status(self, ids: Sequence[int], status: FaceStatus) -> None:
        if not ids:
            return
        with self.transaction() as c:
            c.executemany("UPDATE faces SET status=? WHERE id=?", [(status.value, i) for i in ids])

    def reset_gallery(self) -> None:
        """Phase B is a full cheap rebuild: clear gallery, keep face vectors.

    Komentar: подбор порогов не должен стоить повторной детекции; поэтому
    галерея полностью пересобирается из сохранённых векторов за минуты.
    """
        with self.transaction() as c:
            c.execute("DELETE FROM exemplars")
            c.execute("DELETE FROM pending")
            c.execute("DELETE FROM cannot_link")
            c.execute("DELETE FROM cooccur_negatives")
            c.execute("DELETE FROM multi_instance")
            c.execute("DELETE FROM identities")
            c.execute("UPDATE faces SET identity_id=NULL, status='extracted'")

    # ---- identities / exemplars ----
    def create_identity(self, centroid: np.ndarray, anchor_face_id: int,
                        sources: Sequence[int], n_faces: int) -> int:
        now = time.time()
        with self.transaction() as c:
            cur = c.execute(
                "INSERT INTO identities(centroid,n_faces,anchor_face_id,status,sources,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (encode_embedding(centroid), n_faces, anchor_face_id, IdentityStatus.ACTIVE.value,
                 json.dumps(sorted(set(sources))), now, now),
            )
            return int(cur.lastrowid)

    def _to_identity(self, r: sqlite3.Row) -> IdentityRow:
        return IdentityRow(
            id=int(r["id"]), centroid=decode_embedding(r["centroid"]), n_faces=int(r["n_faces"]),
            anchor_face_id=int(r["anchor_face_id"]), label=r["label"],
            status=IdentityStatus(r["status"]),
            merged_into=int(r["merged_into"]) if r["merged_into"] is not None else None,
            sources=tuple(json.loads(r["sources"])), confidence=r["confidence"],
        )

    def get_identity(self, identity_id: int) -> Optional[IdentityRow]:
        r = self._conn.execute("SELECT * FROM identities WHERE id=?", (identity_id,)).fetchone()
        return self._to_identity(r) if r else None

    def active_identities(self) -> list[IdentityRow]:
        rows = self._conn.execute(
            "SELECT * FROM identities WHERE status='active' ORDER BY id"
        ).fetchall()
        return [self._to_identity(r) for r in rows]

    def update_identity(self, identity_id: int, *, centroid: Optional[np.ndarray] = None,
                        n_faces: Optional[int] = None, sources: Optional[Sequence[int]] = None,
                        status: Optional[IdentityStatus] = None,
                        merged_into: Optional[int] = None) -> None:
        sets, params = [], []
        if centroid is not None:
            sets.append("centroid=?"); params.append(encode_embedding(centroid))
        if n_faces is not None:
            sets.append("n_faces=?"); params.append(n_faces)
        if sources is not None:
            sets.append("sources=?"); params.append(json.dumps(sorted(set(sources))))
        if status is not None:
            sets.append("status=?"); params.append(status.value)
        if merged_into is not None:
            sets.append("merged_into=?"); params.append(merged_into)
        sets.append("updated_at=?"); params.append(time.time())
        params.append(identity_id)
        with self.transaction() as c:
            c.execute(f"UPDATE identities SET {','.join(sets)} WHERE id=?", params)

    def add_exemplar(self, identity_id: int, face_id: int, emb: np.ndarray, quality: float) -> None:
        with self.transaction() as c:
            c.execute("INSERT INTO exemplars(identity_id,face_id,emb,quality) VALUES(?,?,?,?)",
                      (identity_id, face_id, encode_embedding(emb), quality))

    def get_exemplars(self, identity_id: int) -> list[ExemplarRow]:
        rows = self._conn.execute(
            "SELECT face_id,emb,quality FROM exemplars WHERE identity_id=?", (identity_id,)
        ).fetchall()
        return [ExemplarRow(int(r["face_id"]), decode_embedding(r["emb"]), float(r["quality"]))
                for r in rows]

    def replace_exemplars(self, identity_id: int, items: Sequence[tuple[int, np.ndarray, float]]) -> None:
        with self.transaction() as c:
            c.execute("DELETE FROM exemplars WHERE identity_id=?", (identity_id,))
            c.executemany(
                "INSERT INTO exemplars(identity_id,face_id,emb,quality) VALUES(?,?,?,?)",
                [(identity_id, fid, encode_embedding(e), q) for fid, e, q in items],
            )

    def reassign_faces(self, from_id: int, to_id: int) -> None:
        with self.transaction() as c:
            c.execute("UPDATE faces SET identity_id=? WHERE identity_id=?", (to_id, from_id))

    def files_for_identity(self, identity_id: int) -> list[tuple[int, str]]:
        rows = self._conn.execute(
            "SELECT DISTINCT f.id, f.path FROM faces fa JOIN files f ON f.id=fa.file_id "
            "WHERE fa.identity_id=? AND fa.status='assigned'", (identity_id,)
        ).fetchall()
        return [(int(r["id"]), r["path"]) for r in rows]

    # ---- pending ----
    def add_pending(self, face_id: int, source_id: int, emb: np.ndarray, quality: float) -> None:
        with self.transaction() as c:
            c.execute("INSERT OR REPLACE INTO pending(face_id,source_id,emb,quality,created_at) "
                      "VALUES(?,?,?,?,?)", (face_id, source_id, encode_embedding(emb), quality, time.time()))

    def iter_pending(self) -> list[PendingRow]:
        rows = self._conn.execute("SELECT * FROM pending").fetchall()
        return [PendingRow(int(r["face_id"]), int(r["source_id"]),
                           decode_embedding(r["emb"]), float(r["quality"])) for r in rows]

    def delete_pending(self, face_id: int) -> None:
        with self.transaction() as c:
            c.execute("DELETE FROM pending WHERE face_id=?", (face_id,))

    # ---- co-occurrence / calibration ----
    def upsert_cannot_link(self, a: int, b: int, file_id: int) -> None:
        a, b = _pair(a, b)
        with self.transaction() as c:
            c.execute(
                "INSERT INTO cannot_link(a,b,n_files,example_file_id) VALUES(?,?,1,?) "
                "ON CONFLICT(a,b) DO UPDATE SET n_files=n_files+1", (a, b, file_id))

    def cannot_link_exists(self, a: int, b: int) -> bool:
        a, b = _pair(a, b)
        r = self._conn.execute("SELECT 1 FROM cannot_link WHERE a=? AND b=?", (a, b)).fetchone()
        return r is not None

    def cannot_link_between_groups(self, g1: Sequence[int], g2: Sequence[int]) -> bool:
        """Check any cannot_link pair across two identity groups (both orientations).

        Komentar: cannot_link хранится канонически (a < b), но группы могут
        пересекаться с любой стороной пары, поэтому проверяем обе ориентации.
        Плейсхолдеры ph1/ph2 встречаются дважды (ветка OR) — параметры обязаны
        повторяться в том же порядке: g1, g2, g2, g1.
        """
        if not g1 or not g2:
            return False
        ph1 = ",".join("?" * len(g1))
        ph2 = ",".join("?" * len(g2))
        sql = (
            f"SELECT 1 FROM cannot_link "
            f"WHERE (a IN ({ph1}) AND b IN ({ph2})) "
            f"OR (a IN ({ph2}) AND b IN ({ph1})) LIMIT 1"
        )
        params = (*g1, *g2, *g2, *g1)
        r = self._conn.execute(sql, params).fetchone()
        return r is not None

    def add_negative(self, source_id: int, sim: float) -> None:
        with self.transaction() as c:
            c.execute("INSERT INTO cooccur_negatives(source_id,sim) VALUES(?,?)", (source_id, sim))

    def negatives(self, source_id: int) -> list[float]:
        rows = self._conn.execute(
            "SELECT sim FROM cooccur_negatives WHERE source_id=?", (source_id,)
        ).fetchall()
        return [float(r["sim"]) for r in rows]

    def add_multi_instance(self, file_id: int, identity_id: int, n_faces: int, kind: str) -> None:
        with self.transaction() as c:
            c.execute("INSERT INTO multi_instance(file_id,identity_id,n_faces,kind) VALUES(?,?,?,?)",
                      (file_id, identity_id, n_faces, kind))

    def add_audit(self, kind: str, detail: str) -> None:
        with self.transaction() as c:
            c.execute("INSERT INTO audit(ts,kind,detail) VALUES(?,?,?)", (time.time(), kind, detail))

    def overrides(self) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
        must, cannot = set(), set()
        for r in self._conn.execute("SELECT kind,a,b FROM overrides").fetchall():
            p = _pair(int(r["a"]), int(r["b"]))
            (must if r["kind"] == "must_link" else cannot).add(p)
        return must, cannot

    def counts(self) -> dict[str, int]:
        out = {}
        for t in ("files", "faces", "identities", "pending", "cannot_link"):
            out[t] = int(self._conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
        out["active_identities"] = int(self._conn.execute(
            "SELECT COUNT(*) FROM identities WHERE status='active'").fetchone()[0])
        return out

    def source_kind_map(self) -> dict[int, str]:
        """Map source_id -> kind name (for ThresholdResolver)."""
        rows = self._conn.execute("SELECT id, kind FROM sources").fetchall()
        return {int(r["id"]): r["kind"] for r in rows}