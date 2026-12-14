"""Phase A pipeline: scan -> parallel decode -> GPU detect -> quality -> persist.

Single GPU inference consumer; CPU reader pool decodes JPEG (cv2 releases GIL).
Resumable by (path, size, mtime); per-file errors are recorded, not fatal.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np

from face_archive.config import AppConfig
from face_archive.database import Repository
from face_archive.engine import InsightFaceEngine, read_image, scan_images
from face_archive.models import FaceStatus
from face_archive.util import (
    composite_quality,
    encode_embedding,
    l2_normalize,
    sharpness_laplacian,
    yaw_from_kps,
)

log = logging.getLogger(__name__)


class ExtractionPipeline:
    """Orchestrates Phase A (Pipeline pattern)."""

    def __init__(self, repo: Repository, engine: InsightFaceEngine, cfg: AppConfig,
                 source_ids: dict[str, int]) -> None:
        self._repo = repo
        self._engine = engine
        self._cfg = cfg
        self._source_ids = source_ids

    def run(self) -> dict[str, int]:
        stats = {"files_done": 0, "files_skipped": 0, "files_error": 0, "faces": 0}
        known = self._repo.file_key_map()
        tasks: list[tuple[Path, int]] = []
        for spec in self._cfg.sources:
            sid = self._source_ids[spec.root]
            for path in scan_images(spec.root):
                try:
                    st = path.stat()
                except OSError:
                    continue
                key = (st.st_size, st.st_mtime)
                prev = known.get(str(path))
                if prev and prev[0] == key[0] and prev[1] == key[1] and prev[2] == "done":
                    stats["files_skipped"] += 1
                    continue
                tasks.append((path, sid))

        batch: list[dict] = []
        pending_files = 0
        with ThreadPoolExecutor(max_workers=self._cfg.engine.reader_workers) as pool:
            # chunks ограничивают память: декодируем пачку, инферим, коммитим
            for chunk_start in range(0, len(tasks), self._cfg.engine.batch_files):
                chunk = tasks[chunk_start:chunk_start + self._cfg.engine.batch_files]
                decoded = list(pool.map(lambda t: (t[0], t[1], read_image(t[0])), chunk))
                for path, sid, img in decoded:
                    try:
                        st = path.stat()
                        if img is None:
                            self._repo.upsert_file(str(path), sid, st.st_size, st.st_mtime,
                                                   "error", "decode_failed")
                            stats["files_error"] += 1
                            continue
                        # если файл изменился — удаляем старые лица, чтобы не было stale-векторов
                        prev = known.get(str(path))
                        if prev and (prev[0] != st.st_size or prev[1] != st.st_mtime):
                            fid = self._repo.upsert_file(str(path), sid, st.st_size, st.st_mtime, "processing")
                            self._repo.delete_faces_for_file(fid)
                        else:
                            fid = self._repo.upsert_file(str(path), sid, st.st_size, st.st_mtime, "processing")
                        detections = self._engine.detect(img)
                        rows = []
                        for det in detections:
                            x1, y1, x2, y2 = det.bbox
                            size_px = float(min(x2 - x1, y2 - y1))
                            sharp = sharpness_laplacian(img, det.bbox)
                            if det.pose is not None:
                                pitch, yaw = float(det.pose[0]), float(det.pose[1])
                            else:
                                pitch, yaw = 0.0, yaw_from_kps(det.kps)
                            score = composite_quality(det.det_score, size_px, sharp, yaw)
                            rows.append({
                                "file_id": fid, "source_id": sid,
                                "bbox": json.dumps(det.bbox),
                                "det_score": det.det_score, "size_px": size_px,
                                "sharpness": sharp, "yaw_deg": yaw, "pitch_deg": pitch,
                                "quality_score": score,
                                "emb": encode_embedding(det.embedding),
                                "status": FaceStatus.EXTRACTED.value,
                            })
                        self._repo.insert_faces(rows)
                        self._repo.upsert_file(str(path), sid, st.st_size, st.st_mtime, "done")
                        stats["files_done"] += 1
                        stats["faces"] += len(rows)
                    except Exception as exc:  # noqa: BLE001
                        log.warning("File error %s: %s", path, exc)
                        try:
                            st = path.stat()
                            self._repo.upsert_file(str(path), sid, st.st_size, st.st_mtime,
                                                   "error", str(exc)[:500])
                        except OSError:
                            pass
                        stats["files_error"] += 1
                log.info("Phase A progress: %s", stats)
        return stats