"""Phase A pipeline: scan CLI-provided paths -> decode -> GPU detect -> persist.

Single GPU inference consumer; CPU reader pool decodes JPEG (cv2 releases GIL).
Resumable by (path, size, mtime); per-file errors are recorded, not fatal.
Targets come from the CLI (--path/--kind), not from the config.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

from face_archive.config import AppConfig
from face_archive.database import Repository
from face_archive.engine import InsightFaceEngine, read_image, scan_images
from face_archive.models import FaceStatus
from face_archive.util import (
    composite_quality,
    encode_embedding,
    sharpness_laplacian,
    yaw_from_kps,
)

log = logging.getLogger(__name__)


class ExtractionPipeline:
    """Orchestrates Phase A (Pipeline pattern) over explicit CLI targets."""

    def __init__(self, repo: Repository, engine: InsightFaceEngine, cfg: AppConfig) -> None:
        self._repo = repo
        self._engine = engine
        self._cfg = cfg

    def run(self, targets: Sequence[tuple[str, int]]) -> dict[str, int]:
        """targets: list of (root_dir_abs_path, source_id)."""
        stats = {"files_done": 0, "files_skipped": 0, "files_error": 0, "faces": 0}
        known = self._repo.file_key_map()

        # dedup по пути на случай пересечения корней в одном запуске
        tasks: dict[str, int] = {}
        for root, sid in targets:
            for path in scan_images(root):
                tasks[str(path)] = sid

        batch_size = self._cfg.engine.batch_files
        items = list(tasks.items())
        with ThreadPoolExecutor(max_workers=self._cfg.engine.reader_workers) as pool:
            for start in range(0, len(items), batch_size):
                chunk = items[start:start + batch_size]
                decoded = list(pool.map(lambda it: (it[0], it[1], read_image(it[0])), chunk))
                for path, sid, img in decoded:
                    self._process_one(path, sid, img, known, stats)
                log.info("Phase A progress: %s", stats)
        return stats

    def _process_one(self, path: str, sid: int, img, known: dict, stats: dict) -> None:
        try:
            p = Path(path)
            st = p.stat()
            if img is None:
                self._repo.upsert_file(path, sid, st.st_size, st.st_mtime, "error", "decode_failed")
                stats["files_error"] += 1
                return
            prev = known.get(path)
            if prev and prev[0] == st.st_size and prev[1] == st.st_mtime and prev[2] == "done":
                stats["files_skipped"] += 1
                return
            fid = self._repo.upsert_file(path, sid, st.st_size, st.st_mtime, "processing")
            if prev and (prev[0] != st.st_size or prev[1] != st.st_mtime):
                # файл изменился — сбрасываем старые лица, чтобы не было stale-векторов
                self._repo.delete_faces_for_file(fid)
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
                    "file_id": fid, "source_id": sid, "bbox": json.dumps(det.bbox),
                    "det_score": det.det_score, "size_px": size_px, "sharpness": sharp,
                    "yaw_deg": yaw, "pitch_deg": pitch, "quality_score": score,
                    "emb": encode_embedding(det.embedding),
                    "status": FaceStatus.EXTRACTED.value,
                })
            self._repo.insert_faces(rows)
            self._repo.upsert_file(path, sid, st.st_size, st.st_mtime, "done")
            stats["files_done"] += 1
            stats["faces"] += len(rows)
        except Exception as exc:  # noqa: BLE001
            log.warning("File error %s: %s", path, exc)
            try:
                st = Path(path).stat()
                self._repo.upsert_file(path, sid, st.st_size, st.st_mtime, "error", str(exc)[:500])
            except OSError:
                pass
            stats["files_error"] += 1