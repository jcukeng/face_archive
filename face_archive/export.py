"""Export: per-identity normalized centroid vectors + manifest; debug symlinks.

Vector contract for Arc2Face: float32, shape (512,), L2-normalized.
Loader node (separate artifact) reads these .npy files into ComfyUI.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np

from face_archive.config import AppConfig
from face_archive.database import Repository
from face_archive.util import l2_normalize

log = logging.getLogger(__name__)


def _clean_dir(dir_path: Path) -> None:
    """Remove directory contents entirely and recreate an empty directory.

    Komentar: применяется только к настроенным выходным каталогам
    (embeddings_dir / links_dir). В режиме пересборки артефакты устаревших
    прогонов удаляются, чтобы не копились файлы несуществующих более identity
    и не ломались внешние ссылки на них.
    """
    if dir_path.exists():
        shutil.rmtree(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)


class VectorExporter:
    """Write embeddings/identity_<id>.npy + manifest.json (+ optional bulk)."""

    def __init__(self, repo: Repository, cfg: AppConfig, clean: bool = False) -> None:
        self._repo = repo
        self._cfg = cfg
        self._clean = clean

    def run(self) -> dict[str, int]:
        out_dir = Path(self._cfg.output.embeddings_dir)
        if self._clean:
            _clean_dir(out_dir)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
        identities = self._repo.active_identities()
        manifest = []
        bulk_vecs, bulk_ids = [], []
        for ident in identities:
            vec = l2_normalize(ident.centroid).astype(np.float32)  # (512,) float32, normalized
            np.save(out_dir / f"identity_{ident.id}.npy", vec)
            exemplars = self._repo.get_exemplars(ident.id)
            manifest.append({
                "id": ident.id,
                "label": ident.label,
                "file": f"identity_{ident.id}.npy",
                "shape": [512],
                "dtype": "float32",
                "normalized": True,
                "model": self._cfg.engine.model_name,
                "n_faces": ident.n_faces,
                "sources": list(ident.sources),
                "exemplar_count": len(exemplars),
                "anchor_face_id": ident.anchor_face_id,
                "confidence": ident.confidence,
            })
            if self._cfg.output.bulk:
                bulk_vecs.append(vec)
                bulk_ids.append(ident.id)
        manifest_path = Path(self._cfg.output.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if self._cfg.output.bulk and bulk_vecs:
            np.save(out_dir / "embeddings.npy", np.stack(bulk_vecs).astype(np.float32))
            (out_dir / "ids.json").write_text(json.dumps(bulk_ids), encoding="utf-8")
        stats = {"identities_exported": len(identities)}
        log.info("Vector export: %s", stats)
        return stats


class SymlinkExporter:
    """Debug view: symlink whole files into per-identity folders (idempotent)."""

    def __init__(self, repo: Repository, cfg: AppConfig, clean: bool = False) -> None:
        self._repo = repo
        self._cfg = cfg
        self._clean = clean

    def run(self) -> dict[str, int]:
        base = Path(self._cfg.output.links_dir)
        if self._clean:
            _clean_dir(base)
        else:
            base.mkdir(parents=True, exist_ok=True)
        created = 0
        for ident in self._repo.active_identities():
            folder_name = ident.label or f"person_{ident.id}"
            folder = base / folder_name
            folder.mkdir(parents=True, exist_ok=True)
            for file_id, path in self._repo.files_for_identity(ident.id):
                src = Path(path).resolve()
                link = folder / f"{file_id}_{src.name}"
                if link.is_symlink() or link.exists():
                    if link.is_symlink() and os.readlink(link) == str(src):
                        continue
                    link.unlink()
                try:
                    os.symlink(src, link)
                    created += 1
                except OSError as exc:
                    log.warning("Symlink failed %s -> %s: %s", link, src, exc)
        stats = {"symlinks_created": created}
        log.info("Symlink export: %s", stats)
        return stats