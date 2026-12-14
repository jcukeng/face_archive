"""CLI + dependency Factory + phase orchestration.

Config holds policy; per-run data (directory, kind) are CLI arguments:
  extract / all require --path (repeatable) and --kind.
  calibrate / assign / export / links operate on the database and need no path.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from face_archive.ann import HnswIndex
from face_archive.analysis import Calibrator, CooccurrenceBuilder
from face_archive.assignment import AssignmentPipeline
from face_archive.config import AppConfig, ThresholdResolver, load_config
from face_archive.database import Repository
from face_archive.engine import InsightFaceEngine
from face_archive.errors import ConfigError, FaceArchiveError
from face_archive.export import SymlinkExporter, VectorExporter
from face_archive.extraction import ExtractionPipeline
from face_archive.merging import MergePipeline

log = logging.getLogger("face_archive")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _known_kinds(cfg: AppConfig) -> set[str]:
    return {k.name for k in cfg.kinds}


def _validate_kind(cfg: AppConfig, kind: str) -> None:
    if kind not in _known_kinds(cfg):
        raise ConfigError(f"Unknown kind '{kind}'. Available: {sorted(_known_kinds(cfg))}")


def _resolver(repo: Repository, cfg: AppConfig) -> ThresholdResolver:
    return ThresholdResolver(cfg, repo.source_kind_map())


def _build_index(cfg: AppConfig, capacity: int | None = None) -> HnswIndex:
    a = cfg.assignment
    return HnswIndex(dim=512, capacity=capacity or a.ann_capacity, ef=a.ann_ef,
                     m=a.ann_M, ef_construction=a.ann_ef_construction)


def cmd_extract(cfg: AppConfig, args: argparse.Namespace) -> None:
    _validate_kind(cfg, args.kind)
    paths = [str(Path(p).expanduser().resolve()) for p in (args.path or [])]
    if not paths:
        raise ConfigError("--path is required for extract")
    repo = Repository(cfg.db_path)
    try:
        targets = [(p, repo.upsert_source(p, args.kind)) for p in paths]
        engine = InsightFaceEngine(cfg.engine.model_name, cfg.engine.device_id, cfg.engine.det_size)
        stats = ExtractionPipeline(repo, engine, cfg).run(targets)
        log.info("Extract done: %s | db=%s", stats, repo.counts())
    finally:
        repo.close()


def cmd_calibrate(cfg: AppConfig, args: argparse.Namespace) -> None:
    repo = Repository(cfg.db_path)
    try:
        suggestions = Calibrator(repo, _resolver(repo, cfg), cfg).run()
        for kind, entry in suggestions.items():
            log.info("  %s: %s", kind, entry)
    finally:
        repo.close()


def cmd_assign(cfg: AppConfig, args: argparse.Namespace) -> None:
    repo = Repository(cfg.db_path)
    try:
        resolver = _resolver(repo, cfg)
        centroid_index = _build_index(cfg)
        pending_index = _build_index(cfg, capacity=cfg.assignment.ann_capacity)
        assignment = AssignmentPipeline(repo, resolver, cfg, centroid_index, pending_index)
        assignment.run_main()
        CooccurrenceBuilder(repo, resolver, cfg).run()
        merges = MergePipeline(repo, resolver, cfg, centroid_index).run()
        assignment.run_deferred()
        CooccurrenceBuilder(repo, resolver, cfg).run()
        log.info("Assign done: merges=%d | db=%s", merges, repo.counts())
    finally:
        repo.close()


def cmd_export(cfg: AppConfig, args: argparse.Namespace) -> None:
    repo = Repository(cfg.db_path)
    try:
        VectorExporter(repo, cfg, clean=getattr(args, "clean", False)).run()
    finally:
        repo.close()


def cmd_links(cfg: AppConfig, args: argparse.Namespace) -> None:
    repo = Repository(cfg.db_path)
    try:
        SymlinkExporter(repo, cfg, clean=getattr(args, "clean", False)).run()
    finally:
        repo.close()


def cmd_all(cfg: AppConfig, args: argparse.Namespace) -> None:
    cmd_extract(cfg, args)
    if not args.no_calibrate:
        cmd_calibrate(cfg, args)
    cmd_assign(cfg, args)
    cmd_export(cfg, args)
    cmd_links(cfg, args)


def _add_data_args(p: argparse.ArgumentParser) -> None:
    """Per-run inputs: one or more directories of a single kind."""
    p.add_argument("--path", action="append", default=None,
                   help="Input directory (repeatable; roots must be disjoint)")
    p.add_argument("--kind", default=None, help="Kind name defined in [[kinds]]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="face_archive", description=__doc__)
    parser.add_argument("--config", required=True, help="Path to TOML config")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p_extract = sub.add_parser("extract", help="Phase A: detect+embed --path into SQLite")
    _add_data_args(p_extract)
    sub.add_parser("calibrate", help="Suggest per-kind thresholds from co-occurrence negatives")
    sub.add_parser("assign", help="Phase B: main + cooccurrence + merge + deferred")

    p_export = sub.add_parser("export", help="Export per-identity .npy vectors + manifest")
    p_export.add_argument("--clean", action="store_true",
                          help="Delete embeddings_dir before writing (rebuild mode)")
    p_links = sub.add_parser("links", help="Debug symlinks of whole files per identity")
    p_links.add_argument("--clean", action="store_true",
                         help="Delete links_dir before writing (rebuild mode)")

    p_all = sub.add_parser("all", help="extract -> calibrate -> assign -> export -> links")
    _add_data_args(p_all)
    p_all.add_argument("--no-calibrate", action="store_true")
    p_all.add_argument("--clean", action="store_true",
                       help="Delete export/links output dirs before writing")

    args = parser.parse_args(argv)
    _setup_logging(args.log_level)

    try:
        cfg = load_config(args.config)
        handlers = {
            "extract": cmd_extract, "calibrate": cmd_calibrate, "assign": cmd_assign,
            "export": cmd_export, "links": cmd_links, "all": cmd_all,
        }
        handlers[args.command](cfg, args)
        return 0
    except FaceArchiveError as exc:
        log.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        log.warning("Interrupted; Phase A resume is safe.")
        return 130


if __name__ == "__main__":
    sys.exit(main())