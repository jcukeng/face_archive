"""CLI + dependency Factory + phase orchestration.

Commands: extract | calibrate | assign | export | links | all.
`assign` runs the full Phase B: main -> cooccurrence -> merge -> deferred -> cooccurrence.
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
from face_archive.errors import FaceArchiveError
from face_archive.export import SymlinkExporter, VectorExporter
from face_archive.extraction import ExtractionPipeline
from face_archive.merging import MergePipeline

log = logging.getLogger("face_archive")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _build_sources(repo: Repository, cfg: AppConfig) -> dict[str, int]:
    return {spec.root: repo.upsert_source(spec.root, spec.kind) for spec in cfg.sources}


def _build_index(cfg: AppConfig, capacity: int | None = None) -> HnswIndex:
    a = cfg.assignment
    return HnswIndex(dim=512, capacity=capacity or a.ann_capacity, ef=a.ann_ef,
                     m=a.ann_M, ef_construction=a.ann_ef_construction)


def _resolver(repo: Repository, cfg: AppConfig) -> ThresholdResolver:
    return ThresholdResolver(cfg, _build_sources(repo, cfg))


def cmd_extract(cfg: AppConfig, args: argparse.Namespace) -> None:
    repo = Repository(cfg.db_path)
    try:
        source_ids = _build_sources(repo, cfg)
        engine = InsightFaceEngine(cfg.engine.model_name, cfg.engine.device_id, cfg.engine.det_size)
        stats = ExtractionPipeline(repo, engine, cfg, source_ids).run()
        log.info("Extract done: %s | db=%s", stats, repo.counts())
    finally:
        repo.close()


def cmd_calibrate(cfg: AppConfig, args: argparse.Namespace) -> None:
    repo = Repository(cfg.db_path)
    try:
        suggestions = Calibrator(repo, _resolver(repo, cfg), cfg).run()
        for root, entry in suggestions.items():
            log.info("  %s: %s", root, entry)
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
        VectorExporter(repo, cfg).run()
    finally:
        repo.close()


def cmd_links(cfg: AppConfig, args: argparse.Namespace) -> None:
    repo = Repository(cfg.db_path)
    try:
        SymlinkExporter(repo, cfg).run()
    finally:
        repo.close()


def cmd_all(cfg: AppConfig, args: argparse.Namespace) -> None:
    cmd_extract(cfg, args)
    if not args.no_calibrate:
        cmd_calibrate(cfg, args)
    cmd_assign(cfg, args)
    cmd_export(cfg, args)
    cmd_links(cfg, args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="face_archive", description=__doc__)
    parser.add_argument("--config", required=True, help="Path to TOML config")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("extract", help="Phase A: detect+embed all faces into SQLite (resumable)")
    sub.add_parser("calibrate", help="Suggest per-source thresholds from co-occurrence negatives")
    sub.add_parser("assign", help="Phase B: main + cooccurrence + merge + deferred")
    sub.add_parser("export", help="Export per-identity .npy vectors + manifest")
    sub.add_parser("links", help="Debug symlinks of whole files per identity")
    p_all = sub.add_parser("all", help="extract -> calibrate -> assign -> export -> links")
    p_all.add_argument("--no-calibrate", action="store_true")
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