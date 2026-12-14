"""Configuration loading, validation, and per-source threshold resolution (Strategy)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from face_archive.errors import ConfigError
from face_archive.models import Gate, SourceProfile, Thresholds


@dataclass(frozen=True, slots=True)
class EngineConfig:
    model_name: str = "buffalo_l"
    device_id: int = 0
    det_size: tuple[int, int] = (640, 640)
    reader_workers: int = 8
    batch_files: int = 200


@dataclass(frozen=True, slots=True)
class AssignmentConfig:
    candidate_k: int = 16
    exemplars_k: int = 8
    ann_capacity: int = 200000
    ann_ef: int = 64
    ann_M: int = 16
    ann_ef_construction: int = 200
    merge_passes: int = 3
    merge_candidate_k: int = 16
    max_pairs_per_file: int = 200


@dataclass(frozen=True, slots=True)
class CalibrationConfig:
    quantile: float = 0.999
    min_samples: int = 2000
    margin: float = 0.05
    output: str = "./calibration_suggestions.json"


@dataclass(frozen=True, slots=True)
class ExportConfig:
    embeddings_dir: str = "./embeddings"
    manifest: str = "./embeddings/manifest.json"
    bulk: bool = False
    links_dir: str = "./grouped"


@dataclass(frozen=True, slots=True)
class SourceSpec:
    root: str
    kind: str
    overrides: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AppConfig:
    db_path: str
    engine: EngineConfig
    assignment: AssignmentConfig
    calibration: CalibrationConfig
    export: ExportConfig
    defaults: dict[str, Any]
    sources: tuple[SourceSpec, ...]


def _gate(d: dict[str, Any]) -> Gate:
    return Gate(
        det_score=float(d.get("det_score", 0.6)),
        size_px=float(d.get("size_px", 50)),
        sharpness=float(d.get("sharpness", 0.0)),
        yaw_deg=float(d.get("yaw_deg", 180.0)),
    )


def _thresholds(d: dict[str, Any]) -> Thresholds:
    return Thresholds(
        t_match=float(d["T_match"]),
        t_match_lowq=float(d.get("T_match_lowq", d["T_match"] + 0.04)),
        t_update=float(d["T_update"]),
        t_merge=float(d["T_merge"]),
        t_distinct=float(d["T_distinct"]),
    )


def load_config(path: str | Path) -> AppConfig:
    """Load and validate TOML config; fail-fast on inconsistency."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Config not found: {p}")
    with p.open("rb") as fh:
        raw = tomllib.load(fh)

    db = raw.get("database", {})
    eng = raw.get("engine", {})
    asg = raw.get("assignment", {})
    cal = raw.get("calibration", {})
    exp = raw.get("export", {})
    defaults = raw.get("defaults")
    if not defaults:
        raise ConfigError("[defaults] profile is required")
    for key in ("T_match", "T_update", "T_merge", "T_distinct"):
        if key not in defaults:
            raise ConfigError(f"[defaults] missing {key}")

    engine = EngineConfig(
        model_name=str(eng.get("model_name", "buffalo_l")),
        device_id=int(eng.get("device_id", 0)),
        det_size=tuple(eng.get("det_size", (640, 640))),
        reader_workers=int(eng.get("reader_workers", 8)),
        batch_files=int(eng.get("batch_files", 200)),
    )
    assignment = AssignmentConfig(
        candidate_k=int(asg.get("candidate_k", 16)),
        exemplars_k=int(asg.get("exemplars_k", 8)),
        ann_capacity=int(asg.get("ann_capacity", 200000)),
        ann_ef=int(asg.get("ann_ef", 64)),
        ann_M=int(asg.get("ann_M", 16)),
        ann_ef_construction=int(asg.get("ann_ef_construction", 200)),
        merge_passes=int(asg.get("merge_passes", 3)),
        merge_candidate_k=int(asg.get("merge_candidate_k", 16)),
        max_pairs_per_file=int(asg.get("max_pairs_per_file", 200)),
    )
    calibration = CalibrationConfig(
        quantile=float(cal.get("quantile", 0.999)),
        min_samples=int(cal.get("min_samples", 2000)),
        margin=float(cal.get("margin", 0.05)),
        output=str(cal.get("output", "./calibration_suggestions.json")),
    )
    export = ExportConfig(
        embeddings_dir=str(exp.get("embeddings_dir", "./embeddings")),
        manifest=str(exp.get("manifest", "./embeddings/manifest.json")),
        bulk=bool(exp.get("bulk", False)),
        links_dir=str(exp.get("links_dir", "./grouped")),
    )

    sources: list[SourceSpec] = []
    for s in raw.get("sources", []):
        root = s.get("root")
        if not root:
            raise ConfigError("[[sources]] entry missing root")
        kind = str(s.get("kind", defaults.get("kind", "real")))
        overrides = {k: v for k, v in s.items() if k not in ("root", "kind")}
        sources.append(SourceSpec(root=str(root), kind=kind, overrides=overrides))
    if not sources:
        raise ConfigError("At least one [[sources]] root is required")

    cfg = AppConfig(
        db_path=str(db.get("path", "./face_archive.db")),
        engine=engine,
        assignment=assignment,
        calibration=calibration,
        export=export,
        defaults=dict(defaults),
        sources=tuple(sources),
    )
    _validate(cfg)
    return cfg


def _validate(cfg: AppConfig) -> None:
    """Ensure monotone gates and sane threshold ordering."""
    d = cfg.defaults
    floor, enroll, update = _gate(d["floor"]), _gate(d["enroll"]), _gate(d["update"])
    if not (floor.det_score <= enroll.det_score <= update.det_score):
        raise ConfigError("det_score gates must be monotone: floor <= enroll <= update")
    if not (floor.size_px <= enroll.size_px <= update.size_px):
        raise ConfigError("size_px gates must be monotone: floor <= enroll <= update")
    th = _thresholds(d)
    if not (th.t_match <= th.t_update):
        raise ConfigError("Require T_match <= T_update (hysteresis)")
    if not (0.0 < th.t_distinct < 1.0):
        raise ConfigError("T_distinct must be in (0,1)")


class ThresholdResolver:
    """Strategy: resolve thresholds/gates per source_id; cross-source merge = max."""

    def __init__(self, cfg: AppConfig, source_ids: dict[str, int]) -> None:
        self._profiles: dict[int, SourceProfile] = {}
        base_th = _thresholds(cfg.defaults)
        base_floor = _gate(cfg.defaults["floor"])
        base_enroll = _gate(cfg.defaults["enroll"])
        base_update = _gate(cfg.defaults["update"])
        for spec in cfg.sources:
            sid = source_ids[spec.root]
            merged = dict(cfg.defaults)
            merged.update(spec.overrides)
            th = _thresholds(merged)
            self._profiles[sid] = SourceProfile(
                source_id=sid,
                root=spec.root,
                kind=spec.kind,
                thresholds=th,
                floor=_gate(merged.get("floor", {})) if "floor" in merged else base_floor,
                enroll=_gate(merged.get("enroll", {})) if "enroll" in merged else base_enroll,
                update=_gate(merged.get("update", {})) if "update" in merged else base_update,
            )
        self._base_th = base_th

    def profile(self, source_id: int) -> SourceProfile:
        return self._profiles[source_id]

    def thresholds(self, source_id: int) -> Thresholds:
        return self._profiles[source_id].thresholds

    def cross_source_t_merge(self, sources_a: tuple[int, ...], sources_b: tuple[int, ...]) -> float:
        """Conservative cross-source merge threshold = max over involved profiles."""
        involved = set(sources_a) | set(sources_b)
        return max(self._profiles[s].thresholds.t_merge for s in involved)