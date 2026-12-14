"""Configuration loading, validation, and per-kind threshold resolution.

Design contract:
  * Config stores only rarely-changing POLICY: engine, ANN, calibration,
    quality gates, per-kind thresholds, and the output layout.
  * Per-run inputs (data directory, kind) are CLI arguments, not config.
  * Every output artifact path is resolved relative to [output].base.
  * The database path is deliberately kept OUTSIDE the cleanable output tree.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from face_archive.errors import ConfigError
from face_archive.models import Gate, KindProfile, Thresholds

# Разумные дефолты ворот качества; используются, если [quality] что-то пропустил.
_DEFAULT_FLOOR = {"det_score": 0.60, "size_px": 50, "sharpness": 0.0, "yaw_deg": 180.0}
_DEFAULT_ENROLL = {"det_score": 0.80, "size_px": 100, "sharpness": 60.0, "yaw_deg": 30.0}
_DEFAULT_UPDATE = {"det_score": 0.85, "size_px": 120, "sharpness": 90.0, "yaw_deg": 25.0}


@dataclass(frozen=True, slots=True)
class EngineConfig:
    model_name: str = "buffalo_l"
    device_id: int = 0
    det_size: tuple[int, int] = (640, 640)
    reader_workers: int = 8
    batch_files: int = 200


@dataclass(frozen=True, slots=True)
class AssignmentConfig:
    min_samples: int = 1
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


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """Absolute artifact paths, already resolved from [output].base."""

    embeddings_dir: str
    links_dir: str
    manifest: str
    calibration: str
    bulk: bool = False


@dataclass(frozen=True, slots=True)
class QualityGates:
    floor: Gate
    enroll: Gate
    update: Gate


@dataclass(frozen=True, slots=True)
class AppConfig:
    db_path: str
    engine: EngineConfig
    assignment: AssignmentConfig
    calibration: CalibrationConfig
    output: OutputConfig
    quality: QualityGates
    kinds: tuple[KindProfile, ...]


def _gate_from(d: dict[str, Any] | None, defaults: dict[str, float]) -> Gate:
    """Build a Gate, filling missing components from defaults."""
    merged = {**defaults, **(d or {})}
    return Gate(
        det_score=float(merged["det_score"]),
        size_px=float(merged["size_px"]),
        sharpness=float(merged["sharpness"]),
        yaw_deg=float(merged["yaw_deg"]),
    )


def _thresholds_from(d: dict[str, Any]) -> Thresholds:
    for key in ("T_match", "T_update", "T_merge", "T_distinct"):
        if key not in d:
            raise ConfigError(f"[[kinds]] entry '{d.get('name', '?')}' missing {key}")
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

    db_path = str(Path(raw.get("database", {}).get("path", "./face_archive.db")).expanduser().resolve())

    eng = raw.get("engine", {})
    engine = EngineConfig(
        model_name=str(eng.get("model_name", "buffalo_l")),
        device_id=int(eng.get("device_id", 0)),
        det_size=tuple(int(v) for v in eng.get("det_size", (640, 640))),
        reader_workers=int(eng.get("reader_workers", 8)),
        batch_files=int(eng.get("batch_files", 200)),
    )

    asg = raw.get("assignment", {})
    assignment = AssignmentConfig(
        min_samples=int(asg.get("min_samples", 1)),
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

    cal = raw.get("calibration", {})
    calibration = CalibrationConfig(
        quantile=float(cal.get("quantile", 0.999)),
        min_samples=int(cal.get("min_samples", 2000)),
        margin=float(cal.get("margin", 0.05)),
    )

    # Все пути артефактов — относительные от [output].base, разрешаются сразу.
    out = raw.get("output", {})
    base = Path(str(out.get("base", "./output"))).expanduser().resolve()
    output = OutputConfig(
        embeddings_dir=str(base / out.get("embeddings", "embeddings")),
        links_dir=str(base / out.get("links", "grouped")),
        manifest=str(base / out.get("manifest", "embeddings/manifest.json")),
        calibration=str(base / out.get("calibration", "calibration_suggestions.json")),
        bulk=bool(out.get("bulk", False)),
    )

    q = raw.get("quality", {})
    quality = QualityGates(
        floor=_gate_from(q.get("floor"), _DEFAULT_FLOOR),
        enroll=_gate_from(q.get("enroll"), _DEFAULT_ENROLL),
        update=_gate_from(q.get("update"), _DEFAULT_UPDATE),
    )

    kinds: list[KindProfile] = []
    seen_names: set[str] = set()
    for entry in raw.get("kinds", []):
        name = str(entry.get("name", "")).strip()
        if not name:
            raise ConfigError("[[kinds]] entry missing 'name'")
        if name in seen_names:
            raise ConfigError(f"Duplicate [[kinds]] name: {name}")
        seen_names.add(name)
        thresholds = _thresholds_from(entry)
        # ворота профиля: глобальные, с опциональным переопределением в [[kinds]]
        floor = _gate_from(entry.get("floor"), _gate_dict(quality.floor))
        enroll = _gate_from(entry.get("enroll"), _gate_dict(quality.enroll))
        update = _gate_from(entry.get("update"), _gate_dict(quality.update))
        kinds.append(KindProfile(name=name, thresholds=thresholds,
                                 floor=floor, enroll=enroll, update=update))
    if not kinds:
        raise ConfigError("At least one [[kinds]] profile is required")

    cfg = AppConfig(db_path=db_path, engine=engine, assignment=assignment,
                    calibration=calibration, output=output, quality=quality,
                    kinds=tuple(kinds))
    _validate(cfg)
    return cfg


def _gate_dict(gate: Gate) -> dict[str, float]:
    return {"det_score": gate.det_score, "size_px": gate.size_px,
            "sharpness": gate.sharpness, "yaw_deg": gate.yaw_deg}


def _monotone(floor: Gate, enroll: Gate, update: Gate, ctx: str) -> None:
    if not (floor.det_score <= enroll.det_score <= update.det_score):
        raise ConfigError(f"{ctx}: det_score gates must be monotone floor<=enroll<=update")
    if not (floor.size_px <= enroll.size_px <= update.size_px):
        raise ConfigError(f"{ctx}: size_px gates must be monotone floor<=enroll<=update")


def _validate(cfg: AppConfig) -> None:
    if cfg.assignment.min_samples not in (1, 2):
        raise ConfigError("assignment.min_samples must be 1 (instant) or 2 (quarantine)")
    _monotone(cfg.quality.floor, cfg.quality.enroll, cfg.quality.update, "quality")
    for kind in cfg.kinds:
        th = kind.thresholds
        if not (th.t_match <= th.t_update):
            raise ConfigError(f"kinds[{kind.name}]: require T_match <= T_update (hysteresis)")
        if not (th.t_match <= th.t_match_lowq):
            raise ConfigError(f"kinds[{kind.name}]: require T_match <= T_match_lowq")
        if not (0.0 < th.t_distinct < 1.0):
            raise ConfigError(f"kinds[{kind.name}]: T_distinct must be in (0,1)")
        _monotone(kind.floor, kind.enroll, kind.update, f"kinds[{kind.name}]")


class ThresholdResolver:
    """Strategy: resolve thresholds/gates by kind name; cross-source merge = max."""

    def __init__(self, cfg: AppConfig, source_kind: dict[int, str]) -> None:
        self._profiles = {k.name: k for k in cfg.kinds}
        self._by_source = {sid: self._profiles[name] for sid, name in source_kind.items()}

    def profile(self, source_id: int) -> KindProfile:
        return self._by_source[source_id]

    def thresholds(self, source_id: int) -> Thresholds:
        return self._by_source[source_id].thresholds

    def cross_source_t_merge(self, sources_a: tuple[int, ...], sources_b: tuple[int, ...]) -> float:
        """Conservative cross-source merge threshold = max over involved profiles."""
        involved = set(sources_a) | set(sources_b)
        return max(self._by_source[s].thresholds.t_merge for s in involved)