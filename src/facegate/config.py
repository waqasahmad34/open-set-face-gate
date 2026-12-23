"""Typed configuration loaded from YAML (see ``configs/``)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    pack: str = "buffalo_l"  # InsightFace model pack (see facegate.models.PACKS)
    det_size: int = 640  # detector input side; multiple of 32
    det_threshold: float = 0.5
    threads: int = 0  # 0 = let ONNX Runtime decide


@dataclass
class GateConfig:
    quality: str = "learned"  # "none" | "norm" | "learned"
    quality_model: str = "results/quality_model.joblib"
    min_quality: float = float("-inf")  # set by `facegate calibrate`
    min_eye_distance: float = 10.0  # pixels in the original frame
    max_abs_yaw: float = 0.6
    min_det_score: float = 0.5


@dataclass
class DecisionConfig:
    tau: float = 0.3  # cosine threshold; set by `facegate calibrate`


@dataclass
class AlertConfig:
    min_unknown_frames: int = 5
    cooldown_frames: int = 300
    telegram: bool = False
    out_dir: str = "runs/alerts"


@dataclass
class DataConfig:
    root: str = "data"  # where datasets are placed (see README)
    cache: str = "cache"  # embeddings and cues computed once
    seed: int = 0
    min_images_known: int = 4  # LFW identities with >= this many images are "known"
    gallery_per_id: int = 2  # enrolment images per known identity
    max_probes_per_id: int = 6  # cap so a few heavily photographed people do not dominate
    n_unknown: int = 3000  # non-mated identities (one image each), split val/test
    variants: int = 8  # per probe: the clean image + (variants - 1) random degradations
    sweep_per_class: int = 300  # test mated / non-mated probes used in the E2 sweep
    backbones: list = field(default_factory=lambda: ["r50", "mbf"])


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    data: DataConfig = field(default_factory=DataConfig)

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Read a YAML file; missing keys keep their defaults, unknown keys are errors."""
        raw = yaml.safe_load(Path(path).read_text()) or {}
        cfg = cls()
        for section in fields(cls):
            values = raw.pop(section.name, {}) or {}
            target = getattr(cfg, section.name)
            allowed = {f.name for f in fields(target)}
            unknown = set(values) - allowed
            if unknown:
                raise KeyError(f"{path}: unknown keys in [{section.name}]: {sorted(unknown)}")
            for key, value in values.items():
                setattr(target, key, value)
        if raw:
            raise KeyError(f"{path}: unknown sections {sorted(raw)}")
        return cfg
