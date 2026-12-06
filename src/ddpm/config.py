"""
Experiment configuration.

A run is fully described by one YAML file (see configs/) plus optional
command-line overrides in dotted form, e.g. `training.lr=1e-4`. The YAML is
parsed into typed dataclasses, so a misspelled key fails immediately instead
of being silently ignored, and the whole config is logged to W&B with the run.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml


class _Section:
    """Coerces YAML values to the type of each field's default.

    YAML reads `1e-4` as a string and lists as lists; this restores floats
    and tuples so the rest of the code can rely on the declared types.
    """

    def __post_init__(self):
        for f in fields(self):
            default = f.default if f.default is not dataclasses.MISSING else None
            value = getattr(self, f.name)
            if isinstance(default, bool) or value is None:
                continue
            if isinstance(default, (int, float)) and isinstance(value, (str, int, float)):
                setattr(self, f.name, type(default)(value))
            elif isinstance(default, tuple) and isinstance(value, list):
                setattr(self, f.name, tuple(value))


@dataclass
class DataConfig(_Section):
    name: str = "celeba"            # key in ddpm.datasets.DATASETS
    root: str = "data/celeba"
    image_size: int = 64
    channels: int = 3
    num_workers: int = 4


@dataclass
class ModelConfig(_Section):
    backend: str = "torch"          # key in ddpm.nn.BACKENDS: "scratch" | "torch"
    base_channels: int = 128
    channel_mults: Tuple[int, ...] = (1, 1, 2, 4)
    time_emb_dim: int = 512
    num_layers: int = 2
    num_groups: int = 32
    num_heads: int = 4
    attn_resolutions: Tuple[int, ...] = (16,)
    dropout: float = 0.0


@dataclass
class DiffusionConfig(_Section):
    timesteps: int = 1000
    schedule: str = "linear"        # key in ddpm.diffusion.SCHEDULES
    schedule_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingConfig(_Section):
    seed: int = 42
    batch_size: int = 64            # per GPU; global batch = batch_size * world_size
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_steps: int = 1000
    max_steps: int = 100_000
    grad_clip: float = 1.0
    ema_decay: float = 0.9995
    mixed_precision: str = "fp16"   # "no" | "fp16" | "bf16"
    compile: bool = False
    output_dir: str = "outputs"
    resume: Optional[str] = None    # path to a checkpoint to resume from
    log_every: int = 100
    sample_every: int = 5000
    num_samples: int = 64
    checkpoint_every: int = 5000


@dataclass
class WandbConfig(_Section):
    project: str = "ddpm-from-scratch"
    entity: Optional[str] = None
    name: Optional[str] = None
    mode: str = "online"            # "online" | "offline" | "disabled"
    tags: List[str] = field(default_factory=list)
    log_model: bool = True          # upload the final checkpoint as a W&B artifact


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Config":
        unknown = set(raw) - set(_SECTIONS)
        if unknown:
            raise ValueError(f"Unknown config sections: {sorted(unknown)}")
        return cls(**{name: section(**(raw.get(name) or {})) for name, section in _SECTIONS.items()})

    @classmethod
    def load(cls, path: str | Path, overrides: Iterable[str] = ()) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        for override in overrides:
            _apply_override(raw, override)
        return cls.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_SECTIONS = {
    "data": DataConfig,
    "model": ModelConfig,
    "diffusion": DiffusionConfig,
    "training": TrainingConfig,
    "wandb": WandbConfig,
}


def _apply_override(raw: Dict[str, Any], override: str) -> None:
    """Applies `a.b.c=value` to a nested dict, parsing value as YAML."""
    if "=" not in override:
        raise ValueError(f"Override must look like key.path=value, got '{override}'")
    key, value = override.split("=", 1)
    *parents, leaf = key.split(".")
    node = raw
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = _parse_value(value)


def _parse_value(value: str) -> Any:
    parsed = yaml.safe_load(value)
    if isinstance(parsed, str):
        try:
            return float(parsed)  # YAML 1.1 leaves "1e-4" as a string
        except ValueError:
            pass
    return parsed
