# SPDX-License-Identifier: GPL-3.0-or-later
"""Run configuration: one TOML file per (architecture, variant, size).

``models/<arch>/configs/<variant>-<size>.toml`` holds everything that defines
a training run except the seed, the dataset and the framework, which come
from the command line. The resolved configuration is written into every run
folder, so a run can always be repeated.

Budgets are in *positions seen*, not epochs or hours, so runs compare across
machines.
"""

import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from chessnn.core import registry


@dataclass
class TrainConfig:
    batch_size: int = 1024
    positions: int = 100_000_000  # training budget
    lr: float = 1e-3  # peak learning rate (AdamW)
    min_lr_ratio: float = 0.05  # cosine decays to lr * min_lr_ratio
    warmup_positions: int = 2_000_000
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip: float = 1.0  # max global gradient norm; 0 = off
    value_weight: float = 0.5  # loss = policy + value_weight * value
    eval_every_positions: int = 5_000_000
    val_positions: int = 250_000  # fixed validation subset
    checkpoint_minutes: float = 10.0
    log_every_steps: int = 50


@dataclass
class RunConfig:
    arch: str
    variant: str  # "human" or "strong"
    size: str  # "s", "m", "l"
    framework: str = "torch"  # "torch" or "jax"
    data: str = "small-v1"
    seed: int = 0
    use_context: bool = True  # rating / time-control / clock inputs (human variant)
    model: dict = field(default_factory=dict)  # architecture-specific
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def name(self) -> str:
        """``mlp-human-s-pt``: the weights-id stem (without the version)."""
        fw = {"torch": "pt", "jax": "jax"}[self.framework]
        return f"{self.arch}-{self.variant}-{self.size}-{fw}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["train"]["betas"] = list(self.train.betas)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        d = dict(d)
        t = dict(d.pop("train", {}))
        if "betas" in t:
            t["betas"] = tuple(t["betas"])
        return cls(**d, train=TrainConfig(**t))


def config_path(arch: str, variant: str, size: str) -> Path:
    return registry.models_dir() / arch / "configs" / f"{variant}-{size}.toml"


def load(
    arch: str,
    variant: str,
    size: str,
    framework: str = "torch",
    data: str | None = None,
    seed: int = 0,
    overrides: dict | None = None,
) -> RunConfig:
    """Read the preset and apply command-line values and ``train`` overrides."""
    path = config_path(arch, variant, size)
    d = tomllib.loads(path.read_text())
    for key in ("arch", "variant", "size"):
        if d.get(key) != locals()[key]:
            raise ValueError(f"{path}: {key} is {d.get(key)!r}, expected {locals()[key]!r}")
    d["framework"] = framework
    d["seed"] = seed
    if data:
        d["data"] = data
    if overrides:
        d.setdefault("train", {}).update(overrides)
    unknown = set(d.get("train", {})) - set(TrainConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown train settings {sorted(unknown)}")
    return RunConfig.from_dict(d)
