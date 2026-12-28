"""YAML + environment configuration management backed by Pydantic v2."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from core.exceptions.errors import ConfigurationError


class ProjectConfig(BaseModel):
    name: str = "ASCLEPIA"
    version: str = "0.1.0"
    seed: int = 42
    environment: str = "development"


class PathsConfig(BaseModel):
    data_dir: str = "data"
    registry_dir: str = "data/registry"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    external_dir: str = "data/external"
    embeddings_dir: str = "data/embeddings"
    experiments_dir: str = "experiments/results"
    checkpoints_dir: str = "training/checkpoints"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "text"


class AsclepiaConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    engines: dict[str, str] = Field(default_factory=dict)
    engine_configs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    base_dir: str = "."

    def resolve_path(self, relative_path: str) -> Path:
        p = Path(relative_path)
        return p if p.is_absolute() else Path(self.base_dir) / p

    def get_engine_config(self, engine_name: str) -> dict[str, Any]:
        return dict(self.engine_configs.get(engine_name, {}))


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML in {path}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Expected mapping in YAML file {path}")
    return raw


def load_config(
    config_path: str | Path = "configs/default.yaml",
    *,
    base_dir: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AsclepiaConfig:
    """Load the master YAML config, per-engine YAMLs, and environment overrides."""
    root = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()
    cfg_file = Path(config_path)
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file

    data = _load_yaml(cfg_file)
    engine_configs: dict[str, dict[str, Any]] = {}
    for eng_key, eng_path_str in data.get("engines", {}).items():
        eng_path = Path(eng_path_str)
        if not eng_path.is_absolute():
            eng_path = root / eng_path
        if eng_path.exists():
            engine_configs[eng_key] = _load_yaml(eng_path)

    if overrides:
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(data.get(key), dict):
                data[key] = {**data[key], **value}
            else:
                data[key] = value

    # Environment variable overrides
    env_seed = os.getenv("ASCLEPIA_SEED")
    if env_seed is not None:
        data.setdefault("project", {})["seed"] = int(env_seed)
    env_name = os.getenv("ASCLEPIA_ENV")
    if env_name:
        data.setdefault("project", {})["environment"] = env_name
    env_log = os.getenv("ASCLEPIA_LOG_LEVEL")
    if env_log:
        data.setdefault("logging", {})["level"] = env_log
    env_fmt = os.getenv("ASCLEPIA_LOG_FORMAT")
    if env_fmt:
        data.setdefault("logging", {})["format"] = env_fmt

    data["engine_configs"] = engine_configs
    data["base_dir"] = str(root)
    return AsclepiaConfig.model_validate(data)
