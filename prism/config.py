"""Configuration files and data locations.

All data locations are resolved from, in this order: an explicit argument
(``--data-root`` of the scripts), the ``data_root`` entry of the
configuration file, the environment variable ``PRISM_DATA``.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "final_pipeline.yaml"


def load_config(path=None) -> dict:
    """Read a YAML configuration file (default: ``configs/final_pipeline.yaml``)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as handle:
        config = yaml.safe_load(handle)
    config["_path"] = str(path)
    return config


def load_dataset_config(name: str, config_dir=None) -> dict:
    """Read ``configs/dataset_configs/<name>.yaml``."""
    directory = Path(config_dir) if config_dir else REPO_ROOT / "configs" / "dataset_configs"
    with open(directory / f"{name}.yaml") as handle:
        return yaml.safe_load(handle)


def resolve_data_root(cli_value=None, config: dict | None = None) -> Path:
    """Directory that holds ``raw/`` and ``processed/`` (see docs/datasets.md)."""
    value = cli_value or (config or {}).get("data_root") or os.environ.get("PRISM_DATA")
    if not value:
        raise SystemExit("No data location: pass --data-root, set data_root in the configuration file "
                         "or set the environment variable PRISM_DATA.")
    return Path(value).expanduser()


def resolve_repo_path(path) -> Path:
    """Paths in configuration files are relative to the repository root unless absolute."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def member_groups(config: dict, member: dict) -> list:
    """Feature groups of an ensemble member (its own list, or the shared ``field.feature_groups``)."""
    return list(member.get("feature_groups") or config["field"]["feature_groups"])
