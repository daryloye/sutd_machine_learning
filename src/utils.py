"""Shared helpers: configuration, logging, paths and seeding."""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

DEFAULT_CONFIG = "configs/config.yaml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two config dictionaries. Lists and scalars in `override` replace those in `base`."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read a YAML configuration file into a dictionary.

    A config may start with `base: other.yaml` (relative to its own folder).
    It then inherits everything from that file and overrides only what it
    sets. configs/science_2025.yaml uses this to change the cycle and target
    while keeping every other setting identical to the main maths run.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base = cfg.pop("base", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    return cfg


def is_synthetic(data_source: str | None) -> bool:
    """True unless the data source names a real PISA cycle (pisa2022, pisa2025)."""
    return not str(data_source or "").startswith("pisa")


def config_arg_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the --config option every script shares."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path to config.yaml")
    return parser


def get_logger(name: str) -> logging.Logger:
    """Console logger with a uniform format."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def set_seed(seed: int) -> None:
    """Seed Python and NumPy. scikit-learn estimators get the seed explicitly."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if needed and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(obj: Any, path: str | Path) -> None:
    """Write a JSON file, creating the parent directory if needed."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)


def read_json(path: str | Path) -> Any:
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def all_feature_names(cfg: dict[str, Any]) -> list[str]:
    """Every candidate feature named in the config, numeric first."""
    return list(cfg["features"]["numeric"]) + list(cfg["features"]["categorical"])
