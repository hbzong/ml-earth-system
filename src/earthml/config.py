"""YAML config loading.

Configs are plain nested dicts. Relative paths under the keys listed in
``PATH_KEYS`` are resolved against the directory containing the config file,
so scripts behave the same regardless of the working directory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

PATH_KEYS = ("results_dir", "checkpoint_dir", "checkpoint")


def _resolve_paths(node: Any, base: Path) -> Any:
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key in PATH_KEYS and isinstance(value, str) and value:
                path = Path(value).expanduser()
                out[key] = path if path.is_absolute() else (base / path).resolve()
            else:
                out[key] = _resolve_paths(value, base)
        return out
    if isinstance(node, list):
        return [_resolve_paths(v, base) for v in node]
    return node


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and resolve relative output paths.

    Args:
        path: Path to the YAML file.

    Returns:
        Nested dict; values under ``PATH_KEYS`` become absolute ``Path`` objects.
    """
    path = Path(path).resolve()
    with path.open() as f:
        cfg = yaml.safe_load(f) or {}
    cfg = _resolve_paths(cfg, path.parent)
    cfg["_config_path"] = path
    logger.info("Loaded config %s", path)
    return cfg


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging for command-line scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
