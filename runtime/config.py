"""Single source of truth for tunables: config/params.yaml (plan.md §18)."""

from __future__ import annotations

import copy
import functools
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "params.yaml"


@functools.lru_cache(maxsize=8)
def _load(path: str) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return a deep copy so callers can override without poisoning the cache."""
    return copy.deepcopy(_load(str(path or DEFAULT_CONFIG_PATH)))


def get(cfg: dict[str, Any], dotted: str, default: Any = None) -> Any:
    """cfg_get(cfg, 'gate.quiet_hours_local') -> [9, 21]"""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
