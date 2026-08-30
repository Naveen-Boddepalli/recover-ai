"""Data access for the API: one read-only connection, one metrics file.

Nothing here writes. `mode=ro` on the connection URI makes that a property of
the handle rather than a promise in a docstring.
"""

from __future__ import annotations

import functools
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from agent.llm import make_provider
from runtime.config import load_config
from runtime.money import fmt_inr, fmt_inr_compact

REPO = Path(__file__).resolve().parent.parent

# Overridable so the service can be pointed at another run's artefacts (and so
# tests can point it at a throwaway one) without editing code.
DEMO_DB = Path(os.environ.get("RECOVERAI_DB") or REPO / "data" / "demo.db")
METRICS = Path(os.environ.get("RECOVERAI_METRICS") or REPO / "data" / "metrics.json")

NO_DATA = (
    "No demo database found. Generate one first: uv run python -m eval.run_experiment --seeds 4"
)


@functools.lru_cache(maxsize=1)
def conn() -> sqlite3.Connection | None:
    if not DEMO_DB.exists():
        return None
    c = sqlite3.connect(f"file:{DEMO_DB}?mode=ro", uri=True, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


@functools.lru_cache(maxsize=1)
def metrics() -> dict[str, Any] | None:
    if not METRICS.exists():
        return None
    return json.loads(METRICS.read_text())


@functools.lru_cache(maxsize=1)
def llm():
    """Served entirely from the committed disk cache: offline and ₹0."""
    return make_provider(load_config(), "mock")


def rows(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    c = conn()
    if c is None:
        return []
    return [dict(r) for r in c.execute(sql, params).fetchall()]


def one(sql: str, params: tuple = ()) -> dict[str, Any] | None:
    got = rows(sql, params)
    return got[0] if got else None


def money(paise: int | float | None) -> dict[str, Any]:
    """Every money field crosses the wire as paise *and* a display string.

    The frontend never does money arithmetic and never reimplements ₹ grouping.
    """
    p = 0 if paise is None else int(paise)
    return {"paise": p, "display": fmt_inr(p), "compact": fmt_inr_compact(p)}
