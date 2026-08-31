"""FastAPI service for the Next.js dashboard in `web/`.

    uv run uvicorn api.main:app --reload --port 8000

Read-only over the frozen demo run. Every route is a GET, the SQLite handle is
opened `mode=ro`, and there is no write path to add one to by accident. The
Streamlit dashboard in `dashboard/` is unaffected and remains the reference.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from api import panels, whatif
from api.store import NO_DATA, conn, metrics

DISCLAIMER = (
    "Calibrated simulation — not production traffic. No real money moved and there is "
    "no PSP account. Sources and weaknesses are documented in data/CALIBRATION.md."
)

app = FastAPI(
    title="RecoverAI",
    description=__doc__,
    version="0.1.0",
)

# The Next.js dev server proxies /api/* server-side, so CORS is only needed for
# someone pointing a browser or a client straight at port 8000.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _require_db() -> None:
    if conn() is None:
        raise HTTPException(status_code=503, detail=NO_DATA)


def _require_metrics() -> None:
    if metrics() is None:
        raise HTTPException(
            status_code=503,
            detail="No metrics.json. Run: uv run python -m eval.run_experiment --seeds 4",
        )


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": conn() is not None,
        "has_db": conn() is not None,
        "has_metrics": metrics() is not None,
        "detail": None if conn() is not None else NO_DATA,
    }


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    _require_db()
    return {**panels.meta(), "disclaimer": DISCLAIMER}


@app.get("/api/headline")
def headline() -> dict[str, Any]:
    _require_db()
    return panels.headline()


@app.get("/api/lift-by-class")
def lift_by_class() -> list[dict[str, Any]]:
    _require_metrics()
    return panels.lift_by_class()


@app.get("/api/queue/filters")
def queue_filters() -> dict[str, list[str]]:
    _require_db()
    return panels.queue_filters()


@app.get("/api/queue")
def queue(
    canonical_class: str | None = None,
    action: str | None = None,
    overrides_only: bool = False,
    limit: int = Query(400, ge=1, le=2000),
) -> list[dict[str, Any]]:
    _require_db()
    return panels.queue(canonical_class, action, overrides_only, limit)


@app.get("/api/trace/{root_attempt_id}")
def trace(root_attempt_id: str) -> dict[str, Any]:
    _require_db()
    got = panels.trace(root_attempt_id)
    if got is None:
        raise HTTPException(status_code=404, detail=f"no such attempt: {root_attempt_id}")
    return got


@app.get("/api/proof")
def proof() -> dict[str, Any]:
    _require_metrics()
    return panels.proof()


@app.get("/api/whatif/knobs")
def whatif_knobs() -> list[dict[str, Any]]:
    """The cost coefficients the panel may move, with their shipped values."""
    return whatif.knobs()


@app.get("/api/whatif")
def whatif_redecide(request: Request) -> dict[str, Any]:
    """Re-decide every logged decision under different cost coefficients.

    Still a GET, still read-only: the overrides are applied to an in-memory
    copy of the config and never touch `config/params.yaml`, the database,
    or any published number.
    """
    _require_db()
    overrides: dict[str, float] = {}
    for key, raw in request.query_params.items():
        if key not in whatif.KNOBS:
            raise HTTPException(status_code=400, detail=f"unknown knob: {key}")
        try:
            overrides[key] = float(raw)
        except ValueError:
            raise HTTPException(
                status_code=400, detail=f"{key} must be a number, got {raw!r}"
            ) from None
    return whatif.redecide(overrides)
