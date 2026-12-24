"""Phase 10 — FastAPI backend: POST /match/stream (SSE), /quota, /meta. No frontend here.

    uvicorn src.api.app:app --port 8000 --no-access-log

Privacy: the narrative travels in a POST body, never in the URL — a query
string lands in access logs, proxy logs and browser history. The uvicorn
access log is also switched off in `lifespan` (DEMO_ACCESS_LOG=1 to re-enable
for debugging); `--no-access-log` above does the same from the command line.

The static UI lives in `frontend/` and is deployed separately (its own static
host, or `python -m http.server` locally) — set `TRIALMATCH_API_BASE` in
`frontend/index.html` to point it at wherever this backend runs. CORS is open
by default (`DEMO_CORS_ORIGINS`, comma-separated) since this is a public demo
with no cookies/credentials to protect; narrow it for anything less throwaway.

See specs/10-end-to-end-system.md and docs/decisions/ for design context.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from src.api.pipeline import (CALLS_PER_SEARCH, CORPUS_SNAPSHOT_DATE, DETAIL_N, LIVE_TOP_N,
                              MAX_NARRATIVE_CHARS, REASONING, RECRUITING_ONLY, run_match)
from src.api.state import RETRIEVAL, AppState

DAILY_CAP = int(os.environ.get("DEMO_GEMINI_DAILY_CAP", "150"))
MATCH_CONCURRENCY = int(os.environ.get("DEMO_MATCH_CONCURRENCY", "2"))
CORS_ORIGINS = [o.strip() for o in os.environ.get("DEMO_CORS_ORIGINS", "*").split(",") if o.strip()]
ACCESS_LOG = os.environ.get("DEMO_ACCESS_LOG", "0") == "1"


class MatchRequest(BaseModel):
    narrative: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs after uvicorn has configured logging, so this sticks even when the
    # server was started without --no-access-log.
    logging.getLogger("uvicorn.access").disabled = not ACCESS_LOG
    app.state.trialmatch = AppState(daily_cap=DAILY_CAP, concurrency=MATCH_CONCURRENCY)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


# DEMO_FRONTEND_DIR=frontend serves the static UI from this same process at
# "/" (one URL, no CORS) — how the Hugging Face Space runs. Unset, the API
# stays API-only and "/" is the health check, as before.
FRONTEND_DIR = os.environ.get("DEMO_FRONTEND_DIR", "")


async def health():
    return {"service": "trialmatch-rag-api", "status": "ok"}

app.add_api_route("/health", health, methods=["GET"])
if not FRONTEND_DIR:
    app.add_api_route("/", health, methods=["GET"])


@app.get("/quota")
async def quota_status(request: Request):
    return {**app.state.trialmatch.quota.status(), "calls_per_search": CALLS_PER_SEARCH}


@app.get("/meta")
async def meta():
    """Static facts the UI must show next to any result."""
    reasoning = {"reasoning": REASONING, "trials_read": LIVE_TOP_N, "trials_detailed": DETAIL_N}
    if RETRIEVAL == "ctgov":
        return {**reasoning, "retrieval": "ctgov", "corpus_snapshot": None,
                "corpus_source": "ClinicalTrials.gov API v2, searched at query time",
                "recruiting_filter": True,
                "status_source": "ClinicalTrials.gov API v2, at query time"}
    return {**reasoning, "retrieval": "local", "corpus_snapshot": CORPUS_SNAPSHOT_DATE,
            "corpus_source": "ClinicalTrials.gov snapshot (TREC Clinical Trials 2021/2022)",
            "recruiting_filter": RECRUITING_ONLY,
            "status_source": "ClinicalTrials.gov API v2, checked at query time"
            if RECRUITING_ONLY else "corpus snapshot"}


@app.post("/match/stream")
async def match_stream(request: Request, body: MatchRequest):
    """POST so the narrative never appears in a URL (see module docstring).

    ALWAYS returns HTTP 200 + text/event-stream — every error (over budget,
    overloaded, empty narrative...) goes through an `error` EVENT inside the
    stream, never an HTTP status code.

    Why: the browser's `EventSource` can't read the body of a response with
    a non-200 status or wrong content-type — it just sees a bare connection
    failure, `ev.data` is empty, and the user sees a generic "Connection
    lost." even though the server returned a proper reason (e.g. 429 with
    JSON {"error": "over budget..."}). The frontend now reads the stream with
    fetch() rather than EventSource (EventSource cannot POST), but keeping
    every error in-band means it still has one code path for all failures.
    """
    state: AppState = app.state.trialmatch
    ip = _client_ip(request)
    narrative = body.narrative.strip()

    async def event_gen():
        if not narrative:
            yield {"event": "error", "data": json.dumps({"message": "benh an dang trong"})}
            return
        if len(narrative) > MAX_NARRATIVE_CHARS:
            yield {"event": "error", "data": json.dumps(
                {"message": f"benh an vuot {MAX_NARRATIVE_CHARS} ky tu — gioi han "
                            f"co chu dich cua demo"})}
            return

        ok, why = state.quota.reserve(ip, estimated_calls=CALLS_PER_SEARCH)
        if not ok:
            yield {"event": "error", "data": json.dumps({"message": why})}
            return

        if not await state.concurrency.try_acquire():
            yield {"event": "error", "data": json.dumps(
                {"message": "demo dang ban, thu lai sau vai giay"})}
            return
        usage: dict = {}
        try:
            async for name, payload in run_match(state, narrative, usage):
                yield {"event": name, "data": json.dumps(payload, ensure_ascii=False)}
        except Exception as e:  # noqa: BLE001 — surface the error over SSE instead of a bare 500
            yield {"event": "error", "data": json.dumps({"message": str(e)})}
        finally:
            # Also on a disconnect or an error: those calls were spent too.
            state.quota.commit(ip, usage.get("calls", 0))
            await state.concurrency.release()

    return EventSourceResponse(event_gen())


if FRONTEND_DIR:
    from fastapi.staticfiles import StaticFiles
    # Mounted last so /health, /quota, /meta and /match/stream keep priority.
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
