"""Live recruitment status from the ClinicalTrials.gov API v2 — demo only.

The research corpus is the TREC snapshot of 2021-04-27, so the `status` column
in data/trials.db is the status ON THAT DAY. A live user must never be pointed
at a trial that has since completed or been withdrawn (the report's own demo
example, NCT00841555, is COMPLETED today). So the demo looks up each candidate's
CURRENT status before reasoning and keeps only trials open to patients.

Only NCT ids leave the server here — never the patient narrative.

This changes nothing in the research ladder (rungs 1-5 score the frozen
snapshot against TREC qrels); it is a filter on the live demo's candidate list.
"""

from __future__ import annotations

from datetime import datetime, timezone

import httpx

API_URL = "https://clinicaltrials.gov/api/v2/studies"
CHUNK = 100          # ids per request — keeps the GET URL well under limits
TIMEOUT_S = 8.0

# API v2 `overallStatus` values under which a new patient can still get in.
# AVAILABLE = expanded access open; everything else (COMPLETED, TERMINATED,
# WITHDRAWN, SUSPENDED, ACTIVE_NOT_RECRUITING, UNKNOWN, ...) is closed to them.
OPEN_STATUSES = frozenset({"RECRUITING", "NOT_YET_RECRUITING",
                           "ENROLLING_BY_INVITATION", "AVAILABLE"})


def parse_studies(payload: dict) -> dict[str, dict]:
    """API v2 response -> {nct_id: {"status": ..., "last_update": ...}}.

    An id the registry does not return (withdrawn from the registry, typo) is
    simply absent: the caller must treat "absent" as "not known to be open".
    """
    out: dict[str, dict] = {}
    for study in payload.get("studies") or []:
        ps = study.get("protocolSection") or {}
        nct = (ps.get("identificationModule") or {}).get("nctId")
        sm = ps.get("statusModule") or {}
        if not nct:
            continue
        out[nct] = {
            "status": sm.get("overallStatus") or "UNKNOWN",
            "last_update": (sm.get("lastUpdatePostDateStruct") or {}).get("date") or "",
        }
    return out


def fetch_status(nct_ids: list[str], client: httpx.Client | None = None) -> dict[str, dict]:
    """Current status for up to CHUNK ids in one request. Raises on any HTTP
    or network failure — the caller decides how to degrade."""
    if not nct_ids:
        return {}
    if len(nct_ids) > CHUNK:
        raise ValueError(f"at most {CHUNK} ids per request, got {len(nct_ids)}")
    params = {"filter.ids": ",".join(nct_ids),
              "fields": "NCTId,OverallStatus,LastUpdatePostDate",
              "pageSize": str(CHUNK)}
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT_S)
    try:
        r = client.get(API_URL, params=params)
        r.raise_for_status()
        return parse_studies(r.json())
    finally:
        if own:
            client.close()


def select_open(ranked: list[str], want: int, fetch=fetch_status) -> tuple[list[str], dict]:
    """Walk the fused ranking in chunks, keep the first `want` trials that are
    open today, preserving retrieval order.

    Returns (kept ids, info). `info["statuses"]` maps every CHECKED id to its
    live status; `info["source"]` is "clinicaltrials.gov" on success. If the
    very first lookup fails, nothing is filtered: the caller gets the top
    `want` ids unchanged with source "snapshot", so the UI can say the status
    shown is the 2021 one and could not be verified.
    """
    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    statuses: dict[str, dict] = {}
    kept: list[str] = []
    n_checked = 0
    for s in range(0, len(ranked), CHUNK):
        chunk = ranked[s:s + CHUNK]
        try:
            got = fetch(chunk)
        except Exception as e:  # noqa: BLE001 — registry down must not kill the demo
            if n_checked == 0:
                return ranked[:want], {"source": "snapshot", "error": str(e),
                                       "checked": 0, "open": 0,
                                       "checked_at": checked_at, "statuses": {}}
            break  # partial success: keep what was verified so far
        n_checked += len(chunk)
        for nct in chunk:
            st = got.get(nct)
            statuses[nct] = st or {"status": "NOT_FOUND", "last_update": ""}
            if st and st["status"] in OPEN_STATUSES and len(kept) < want:
                kept.append(nct)
        if len(kept) >= want:
            break
    return kept, {"source": "clinicaltrials.gov", "checked": n_checked,
                  "open": len(kept), "checked_at": checked_at, "statuses": statuses}
