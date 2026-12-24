"""Phase 10 — orchestrates `/match`: 7 steps, streaming an event as each one finishes.

Never blocks the whole request on the slowest call. Measured on real data
(`data/reasoning/*.json`, 1,499 real records, Phase 8): median 4.35s, max
72.98s per trial-mode call — blocking would mean a blank screen for up to
73s with no signal. `trial_result` fires as soon as EACH trial finishes
reasoning, not after the final ranking.

Every step reuses functions already built in Phase 3-9 (see specs/10's
"Decide: Nothing new" and the approved plan) — this is only an orchestration
layer, no new algorithm.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from typing import AsyncIterator

from src.api import ctgov
from src.corpus import store
from src.extraction import extract, gemini, query
from src.generation import render
from src.reasoning import aggregate, reason, whole_trial

# How the LLM reads the retrieved trials (specs/12 compares the two methods):
#   "hybrid"    S4 (one whole-trial judgement, 1 call per trial) ranks LIVE_TOP_N
#               trials, then S5 (one label per criterion, 1+ calls per trial)
#               explains the DETAIL_N best ones. S5 never changes the ranking: in
#               the controlled study S4 ranked better in all three years.
#   "whole"     S4 only.    "criterion"  S5 only (the demo before 2026-12).
# The combination itself was not evaluated; only S4 and S5 separately were.
REASONING = os.environ.get("DEMO_REASONING", "hybrid")
if REASONING not in ("hybrid", "whole", "criterion"):
    raise ValueError(f"DEMO_REASONING={REASONING!r}: expected hybrid, whole or criterion")
# Trials the LLM reads; separate from the research window of 20 (UX/quota knob).
LIVE_TOP_N = int(os.environ.get("DEMO_TOP_N", "5" if REASONING == "criterion" else "10"))
DETAIL_N = int(os.environ.get("DEMO_DETAIL_N", "3")) if REASONING == "hybrid" else 0
# Reserved per search: extraction + reading + details. A trial with more than
# reason.MAX_CRIT_PER_CALL criteria costs extra S5 calls; commit() counts those.
CALLS_PER_SEARCH = 1 + LIVE_TOP_N + DETAIL_N
MAX_NARRATIVE_CHARS = 4000  # demo cap: bounds prompt size and quota per request
RRF_K = 60                  # winning config from Phase 6
RRF_WEIGHTS = [0.5, 0.5]    # w_lex — winning config from Phase 6
AGG_RULE = "strict"         # winning rule, F1=0.6222 — Phase 8

# The corpus is the TREC ClinicalTrials.gov snapshot; statuses in trials.db are
# as of this date, not today. Shown in the UI (GET /meta) so nobody reads them
# as current.
CORPUS_SNAPSHOT_DATE = "2021-04-27"
# Live demo only: keep trials that are open to patients TODAY per the
# ClinicalTrials.gov API (src/api/ctgov.py). Set DEMO_RECRUITING_ONLY=0 to show
# the raw top-N of the frozen snapshot instead (e.g. to mirror the research run).
RECRUITING_ONLY = os.environ.get("DEMO_RECRUITING_ONLY", "1") != "0"
# How deep into the fused ranking to look for open trials. Most 2021 trials have
# closed since, so top-N alone would often leave nothing to show.
STATUS_POOL = 300


async def run_match(state, narrative: str, usage: dict | None = None
                    ) -> AsyncIterator[tuple[str, dict]]:
    """Async generator: yields (event_name, payload) per step.

    A single trial's failure (`trial_error`) doesn't cancel the whole request
    — matches the per-item error handling already in `reason.main()`.
    Extraction failure (step 1) falls back to the raw narrative as the query
    rather than aborting, exactly like `query.main()` does for a topic with a
    failed profile.

    `usage["calls"]` counts Gemini calls as they are LAUNCHED, so the caller
    (app.py) can charge the quota even if the client disconnects or a step
    fails: a call already running in a thread cannot be taken back. It is the
    actual count, different from the estimate used at `quota.reserve()`.
    """
    request_id = uuid.uuid4().hex[:12]
    t0 = time.time()
    usage = {} if usage is None else usage
    usage["calls"] = 0

    yield "stage", {"stage": "extracting"}
    usage["calls"] += 1
    clean, dropped, _meta = await asyncio.to_thread(extract.extract_one, narrative)
    yield "profile", {"profile": clean, "dropped": dropped}

    yield "stage", {"stage": "retrieving"}
    if state.retrieval == "ctgov":
        from src.api import live_search
        ranked, db_path, info = await asyncio.to_thread(
            live_search.search, clean or {}, LIVE_TOP_N)
        conn = store.ThreadLocalDB(db_path) if db_path else None
        updated = info.pop("last_update", {})
        live_status = {n: {"status": None, "last_update": updated.get(n)} for n in ranked}
        status_filter = {**info, "applied": "error" not in info}
    else:
        db_path, conn = None, state.conn
        ranked, live_status, status_filter = await _retrieve_local(
            state, request_id, clean, narrative)
    yield "candidates", {"nct_ids": ranked, "status_filter": status_filter}

    async def by_criterion(nct: str) -> tuple[str, list[dict], int, dict]:
        crit = store.get_criteria(conn, nct)
        if not crit:
            return nct, [], 0, {}
        usage["calls"] += -(-len(crit) // reason.MAX_CRIT_PER_CALL)
        rejections: dict[str, int] = {}
        kept, _meta = await asyncio.to_thread(
            reason.run_batch_trial, gemini.MODEL, request_id, nct, crit,
            narrative, conn, False, rejections, reason.MAX_CRIT_PER_CALL)
        return nct, kept, len(crit), rejections

    async def by_trial(nct: str) -> tuple[str, dict, list[dict]]:
        crit = store.get_criteria(conn, nct)
        if not crit:
            return nct, {}, []
        usage["calls"] += 1
        rec = await asyncio.to_thread(whole_trial.judge, conn, gemini.MODEL, nct,
                                      crit, narrative)
        return nct, rec, crit

    read = by_criterion if REASONING == "criterion" else by_trial
    tasks = [asyncio.create_task(read(nct)) for nct in ranked]
    scores: dict[str, float] = {}
    decisions: dict[str, str | None] = {}
    detailed: list[str] = []
    try:
        async for event in _collect(tasks, conn, live_status, scores, decisions):
            yield event

        # Ties (e.g. two disqualified trials) keep retrieval order.
        final_order = sorted(scores, key=lambda n: (-scores[n], ranked.index(n)))
        detail_ids = final_order[:DETAIL_N]
        if detail_ids:
            yield "ranking", {"ranked": final_order, "detail_ids": detail_ids}
            tasks = [asyncio.create_task(_tagged(nct, by_criterion(nct)))
                     for nct in detail_ids]
            for coro in asyncio.as_completed(tasks):
                nct, out, error = await coro
                if error:
                    yield "detail_error", {"nct_id": nct, "message": error}
                    continue
                _, kept, n_total, rejections = out
                detailed.append(nct)
                yield "trial_detail", render.trial_detail(
                    nct, kept, n_total, rejections, decisions.get(nct))
    finally:
        for t in tasks:
            t.cancel()
        if db_path:
            try:
                os.remove(db_path)
            except OSError:
                pass

    yield "done", {"ranked": final_order, "detailed": detailed,
                   "elapsed_seconds": round(time.time() - t0, 1),
                   "gemini_calls": usage["calls"], "reasoning": REASONING}


async def _tagged(nct: str, coro) -> tuple[str, tuple | None, str | None]:
    """as_completed() loses which task failed; keep the trial id with the error."""
    try:
        return nct, await coro, None
    except Exception as e:  # noqa: BLE001 — a failed explanation must not cancel the ranking
        return nct, None, str(e)


async def _retrieve_local(state, request_id: str, clean: dict | None, narrative: str
                          ) -> tuple[list[str], dict, dict]:
    """The evaluated retrieval: BM25 + dense + RRF over the TREC snapshot."""
    from src.retrieval import bm25, fusion  # JVM / pytrec_eval: local mode only

    q_text = query.build_query(clean, narrative, "prof_narr") if clean else narrative
    lex_run, dense_scores = await asyncio.gather(
        asyncio.to_thread(bm25.search, query.BEST_INDEX, {request_id: q_text},
                          query.BEST_K1, query.BEST_B, 1000),
        asyncio.to_thread(state.dense.query, narrative, 1000),
    )
    fused = fusion.rrf([lex_run, {request_id: dense_scores}], k=RRF_K,
                       weights=RRF_WEIGHTS)[request_id]
    fused_order = sorted(fused, key=lambda d: (-fused[d], d))
    if RECRUITING_ONLY:
        ranked, status_info = await asyncio.to_thread(
            ctgov.select_open, fused_order[:STATUS_POOL], LIVE_TOP_N)
    else:
        ranked, status_info = fused_order[:LIVE_TOP_N], {"source": "snapshot",
                                                         "checked": 0, "statuses": {}}
    live_status = status_info.pop("statuses")
    return ranked, live_status, {
        **status_info, "applied": RECRUITING_ONLY and status_info["source"] != "snapshot",
        "pool": min(STATUS_POOL, len(fused_order)),
        "corpus_snapshot": CORPUS_SNAPSHOT_DATE}


async def _collect(tasks, conn, live_status: dict, scores: dict, decisions: dict):
    """Yield one card per trial as soon as its reasoning finishes."""
    for coro in asyncio.as_completed(tasks):
        try:
            nct, result, *rest = await coro
        except Exception as e:  # noqa: BLE001 — one bad trial must not cancel the whole request
            yield "trial_error", {"message": str(e)}
            continue
        trial = store.get_trial(conn, nct)
        if trial is None:
            continue
        if isinstance(result, dict):        # S4 record from whole_trial.judge
            # Same fallback as the study: an unparseable output scores 0.5.
            score = result["eligibility_score"] if result.get("valid") else 0.5
            decisions[nct] = result.get("decision")
            card = render.whole_trial_card(trial, result, rest[0], score)
        else:
            n_total, rejections = rest
            # Method v2 (specs/12 §4): a criterion with no surviving decision counts
            # as unverifiable, so a trial is never ranked as disqualified just
            # because its quotes failed verification.
            score = aggregate.trial_score(result, rule=AGG_RULE, n_total=n_total)
            card = render.trial_card(trial, result, score, n_total=n_total,
                                     rejections=rejections)
        scores[nct] = score
        live = live_status.get(nct)
        if live:
            card["status"] = live["status"] or card["status"]
            card["status_last_update"] = live["last_update"]
            card["status_source"] = "clinicaltrials.gov"
        else:
            card["status_source"] = f"snapshot {CORPUS_SNAPSHOT_DATE}"
        yield "trial_result", card
