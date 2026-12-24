"""Demo mode "hybrid" (src/api/pipeline.py): S4 ranks, S5 explains the top trials.

    PYTHONPATH=. uv run --with pytest python -m pytest -q tests/test_hybrid_demo.py

Gemini, retrieval and the database are faked; no network, no quota.
"""

from __future__ import annotations

import asyncio
import sys
import types

sys.path.insert(0, ".")

from src.api import live_search, pipeline
from src.generation import render

IDS = [f"NCT0000000{i}" for i in range(6)]
SCORES = dict(zip(IDS, [0.2, 0.9, 0.0, 0.9, 0.5, 0.7]))
CRIT = [{"idx": 0, "section": "inclusion", "text": "Adults"},
        {"idx": 1, "section": "exclusion", "text": "Prior insulin"}]


def judge(conn, model, nct, crit, narrative):
    if nct == IDS[4]:
        raise RuntimeError("quota")
    score = SCORES[nct]
    return {"valid": True, "eligibility_score": score,
            "decision": "likely_eligible" if score > 0.5 else "likely_ineligible",
            "rationale": "Because.",
            "decisive_criteria": [
                {"criterion_idx": 0, "criterion_quote": "Adults", "patient_evidence": "58",
                 "effect": "supports"},
                {"criterion_idx": 9, "criterion_quote": "x", "patient_evidence": "y",
                 "effect": "excludes"}],
            "evidence_check": [
                {"idx_valid": True, "criterion_quote_ok": True, "patient_evidence_ok": True},
                {"idx_valid": False, "criterion_quote_ok": False, "patient_evidence_ok": False}]}


def run_batch(model, tid, nct, crit, narrative, conn, forced, rejections, max_per_call):
    if nct == IDS[5]:
        raise RuntimeError("quota")
    label = "violated" if nct == IDS[3] else "satisfied"
    return [{"criterion_idx": 0, "section": "inclusion", "label": label}], {}


def fake(monkeypatch):
    monkeypatch.setattr(pipeline.extract, "extract_one", lambda n: ({}, [], {}))
    monkeypatch.setattr(live_search, "search", lambda p, n: (IDS, None, {}))
    monkeypatch.setattr(pipeline.store, "get_criteria", lambda c, n: CRIT)
    monkeypatch.setattr(pipeline.store, "get_trial", lambda c, n: {"nct_id": n, "title": "T"})
    monkeypatch.setattr(pipeline.whole_trial, "judge", judge)
    monkeypatch.setattr(pipeline.reason, "run_batch_trial", run_batch)


def run(monkeypatch):
    fake(monkeypatch)

    async def collect():
        state = types.SimpleNamespace(retrieval="ctgov")
        return [e async for e in pipeline.run_match(state, "58-year-old")]
    return asyncio.run(collect())


def test_s4_ranks_and_s5_details_top_three(monkeypatch):
    assert pipeline.REASONING == "hybrid"
    events = run(monkeypatch)
    names = [n for n, _ in events]
    ranking = dict(events)["ranking"]
    # score order, ties keep retrieval order, the failed trial is not ranked
    assert ranking["ranked"] == [IDS[1], IDS[3], IDS[5], IDS[0], IDS[2]]
    assert ranking["detail_ids"] == [IDS[1], IDS[3], IDS[5]]
    assert names.index("ranking") > max(i for i, n in enumerate(names) if n == "trial_result")
    details = {p["nct_id"]: p for n, p in events if n == "trial_detail"}
    assert set(details) == {IDS[1], IDS[3]}
    assert details[IDS[1]]["conflict"] is None and details[IDS[1]]["n_not_assessed"] == 1
    assert details[IDS[3]]["conflict"] == "violations_found"
    assert [p["nct_id"] for n, p in events if n == "detail_error"] == [IDS[5]]
    done = dict(events)["done"]
    assert done["ranked"] == ranking["ranked"]          # S5 never reorders
    assert done["gemini_calls"] == 1 + 6 + 3   # failed calls were spent too
    assert sorted(done["detailed"]) == [IDS[1], IDS[3]]


def test_abandoned_search_is_charged(monkeypatch):
    """A client that disconnects mid-search must not get free Gemini calls."""
    from src.api import app as api
    charged = []

    async def allow():
        return True

    async def release():
        charged.append("released")
    api.app.state.trialmatch = types.SimpleNamespace(
        retrieval="ctgov",
        quota=types.SimpleNamespace(reserve=lambda ip, estimated_calls: (True, None),
                                    commit=lambda ip, n: charged.append(n)),
        concurrency=types.SimpleNamespace(try_acquire=allow, release=release))
    fake(monkeypatch)

    async def leave_after_first_card():
        request = types.SimpleNamespace(headers={}, client=None)
        response = await api.match_stream(request, api.MatchRequest(narrative="58-year-old"))
        async for event in response.body_iterator:
            if event["event"] == "trial_result":
                break
        await response.body_iterator.aclose()
    asyncio.run(leave_after_first_card())
    assert charged == [7, "released"]


def test_whole_card_shows_only_verified_quotes(monkeypatch):
    card = next(p for n, p in run(monkeypatch) if n == "trial_result")
    assert [d["criterion_idx"] for d in card["decisive"]] == [0]
    assert card["n_decisive_unverified"] == 1 and card["rationale"] == "Because."


def test_unreadable_model_output_has_no_score():
    card = render.whole_trial_card({"nct_id": IDS[0]}, {"valid": False}, CRIT, 0.5)
    assert card["score"] is None and card["decision"] is None
    assert card["headline"] == "Not assessed" and card["decisive"] == []


def test_conflict_when_s5_finds_no_violation():
    out = render.trial_detail(IDS[0], [], 2, {}, "likely_ineligible")
    assert out["conflict"] == "no_violation_found"
    assert render.trial_detail(IDS[0], [], 2, {}, None)["conflict"] is None
