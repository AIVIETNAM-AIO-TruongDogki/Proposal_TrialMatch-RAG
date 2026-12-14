"""Offline tests for the free-tier live retrieval (src/api/live_search.py)."""

import os

import httpx

from src.api import live_search
from src.corpus import store

CRIT = ("Inclusion Criteria:\n\n* Age 18 years or older\n* HER2-positive breast cancer\n\n"
        "Exclusion Criteria:\n\n* Active brain metastases\n")


def study(nct, sex="ALL", lo="18 Years", hi=None, crit=CRIT, status="RECRUITING"):
    elig = {"sex": sex, "minimumAge": lo, "eligibilityCriteria": crit}
    if hi:
        elig["maximumAge"] = hi
    return {"protocolSection": {
        "identificationModule": {"nctId": nct, "briefTitle": f"Trial {nct}"},
        "statusModule": {"overallStatus": status,
                         "lastUpdatePostDateStruct": {"date": "2026-11-01"}},
        "designModule": {"phases": ["PHASE1", "PHASE2"], "studyType": "INTERVENTIONAL"},
        "conditionsModule": {"conditions": ["Breast Cancer"]},
        "eligibilityModule": elig,
    }}


PROFILE = {"age": {"value": 58, "unit": "years"}, "sex": {"value": "female"},
           "conditions": [{"name": "breast cancer", "status": "present"},
                          {"name": "brain metastases", "status": "negated"}],
           "biomarkers": [{"name": "HER2", "status": "present"}]}


def client_for(pages):
    seen = []

    def handler(req):
        seen.append(dict(req.url.params))
        return httpx.Response(200, json={"studies": pages[len(seen) - 1]})
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_query_tiers_use_only_present_terms():
    tries = live_search.search_params(PROFILE)
    assert tries[0]["query.cond"] == "breast cancer" and tries[0]["query.term"] == "HER2"
    assert "query.term" not in tries[1]
    assert all("brain metastases" not in str(t) for t in tries)  # negated: never searched
    assert live_search.search_params({}) == []


def test_search_filters_demographics_and_builds_corpus_db():
    pages = [[study("NCT1", sex="MALE"), study("NCT2", hi="40 Years"),
              study("NCT3", crit=""), study("NCT4"), study("NCT5")]]
    client, seen = client_for(pages)
    ranked, path, info = live_search.search(PROFILE, 5, client=client)
    try:
        assert ranked == ["NCT4", "NCT5"]
        assert info["demographic_excluded"] == 2 and info["no_criteria"] == 1
        assert seen[0]["filter.overallStatus"] == live_search.OPEN_STATUSES
        conn = store.open_db(path)
        t = store.get_trial(conn, "NCT4")
        assert t["status"] == "Recruiting" and t["phase"] == "Phase 1/Phase 2"
        crit = store.get_criteria(conn, "NCT4")
        assert [c["section"] for c in crit] == ["inclusion", "inclusion", "exclusion"]
        assert store.verify_quote(conn, "NCT4", crit[1]["idx"], "HER2-positive")
        conn.close()
    finally:
        os.remove(path)


def test_falls_back_when_specific_query_is_empty():
    client, seen = client_for([[], [study("NCT9")]])
    ranked, path, info = live_search.search(PROFILE, 5, client=client)
    os.remove(path)
    assert ranked == ["NCT9"] and len(seen) == 2 and "query.term" not in seen[1]


def test_http_error_is_reported_not_raised():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    ranked, path, info = live_search.search(PROFILE, 5, client=client)
    assert ranked == [] and path is None and info["error"] == "HTTPStatusError"
