"""Lightweight retrieval for the free-tier deployment: search ClinicalTrials.gov live.

The research pipeline retrieves from the frozen TREC snapshot (BM25 + dense +
RRF, ~5 GB of indexes and ~6 GB of RAM). A 512 MB free host cannot hold that,
so `DEMO_RETRIEVAL=ctgov` swaps ONLY the retrieval step for the registry's own
search API, restricted to trials open to patients today. Everything after
retrieval is unchanged: criteria are segmented by the same parser
(`src.corpus.parse`), stored in the same schema, so criterion reasoning and the
verbatim-quote verifier run exactly as in the paper.

This is NOT the evaluated system (see specs/12): the UI says so whenever this
mode is on.

Privacy: only the extracted condition names (and, as a fallback, profile
terms) are sent to ClinicalTrials.gov, never the narrative itself.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile

import httpx

from src.api.ctgov import API_URL, OPEN_STATUSES as _OPEN, TIMEOUT_S
from src.corpus import parse
from src.corpus.build_db import write_batch
from src.reasoning.demographic import patient_demo, violates

SCHEMA = os.path.join(os.path.dirname(parse.__file__), "schema.sql")
OPEN_STATUSES = ",".join(sorted(_OPEN))
PAGE_SIZE = 50          # one request; relevance-ranked by the registry
MAX_COND_TERMS = 3
FIELDS = ",".join((
    "NCTId", "BriefTitle", "BriefSummary", "OverallStatus", "LastUpdatePostDate",
    "Phase", "StudyType", "Condition", "Keyword", "InterventionName",
    "InterventionType", "EligibilityCriteria", "Sex", "MinimumAge", "MaximumAge",
    "HealthyVolunteers",
))


def _present(profile: dict, field: str) -> list[str]:
    return [e["name"] for e in profile.get(field) or []
            if e.get("status") == "present" and e.get("name")]


def search_params(profile: dict) -> list[dict]:
    """Queries to try in order, most specific first."""
    conds = _present(profile, "conditions")[:MAX_COND_TERMS]
    markers = _present(profile, "biomarkers")[:3]
    extra = (markers + _present(profile, "comorbidities"))[:3]
    base = {"filter.overallStatus": OPEN_STATUSES, "pageSize": PAGE_SIZE,
            "fields": FIELDS, "format": "json"}
    tries = []
    if conds and markers:
        # condition AND any biomarker: "HER2-positive breast cancer", not every breast trial
        tries.append({**base, "query.cond": " OR ".join(conds),
                      "query.term": " OR ".join(markers)})
    if conds:
        tries.append({**base, "query.cond": " OR ".join(conds)})
    terms = conds + extra
    if terms:
        tries.append({**base, "query.term": " OR ".join(terms)})
    return tries


def _title_case(v: str | None) -> str | None:
    return v.replace("_", " ").capitalize() if v else v


def to_trial(study: dict) -> tuple[parse.Trial, str | None]:
    p = study.get("protocolSection", {})
    ident, desc = p.get("identificationModule", {}), p.get("descriptionModule", {})
    status, design = p.get("statusModule", {}), p.get("designModule", {})
    conds, arms = p.get("conditionsModule", {}), p.get("armsInterventionsModule", {})
    elig = p.get("eligibilityModule", {})

    blob = parse.normalize_textblock(elig.get("eligibilityCriteria"))
    crits, method = parse.segment_criteria(blob)
    lo, lo_raw = parse.parse_age(elig.get("minimumAge"))
    hi, hi_raw = parse.parse_age(elig.get("maximumAge"))
    phases = [ph.replace("PHASE", "Phase ").replace("EARLY_Phase 1", "Early Phase 1")
              for ph in design.get("phases") or [] if ph != "NA"]
    hv = elig.get("healthyVolunteers")
    t = parse.Trial(
        nct_id=ident.get("nctId"),
        title=ident.get("briefTitle"),
        summary=desc.get("briefSummary"),
        gender=_title_case(elig.get("sex")),
        min_age_years=lo, max_age_years=hi, min_age_raw=lo_raw, max_age_raw=hi_raw,
        healthy_volunteers=None if hv is None else ("Yes" if hv else "No"),
        phase="/".join(phases) or None,
        status=_title_case(status.get("overallStatus")),
        study_type=_title_case(design.get("studyType")),
        criteria_raw=blob, parse_method=method,
        conditions=list(conds.get("conditions") or []),
        keywords=list(conds.get("keywords") or []),
        interventions=[(i.get("name"), i.get("type")) for i in arms.get("interventions") or []
                       if i.get("name")],
        criteria=crits,
    )
    updated = (status.get("lastUpdatePostDateStruct") or {}).get("date")
    return t, updated


def fetch(params: dict, client: httpx.Client) -> list[dict]:
    r = client.get(API_URL, params=params)
    r.raise_for_status()
    return r.json().get("studies", [])


def search(profile: dict, want: int, client: httpx.Client | None = None
           ) -> tuple[list[str], str | None, dict]:
    """Return (ranked nct_ids, path of a per-request SQLite db, info).

    The db holds only the returned trials, in the corpus schema, so
    `store.get_trial`, `store.get_criteria` and `store.verify_quote` work on it
    unchanged. The caller deletes the file.
    """
    tries = search_params(profile or {})
    info = {"source": "ctgov_search", "found": 0, "checked": 0,
            "demographic_excluded": 0, "no_criteria": 0, "query": None}
    if not tries:
        info["error"] = "no condition extracted from the narrative"
        return [], None, info
    years, sex = patient_demo(profile)
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT_S)
    try:
        studies, used = [], None
        for params in tries:
            studies = fetch(params, client)
            if studies:
                used = params
                break
    except httpx.HTTPError as e:
        info["error"] = type(e).__name__
        return [], None, info
    finally:
        if own:
            client.close()

    info["found"] = len(studies)
    if used:
        info["query"] = " AND ".join(f"({used[k]})" for k in ("query.cond", "query.term")
                                     if k in used)
    keep: list[parse.Trial] = []
    updated: dict[str, str | None] = {}
    for s in studies:
        t, upd = to_trial(s)
        info["checked"] += 1
        if not t.nct_id:
            continue
        if not t.criteria:
            info["no_criteria"] += 1
            continue
        if violates({"min_age_years": t.min_age_years, "max_age_years": t.max_age_years,
                     "gender": t.gender}, years, sex):
            info["demographic_excluded"] += 1
            continue
        keep.append(t)
        updated[t.nct_id] = upd
        if len(keep) == want:
            break

    fd, path = tempfile.mkstemp(prefix="trialmatch-", suffix=".db")
    os.close(fd)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(open(SCHEMA, encoding="utf-8").read())
        write_batch(conn, keep)
        conn.commit()
    finally:
        conn.close()
    info["last_update"] = updated
    return [t.nct_id for t in keep], path, info
