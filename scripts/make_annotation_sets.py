"""specs/12 §6 + §7 — build the two human-annotation sets for TREC 2022.

    PYTHONPATH=. .venv/bin/python scripts/make_annotation_sets.py

Writes, under annotation/:
  judgments_2022.json         §6 supplementary judgments: every UNJUDGED pair in
                              the top 10 of S1 dense, S2 hybrid, S4 and S5 v2,
                              plus 90 judged controls (30 per NIST label), shuffled.
  evidence_audit_2022.json    §7 evidence audit: 100 (patient, trial) pairs shared
                              by S4 and S5, stratified by NIST label and by S4/S5
                              disagreement; the two outputs appear as "A"/"B" in
                              random order per pair.
  _key_judgments_2022.json    which systems surfaced each pair, NIST label of the
  _key_evidence_2022.json     controls, and which output is S4/S5. DO NOT open
                              these while annotating — they unblind the task.

Open annotation/index.html in a browser to annotate (works offline).
"""

from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from src.corpus import store
from src.eval import data, metrics, run_io
from src.extraction import gemini
from src.reasoning import aggregate, reason, score as rscore
from s4_vs_s5 import rerank_scores, s4_records, s4_scores

SEED = 20261214
YEAR = 2022
OUT = "annotation"
SPLIT = {2021: "dev", 2022: "test"}
RUNS = {"S1": "runs/dense.test.txt", "S2": "runs/hybrid.test.txt"}


def runs_for(year: int) -> dict[str, str]:
    return {"S1": f"runs/dense.{SPLIT[year]}.txt", "S2": f"runs/hybrid.{SPLIT[year]}.txt"}
N_CONTROLS_PER_LABEL = 30
N_AUDIT = 100


def trial_view(conn, nct: str) -> dict:
    t = store.get_trial(conn, nct) or {}
    return {"nct_id": nct, "title": t.get("title") or "",
            "conditions": t.get("conditions") or [],
            "summary": (t.get("summary") or "")[:1500],
            "criteria": [{"idx": c["idx"], "section": c["section"], "text": c["text"]}
                         for c in store.get_criteria(conn, nct)]}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=YEAR, choices=sorted(SPLIT),
                    help="2022 = the study; 2021 only to dry-run the tooling")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    return build(a.year, a.out)


def build(YEAR: int, OUT: str) -> int:
    RUNS = runs_for(YEAR)
    rng = random.Random(SEED)
    os.makedirs(OUT, exist_ok=True)
    conn = store.open_db("data/trials.db")
    topics = data.load_topics(YEAR)
    qrels = data.load_qrels(YEAR)
    model = gemini.MODEL

    base = run_io.read_run(RUNS["S2"])
    s5_dec, s5_blob = rscore.load_decisions(reason.cache_path(YEAR, model, "trial", False))
    ntot = rscore.n_total_map(s5_blob)
    s5v2 = {k: aggregate.trial_score(v, "strict", n_total=ntot.get(k)) for k, v in s5_dec.items()}
    s4_recs, _, missing = s4_records(YEAR, model, s5_blob["records"])
    if missing:
        print(f"!! S4 thieu {len(missing)} cap — tinh nhu khong hop le", file=sys.stderr)
    s4, s4_decision, _ = s4_scores(s4_recs)
    runs = {"S1": run_io.read_run(RUNS["S1"]), "S2": base,
            "S4": rerank_scores(base, s4), "S5": rerank_scores(base, s5v2)}

    # ---------------------------------------------------------------- §6
    surfaced: dict[tuple, set] = {}
    for name, run in runs.items():
        for tid in qrels:
            for nct in metrics._rank(run.get(tid, {}))[:10]:
                surfaced.setdefault((tid, nct), set()).add(name)
    unjudged = sorted(k for k in surfaced if k[1] not in qrels.get(k[0], {}))
    judged = sorted(k for k in surfaced if k[1] in qrels.get(k[0], {}))
    controls = []
    for lab in (data.ELIGIBLE, data.EXCLUDED, data.NOT_RELEVANT):
        pool = [k for k in judged if qrels[k[0]][k[1]] == lab]
        controls += rng.sample(pool, min(N_CONTROLS_PER_LABEL, len(pool)))
    items = [(k, "pool") for k in unjudged] + [(k, "control") for k in controls]
    rng.shuffle(items)
    j_items, j_key = [], []
    for i, ((tid, nct), kind) in enumerate(items, 1):
        iid = f"J{i:04d}"
        j_items.append({"id": iid, "topic_id": tid, "patient": topics[tid],
                        "trial": trial_view(conn, nct)})
        j_key.append({"id": iid, "topic_id": tid, "nct_id": nct, "kind": kind,
                      "systems": sorted(surfaced[(tid, nct)]),
                      "nist": qrels.get(tid, {}).get(nct)})
    json.dump({"task": "judgments", "year": YEAR, "labels": ["E", "X", "N"],
               "items": j_items}, open(f"{OUT}/judgments_{YEAR}.json", "w"), indent=1)
    json.dump(j_key, open(f"{OUT}/_key_judgments_{YEAR}.json", "w"), indent=1)
    print(f"§6: {len(unjudged)} cap chua cham + {len(controls)} doi chung = {len(items)} muc")

    # ---------------------------------------------------------------- §7
    s4_valid = {tuple(key.split("|", 1)) for key, r in s4_recs.items() if r.get("valid")}
    window = {(t, d) for t, docs in base.items() for d in metrics._rank(docs)[:reason.TOP_N]}
    shared = sorted(set(s5_dec) & s4_valid & window)
    def stratum(k):
        g = qrels.get(k[0], {}).get(k[1])
        lab = {data.ELIGIBLE: "E", data.EXCLUDED: "X"}.get(g, "other")
        s5_out = s5v2[k] == aggregate.DISQUALIFIED
        s4_out = s4_decision.get(k) == "likely_ineligible"
        return lab, "disagree" if s5_out != s4_out else "agree"
    by = {}
    for k in shared:
        by.setdefault(stratum(k), []).append(k)
    strata = sorted(by)
    pick, per = [], max(1, N_AUDIT // len(strata))
    for s in strata:
        pick += rng.sample(by[s], min(per, len(by[s])))
    rest = [k for k in shared if k not in set(pick)]
    pick += rng.sample(rest, max(0, N_AUDIT - len(pick)))
    rng.shuffle(pick)

    def s5_output(k):
        return {"kind": "per-criterion",
                "verdict": "ineligible" if s5v2[k] == aggregate.DISQUALIFIED else "not ruled out",
                "items": [{"criterion_idx": d["criterion_idx"], "label": d["label"],
                           "criterion_quote": d["criterion_quote"],
                           "patient_evidence": d["patient_evidence"],
                           "reasoning": d.get("reasoning", "")}
                          for d in s5_dec[k] if d["label"] != "unverifiable"],
                "n_unverifiable": sum(1 for d in s5_dec[k] if d["label"] == "unverifiable")}

    def s4_output(k):
        r = s4_recs[f"{k[0]}|{k[1]}"]
        return {"kind": "whole-trial",
                "verdict": {"likely_ineligible": "ineligible"}.get(r["decision"], "not ruled out"),
                "items": [{"criterion_idx": c.get("criterion_idx"),
                           "label": "violated" if c.get("effect") == "excludes" else "satisfied",
                           "criterion_quote": c.get("criterion_quote", ""),
                           "patient_evidence": c.get("patient_evidence", ""),
                           "reasoning": ""} for c in r.get("decisive_criteria", [])],
                "rationale": r.get("rationale", "")}

    a_items, a_key = [], []
    for i, k in enumerate(pick, 1):
        flip = rng.random() < 0.5
        outs = {"A": s4_output(k), "B": s5_output(k)} if flip else {"A": s5_output(k), "B": s4_output(k)}
        iid = f"E{i:03d}"
        a_items.append({"id": iid, "topic_id": k[0], "patient": topics[k[0]],
                        "trial": trial_view(conn, k[1]), "outputs": outs})
        a_key.append({"id": iid, "topic_id": k[0], "nct_id": k[1],
                      "A": "S4" if flip else "S5", "B": "S5" if flip else "S4",
                      "stratum": list(stratum(k)), "nist": qrels.get(k[0], {}).get(k[1])})
    json.dump({"task": "evidence", "year": YEAR, "items": a_items},
              open(f"{OUT}/evidence_audit_{YEAR}.json", "w"), indent=1)
    json.dump(a_key, open(f"{OUT}/_key_evidence_{YEAR}.json", "w"), indent=1)
    print(f"§7: {len(a_items)} cap, {len(strata)} tang: " +
          ", ".join(f"{s}={len(by[s])}" for s in strata))
    return 0


if __name__ == "__main__":
    sys.exit(main())
