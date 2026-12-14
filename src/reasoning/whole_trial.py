"""Baseline S4 (specs/12) — ONE whole-trial eligibility judgement per (patient, trial).

    python -m src.reasoning.whole_trial --year 2021 --estimate
    python -m src.reasoning.whole_trial --year 2021 --workers 4

The controlled counterpart of rung 5 (S5, `reason.py`). Held fixed between the
two, so that the only difference is criterion-level decomposition:
  * the same model (`gemini.MODEL`) and decoding settings (`gemini.chat_json`);
  * the same patient text (`data.load_topics`) and the same criteria list
    (`store.get_criteria`, same "[idx] (section) text" lines);
  * the same (topic, trial) pairs — read from the S5 cache, i.e. the same
    hybrid top-20, so no candidate drifts in between;
  * the same rules on missing information, negation and qualifiers
    (prompts/whole_trial_system.txt mirrors eligibility_system.txt).
What differs: one call returns ONE score in [0, 1] + a decision + up to 5
decisive criteria with verbatim quotes, instead of one label per criterion.

Quotes are checked with the SAME verifier as S5 (`store.verify_quote` and
`verify.grounded_in`) but never used to change the score — S4's score does
not depend on them. The pass rate is recorded for the evidence audit (RQ3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import prompts
from src.corpus import store
from src.eval import data
from src.extraction import gemini
from src.reasoning import reason, verify

MODE = "whole"
DECISIONS = ("likely_eligible", "likely_ineligible", "insufficient_information")

SYSTEM = prompts.load("whole_trial_system")

SCHEMA = {
    "type": "object",
    "properties": {
        "eligibility_score": {"type": "number", "minimum": 0, "maximum": 1},
        "decision": {"type": "string", "enum": list(DECISIONS)},
        "decisive_criteria": {
            "type": "array", "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "criterion_idx": {"type": "integer"},
                    "criterion_quote": {"type": "string"},
                    "patient_evidence": {"type": "string"},
                    "effect": {"type": "string", "enum": ["supports", "excludes"]},
                },
                "required": ["criterion_idx", "criterion_quote", "patient_evidence", "effect"],
                "additionalProperties": False,
            },
        },
        "rationale": {"type": "string", "maxLength": 400},
    },
    "required": ["eligibility_score", "decision", "decisive_criteria", "rationale"],
    "additionalProperties": False,
}


def user_prompt(narrative: str, nct_id: str, criteria: list[dict]) -> str:
    tpl = prompts.load("eligibility_batch_item")       # identical criterion lines to S5
    body = "\n".join(tpl.format(idx=c["idx"], section=c["section"], text=c["text"])
                     for c in criteria)
    return prompts.load("whole_trial_user").format(
        narrative=narrative, nct_id=nct_id, n=len(criteria), criteria=body)


def prompt_hash() -> str:
    blob = (SYSTEM + prompts.load("whole_trial_user") + prompts.load("eligibility_batch_item")
            + json.dumps(SCHEMA, sort_keys=True))
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def check_evidence(conn, nct: str, crit: list[dict], items: list[dict],
                   narrative: str) -> list[dict]:
    """Per decisive criterion: does each quote exist in its source?"""
    valid = {c["idx"] for c in crit}
    out = []
    for it in items or []:
        i = it.get("criterion_idx")
        ok_idx = isinstance(i, int) and i in valid
        out.append({
            "criterion_idx": i,
            "idx_valid": ok_idx,
            "criterion_quote_ok": bool(ok_idx and store.verify_quote(
                conn, nct, i, it.get("criterion_quote") or "")),
            "patient_evidence_ok": verify.grounded_in(it.get("patient_evidence") or "",
                                                      narrative),
        })
    return out


def judge(conn, model: str, nct: str, crit: list[dict], narrative: str) -> dict:
    out, meta = gemini.chat_json(model, SYSTEM, user_prompt(narrative, nct, crit), SCHEMA)
    rec = {"n_criteria": len(crit), "seconds": meta["seconds"],
           "prompt_tokens": meta["prompt_tokens"], "output_tokens": meta["output_tokens"]}
    if not isinstance(out, dict) or out.get("decision") not in DECISIONS:
        rec.update({"valid": False, "raw": (meta.get("raw") or "")[:2000]})
        return rec
    try:
        score = min(max(float(out.get("eligibility_score")), 0.0), 1.0)
    except (TypeError, ValueError):
        rec.update({"valid": False, "raw": (meta.get("raw") or "")[:2000]})
        return rec
    items = out.get("decisive_criteria") or []
    rec.update({"valid": True, "eligibility_score": score, "decision": out["decision"],
                "decisive_criteria": items,
                "rationale": (out.get("rationale") or "")[:400],
                "evidence_check": check_evidence(conn, nct, crit, items, narrative)})
    return rec


def pairs_from_s5(year: int, model: str) -> list[tuple[str, str]]:
    blob = json.load(open(reason.cache_path(year, model, "trial", False), encoding="utf-8"))
    return [tuple(k.split("|", 1)) for k in blob["records"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=data.DEV_YEAR, choices=[2021, 2022, 2023])
    ap.add_argument("--model", default=gemini.MODEL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="chi N cap dau — smoke test")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--db", default="data/trials.db")
    args = ap.parse_args()

    pairs = pairs_from_s5(args.year, args.model)
    if args.limit:
        pairs = pairs[:args.limit]
    path = reason.cache_path(args.year, args.model, MODE, False)
    ph = prompt_hash()
    recs = reason.load_cache(path, ph)
    todo = [p for p in pairs if f"{p[0]}|{p[1]}" not in recs
            or not recs[f"{p[0]}|{p[1]}"].get("valid")]
    print(f"S4 whole-trial {args.year}: {len(pairs):,} cap (= cap cua S5), "
          f"{len(pairs) - len(todo):,} da co cache, {len(todo):,} can goi "
          f"({len(todo):,} lan goi API, model {args.model}, prompt {ph})")
    if args.estimate or not todo:
        return 0
    if not gemini.KEYS:
        print("Khong co GEMINI_API_KEY_* trong .env.", file=sys.stderr)
        return 1

    topics = data.load_topics(args.year)
    conn = store.ThreadLocalDB(args.db)     # one sqlite connection per worker thread
    lock = threading.Lock()
    fails_in_row = 0
    done = 0
    t0 = time.time()

    def work(p):
        tid, nct = p
        return p, judge(conn, args.model, nct, store.get_criteria(conn, nct), topics[tid])

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, p) for p in todo]
        for f in as_completed(futs):
            try:
                (tid, nct), rec = f.result()
            except Exception as e:  # noqa: BLE001 — never let one pair abort the run unsaved
                fails_in_row += 1
                print(f"  LOI: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                if fails_in_row >= reason.MAX_CONSECUTIVE_FAILS:
                    print("!! nhieu loi lien tiep — kha nang het han ngach; dung lai, "
                          "phan da xong nam trong cache.", file=sys.stderr)
                    for g in futs:
                        g.cancel()
                    break
                continue
            fails_in_row = 0
            with lock:
                recs[f"{tid}|{nct}"] = rec
                done += 1
                if done % 25 == 0:
                    reason.save_cache(path, ph, args.model, MODE, recs)
                    print(f"  {done}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    reason.save_cache(path, ph, args.model, MODE, recs)
    n_valid = sum(1 for r in recs.values() if r.get("valid"))
    print(f"Da ghi {path}: {len(recs):,} ban ghi, {n_valid:,} hop le, "
          f"{time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
