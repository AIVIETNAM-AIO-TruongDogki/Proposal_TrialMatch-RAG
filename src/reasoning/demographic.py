"""S6 — structured demographic filter, the no-LLM eligibility baseline (specs/12 §5).

    PYTHONPATH=. .venv/bin/python -m src.reasoning.demographic --year 2021 \
        --base-run runs/hybrid.dev.txt --out runs/demo_filter.dev.txt

The cheapest thing a criterion-level LLM must beat: age and sex are the two
eligibility facts every registry record states in structured fields. Patient
age/sex come from the SAME Gemini profiles the BM25 query uses (no new call).

Rule, per (patient, trial) in the reasoned window (top-20, like S4/S5):
  fail  = patient age known and outside [min_age, max_age] of the trial, or
          patient sex known and the trial is restricted to the other sex
  pass  = everything else — a NULL bound or unknown patient value is not a
          violation (invariant 3: missing stays missing)
Failing trials are demoted below the unreasoned tail; order is otherwise
unchanged. A decisive rule, not a score: it can only remove, never promote.
"""

from __future__ import annotations

import argparse
import json
import sys

from src.corpus import store
from src.eval import data, run_io
from src.extraction import extract, gemini

WINDOW = 20
UNIT_TO_YEARS = {"years": 1.0, "year": 1.0, "months": 1 / 12, "month": 1 / 12,
                 "weeks": 1 / 52.18, "week": 1 / 52.18, "days": 1 / 365.25, "day": 1 / 365.25}


def patient_demo(profile: dict) -> tuple[float | None, str | None]:
    age = (profile or {}).get("age") or {}
    years = None
    if isinstance(age.get("value"), (int, float)):
        years = age["value"] * UNIT_TO_YEARS.get((age.get("unit") or "years").lower(), 1.0)
    sex = ((profile or {}).get("sex") or {}).get("value")
    sex = sex.lower() if isinstance(sex, str) and sex.lower() in ("male", "female") else None
    return years, sex


def violates(trial: dict, years: float | None, sex: str | None) -> list[str]:
    why = []
    if years is not None:
        lo, hi = trial.get("min_age_years"), trial.get("max_age_years")
        if lo is not None and years < lo:
            why.append(f"age {years:.1f} < min {lo:g}")
        if hi is not None and years > hi:
            why.append(f"age {years:.1f} > max {hi:g}")
    g = (trial.get("gender") or "").lower()
    if sex and g in ("male", "female") and g != sex:
        why.append(f"sex {sex} but trial {g}-only")
    return why


def demo_filter(base: dict, profiles: dict, conn, window: int = WINDOW) -> tuple[dict, dict]:
    out, fails = {}, {}
    for tid, docs in base.items():
        years, sex = patient_demo(profiles.get(tid))
        ranked = sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))
        n = len(ranked)
        new = {}
        for i, (nct, _) in enumerate(ranked):
            tie = (n - i) / (n + 1)
            if i < window:
                why = violates(store.get_trial(conn, nct) or {}, years, sex)
                if why:
                    fails[(tid, nct)] = why
                    new[nct] = -1000.0 + tie
                    continue
            new[nct] = tie
        out[tid] = new
    return out, fails


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=data.DEV_YEAR, choices=[2021, 2022, 2023])
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--db", default="data/trials.db")
    ap.add_argument("--model", default=gemini.MODEL, help="model cua profile")
    args = ap.parse_args()

    path = f"{extract.PROFILE_DIR}/{args.year}.{args.model}.json"
    blob = json.load(open(path, encoding="utf-8"))
    profiles = {k: (v or {}).get("profile") for k, v in blob.get("records", blob).items()}
    conn = store.open_db(args.db)
    base = run_io.read_run(args.base_run)
    run, fails = demo_filter(base, profiles, conn)
    run_io.write_run(args.out, run, tag="demo_filter")

    qrels = data.load_qrels(args.year)
    lab = {}
    for (tid, nct) in fails:
        g = qrels.get(tid, {}).get(nct, "unjudged")
        lab[g] = lab.get(g, 0) + 1
    known = sum(1 for p in profiles.values() if patient_demo(p) != (None, None))
    print(f"S6 demographic: {len(fails)} cap bi loai trong top-{WINDOW} "
          f"({known}/{len(profiles)} benh an co tuoi/gioi). NIST cua cap bi loai: {lab}")
    from src.eval import metrics  # pytrec_eval: not installed on the lite demo host
    agg = metrics.aggregate(metrics.evaluate(run, qrels))
    for k in ("eligible/ndcg_cut_10", "elig/contamination_10", "elig/judged_10"):
        print(f"  {k} = {agg[k]:.4f}")
    print(f"Da ghi {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
