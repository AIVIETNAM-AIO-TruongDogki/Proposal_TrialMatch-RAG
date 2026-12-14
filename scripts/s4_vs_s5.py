"""specs/12 RQ1/RQ2 — S4 (whole-trial) vs S5 (criterion-level) on identical candidates.

    PYTHONPATH=. .venv/bin/python scripts/s4_vs_s5.py --year 2021 --base-run runs/hybrid.dev.txt
    PYTHONPATH=. .venv/bin/python scripts/s4_vs_s5.py --year 2022 --base-run runs/hybrid.test.txt

Read-only over the caches: no API call. Both systems re-rank the SAME base run
with the SAME policy — reasoned top-20 above the unreasoned tail, retrieval
order as tie-break, tail untouched — so they differ only in how a trial's
eligibility score is produced:
  S5 v1   strict rule on surviving criterion decisions (= published rung 5)
  S5 v2   strict rule, missing decisions counted as unverifiable (specs/12 §4)
  S4      the model's whole-trial `eligibility_score`; an invalid output
          (no parseable decision) scores 0.5 — "unknown", neither end
Demote variants move disqualified trials (S5: any violated; S4:
`likely_ineligible`) below the unreasoned tail.

Endpoints (fixed before looking): primary eligible nDCG@10 (S5 v2 − S4);
secondary X/(E+X)@10, ratio of sums over topics. Paired bootstrap 95% CIs
(20,000 resamples, seed 20261214) and a paired sign-flip randomization test
for the per-topic primary endpoint. Also: trial-level classification on
judged pairs, E-vs-X AUROC of the raw scores, cost, evidence pass rates.
Writes results/_s4_vs_s5.{year}.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys

from src.corpus import store
from src.eval import data, metrics, run_io
from src.reasoning import aggregate, reason, score as rscore, whole_trial
from src.extraction import gemini

SEED = 20261214
N_BOOT = 20000
N_PERM = 100000
UNKNOWN = 0.5


def s4_scores(recs: dict) -> tuple[dict, dict, int]:
    score, decision, n_invalid = {}, {}, 0
    for key, r in recs.items():
        tid, nct = key.split("|", 1)
        if r.get("valid"):
            score[(tid, nct)] = r["eligibility_score"]
            decision[(tid, nct)] = r["decision"]
        else:
            score[(tid, nct)] = UNKNOWN
            decision[(tid, nct)] = None
            n_invalid += 1
    return score, decision, n_invalid


def s4_records(year: int, model: str, s5_keys) -> tuple[dict, dict, list]:
    """S4 cache records, with every S5 pair S4 never answered (quota/5xx after
    all retries) added as an invalid output — the same neutral score as an
    unparseable answer. Returns (records, blob, missing keys)."""
    blob = json.load(open(reason.cache_path(year, model, whole_trial.MODE, False),
                          encoding="utf-8"))
    missing = [k for k in s5_keys if k not in blob["records"]]
    recs = {**{k: {"valid": False, "missing": True} for k in missing}, **blob["records"]}
    return recs, blob, missing


def rerank_scores(base: dict, sc: dict, demote: set | None = None,
                  window: int = reason.TOP_N) -> dict:
    """Same placement policy as aggregate.rerank_by_eligibility, restricted to
    the reasoned window: a cached score for a pair that is NOT in this base
    run's top-`window` is ignored (a regenerated base run can shift a few
    pairs across the boundary; they must not be promoted from rank 21+)."""
    out = {}
    for tid, docs in base.items():
        ranked = sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))
        n = len(ranked)
        new = {}
        for i, (nct, _) in enumerate(ranked):
            tie = (n - i) / (n + 1)
            key = (tid, nct)
            if i < window and key in sc:
                if demote and key in demote:
                    new[nct] = -1000.0 + tie
                else:
                    new[nct] = 1000.0 + sc[key] * 100.0 + tie
            else:
                new[nct] = tie
        out[tid] = new
    return out


def topk_counts(run: dict, qrels: dict, k: int = 10) -> dict:
    out = {}
    for tid in qrels:
        top = metrics._rank(run.get(tid, {}))[:k]
        rel = qrels[tid]
        out[tid] = (sum(1 for d in top if rel.get(d) == data.ELIGIBLE),
                    sum(1 for d in top if rel.get(d) == data.EXCLUDED),
                    sum(1 for d in top if d in rel))
    return out


def ratio_x(cnt: dict, tids: list) -> float:
    e = sum(cnt[t][0] for t in tids)
    x = sum(cnt[t][1] for t in tids)
    return x / (e + x) if e + x else 0.0


def boot_ci(stat, tids: list, rng: random.Random) -> tuple[float, float]:
    draws = sorted(stat([rng.choice(tids) for _ in tids]) for _ in range(N_BOOT))
    return draws[int(0.025 * N_BOOT)], draws[int(0.975 * N_BOOT) - 1]


def units_for(year: int, tids: list[str]) -> dict[str, str]:
    """Unit of analysis (specs/12 §8): the topic, except on 2023 where the
    5 questionnaires of one condition template form one unit."""
    if year != 2023:
        return {t: t for t in tids}
    import xml.etree.ElementTree as ET
    root = ET.parse(f"rawdata/topics{year}.xml").getroot()
    tmpl = {data.topic_id(year, t.get("number")): t.get("template") for t in root.findall("topic")}
    return {t: tmpl[t] for t in tids}


def _groups(tids: list[str], unit_of: dict[str, str]) -> list[list[str]]:
    g: dict[str, list[str]] = {}
    for t in tids:
        g.setdefault(unit_of[t], []).append(t)
    return [g[k] for k in sorted(g)]


def cluster_boot(stat, tids: list[str], unit_of: dict[str, str],
                 rng: random.Random) -> tuple[float, float]:
    groups = _groups(tids, unit_of)
    draws = sorted(stat([t for _ in groups for t in rng.choice(groups)])
                   for _ in range(N_BOOT))
    return draws[int(0.025 * N_BOOT)], draws[int(0.975 * N_BOOT) - 1]


def perm_p(stat, tids: list[str], unit_of: dict[str, str], rng: random.Random
           ) -> tuple[float, str]:
    """Paired randomization test: swap the two systems' outputs within whole
    units. `stat(swapped)` recomputes the statistic with the topics in
    `swapped` exchanged. Exact (all 2^G swaps) when G <= 16, else Monte Carlo."""
    groups = _groups(tids, unit_of)
    G = len(groups)
    obs = abs(stat(frozenset()))
    if G <= 16:
        hit = 0
        for mask in range(2 ** G):
            sw = frozenset(t for i, g in enumerate(groups) if mask >> i & 1 for t in g)
            hit += abs(stat(sw)) >= obs - 1e-12
        return hit / 2 ** G, f"exact, {G} unit"
    hit = 0
    for _ in range(N_PERM):
        sw = frozenset(t for g in groups if rng.random() < 0.5 for t in g)
        hit += abs(stat(sw)) >= obs - 1e-12
    return (hit + 1) / (N_PERM + 1), f"MC {N_PERM:,}, {G} unit"


def holm(ps: dict[str, float]) -> dict[str, float]:
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def classify(pred: dict, qrels: dict) -> dict:
    tp = fp = fn = tn = 0
    for (tid, nct), p in pred.items():
        g = qrels.get(tid, {}).get(nct)
        if g is None:
            continue
        y = g == data.ELIGIBLE
        tp += p and y; fp += p and not y; fn += (not p) and y; tn += (not p) and not y
    n = tp + fp + fn + tn
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    npr = tn / (tn + fn) if tn + fn else 0.0
    nrc = tn / (tn + fp) if tn + fp else 0.0
    f1n = 2 * npr * nrc / (npr + nrc) if npr + nrc else 0.0
    return {"n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr,
            "recall": rc, "f1_eligible": f1, "macro_f1": (f1 + f1n) / 2,
            "accuracy": (tp + tn) / n if n else 0.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--model", default=gemini.MODEL)
    ap.add_argument("--db", default="data/trials.db",
                    help="data/trials2023.db cho nam 2023")
    ap.add_argument("--max-missing", type=int, default=0,
                    help="so cap S4 thieu toi da, tinh nhu khong hop le")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=RUN",
                    help="them he thong tu file run vao Bang 1, vd 'S0 BM25=runs/bm25_prof_narr.test.txt'")
    ap.add_argument("--write-runs", default=None, metavar="SPLIT",
                    help="ghi run TREC cua S4/S5 thanh runs/{s4_whole,s5_v2,...}.SPLIT.txt")
    ap.add_argument("--s6-run", default=None,
                    help="run cua S6 (src.reasoning.demographic) de so sanh cung bang")
    args = ap.parse_args()

    qrels = data.load_qrels(args.year)
    base = run_io.read_run(args.base_run)
    s5_dec, s5_blob = rscore.load_decisions(reason.cache_path(args.year, args.model, "trial", False))
    ntot = rscore.n_total_map(s5_blob)
    # The study's pairs = this base run's reasoned window. Cached pairs outside
    # it are dropped everywhere (ranking, classification, AUROC, cost).
    window = {(t, d) for t, docs in base.items()
              for d in metrics._rank(docs)[:reason.TOP_N]}
    conn = store.open_db(args.db)
    # A trial with no parsed criteria is never reasoned by either system
    # (reason.plan_work skips it); both leave it below the reasoned trials.
    no_s5 = sorted(k for k in window - set(s5_dec) if store.get_criteria(conn, k[1]))
    if no_s5:
        print(f"!! {len(no_s5)} cap trong top-{reason.TOP_N} chua co S5 — chay "
              f"src.reasoning.reason --run {args.base_run} truoc.", file=sys.stderr)
        return 1
    s5_dec = {k: v for k, v in s5_dec.items() if k in window}
    s5_blob = {**s5_blob, "records": {k: r for k, r in s5_blob["records"].items()
                                      if tuple(k.split("|", 1)) in window}}
    s4_recs, s4_blob, missing = s4_records(args.year, args.model, s5_blob["records"])
    s4_recs = {k: r for k, r in s4_recs.items() if tuple(k.split("|", 1)) in window}
    if len(missing) > args.max_missing:
        print(f"!! S4 thieu {len(missing)} cap so voi S5 (> --max-missing "
              f"{args.max_missing}) — chay whole_trial truoc.", file=sys.stderr)
        return 1
    s4, s4_decision, n_invalid = s4_scores(s4_recs)

    s5v1 = {k: aggregate.trial_score(v, "strict") for k, v in s5_dec.items()}
    s5v2 = {k: aggregate.trial_score(v, "strict", n_total=ntot.get(k)) for k, v in s5_dec.items()}
    systems = {
        "S2 hybrid (base)": base,
        "S5 v1 (published rung 5)": rerank_scores(base, s5v1),
        "S5 v2": rerank_scores(base, s5v2),
        "S5 v2 + demote": rerank_scores(base, s5v2, {k for k, v in s5v2.items()
                                                     if v == aggregate.DISQUALIFIED}),
        "S4 whole-trial": rerank_scores(base, s4),
        "S4 + demote": rerank_scores(base, s4, {k for k, d in s4_decision.items()
                                                if d == "likely_ineligible"}),
    }
    # M4: the other aggregation rules on the same decisions (ranking view)
    for rule in ("lenient", "count"):
        sc = {k: aggregate.trial_score(v, rule, n_total=ntot.get(k)) for k, v in s5_dec.items()}
        systems[f"S5 v2 {rule} (M4)"] = rerank_scores(base, sc)
    if args.s6_run:
        systems["S6 demographic filter"] = run_io.read_run(args.s6_run)
    for spec in args.extra:
        name, path = spec.split("=", 1)
        systems[name] = run_io.read_run(path)
    if args.write_runs:
        for name, fname in (("S4 whole-trial", "s4_whole"), ("S4 + demote", "s4_whole_demote"),
                            ("S5 v2", "s5_v2"), ("S5 v2 + demote", "s5_v2_demote")):
            run_io.write_run(f"runs/{fname}.{args.write_runs}.txt", systems[name], tag=fname)

    rows, per = {}, {}
    for name, run in systems.items():
        ev = metrics.evaluate(run, qrels)
        agg = metrics.aggregate(ev)
        cnt = topk_counts(run, qrels)
        tids = sorted(cnt)
        per[name] = (ev, cnt)
        rows[name] = {"elig_ndcg10": agg["eligible/ndcg_cut_10"],
                      "elig_p10": agg["eligible/P_10"],
                      "official_ndcg10": agg["official/ndcg_cut_10"],
                      "contam10": agg["elig/contamination_10"],
                      "judged10": agg["elig/judged_10"],
                      "x_over_ex10": ratio_x(cnt, tids),
                      "recall1000": agg["elig/recall_1000"],
                      # M5 pool sensitivity: unjudged docs removed (Sakai 2007) / bpref
                      "cond_ndcg10": agg["cond/ndcg_cut_10"],
                      "bpref": agg["eligible/bpref"]}

    print(f"\nTREC CT {args.year} — {len(qrels)} topic, base {args.base_run}, "
          f"{len(s5_dec):,} cap suy luan (S4 khong hop le: {n_invalid}, "
          f"trong do thieu: {len(missing)})")
    hdr = (f"{'he thong':28s} {'eNDCG10':>8s} {'eP10':>6s} {'oNDCG10':>8s} "
           f"{'conta10':>8s} {'X/(E+X)':>8s} {'judged':>7s} {'R@1000':>7s} {'cNDCG10':>8s} {'bpref':>6s}")
    print(hdr); print("-" * len(hdr))
    for n, r in rows.items():
        print(f"{n:28s} {r['elig_ndcg10']:8.4f} {r['elig_p10']:6.3f} {r['official_ndcg10']:8.4f} "
              f"{r['contam10']:8.4f} {r['x_over_ex10']:8.4f} {r['judged10']:7.3f} "
              f"{r['recall1000']:7.4f} {r['cond_ndcg10']:8.4f} {r['bpref']:6.4f}")

    rng = random.Random(SEED)
    comparisons = {}
    m, mc = "eligible/ndcg_cut_10", "cond/ndcg_cut_10"
    for a, b in (("S4 whole-trial", "S5 v2"), ("S4 whole-trial", "S5 v1 (published rung 5)"),
                 ("S2 hybrid (base)", "S4 whole-trial"), ("S2 hybrid (base)", "S5 v2"),
                 ("S4 + demote", "S5 v2 + demote"),
                 ("S6 demographic filter", "S5 v2"), ("S6 demographic filter", "S4 whole-trial")):
        if a not in per or b not in per:
            continue
        ea, ca = per[a]
        eb, cb = per[b]
        tids = sorted(set(ea[m]) & set(eb[m]) & set(ca) & set(cb))
        unit_of = units_for(args.year, tids)

        def h1(sw, ea=ea, eb=eb, tids=tids, key=m):
            return sum((ea[key][t] - eb[key][t]) if t in sw else (eb[key][t] - ea[key][t])
                       for t in tids) / len(tids)

        def h2(sw, ca=ca, cb=cb, tids=tids):
            A = {t: (cb if t in sw else ca)[t] for t in tids}
            B = {t: (ca if t in sw else cb)[t] for t in tids}
            return ratio_x(B, tids) - ratio_x(A, tids)

        d1, d2 = h1(frozenset()), h2(frozenset())
        lo1, hi1 = cluster_boot(lambda s: sum(eb[m][t] - ea[m][t] for t in s) / len(s),
                                tids, unit_of, rng)
        lo2, hi2 = cluster_boot(lambda s: ratio_x(cb, s) - ratio_x(ca, s), tids, unit_of, rng)
        p1, how = perm_p(h1, tids, unit_of, rng)
        p2, _ = perm_p(h2, tids, unit_of, rng)
        ct_ = sorted(set(ea[mc]) & set(eb[mc]))
        dc = sum(eb[mc][t] - ea[mc][t] for t in ct_) / len(ct_)
        loc, hic = cluster_boot(lambda s: sum(eb[mc][t] - ea[mc][t] for t in s) / len(s),
                                ct_, units_for(args.year, ct_), rng)
        comparisons[f"{b} - {a}"] = {
            "test": how,
            "elig_ndcg10": {"diff": d1, "ci": [lo1, hi1], "p": p1, "n_topics": len(tids)},
            "x_over_ex10": {"diff": d2, "ci": [lo2, hi2], "p": p2, "n_topics": len(tids)},
            "cond_ndcg10": {"diff": dc, "ci": [loc, hic], "n_topics": len(ct_)}}
        print(f"\n{b}  −  {a}   [{how}]")
        print(f"  elig nDCG@10  {d1:+.4f}  CI95 [{lo1:+.4f}, {hi1:+.4f}]  p={p1:.4f}"
              f"  ({len(tids)} topic)")
        print(f"  X/(E+X)@10    {d2:+.4f}  CI95 [{lo2:+.4f}, {hi2:+.4f}]  p={p2:.4f}")
        print(f"  cond nDCG@10  {dc:+.4f}  CI95 [{loc:+.4f}, {hic:+.4f}]  (bo doc chua cham)")

    # specs/12 §8: H1 (S5 > S4 on eligible nDCG@10) and H2 (S5 < S4 on
    # X/(E+X)@10), Holm over the two. Confirmatory ONLY on 2023; on other years
    # the same numbers are labelled exploratory/retrospective.
    prim = comparisons["S5 v2 - S4 whole-trial"]
    adj = holm({"H1": prim["elig_ndcg10"]["p"], "H2": prim["x_over_ex10"]["p"]})
    hyp = {
        "status": "confirmatory" if args.year == 2023 else
                  ("retrospective" if args.year == 2022 else "exploratory (dev)"),
        "H1": {"diff": prim["elig_ndcg10"]["diff"], "p_holm": adj["H1"],
               "predicted_direction": prim["elig_ndcg10"]["diff"] > 0,
               "confirmed": prim["elig_ndcg10"]["diff"] > 0 and adj["H1"] < 0.05},
        "H2": {"diff": prim["x_over_ex10"]["diff"], "p_holm": adj["H2"],
               "predicted_direction": prim["x_over_ex10"]["diff"] < 0,
               "confirmed": prim["x_over_ex10"]["diff"] < 0 and adj["H2"] < 0.05},
    }
    print(f"\nGia thuyet ({hyp['status']}), S5 v2 vs S4, Holm:")
    for h in ("H1", "H2"):
        r = hyp[h]
        print(f"  {h}: diff {r['diff']:+.4f}  p_holm={r['p_holm']:.4f}  "
              f"dung chieu du doan={r['predicted_direction']}  XAC NHAN={r['confirmed']}")

    # trial-level classification on judged pairs
    cls = {
        "S5 v1 strict": classify({k: v > 0 for k, v in s5v1.items()}, qrels),
        "S5 v2 strict": classify({k: v > 0 for k, v in s5v2.items()}, qrels),
        "S4 decision": classify({k: d != "likely_ineligible" for k, d in s4_decision.items()},
                                qrels),
    }
    print("\nPhan loai muc trial (cap da cham; du doan 'du dieu kien' = khong bi loai)")
    for n, c in cls.items():
        print(f"  {n:14s} n={c['n']:4d} P={c['precision']:.4f} R={c['recall']:.4f} "
              f"F1(E)={c['f1_eligible']:.4f} mF1={c['macro_f1']:.4f} acc={c['accuracy']:.4f}")

    def e_vs_x(sc):
        pos = [v for (t, n), v in sc.items() if qrels.get(t, {}).get(n) == data.ELIGIBLE]
        neg = [v for (t, n), v in sc.items() if qrels.get(t, {}).get(n) == data.EXCLUDED]
        return auroc(pos, neg)
    disc = {"S5 v1": e_vs_x(s5v1), "S5 v2": e_vs_x(s5v2), "S4": e_vs_x(s4)}
    print("\nAUROC ELIGIBLE vs EXCLUDED (diem tho, cap lien quan da cham): " +
          "  ".join(f"{k}={v:.4f}" for k, v in disc.items()))

    def cost(recs):
        # S5: one call per 30 criteria (reason.MAX_CRIT_PER_CALL); S4: one per pair.
        # A pair S4 never answered cost nothing that was recorded.
        return {"calls": sum(-(-r.get("n_criteria", 0) // reason.MAX_CRIT_PER_CALL)
                             if "decisions" in r else (0 if r.get("missing") else 1)
                             for r in recs.values()),
                "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in recs.values()),
                "output_tokens": sum(r.get("output_tokens") or 0 for r in recs.values()),
                "seconds": round(sum(r.get("seconds") or 0 for r in recs.values()), 1)}
    costs = {"S5": cost(s5_blob["records"]), "S4": cost(s4_recs)}
    print("\nChi phi: " + "  |  ".join(
        f"{k}: {v['calls']:,} goi, {v['prompt_tokens']:,} tok vao, {v['output_tokens']:,} tok ra"
        for k, v in costs.items()))

    checks = [c for r in s4_recs.values() if r.get("valid") for c in r.get("evidence_check", [])]
    s4_ev = {"n_quotes": len(checks),
             "criterion_quote_ok": sum(c["criterion_quote_ok"] for c in checks) / max(len(checks), 1),
             "patient_evidence_ok": sum(c["patient_evidence_ok"] for c in checks) / max(len(checks), 1)}
    n_crit = sum(r["n_criteria"] for r in s5_blob["records"].values())
    n_kept = sum(len(r["decisions"]) for r in s5_blob["records"].values())
    s5_ev = {"n_criteria": n_crit, "kept_after_verifier": n_kept / max(n_crit, 1)}
    print(f"Bang chung: S4 {s4_ev['n_quotes']:,} trich dan, tieu chi dung "
          f"{s4_ev['criterion_quote_ok']:.1%}, benh an dung {s4_ev['patient_evidence_ok']:.1%}; "
          f"S5 giu {s5_ev['kept_after_verifier']:.1%} quyet dinh sau verifier")

    out = f"results/_s4_vs_s5.{args.year}.json"
    json.dump({"year": args.year, "base_run": args.base_run, "model": args.model,
               "s4_prompt_hash": s4_blob.get("prompt_hash"), "s5_prompt_hash": s5_blob.get("prompt_hash"),
               "seed": SEED, "n_boot": N_BOOT, "n_perm": N_PERM, "s4_invalid": n_invalid,
               "s4_missing": len(missing),
               "systems": rows, "comparisons": comparisons, "hypotheses": hyp, "classification": cls,
               "auroc_e_vs_x": disc, "cost": costs, "evidence": {"S4": s4_ev, "S5": s5_ev}},
              open(out, "w", encoding="utf-8"), indent=2)
    print(f"\nDa ghi {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
