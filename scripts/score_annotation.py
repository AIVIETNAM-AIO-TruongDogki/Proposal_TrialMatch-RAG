"""Score the human audit (specs/12 §6, §7) once labels are exported.

    PYTHONPATH=. .venv/bin/python scripts/score_annotation.py \
        --judgments annotation/labels/labels_judgments_2022_<id>.json \
        [--evidence annotation/labels/labels_evidence_2022_<id>.json]

§6: validity on the 90 NIST controls (raw agreement, Cohen's kappa, class-wise
F1, confusion matrix), uncertain rate, then S1/S2/S4/S5 re-scored with NIST
qrels + supplementary judgments, with sensitivity bounds (uncertain -> E vs
uncertain -> X). NIST qrels stay primary; supplementary numbers are reported
separately. §7: per-system rates of each audit check (unblinded via the key).
Writes results/_annotation.2022.json.
"""

from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from src.eval import data, metrics, run_io

NIST = {2: "E", 1: "X", 0: "N"}
TO_REL = {"E": data.ELIGIBLE, "X": data.EXCLUDED, "N": data.NOT_RELEVANT}
LABELS = ("E", "X", "N")


def kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n)
             for c in LABELS)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def classwise_f1(pairs):
    out = {}
    for c in LABELS:
        tp = sum(a == c and b == c for a, b in pairs)
        fp = sum(a == c and b != c for a, b in pairs)
        fn = sum(a != c and b == c for a, b in pairs)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        out[c] = 2 * p * r / (p + r) if p + r else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgments", required=True)
    ap.add_argument("--evidence", default=None)
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--dir", default="annotation")
    args = ap.parse_args()
    y = args.year

    key = {k["id"]: k for k in json.load(open(f"{args.dir}/_key_judgments_{y}.json"))}
    lab = json.load(open(args.judgments))["labels"]
    done = {i: l for i, l in lab.items() if l.get("label") in LABELS}
    print(f"§6: {len(done)}/{len(key)} muc da gan nhan")

    ctrl = [(done[i]["label"], NIST[key[i]["nist"]]) for i in done if key[i]["kind"] == "control"]
    conf = {a: {b: sum(1 for x, z in ctrl if x == a and z == b) for b in LABELS} for a in LABELS}
    validity = {"n_controls": len(ctrl),
                "raw_agreement": sum(a == b for a, b in ctrl) / max(len(ctrl), 1),
                "kappa_vs_nist": kappa(ctrl) if ctrl else None,
                "f1_by_class": classwise_f1(ctrl) if ctrl else None,
                "confusion_annotator_by_nist": conf}
    unc = sum(1 for l in done.values() if l.get("uncertain")) / max(len(done), 1)
    print(f"  doi chung: n={len(ctrl)}  dong y={validity['raw_agreement']:.3f}  "
          f"kappa={validity['kappa_vs_nist'] or 0:.3f}  uncertain={unc:.1%}")
    print("  confusion (hang = nguoi gan, cot = NIST):")
    for a in LABELS:
        print("   ", a, " ".join(f"{conf[a][b]:4d}" for b in LABELS))

    qrels = data.load_qrels(y)
    pool = [key[i] for i in done if key[i]["kind"] == "pool"]

    def merged(uncertain_as: str | None):
        q = {t: dict(d) for t, d in qrels.items()}
        for k in pool:
            l = done[k["id"]]
            lbl = uncertain_as if (uncertain_as and l.get("uncertain")) else l["label"]
            q.setdefault(k["topic_id"], {})[k["nct_id"]] = TO_REL[lbl]
        return q

    # The four systems are rebuilt exactly as make_annotation_sets.py built them.
    from s4_vs_s5 import rerank_scores, s4_records, s4_scores, topk_counts, ratio_x
    from make_annotation_sets import runs_for
    RUNS = runs_for(y)
    from src.extraction import gemini
    from src.reasoning import aggregate, reason, score as rscore
    base = run_io.read_run(RUNS["S2"])
    s5_dec, s5_blob = rscore.load_decisions(reason.cache_path(y, gemini.MODEL, "trial", False))
    ntot = rscore.n_total_map(s5_blob)
    s5v2 = {k: aggregate.trial_score(v, "strict", n_total=ntot.get(k)) for k, v in s5_dec.items()}
    s4, _, _ = s4_scores(s4_records(y, gemini.MODEL, s5_blob["records"])[0])
    systems = {"S1": run_io.read_run(RUNS["S1"]), "S2": base,
               "S4": rerank_scores(base, s4), "S5": rerank_scores(base, s5v2)}

    table = {}
    for qname, q in (("NIST", qrels), ("NIST+supp", merged(None)),
                     ("NIST+supp (unc->E)", merged("E")), ("NIST+supp (unc->X)", merged("X"))):
        row = {}
        for s, run in systems.items():
            agg = metrics.aggregate(metrics.evaluate(run, q))
            cnt = topk_counts(run, q)
            row[s] = {"elig_ndcg10": agg["eligible/ndcg_cut_10"],
                      "x_over_ex10": ratio_x(cnt, sorted(cnt)),
                      "judged10": agg["elig/judged_10"]}
        table[qname] = row
        print(f"\n  {qname}")
        for s, r in row.items():
            print(f"    {s}: eNDCG10={r['elig_ndcg10']:.4f}  X/(E+X)={r['x_over_ex10']:.4f}  "
                  f"judged={r['judged10']:.3f}")

    audit = None
    if args.evidence:
        ek = {k["id"]: k for k in json.load(open(f"{args.dir}/_key_evidence_{y}.json"))}
        el = json.load(open(args.evidence))["labels"]
        checks = ("quote_exists", "quote_relevant", "quote_sufficient",
                  "unstated_inference", "decisive_missed")
        audit = {}
        for sysname in ("S4", "S5"):
            vals = {c: [] for c in checks}
            for i, l in el.items():
                slot = "A" if ek[i]["A"] == sysname else "B"
                for c in checks:
                    v = (l.get(slot) or {}).get(c)
                    if v in ("yes", "no"):
                        vals[c].append(v == "yes")
            audit[sysname] = {c: (sum(v) / len(v) if v else None, len(v)) for c, v in vals.items()}
        print("\n§7 kiem toan bang chung (ty le 'yes', n):")
        for c in checks:
            print(f"  {c:20s} S4={audit['S4'][c][0] or 0:.3f} (n={audit['S4'][c][1]})  "
                  f"S5={audit['S5'][c][0] or 0:.3f} (n={audit['S5'][c][1]})")

    if args.dir != "annotation":
        print("(dry-run: khong ghi results/)"); return 0
    json.dump({"year": y, "validity": validity, "uncertain_rate": unc,
               "n_pool_labelled": len(pool), "rescored": table, "evidence_audit": audit},
              open(f"results/_annotation.{y}.json", "w"), indent=2)
    print(f"\nDa ghi results/_annotation.{y}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
