"""specs/12 §8 sensitivity for the 2023 confirmatory test: the same S5 v2 − S4 contrast
with the topic as unit (MC randomization, 37 topics) and leaving one template out at a time.
Reads runs/s5_v2.2023.txt and runs/s4_whole.2023.txt (written by s4_vs_s5.py --write-runs).
Writes results/_sensitivity.2023.json."""
import json
import random
import sys

sys.path.insert(0, "scripts")
from s4_vs_s5 import cluster_boot, perm_p, ratio_x, topk_counts, units_for  # noqa: E402
from src.eval import data, metrics, run_io  # noqa: E402

Y, M = 2023, "eligible/ndcg_cut_10"
qrels = data.load_qrels(Y)
a = run_io.read_run("runs/s4_whole.2023.txt")
b = run_io.read_run("runs/s5_v2.2023.txt")
ea, eb = metrics.evaluate(a, qrels), metrics.evaluate(b, qrels)
ca, cb = topk_counts(a, qrels), topk_counts(b, qrels)
tids = sorted(t for t in ea[M] if t in eb[M])
unit = units_for(Y, tids)


def contrast(ts, unit_of, seed=20261214):
    rng = random.Random(seed)
    d1 = lambda s: sum(eb[M][t] - ea[M][t] for t in s) / len(s)  # noqa: E731
    d2 = lambda s: ratio_x(cb, s) - ratio_x(ca, s)  # noqa: E731
    sw1 = lambda sw: sum((ea[M][t] - eb[M][t]) if t in sw else (eb[M][t] - ea[M][t]) for t in ts) / len(ts)  # noqa: E731

    def sw2(sw):
        A = {t: (cb if t in sw else ca)[t] for t in ts}
        B = {t: (ca if t in sw else cb)[t] for t in ts}
        return ratio_x(B, ts) - ratio_x(A, ts)
    p1, how = perm_p(sw1, ts, unit_of, rng)
    p2, _ = perm_p(sw2, ts, unit_of, rng)
    return {"n_topics": len(ts), "test": how,
            "d_elig_ndcg10": d1(ts), "ci_elig": cluster_boot(d1, ts, unit_of, rng), "p_elig": p1,
            "d_x_ratio": d2(ts), "ci_x": cluster_boot(d2, ts, unit_of, rng), "p_x": p2}


out = {"primary_template_unit": contrast(tids, unit),
       "per_topic_unit": contrast(tids, {t: t for t in tids}),
       "leave_one_template_out": {}}
for g in sorted(set(unit.values())):
    ts = [t for t in tids if unit[t] != g]
    out["leave_one_template_out"][g] = contrast(ts, {t: unit[t] for t in ts})
json.dump(out, open("results/_sensitivity.2023.json", "w"), indent=1)
for k in ("primary_template_unit", "per_topic_unit"):
    r = out[k]
    print(f"{k:24s} d_elig {r['d_elig_ndcg10']:+.4f} CI [{r['ci_elig'][0]:+.4f},{r['ci_elig'][1]:+.4f}] p={r['p_elig']:.4f} | "
          f"d_X {r['d_x_ratio']:+.4f} p={r['p_x']:.4f} ({r['test']})")
for g, r in out["leave_one_template_out"].items():
    print(f"  without {g:10s} d_elig {r['d_elig_ndcg10']:+.4f} p={r['p_elig']:.4f} | d_X {r['d_x_ratio']:+.4f} p={r['p_x']:.4f}")
