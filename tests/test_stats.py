"""Checks for the confirmatory statistics in scripts/s4_vs_s5.py (specs/12 §8).

    PYTHONPATH=. .venv/bin/python tests/test_stats.py
"""

import random
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")

from s4_vs_s5 import holm, perm_p, ratio_x, units_for  # noqa: E402


def test_exact_perm_group_level():
    # 3 units, all diffs +1 -> only the identity and the full swap reach |obs|
    tids = ["a1", "a2", "b1", "c1"]
    unit = {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}
    d = {t: 1.0 for t in tids}
    stat = lambda sw: sum(-d[t] if t in sw else d[t] for t in tids) / len(tids)
    p, how = perm_p(stat, tids, unit, random.Random(0))
    assert how.startswith("exact, 3"), how
    assert abs(p - 2 / 8) < 1e-12, p


def test_swap_moves_whole_unit():
    # unit A contributes +3 twice; swapping A must flip both topics together
    tids = ["a1", "a2", "b1"]
    unit = {"a1": "A", "a2": "A", "b1": "B"}
    d = {"a1": 3.0, "a2": 3.0, "b1": 0.0}
    seen = set()
    def stat(sw):
        seen.add(frozenset(sw))
        return sum(-d[t] if t in sw else d[t] for t in tids)
    perm_p(stat, tids, unit, random.Random(0))
    assert frozenset({"a1"}) not in seen and frozenset({"a1", "a2"}) in seen


def test_holm():
    adj = holm({"H1": 0.01, "H2": 0.04})
    assert abs(adj["H1"] - 0.02) < 1e-12 and abs(adj["H2"] - 0.04) < 1e-12
    adj = holm({"H1": 0.03, "H2": 0.02})
    assert abs(adj["H2"] - 0.04) < 1e-12 and abs(adj["H1"] - 0.04) < 1e-12


def test_ratio_of_sums():
    cnt = {"t1": (1, 3, 9), "t2": (3, 1, 9)}
    assert ratio_x(cnt, ["t1", "t2"]) == 0.5
    assert ratio_x(cnt, ["t1"]) == 0.75


def test_units_2023_templates():
    u = units_for(2023, ["2023_1", "2023_5", "2023_6", "2023_21"])
    assert u["2023_1"] == u["2023_5"] == "glaucoma"
    assert u["2023_21"] == "COVID-19" and u["2023_6"] != "glaucoma"
    assert units_for(2022, ["2022_1"]) == {"2022_1": "2022_1"}


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok ", name); n += 1
    print(f"{n} test pass")
