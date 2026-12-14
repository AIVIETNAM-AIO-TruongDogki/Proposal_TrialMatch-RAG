"""Ghim cac sua doi method v2 (specs/12 §4) va dam bao v1 KHONG doi.

    python tests/test_v2.py

v1 phai cho dung con so Phase 8/11 da cong bo, nen moi thay doi v2 deu nam sau
mot tham so tuong minh (n_total, relevance_level...) — test nay ghim ca hai phia.
"""

from __future__ import annotations

import sys

sys.path.insert(0, ".")

from src.generation import render
from src.reasoning.aggregate import DISQUALIFIED, rerank_by_eligibility, trial_score


def d(label, section="exclusion", idx=0):
    return {"criterion_idx": idx, "label": label, "section": section,
            "criterion_quote": "Prior chemotherapy", "patient_evidence": "", "reasoning": ""}


def test_v1_khong_doi():
    assert trial_score([], "strict") == DISQUALIFIED
    a = trial_score([d("satisfied"), d("unverifiable")], "strict")
    b = trial_score([d("satisfied"), d("unverifiable")], "strict", n_total=None)
    assert a == b > 0


def test_v2_thieu_quyet_dinh_khong_bi_loai():
    s = trial_score([], "strict", n_total=12)
    assert s != DISQUALIFIED and s > 0


def test_v2_tieu_chi_thieu_tinh_la_unverifiable():
    kept = [d("satisfied", idx=0), d("satisfied", idx=1)]
    explicit = kept + [d("unverifiable", idx=2), d("unverifiable", idx=3)]
    assert trial_score(kept, "strict", n_total=4) == trial_score(explicit, "strict")
    # thieu thong tin lam HA diem so voi khi chi dem quyet dinh con lai
    assert trial_score(kept, "strict", n_total=4) < trial_score(kept, "strict")


def test_v2_vi_pham_van_loai():
    assert trial_score([d("violated")], "strict", n_total=10) == DISQUALIFIED


def test_strict_xep_hang_theo_ty_le_satisfied():
    hi = trial_score([d("satisfied")] * 3 + [d("unverifiable")], "strict")
    lo = trial_score([d("satisfied")] * 1 + [d("unverifiable")] * 3, "strict")
    assert hi > lo


def test_rerank_dung_n_total():
    base = {"t": {"A": 2.0, "B": 1.0}}
    dec = {("t", "A"): [], ("t", "B"): [d("satisfied")]}
    v1 = rerank_by_eligibility(base, dec, "strict")
    v2 = rerank_by_eligibility(base, dec, "strict", n_total_by={("t", "A"): 5, ("t", "B"): 1})
    # v1: A (khong quyet dinh) bi loai -> diem 1000 + 0; v2: A chi bi ha diem
    assert v2["t"]["A"] > v1["t"]["A"]


def test_render_not_assessed():
    trial = {"nct_id": "NCT0", "title": "x"}
    card = render.trial_card(trial, [], 0.1, n_total=7,
                             rejections={"patient_evidence_empty": 7})
    assert card["n_not_assessed"] == 7 and card["n_criteria"] == 7
    assert card["headline"].startswith("Not assessed")
    card2 = render.trial_card(trial, [d("satisfied", idx=1)], 0.5, n_total=3)
    assert card2["n_not_assessed"] == 2
    assert card2["headline"].startswith("Potentially eligible — 1 of 3")
    # polish.py goi headline voi 3 tham so — van phai chay
    assert render.headline(3, 1, 0).startswith("Potentially eligible")


def test_metrics_tie_break_va_nguong_official():
    try:
        from src.eval import metrics
    except ImportError:
        print("    (bo qua: chua cai pytrec_eval)")
        return
    # 11 tai lieu cung diem: top-10 theo _rank() la d00..d09 (doc id tang dan).
    run = {"q": {f"d{i:02d}": 1.0 for i in range(11)}}
    qrels = {"q": {"d10": 2, "d00": 1}}           # d10 nam NGOAI top-10 theo _rank
    per = metrics.evaluate(run, qrels)
    assert per["eligible/P_10"]["q"] == 0.0, per["eligible/P_10"]
    assert per["elig/contamination_10"]["q"] == 0.1
    # official binary: chi ELIGIBLE la relevant -> d00 (EXCLUDED) khong duoc tinh
    assert per["official/P_10"]["q"] == 0.0, per["official/P_10"]
    # official nDCG van cho gain duong cho EXCLUDED
    assert per["official/ndcg_cut_10"]["q"] > 0.0


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} test pass")
