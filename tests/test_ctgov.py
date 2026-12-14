"""Ghim hanh vi loc trang thai tuyen cua demo (src/api/ctgov.py) — khong goi mang.

    python tests/test_ctgov.py

Loi nguy hiem nhat o day la loi im lang: demo dua nguoi dung toi mot trial da
dong, hoac lam mat thu tu xep hang cua retrieval. Ca hai deu tra ve mot danh
sach trong hop ly, nen phai ghim bang test.
"""

from __future__ import annotations

import sys

sys.path.insert(0, ".")

from src.api.ctgov import CHUNK, parse_studies, select_open


def study(nct, status, date="2026-01-01"):
    return {"protocolSection": {"identificationModule": {"nctId": nct},
                                "statusModule": {"overallStatus": status,
                                                 "lastUpdatePostDateStruct": {"date": date}}}}


def fake_registry(table):
    calls = []

    def fetch(ids):
        calls.append(list(ids))
        return parse_studies({"studies": [study(i, table[i]) for i in ids if i in table]})
    return fetch, calls


def test_parse_bo_qua_ban_ghi_thieu_id():
    got = parse_studies({"studies": [study("NCT1", "RECRUITING"), {"protocolSection": {}}]})
    assert got == {"NCT1": {"status": "RECRUITING", "last_update": "2026-01-01"}}
    assert parse_studies({}) == {}


def test_chi_giu_trial_mo_va_giu_thu_tu_retrieval():
    fetch, _ = fake_registry({"A": "COMPLETED", "B": "RECRUITING", "C": "TERMINATED",
                              "D": "NOT_YET_RECRUITING", "E": "RECRUITING"})
    kept, info = select_open(["A", "B", "C", "D", "E"], want=2, fetch=fetch)
    assert kept == ["B", "D"], kept                 # thu tu goc, khong sap lai
    assert info["source"] == "clinicaltrials.gov"
    assert info["statuses"]["A"]["status"] == "COMPLETED"


def test_id_khong_co_tren_registry_khong_duoc_coi_la_mo():
    fetch, _ = fake_registry({"B": "RECRUITING"})
    kept, info = select_open(["GONE", "B"], want=5, fetch=fetch)
    assert kept == ["B"]
    assert info["statuses"]["GONE"]["status"] == "NOT_FOUND"


def test_dung_som_khi_du_so_luong():
    ids = [f"N{i}" for i in range(3 * CHUNK)]
    fetch, calls = fake_registry({i: "RECRUITING" for i in ids})
    kept, info = select_open(ids, want=5, fetch=fetch)
    assert kept == ids[:5] and len(calls) == 1 and info["checked"] == CHUNK


def test_registry_sap_ngay_lan_dau_thi_khong_loc_va_bao_snapshot():
    def down(ids):
        raise ConnectionError("timeout")
    kept, info = select_open(["A", "B", "C"], want=2, fetch=down)
    assert kept == ["A", "B"]
    assert info["source"] == "snapshot" and "timeout" in info["error"]


def test_registry_sap_giua_chung_thi_giu_phan_da_kiem():
    ids = [f"N{i}" for i in range(2 * CHUNK)]
    state = {"n": 0}

    def flaky(chunk):
        state["n"] += 1
        if state["n"] > 1:
            raise ConnectionError("503")
        return {chunk[0]: {"status": "RECRUITING", "last_update": ""}}
    kept, info = select_open(ids, want=5, fetch=flaky)
    assert kept == ["N0"] and info["source"] == "clinicaltrials.gov"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} test pass")
