"""Where the specs/12 study stands: which (patient, trial) pairs each LLM system
still needs, per year. Exit code 0 = everything the analysis needs exists.

    PYTHONPATH=. .venv/bin/python scripts/study_status.py
"""

from __future__ import annotations

import json
import os
import sys

from src.corpus import store
from src.eval import metrics, run_io
from src.extraction import gemini
from src.reasoning import reason, whole_trial

YEARS = {2021: ("runs/hybrid.dev.txt", "data/trials.db"),
         2022: ("runs/hybrid.test.txt", "data/trials.db"),
         2023: ("runs/hybrid.2023.txt", "data/trials2023.db")}


def keys(path: str) -> set:
    if not os.path.exists(path):
        return set()
    return {tuple(k.split("|", 1)) for k in json.load(open(path, encoding="utf-8"))["records"]}


def main() -> int:
    ok = True
    for y, (run, db) in YEARS.items():
        if not os.path.exists(run):
            print(f"{y}: chua co {run}")
            ok = False
            continue
        conn = store.open_db(db)
        base = run_io.read_run(run)
        window = {(t, d) for t, docs in base.items() for d in metrics._rank(docs)[:reason.TOP_N]}
        need = {k for k in window if store.get_criteria(conn, k[1])}
        s5 = keys(reason.cache_path(y, gemini.MODEL, "trial", False))
        s4 = keys(reason.cache_path(y, gemini.MODEL, whole_trial.MODE, False))
        miss5, miss4 = len(need - s5), len(need - s4)
        ok &= miss5 == 0 and miss4 == 0
        print(f"{y}: {len(need):,} cap can suy luan | S5 thieu {miss5:,} | S4 thieu {miss4:,}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
