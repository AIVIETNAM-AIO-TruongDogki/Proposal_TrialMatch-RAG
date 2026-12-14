#!/usr/bin/env bash
# specs/12 — run every remaining step of the study, in order. Safe to re-run:
# each step skips what is already done (run files present, API caches resume).
#
#   bash scripts/finish_study.sh            # after the Gemini daily quota resets
#
# Free tier = 500 requests/key/day: a run that hits the quota stops cleanly and
# keeps its cache; just run this again the next day. Stops before the analysis
# while any LLM pair is still missing (scripts/study_status.py).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv/bin/python
export PYTHONPATH=.
if [ -z "${JAVA_HOME:-}" ] && ls -d "$HOME"/.local/opt/jdk-21* >/dev/null 2>&1; then
  JAVA_HOME=$(ls -d "$HOME"/.local/opt/jdk-21* | head -1); export JAVA_HOME
  export PATH="$JAVA_HOME/bin:$PATH"
fi
DEVICE=${DEVICE:-cpu}
say() { printf '\n== %s ==\n' "$*"; }

# ---------------------------------------------------------------- 2022 + 2021 (no 2023 dependency)
say "S5 2022 (only pairs new in the regenerated top-20)"
$PY -m src.reasoning.reason --run runs/hybrid.test.txt --year 2022 || true
say "S4 2022"
$PY -m src.reasoning.whole_trial --year 2022 --workers 4 || true
say "S4 2021 (fill)"
$PY -m src.reasoning.whole_trial --year 2021 --workers 2 || true

# ---------------------------------------------------------------- 2023 retrieval
# Never start a second encoder on the same checkpoint folder: wait for one
# already running (it may have been started by hand or an earlier call).
while pgrep -f "scripts/dense_reuse.py" >/dev/null; do
  echo "  cho dense_reuse dang chay xong ..."; sleep 120
done
if [ ! -f runs/dense.2023.txt ]; then
  [ -f indexes/dense/qwen3.base.2023.npz ] || {
    say "dense index 2023"
    $PY scripts/dense_reuse.py --old-jsonl data/jsonl/base --old-vecs indexes/dense/qwen3.base.npz \
      --new-jsonl data/jsonl2023/base --out indexes/dense/qwen3.base.2023.npz \
      --pool runs/bm25_prof_narr.2023.txt --device "$DEVICE"; }
  say "dense search 2023"
  $PY -m src.dense.search --model qwen3 --vecs indexes/dense/qwen3.base.2023.npz \
    --year 2023 --device "$DEVICE" --out runs/dense.2023.txt
fi
[ -f runs/hybrid.2023.txt ] || { say "RRF 2023"; $PY -m src.retrieval.fusion \
  --lexical runs/bm25_prof_narr.2023.txt --dense runs/dense.2023.txt \
  --out runs/hybrid.2023.txt --year 2023; }

# ---------------------------------------------------------------- 2023 LLM systems
say "S5 2023"
$PY -m src.reasoning.reason --run runs/hybrid.2023.txt --year 2023 --db data/trials2023.db || true
say "S4 2023"
$PY -m src.reasoning.whole_trial --year 2023 --db data/trials2023.db --workers 4 || true

say "trang thai"
if ! $PY scripts/study_status.py; then
  echo "Con cap thieu (thuong la het han ngach ngay). Chay lai script nay ngay mai."
  exit 0
fi

# ---------------------------------------------------------------- S3 / S6 (no API)
while pgrep -f "src.rerank.rerank" >/dev/null; do echo "  cho reranker dang chay ..."; sleep 120; done
for spec in "2022 test data/trials.db" "2023 2023 data/trials2023.db"; do
  set -- $spec
  [ -f "runs/rerank_medcpt_crit.$2.txt" ] || { say "S3 MedCPT+criteria $1"; \
    $PY -m src.rerank.rerank --run "runs/hybrid.$2.txt" --model medcpt --year "$1" \
      --device "$DEVICE" --with-criteria --db "$3" --out "runs/rerank_medcpt_crit.$2.txt"; }
done
[ -f runs/demo_filter.test.txt ] || $PY -m src.reasoning.demographic --year 2022 \
  --base-run runs/hybrid.test.txt --out runs/demo_filter.test.txt

# ---------------------------------------------------------------- analysis
say "Table 1 + S4 vs S5, 2022 (retrospective)"
$PY scripts/s4_vs_s5.py --year 2022 --base-run runs/hybrid.test.txt --max-missing 5 \
  --s6-run runs/demo_filter.test.txt --write-runs test \
  --extra "S0 BM25=runs/bm25_prof_narr.test.txt" --extra "S1 dense=runs/dense.test.txt" \
  --extra "S3 MedCPT+criteria=runs/rerank_medcpt_crit.test.txt"
say "Table 1 + S4 vs S5, 2023 (CONFIRMATORY)"
$PY scripts/s4_vs_s5.py --year 2023 --base-run runs/hybrid.2023.txt --db data/trials2023.db \
  --max-missing 5 --write-runs 2023 \
  --extra "S0 BM25=runs/bm25_prof_narr.2023.txt" --extra "S1 dense=runs/dense.2023.txt" \
  --extra "S3 MedCPT+criteria=runs/rerank_medcpt_crit.2023.txt"

say "paper tables"
$PY scripts/paper_tables.py

say "human-audit sets (2022)"
[ -f annotation/judgments_2022.json ] || $PY scripts/make_annotation_sets.py --year 2022
echo
echo "Xong phan may. Con lai: gan nhan nguoi (annotation/GUIDELINE.md) roi"
echo "  $PY scripts/score_annotation.py --judgments annotation/labels/<file>.json"
