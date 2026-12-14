#!/usr/bin/env bash
# Keep the specs/12 study moving without a person watching: every 10 minutes,
# try one tiny request on each Gemini key in .env (re-read each time, so keys
# added as GEMINI_API_KEY_7, _8, ... are picked up). As soon as one answers,
# run scripts/finish_study.sh. Stop when the confirmatory 2023 result exists.
#
#   nohup bash scripts/auto_resume.sh > logs/auto_resume.log 2>&1 &
cd "$(dirname "$0")/.."
INTERVAL=${INTERVAL:-600}
while [ ! -f results/_s4_vs_s5.2023.json ]; do
  if PYTHONPATH=. .venv/bin/python - <<'PY' 2>/dev/null
import sys
from google import genai
from src.extraction import gemini
for k in gemini.KEYS:
    c = genai.Client(api_key=k)
    try:
        c.models.generate_content(model=gemini.MODEL, contents="ok")
        print(f"{len(gemini.KEYS)} key, co key dung duoc"); sys.exit(0)
    except Exception:
        continue
sys.exit(1)
PY
  then
    echo "$(date '+%F %T') co han ngach -> finish_study.sh"
    bash scripts/finish_study.sh
  else
    echo "$(date '+%F %T') ca $(grep -c '^GEMINI_API_KEY_' .env) key deu het han ngach"
  fi
  [ -f results/_s4_vs_s5.2023.json ] || sleep "$INTERVAL"
done
echo "$(date '+%F %T') xong: results/_s4_vs_s5.2023.json"
