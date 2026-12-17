#!/usr/bin/env bash
# Boot: fetch the demo data from the HF dataset (fast inside HF's network,
# skipped for files already present), then serve API + UI on port 7860.
set -euo pipefail
python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t = time.time()
snapshot_download(os.environ.get("DEMO_DATA_REPO", "dinhbaoishere/trialmatch-rag-demo-data"),
                  repo_type="dataset", local_dir=".",
                  allow_patterns=["data/*", "indexes/**"],
                  token=os.environ.get("HF_TOKEN") or None)
print(f"demo data ready in {time.time() - t:.0f}s", flush=True)
PY
exec uvicorn src.api.app:app --host 0.0.0.0 --port 7860 --no-access-log
