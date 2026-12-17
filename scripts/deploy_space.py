"""Deploy the live demo to a Hugging Face Space (Docker SDK, CPU Basic).

    set -a; . ./.env; set +a
    PYTHONPATH=. .venv/bin/python scripts/deploy_space.py [--key-index 6] [--space NAME]

Copies deploy/hf-space/* + src/ + prompts/ + frontend/ into the Space repo and
sets ONE Gemini key (GEMINI_API_KEY_<key-index> from .env) as the Space secret
GEMINI_API_KEY_1. The demo's own daily cap (src/api/quota.py) bounds its use.
Data comes from the HF dataset named in DEMO_DATA_REPO (see start.sh).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

from huggingface_hub import HfApi

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="trialmatch-rag")
    ap.add_argument("--key-index", type=int, default=6)
    ap.add_argument("--data-repo", default=None)
    args = ap.parse_args()

    api = HfApi(token=os.environ["HF_TOKEN"])
    me = api.whoami()["name"]
    space = f"{me}/{args.space}"
    data_repo = args.data_repo or f"{me}/trialmatch-rag-demo-data"
    key = os.environ.get(f"GEMINI_API_KEY_{args.key_index}")
    if not key:
        print(f"Khong co GEMINI_API_KEY_{args.key_index} trong moi truong.", file=sys.stderr)
        return 1

    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_secret(space, "GEMINI_API_KEY_1", key)
    api.add_space_variable(space, "DEMO_DATA_REPO", data_repo)

    with tempfile.TemporaryDirectory() as d:
        for name in os.listdir("deploy/hf-space"):
            shutil.copy2(os.path.join("deploy/hf-space", name), d)
        for sub in ("src", "prompts", "frontend"):
            shutil.copytree(sub, os.path.join(d, sub), ignore=IGNORE)
        api.upload_folder(folder_path=d, repo_id=space, repo_type="space",
                          commit_message="Deploy TrialMatch-RAG demo", delete_patterns="*")
    print(f"Space: https://huggingface.co/spaces/{space}")
    print(f"App:   https://{space.replace('/', '-').replace('_', '-').lower()}.hf.space")
    return 0


if __name__ == "__main__":
    sys.exit(main())
