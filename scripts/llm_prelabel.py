"""LLM pre-labels for the human audit (specs/12 §6/§7) — suggestions only.

Two models label each item independently (Codex CLI and Antigravity `agy` CLI); the human
annotator then reviews every item in annotation/index.html, where the suggestions are shown
next to the item. Suggestions never count as labels: only what the annotator exports does.
Each call sees only one batch file (patient text + trial + outputs), never the _key_* files.

  python scripts/llm_prelabel.py --task judgments --model codex   [--batch 20] [--workers 3]
  python scripts/llm_prelabel.py --task evidence  --model hydrogen
  python scripts/llm_prelabel.py --merge          # -> annotation/*_2022.suggest.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import subprocess
import tempfile

SETS = {"judgments": "annotation/judgments_2022.json", "evidence": "annotation/evidence_audit_2022.json"}
OUT = "annotation/llm_suggest"
CODEX = glob.glob(os.path.expanduser(
    "~/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex"))
AGY = os.path.expanduser("~/.gemini/bin/agy")
MODELS = {  # name -> (cli, model id, effort)
    "codex": ("codex", "gpt-6.2-sol", "high"),
    "hydrogen": ("agy", "hydrogen", "xhigh"),
    "claude": ("claude", "claude-opus-5-5", "high"),
}
CHECKS = ["quote_exists", "quote_relevant", "quote_sufficient", "unstated_inference", "decisive_missed"]


def guideline() -> str:
    g = open("annotation/GUIDELINE.md", encoding="utf-8").read()
    return g.split("## Pilot and freeze")[0]


def prompt(task: str, batch_path: str) -> str:
    if task == "judgments":
        spec = ('For EVERY item return {"id", "label": "E"|"X"|"N", "uncertain": bool, '
                '"deciding_criteria": [criterion idx...], "reason": "<=40 words"}.')
    else:
        spec = ('For EVERY item and for BOTH outputs A and B return {"id", "A": {checks}, "B": {checks}, '
                '"reason": "<=60 words"} where checks has keys ' + ", ".join(CHECKS) +
                ' each "yes" or "no", following the Task 2 definitions exactly.')
    return (f"You are pre-labelling items for a human annotator. Follow this guideline exactly "
            f"(Task 1 = judgments, Task 2 = evidence):\n\n{guideline()}\n\n"
            f"Read the JSON file {batch_path} (a list of items). Judge only from the text in each item; "
            f"do not look anything up, do not open any other file. {spec}\n"
            f"Reply with ONLY a JSON array, no prose, no code fences.")


def call(model: str, task: str, batch: list[dict], tag: str) -> list[dict]:
    cli, mid, effort = MODELS[model]
    with tempfile.TemporaryDirectory(prefix="prelabel_") as d:
        bp = os.path.join(d, "batch.json")
        json.dump(batch, open(bp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        p = prompt(task, bp)
        if cli == "codex":
            out = os.path.join(d, "out.txt")
            cmd = [CODEX[0], "exec", "-m", mid, "-c", f"model_reasoning_effort={effort}",
                   "-s", "read-only", "--skip-git-repo-check", "-C", d, "-o", out, "-"]
            r = subprocess.run(cmd, input=p, text=True, capture_output=True, timeout=3600)
            txt = open(out, encoding="utf-8").read() if os.path.exists(out) else r.stdout
        elif cli == "claude":
            cmd = ["claude", "-p", p, "--model", mid, "--effort", effort, "--add-dir", d,
                   "--allowedTools", "Read", "--output-format", "text"]
            r = subprocess.run(cmd, text=True, capture_output=True, timeout=3600, cwd=d)
            txt = r.stdout
        else:
            cmd = [AGY, "-p", p, "--model", mid, "--effort", effort, "--add-dir", d,
                   "--mode", "plan", "--output-format", "text"]
            r = subprocess.run(cmd, text=True, capture_output=True, timeout=3600, cwd=d)
            txt = r.stdout
    m = re.search(r"\[.*\]", txt, re.S)
    if not m:
        raise RuntimeError(f"{tag}: no JSON array (rc={r.returncode}) {r.stderr[-400:]} {txt[-400:]}")
    res = json.loads(m.group(0))
    ids = {b["id"] for b in batch}
    got = {x.get("id") for x in res}
    if ids - got:
        raise RuntimeError(f"{tag}: missing {sorted(ids - got)}")
    return [x for x in res if x["id"] in ids]


def run(task: str, model: str, bs: int, workers: int) -> None:
    items = json.load(open(SETS[task], encoding="utf-8"))["items"]
    d = os.path.join(OUT, model, task)
    os.makedirs(d, exist_ok=True)
    jobs = []
    for k in range(0, len(items), bs):
        f = os.path.join(d, f"{k // bs:03d}.json")
        if not os.path.exists(f):
            jobs.append((f, items[k:k + bs]))
    print(f"{model}/{task}: {len(jobs)} batch con lai", flush=True)

    def one(job):
        f, b = job
        for attempt in range(3):
            try:
                res = call(model, task, b, os.path.basename(f))
                json.dump(res, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                return f"ok {f}"
            except Exception as e:  # noqa: BLE001
                err = str(e)[:300]
        return f"FAIL {f}: {err}"

    with cf.ThreadPoolExecutor(workers) as ex:
        for msg in ex.map(one, jobs):
            print(msg, flush=True)


def merge() -> None:
    for task, path in SETS.items():
        s = json.load(open(path, encoding="utf-8"))
        sug = {}
        for model in MODELS:
            for f in sorted(glob.glob(os.path.join(OUT, model, task, "*.json"))):
                for x in json.load(open(f, encoding="utf-8")):
                    sug.setdefault(x["id"], {})[model] = x
        n_agree = n_both = 0
        for it in s["items"]:
            g = sug.get(it["id"], {})
            if len(g) == 2:
                n_both += 1
                a, b = (g[m] for m in sorted(g))
                if task == "judgments":
                    agree = a.get("label") == b.get("label")
                else:
                    agree = all(a.get(o, {}).get(c) == b.get(o, {}).get(c) for o in "AB" for c in CHECKS)
                n_agree += agree
                g["agree"] = agree
            it["suggest"] = g
        s["suggestions_note"] = ("LLM pre-labels (codex gpt-6.2-sol high, claude-opus-5-5 high); "
                                 "suggestions only, the annotator's exported labels are the data.")
        out = path.replace(".json", ".suggest.json")
        json.dump(s, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"{out}: {n_both}/{len(s['items'])} co ca hai goi y, dong y {n_agree}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(SETS))
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge() if a.merge else run(a.task, a.model, a.batch, a.workers)
