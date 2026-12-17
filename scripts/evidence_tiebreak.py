"""Build evidence-audit labels for 2022: Codex+Claude consensus, Neon (Gemini) tie-break on disagreements.
User's own labels (if an export is given) override everything for the items they labelled."""
import json, glob, sys
from pathlib import Path
C = ["quote_exists", "quote_relevant", "quote_sufficient", "unstated_inference", "decisive_missed"]
items = json.load(open("annotation/evidence_audit_2022.suggest.json"))["items"]
neon = {}
for f in sorted(glob.glob("annotation/llm_suggest/neon/out_*.json")):
    for r in json.load(open(f)):
        neon[r["id"]] = r
human = {}
if len(sys.argv) > 1:
    human = json.load(open(sys.argv[1])).get("labels", {})
out, src, missing = {}, {"human": 0, "consensus": 0, "neon": 0}, []
for it in items:
    i, s = it["id"], it["suggest"]
    if i in human and human[i]:
        out[i] = dict(human[i], source="human"); src["human"] += 1; continue
    lab = {"A": {}, "B": {}, "source": "llm", "tiebreak": []}
    for o in "AB":
        for c in C:
            a, b = s["codex"][o][c], s["claude"][o][c]
            if a == b:
                lab[o][c] = a; src["consensus"] += 1
            else:
                v = neon.get(i, {}).get("a", {}).get(f"{o}.{c}")
                if v is None: missing.append(f"{i}.{o}.{c}"); continue
                lab[o][c] = v; lab["tiebreak"].append(f"{o}.{c}"); src["neon"] += 1
    out[i] = lab
Path("annotation/labels").mkdir(exist_ok=True)
json.dump({"task": "evidence", "year": 2022, "annotator": "llm-consensus+neon", "labels": out},
          open("annotation/labels/labels_evidence_2022_llm.json", "w"), indent=1)
print(src, "missing:", len(missing), missing[:10])
