"""Kaggle GPU job: encode the 2023 dense shards that dense_reuse.py exported.

Input  (private dataset): todo_NNNNN.jsonl ({k, id, contents}) + the repo's src/dense/encode.py
Output (/kaggle/working): NNNNN.npz with vecs (fp16 chunk vectors) and owner (doc index k),
exactly what scripts/dense_reuse.py writes into <out>.parts/, plus summary.json.
Pins the local sentence-transformers / transformers versions so vectors match the CPU/GPU
encodes already in the index (same model, fp16, same chunking code).
"""
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "sentence-transformers==6.0.0", "transformers==5.16.1"], check=True)

import numpy as np  # noqa: E402
import torch  # noqa: E402

assert torch.cuda.is_available(), "GPU not available"
enc_py = glob.glob("/kaggle/input/**/encode.py", recursive=True)
assert len(enc_py) == 1, enc_py
src = os.path.dirname(enc_py[0])
sys.path.insert(0, src)
import encode  # noqa: E402

t0 = time.time()
enc = encode.load_encoder("qwen3", "cuda")
summary = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "shards": {}}
for path in sorted(glob.glob(os.path.join(src, "todo_*.jsonl"))):
    shard = os.path.basename(path)[5:10]
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    ks = [r["k"] for r in rows]
    V, own = encode.encode_docs(enc, [r["id"] for r in rows],
                                [r["contents"] for r in rows], 8)
    np.savez(f"/kaggle/working/{shard}.npz", vecs=V,
             owner=np.asarray([ks[o] for o in own], dtype=np.int64))
    summary["shards"][shard] = {"docs": len(rows), "chunks": int(len(V))}
    print(f"shard {shard}: {len(rows)} docs, {len(V)} chunks, {time.time() - t0:.0f}s", flush=True)
summary["seconds"] = round(time.time() - t0, 1)
json.dump(summary, open("/kaggle/working/summary.json", "w"), indent=2)
print(json.dumps(summary))
