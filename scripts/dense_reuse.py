"""Build the TREC 2023 dense index by reusing 2021 vectors for unchanged trials.

    PYTHONPATH=. .venv/bin/python scripts/dense_reuse.py \
        --old-jsonl data/jsonl/base --old-vecs indexes/dense/qwen3.base.npz \
        --new-jsonl data/jsonl2023/base --out indexes/dense/qwen3.base.2023.npz \
        --model qwen3 --device cpu

Why: the 2023 snapshot (2023-05-08) shares most trials with the 2021 one
(2021-04-27), and re-encoding ~450k documents with Qwen3-0.6B on CPU takes
far longer than this machine allows. A document whose `contents` string is
BYTE-IDENTICAL to its 2021 version gets exactly the same chunks, so its
chunk vectors are copied; only new or changed documents are encoded.

Caveat to report: the reused vectors were encoded on GPU (fp16 inference),
the new ones on CPU (fp32, stored as fp16 like the rest). The resulting
cosine differences are ~1e-3 — measured by `--check N`, which re-encodes N
reused documents on CPU and prints the max/mean absolute cosine gap.

Encoding is checkpointed every --shard-docs documents in <out>.parts/ so a
crash loses at most one part.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time

import numpy as np

from src.dense import encode


def digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-jsonl", required=True)
    ap.add_argument("--old-vecs", required=True)
    ap.add_argument("--new-jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen3", choices=list(encode.MODELS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shard-docs", type=int, default=2000)
    ap.add_argument("--check", type=int, default=0,
                    help="re-encode N reused docs to measure the GPU/CPU gap, then exit")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    old_ids, old_texts = encode.read_jsonl_dir(args.old_jsonl)
    old_hash = {i: digest(t) for i, t in zip(old_ids, old_texts)}
    del old_texts
    new_ids, new_texts = encode.read_jsonl_dir(args.new_jsonl)
    reuse = [old_hash.get(i) == digest(t) for i, t in zip(new_ids, new_texts)]
    todo = [k for k, r in enumerate(reuse) if not r]
    n_chunks_todo = sum(len(encode.chunk_words(new_texts[k])) for k in todo)
    print(f"2023: {len(new_ids):,} doc; dung lai {sum(reuse):,} "
          f"({sum(reuse)/len(new_ids):.1%}); can encode {len(todo):,} doc / "
          f"{n_chunks_todo:,} chunk  ({time.time()-t0:.0f}s)", flush=True)
    if args.plan_only:
        return 0

    z = np.load(args.old_vecs, allow_pickle=True)
    oV, oown, oids = z["vecs"], z["owner"], list(z["ids"])
    pos = {d: i for i, d in enumerate(oids)}
    starts = np.searchsorted(oown, np.arange(len(oids)))
    ends = np.searchsorted(oown, np.arange(len(oids)), side="right")
    assert np.all(np.diff(oown) >= 0), "owner array must be sorted"

    enc = encode.load_encoder(args.model, args.device)

    if args.check:
        sample = [k for k, r in enumerate(reuse) if r][:: max(1, sum(reuse) // args.check)][:args.check]
        V, own = encode.encode_docs(enc, [new_ids[k] for k in sample],
                                    [new_texts[k] for k in sample], args.batch)
        gaps = []
        for j, k in enumerate(sample):
            i = pos[new_ids[k]]
            old = oV[starts[i]:ends[i]].astype(np.float32)
            new = V[own == j].astype(np.float32)
            old /= np.linalg.norm(old, axis=1, keepdims=True) + 1e-9
            new /= np.linalg.norm(new, axis=1, keepdims=True) + 1e-9
            gaps.extend(np.abs(1 - (old * new).sum(1)).tolist())
        print(f"GPU(2021) vs CPU: {len(gaps)} chunk, 1-cos max {max(gaps):.2e}, "
              f"mean {np.mean(gaps):.2e}")
        return 0

    parts = args.out + ".parts"
    os.makedirs(parts, exist_ok=True)
    for p0 in range(0, len(todo), args.shard_docs):
        f = os.path.join(parts, f"{p0 // args.shard_docs:05d}.npz")
        if os.path.exists(f):
            continue
        ks = todo[p0:p0 + args.shard_docs]
        V, own = encode.encode_docs(enc, [new_ids[k] for k in ks],
                                    [new_texts[k] for k in ks], args.batch)
        np.savez(f, vecs=V, owner=np.asarray([ks[o] for o in own], dtype=np.int64))
        print(f"  phan {p0 // args.shard_docs}: {p0 + len(ks):,}/{len(todo):,} doc  "
              f"{time.time()-t0:.0f}s", flush=True)

    fresh_V, fresh_own = [], []
    for f in sorted(os.listdir(parts)):
        z2 = np.load(os.path.join(parts, f))
        fresh_V.append(z2["vecs"]); fresh_own.append(z2["owner"])
    fV = np.concatenate(fresh_V) if fresh_V else np.zeros((0, oV.shape[1]), np.float16)
    fown = np.concatenate(fresh_own) if fresh_own else np.zeros(0, np.int64)
    order = np.argsort(fown, kind="stable")
    fV, fown = fV[order], fown[order]
    fs = np.searchsorted(fown, np.arange(len(new_ids)))
    fe = np.searchsorted(fown, np.arange(len(new_ids)), side="right")

    out_V, out_own = [], []
    for k, d in enumerate(new_ids):
        if reuse[k]:
            i = pos[d]
            block = oV[starts[i]:ends[i]]
        else:
            block = fV[fs[k]:fe[k]]
            if len(block) != len(encode.chunk_words(new_texts[k])):
                print(f"!! {d}: thieu vector (phan chua encode?)", file=sys.stderr)
                return 1
        out_V.append(block)
        out_own.append(np.full(len(block), k, dtype=np.int32))
    V = np.concatenate(out_V).astype(np.float16)
    own = np.concatenate(out_own)
    encode.save(args.out, new_ids, V, own, args.model)
    print(f"Da ghi {args.out}: {len(new_ids):,} doc, {len(V):,} chunk "
          f"({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
