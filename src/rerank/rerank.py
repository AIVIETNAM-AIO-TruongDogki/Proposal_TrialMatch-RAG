"""Phase 7 — rerank the top-100 (ladder rung 4).

    python -m src.rerank.rerank --self-test
    python -m src.rerank.rerank --run runs/hybrid.dev.txt --model medcpt \
        --out runs/hybrid_rerank.dev.txt
    python -m src.rerank.rerank --bench runs/hybrid.dev.txt   # all three models

Three model families, three different calling conventions — no single API fits all:
medcpt  MedCPT-Cross-Encoder: a BERT cross-encoder trained JOINTLY with the
        MedCPT retriever. Score = raw logit[0].
bge     bge-reranker-v2-m3: general-purpose cross-encoder. Score = raw logit[0].
qwen3   Qwen3-Reranker-0.6B: NOT a cross-encoder. It's an LLM asked "is this
        relevant?", scored as log P(yes) - log P(no) on the next token.
        Forcing the cross-encoder interface on it produces a meaningless
        score with no error raised.

Method v2 (specs/12 §4): the written run keeps the retrieval TAIL — reranked
top-`depth` first, then ranks depth+1..1000 in their original order — so
Recall@1000 stays comparable with every other rung (Phase 11's rung-4 recall
was a truncation artefact). `--with-criteria` appends the eligibility-criteria
text to each trial (baseline S3): without it the reranker never sees a single
exclusion criterion, so it cannot be compared with eligibility reasoning.

Hard ceiling: Recall@100. Reranking can't save a trial retrieval never
returns — the input run's Recall@100 caps every reranker here. Report it
before any score table, or you'd be tuning against something already capped.

Latency is a result, not a footnote: a reranker that adds 0.01 nDCG at the
cost of 40x latency is a NEGATIVE result for a system meant to actually
ship, and saying so is itself a contribution.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from src.corpus import store
from src.eval import data, metrics, run_io

DEPTH = 100
BATCH = 16

MODELS = {
    "medcpt": "ncbi/MedCPT-Cross-Encoder",
    "bge": "BAAI/bge-reranker-v2-m3",
    "qwen3": "Qwen/Qwen3-Reranker-0.6B",
}


class _CrossEncoder:
    """MedCPT / bge — a real cross-encoder, score = logit[0].

    Also handles a 3-label NLI head (an MedNLI checkpoint, say), which is a
    different object wearing the same interface. There `logit[0]` is one class
    among three rather than a relevance score, so scoring switches to
    `logP(entailment) - logP(contradiction)` — the same contrastive form
    `_QwenReranker` uses for yes/no, and for the same reason: a raw logit
    ignores how much probability mass the other classes took, so two documents
    with equal entailment logits but very different contradiction logits would
    rank equal.

    The switch is driven by the checkpoint's own `id2label`, never by the file
    name, and it prints which mode it chose — an NLI model silently scored as a
    reranker produces a full set of plausible numbers.
    """

    MAX_LEN = 512

    def __init__(self, name: str, device: str = "cuda", score_mode: str = "auto"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.mod = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        if str(device).startswith("cuda"):
            self.mod = self.mod.half()    # fp16 only on GPU; CPU stays fp32

        labels = {str(v).lower(): int(k)
                  for k, v in (self.mod.config.id2label or {}).items()}
        self.nli = None
        if score_mode in ("auto", "nli") and "entailment" in labels and "contradiction" in labels:
            self.nli = (labels["entailment"], labels["contradiction"])
        if score_mode == "logit0":
            self.nli = None
        if self.nli:
            print(f"  [{name}] head NLI {self.mod.config.num_labels} nhan "
                  f"{self.mod.config.id2label} -> cham bang "
                  f"logP(entailment) - logP(contradiction)")
        elif self.mod.config.num_labels > 1:
            print(f"  [{name}] CANH BAO: head {self.mod.config.num_labels} nhan "
                  f"{self.mod.config.id2label} nhung cham bang logit[0]. "
                  f"Kiem tra logit[0] co phai diem lien quan khong.")

    def score(self, query: str, docs: list[str], bs: int = BATCH) -> list[float]:
        out = []
        for i in range(0, len(docs), bs):
            enc = self.tok([query] * len(docs[i:i + bs]), docs[i:i + bs],
                           truncation=True, padding=True, max_length=self.MAX_LEN,
                           return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                logits = self.mod(**enc).logits.float()
            if self.nli:
                ent, con = self.nli
                lp = self.torch.nn.functional.log_softmax(logits, dim=-1)
                out += (lp[:, ent] - lp[:, con]).cpu().tolist()
            else:
                out += logits[:, 0].cpu().tolist()
        return out


class _QwenReranker:
    """Qwen3-Reranker — an LLM answering yes/no, score = logP(yes) - logP(no).

    NOT a cross-encoder: no classification head, only a next-token
    distribution. Loading it with AutoModelForSequenceClassification would fail silently.
    """

    MAX_LEN = 2048
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the "
              "requirements based on the Query. Note that the answer can only be "
              "\"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, name: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.mod = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.float16 if str(device).startswith("cuda") else torch.float32
        ).to(device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")

    def score(self, query: str, docs: list[str], bs: int = BATCH) -> list[float]:
        out = []
        for i in range(0, len(docs), bs):
            prompts = [f"{self.PREFIX}<Query>: {query}\n<Document>: {d}{self.SUFFIX}"
                       for d in docs[i:i + bs]]
            enc = self.tok(prompts, truncation=True, padding=True,
                           max_length=self.MAX_LEN, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                # logits_to_keep=1 — computes logits for only the last
                # position. Without it, transformers computes logits for the
                # WHOLE sequence and we discard all but the last: 16 x 2048 x
                # 151,669 x 2 bytes = 9.94GB instead of 4.9MB. This was the
                # real OOM cause, not insufficient VRAM.
                logits = self.mod(**enc, logits_to_keep=1).logits[:, -1, :].float()
            lp = self.torch.nn.functional.log_softmax(logits, dim=-1)
            out += (lp[:, self.yes] - lp[:, self.no]).cpu().tolist()
        return out


def load_reranker(key: str, device: str = "cuda", score_mode: str = "auto"):
    """`key` is either a name in MODELS or a HF id / local path used verbatim.

    The passthrough exists so a reranker that isn't one of the three benchmarked
    baselines — a fine-tuned checkpoint on disk, say — can be scored without
    editing this dict. It loads as a cross-encoder, which is right for anything
    with a sequence-classification head; an LLM-style reranker needs its own
    class, as `_QwenReranker` shows. `_CrossEncoder` itself branches again on
    the head's `id2label`: a binary relevance head scores by `logit[0]`, a
    3-label NLI head (entailment/neutral/contradiction) scores by
    `logP(entailment) - logP(contradiction)` — see its docstring.

    `score_mode` overrides that auto-detection ("logit0" | "nli" | "auto");
    almost never needed, kept as an escape hatch if id2label is ever wrong.

    Nothing validates that an unknown checkpoint ranks the right way round, so
    run `--self-test --model <path>` first: a binary head trained with the
    classes swapped, or an NLI head misread, silently inverts every ranking.
    """
    name = MODELS.get(key, key)
    return (_QwenReranker(name, device) if key == "qwen3"
            else _CrossEncoder(name, device, score_mode))


def self_test(device: str = "cuda", keys: list[str] | None = None,
              score_mode: str = "auto") -> bool:
    """A relevant pair must score higher than an unrelated pair.

    Default is the three benchmarked families; pass `keys` to check an
    unbenchmarked checkpoint before spending 7,500 pairs on it. This is the only
    thing standing between a wrongly-oriented classification head and a run that
    completes normally with every ranking reversed.
    """
    q = "45-year-old man with anaplastic astrocytoma of the spine, prior radiation."
    rel = "Phase II study of temozolomide in adults with recurrent anaplastic astrocytoma."
    unrel = "Dietary sodium reduction in healthy adolescents: a randomized trial."
    ok_all = True
    for key in (keys or list(MODELS)):
        label = key if len(key) <= 28 else "..." + key[-25:]
        try:
            rr = load_reranker(key, device, score_mode)
            s_rel, s_unrel = rr.score(q, [rel, unrel])
            ok = s_rel > s_unrel
            print(f"  {label:28s} rel={s_rel:+8.3f}  unrel={s_unrel:+8.3f}  "
                  f"{'DAT' if ok else 'KHONG DAT — xep NGUOC'}")
            ok_all &= ok
            del rr
            import torch
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  {label:28s} LOI: {e}", file=sys.stderr)
            ok_all = False
    return ok_all


def doc_texts(nct_ids: list[str], conn, with_criteria: bool = False) -> dict[str, str]:
    """Trial text to rerank — store.retrieval_text() exactly, as used at index time.

    `with_criteria` appends the raw eligibility-criteria block (baseline S3).
    The topical part stays FIRST, so when a 512-token cross-encoder truncates,
    it cuts criteria, not the title/conditions.
    """
    out = {}
    for nct in nct_ids:
        t = store.get_trial(conn, nct)
        txt = store.retrieval_text(t) if t else ""
        if with_criteria and t and t.get("criteria_raw"):
            txt += "\nEligibility criteria:\n" + " ".join(t["criteria_raw"].split())
        out[nct] = txt
    return out


def with_tail(base_topic: dict[str, float], reranked: dict[str, float]) -> dict[str, float]:
    """Reranked docs first (by reranker score), then the rest of the base run in
    its original order — scores rewritten as ranks so nothing can interleave."""
    head = sorted(reranked.items(), key=lambda kv: (-kv[1], kv[0]))
    tail = [d for d, _ in sorted(base_topic.items(), key=lambda kv: (-kv[1], kv[0]))
            if d not in reranked]
    order = [d for d, _ in head] + tail
    return {d: float(len(order) - i) for i, d in enumerate(order)}


def rerank_run(run: dict, topics: dict[str, str], key: str, depth: int = DEPTH,
               device: str = "cuda", db: str = "data/trials.db",
               score_mode: str = "auto", with_criteria: bool = False,
               keep_tail: bool = True) -> tuple[dict, float]:
    conn = store.open_db(db)
    rr = load_reranker(key, device, score_mode)
    out: dict[str, dict[str, float]] = {}
    n_pairs = n_trunc = 0
    max_len = getattr(rr, "MAX_LEN", None)
    t0 = time.time()
    for n, tid in enumerate(sorted(run), 1):
        cand = [d for d, _ in sorted(run[tid].items(),
                                     key=lambda kv: (-kv[1], kv[0]))[:depth]]
        texts = doc_texts(cand, conn, with_criteria)
        docs = [texts[d] for d in cand]
        if max_len and hasattr(rr, "tok"):
            lens = [len(rr.tok(topics[tid], d)["input_ids"]) for d in docs]
            n_trunc += sum(1 for x in lens if x > max_len)
        n_pairs += len(docs)
        scores = dict(zip(cand, rr.score(topics[tid], docs)))
        out[tid] = with_tail(run[tid], scores) if keep_tail else scores
        if n % 25 == 0:
            print(f"    {n}/{len(run)} topic  {time.time()-t0:.0f}s", flush=True)
    el = time.time() - t0
    print(f"  {key}{' +criteria' if with_criteria else ''}: {len(run)} topic x {depth} = "
          f"{n_pairs:,} cap, {el:.0f}s ({el/len(run):.2f}s/topic)")
    if n_pairs and max_len:
        print(f"  bi cat o {max_len} token: {n_trunc:,}/{n_pairs:,} cap "
              f"({n_trunc/n_pairs*100:.1f}%)")
    del rr
    import torch
    torch.cuda.empty_cache()
    return out, el


def recall_at(run: dict, qrels: dict, k: int) -> float:
    hit = tot = 0
    for tid, docs in qrels.items():
        gold = {d for d, r in docs.items() if r == data.ELIGIBLE}
        if not gold:
            continue
        top = set(sorted(run.get(tid, {}), key=lambda d: -run[tid][d])[:k])
        hit += len(top & gold)
        tot += len(gold)
    return hit / max(tot, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run", help="run dau vao (vd runs/hybrid.dev.txt)")
    ap.add_argument("--bench", help="chay ca ba model tren run nay")
    ap.add_argument("--model", help=f"{'|'.join(MODELS)}, hoac HF id / duong dan "
                                     "local bat ky (nap nhu cross-encoder)")
    ap.add_argument("--out")
    ap.add_argument("--year", type=int, default=data.DEV_YEAR, choices=[2021, 2022, 2023])
    ap.add_argument("--depth", type=int, default=DEPTH)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--with-criteria", action="store_true",
                    help="noi them khoi tieu chi vao van ban trial (baseline S3, specs/12)")
    ap.add_argument("--db", default="data/trials.db",
                    help="data/trials2023.db cho TREC 2023")
    ap.add_argument("--no-tail", action="store_true",
                    help="chi ghi top-depth nhu Phase 7/11 (Recall@1000 khong so sanh duoc)")
    ap.add_argument("--score-mode", default="auto", choices=["auto", "logit0", "nli"],
                    help="cach doc logit cua head phan loai — 'auto' doc tu id2label "
                         "cua checkpoint, 'nli' ep logP(entailment)-logP(contradiction), "
                         "'logit0' ep logit[0] tho. Hau nhu khong bao gio can dat tay.")
    args = ap.parse_args()

    if args.self_test:
        keys = [args.model] if args.model else None
        print("Self-test (lien quan phai cao hon khong lien quan):")
        ok = self_test(args.device, keys, args.score_mode)
        print("TAT CA DAT" if ok else "CO RERANKER KHONG DAT")
        return 0 if ok else 1

    src = args.bench or args.run
    if not src:
        ap.error("can --run, --bench hoac --self-test")
    if args.year == data.TEST_YEAR:
        print("!! TAP TEST 2022 — chi cham MOT LAN o Phase 11.", file=sys.stderr)

    topics = data.load_topics(args.year)
    qrels = data.load_qrels(args.year)
    base = run_io.read_run(src)

    r_at_depth = recall_at(base, qrels, args.depth)
    a0 = metrics.aggregate(metrics.evaluate(base, qrels))
    print(f"Dau vao {src}")
    print(f"  TRAN CUNG: Recall@{args.depth} (eligible) = {r_at_depth:.4f}")
    print(f"  Khong reranker nao vuot qua duoc con so nay.")
    print(f"  elig nDCG@10 truoc rerank = {a0['eligible/ndcg_cut_10']:.4f}\n")

    keys = list(MODELS) if args.bench else [args.model]
    rows = []
    for key in keys:
        print(f"== {key} ==")
        r, el = rerank_run(base, topics, key, args.depth, args.device, db=args.db,
                          score_mode=args.score_mode, with_criteria=args.with_criteria,
                          keep_tail=not args.no_tail)
        a = metrics.aggregate(metrics.evaluate(r, qrels))
        # `key` can be a path when it isn't one of MODELS, and a '/' in it would
        # be read as a directory that doesn't exist. Keep the last segment only.
        out = args.out or f"runs/rerank_{key.rstrip('/').split('/')[-1]}.dev.txt"
        run_io.write_run(out, r, f"rerank_{key}",
                         depth=args.depth if args.no_tail else 1000)
        rows.append({"model": key, "elig_ndcg10": a["eligible/ndcg_cut_10"],
                     "official_ndcg10": a["official/ndcg_cut_10"],
                     "contam10": a["elig/contamination_10"],
                     "seconds": el, "sec_per_topic": el / len(base), "run": out})
        print(f"  elig nDCG@10={a['eligible/ndcg_cut_10']:.4f} "
              f"(truoc: {a0['eligible/ndcg_cut_10']:.4f})  -> {out}\n")

    if args.bench:
        print("=" * 78)
        hdr = (f"{'model':10s} {'eligNDCG10':>11s} {'offNDCG10':>10s} {'contam10':>9s} "
               f"{'giay':>7s} {'s/topic':>8s}")
        print(hdr); print("-" * len(hdr))
        print(f"{'(truoc)':10s} {a0['eligible/ndcg_cut_10']:11.4f} "
              f"{a0['official/ndcg_cut_10']:10.4f} {a0['elig/contamination_10']:9.4f} "
              f"{'-':>7s} {'-':>8s}")
        for r in sorted(rows, key=lambda x: -x["elig_ndcg10"]):
            print(f"{r['model']:10s} {r['elig_ndcg10']:11.4f} {r['official_ndcg10']:10.4f} "
                  f"{r['contam10']:9.4f} {r['seconds']:7.0f} {r['sec_per_topic']:8.2f}")
        print(f"\nTran cung Recall@{args.depth} = {r_at_depth:.4f}")
        os.makedirs("results", exist_ok=True)
        p = f"results/_rerank_bench.{args.year}.json"
        json.dump({"recall_at_depth": r_at_depth, "before": a0["eligible/ndcg_cut_10"],
                   "rows": rows}, open(p, "w", encoding="utf-8"), indent=2)
        print(f"Da ghi {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
