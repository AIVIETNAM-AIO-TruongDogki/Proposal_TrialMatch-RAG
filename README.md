# TrialMatch-RAG

Eligibility-aware retrieval and reasoning for patient-to-clinical-trial matching, evaluated on the
TREC Clinical Trials 2021/2022 benchmark. Core idea: medical relevance does not imply eligibility —
a trial can be a near-perfect topical match and still exclude the patient on one criterion.

**Live demo:** https://trialmatch-rag.onrender.com (free tier: the first load can take ~40 s, and
Gemini calls are capped per day). Synthetic or de-identified cases only.

Full design, invariants, and phase-by-phase build log: [`specs/`](specs/README.md).

## Method

```
patient narrative → extraction → hybrid retrieval (BM25 ∥ dense, RRF) → per-criterion
eligibility reasoning (satisfied / violated / unverifiable, grounded) → ranked trials
```

Reranking was benchmarked and dropped (negative result, see Results). Every eligibility decision
cites the exact criterion text and patient-narrative span it's based on; missing information is
reported as `unverifiable`, never guessed.

## Results

Held-out test set (TREC 2022, 50 narratives), full 375,580-trial corpus, scored **exactly once**
with the configuration frozen on dev-2021. Significance: paired bootstrap, 10k resamples.

| Rung | Configuration | elig nDCG@10 | Recall@1000 | Contamination@10 ↓ |
|---|---|---|---|---|
| 1 | Lexical (BM25) | 0.3191 | 0.5669 | 0.2100 |
| 2 | Dense (`qwen3`) | 0.3624 | 0.6120 | 0.1820 |
| 3 | Hybrid (RRF) | 0.3997 | **0.6912** | 0.2460 |
| 4 | + reranking — *not adopted* | 0.4103 | n/a † | 0.1880 |
| 5 | **+ eligibility reasoning** | **0.4641** | **0.6912** | **0.1600** |

† Reranking only reorders the top-N and truncates, so its Recall@1000 isn't comparable.

**Central finding.** Rung 5 lowers the share of relevant-but-excluded trials in the top 10:
contamination@10 drops $0.2460\to0.1600$ ($p<0.0001$) and elig nDCG@10 rises $0.3997\to0.4641$
($p=0.0048$), with recall untouched. The effect survives conditioning on judged documents:
EXCLUDED/(ELIGIBLE+EXCLUDED) in the top 10 falls $0.392\to0.265$ (95% CI of the change
$[-0.169, -0.083]$). Official nDCG@10 does not change detectably ($p=0.51$, CI $[-0.025, +0.048]$) —
that is "no detectable change", not proof that nothing was lost.

**Controlled comparison (specs/12, complete).** The ladder above does not show that
*decomposing* eligibility into criteria is what helps. Holding the LLM, patient text, criteria text and
candidates fixed, a **whole-trial** baseline (S4: one call per trial, one verdict and score, same
evidence rules) was run on dev 2021 before any further test-set use:

| Dev 2021 (75 topics) | elig nDCG@10 | X/(E+X)@10 ↓ | trial F1 | output tokens |
|---|---|---|---|---|
| Hybrid (no reasoning) | 0.3506 | 0.518 | — | — |
| Age/sex structured filter, no LLM (S6) | 0.3872 | 0.472 | — | 0 |
| Criterion-level, this project (S5 v2) | 0.4209 | 0.418 | 0.622 | 2.03 M |
| **Whole-trial (S4)** | **0.4758** | **0.372** | **0.682** | 0.29 M |

S4 beats S5 on dev (nDCG diff −0.055, 95% CI [−0.082, −0.028], $p=0.0002$), also on condensed
lists, and S5 is not significantly better than the no-LLM age/sex filter ($p=0.10$). Configuration
was frozen at `6720e9b` before 2022 and 2023 were run.

| Eligible nDCG@10 | Hybrid | S5 v2 | **S4** | S5 − S4 [95% CI] | p (Holm) |
|---|---|---|---|---|---|
| 2021 dev, 75 topics | 0.3506 | 0.4209 | **0.4758** | −0.055 [−0.082, −0.028] | 0.0005 |
| 2022 retrospective, 50 topics | 0.4031 | 0.4705 | **0.5054** | −0.035 [−0.067, −0.003] | 0.079 |
| 2023 confirmatory, 37 topics / 8 templates | 0.3846 | 0.4455 | **0.4852** | −0.040 [−0.087, +0.005] | 0.31 |

**Confirmatory outcome: neither H1 (S5 > S4 on eligible nDCG@10) nor H2 (S5 < S4 on X/(E+X)@10) is
confirmed;** both observed differences go the other way. The 2023 test has only 8 template units, so
it rules out a large advantage for decomposition rather than proving S4 better; the direction holds
with the topic as unit and when any one template is left out (`results/_sensitivity.2023.json`).
The defensible value of criterion-level output is auditability, not ranking, and S4's verbatim
evidence passes the same checks (≥99.6%) at ~1/7 of the output tokens. Numbers:
`results/_s4_vs_s5.{2021,2022,2023}.json`, all tables in `paper/tables.md`.
An LLM-assisted audit on 2022 (`results/_annotation.2022.json`) keeps S4 ahead with supplementary
judgments added (0.546 vs 0.520) and finds S4's quotes more often relevant and sufficient; the
supplementary labels track LLM pre-labels almost exactly and the evidence audit was labelled mostly
by LLMs (Codex/Claude consensus, Gemini Neon tie-break), as disclosed in paper §5.4.

**What is weaker than first reported.** On dev, three tiers (indexing, querying, model choice) showed
contamination rising as relevance improved, and on test dense → hybrid raises raw contamination@10
($+0.0640$, $p=0.0010$). But raw contamination counts unjudged documents as clean, and hybrid's
judged@10 is much higher (0.722 → 0.912): holding dense's EXCLUDED-per-judged rate fixed, the coverage
change alone explains ~75% of the rise, and the judged-conditional rate moves only $+0.018$
(CI $[-0.025, +0.062]$). The "relevance ↑ ⇒ contamination ↑" pattern is therefore not established
beyond pool coverage; it is a hypothesis for [specs/12](specs/12-paper-plan.md) to test.

**Honest negatives.** On 50 test topics, dense beats lexical on no metric at significance ($p\ge0.10$
across all five) — the dev ladder's monotone look doesn't survive the smaller sample. Reranking
improves no relevance metric over hybrid ($p\ge0.37$), confirming on unseen data the decision not to
adopt it ([`specs/07`](specs/07-reranking.md)).

**Where it breaks.** Error analysis of all 80 contaminated top-10 trials: only 40% are genuine
reasoning errors. 31% are trials the reasoner *correctly disqualified* that the ranking policy kept
visible; 25% are the three-state design working as designed (the narrative is silent, and silence
never disqualifies). The grounding check turns out to verify that a quote is *verbatim*, not that it
is *relevant* — 25% of cases cleared an exclusion criterion with a real but unrelated quote, and all
of them passed verification.

**On the three-state design — not demonstrated.** The forced-choice ablation (removing `unverifiable`,
dev-2021) gives trial-level F1 with ELIGIBLE as positive class 0.6222 vs 0.5851 and accuracy 0.6982 vs
0.7134; binary macro-F1 is 0.6855 vs 0.6831 — essentially tied. The ablation is also confounded: the
forced branch reused the system prompt that says `unverifiable` is the default, so the verifier
rejected 27.4% of its decisions vs 5.7% for three states. No claim that three states beat two is made.
Details: [`specs/08`](specs/08-eligibility-reasoning.md), [Errata](#errata-december-2026).

## Errata (December 2026)

An audit of code, caches and the report (`TrialMatch-RAG.pdf`) found the following. Published Phase 11
numbers are kept as they were produced; fixes are opt-in as **method v2** (`specs/12` §4) so the old
numbers stay reproducible.

| # | Issue | Effect on reported results | Fix |
|---|---|---|---|
| 1 | "Macro F1 0.6222" (this README, `specs/08`) is binary F1 with ELIGIBLE as positive class. | Mislabel only. Binary macro-F1 is 0.6855 (three states) vs 0.6831 (forced). | Relabelled; `src.reasoning.score` prints both. |
| 2 | Forced-choice ablation reused the three-state system prompt ("`unverifiable` is the default"). | Verifier rejections 27.4% vs 5.7%; 16 vs 1 trials lost every decision. The ablation cannot show three states help. | Claim withdrawn; a consistent forced prompt is deferred with RQ5 (`specs/12`). |
| 3 | Report §V.5 says rejected decisions become `unverifiable`; the code dropped them, and a trial with no surviving decision scored as disqualified. | Small (1 dev trial with no decision; 398 trials with ≥1 dropped). | v2: `trial_score(..., n_total=)` / `score --v2` count missing criteria as `unverifiable`. Live demo uses v2 and shows "not assessed" criteria. |
| 4 | Report §VII.9.3 picks reasoning over reranking because it "does not break recall". Rung 4's low recall is the run being cut to top-100. | Argument void. On test, rung 4 vs 5 contamination is not distinguishable ($p=0.066$). | `src.rerank` now keeps the retrieval tail to depth 1,000 (`--no-tail` for the old behaviour). |
| 5 | Rerankers scored `retrieval_text()`, which excludes criteria — they never saw an exclusion criterion. | Rung 4 vs 5 mixes model size, information access and depth. | `--with-criteria` (baseline S3 in `specs/12`). |
| 6 | `official/P_10`, `official/recall_1000`, `official/recip_rank` used threshold rel > 0, counting EXCLUDED as relevant; TREC binary measures count only ELIGIBLE. | Affects those keys in result JSONs. The report's P@10 column already used eligible P@10. | `src/eval/metrics.py`: official binary measures at relevance level 2; nDCG still graded. |
| 7 | pytrec_eval and `_rank()` broke score ties differently. | P@10 and contamination@10 could look at different top-10 sets (e.g. dense, topic `2022_9`). | Runs re-scored by rank before pytrec_eval. |
| 8 | Strict score $(s-0.5u)/n$ is presented as a tunable weighting. | None: for surviving trials $s+u=n$, so ranking equals the satisfied ratio for any weight. | Documented in `aggregate.trial_score`. |
| 9 | Related work: TrialGPT (Jin et al., 2024) already labels criteria with "not enough information"/"not applicable" and cites evidence sentences; Jullien et al. (2024) already compare aggregation rules. | The three-state design and quote grounding are not new by themselves. | Contribution re-scoped in `specs/12`: a controlled criterion-level vs whole-trial comparison. |
| 10 | Contamination paradox (see "What is weaker than first reported" above). | Not established beyond pool coverage. | Supplementary-judgment study in `specs/12` §6. |
| 11 | Error-analysis shares (40% / 31% / 25%) come from regex and word-overlap rules (`scripts/phase11_error_analysis.py`), not human annotation. | Indicative only. | Evidence audit in `specs/12` §7. |

Dev-2021 numbers and per-phase detail: [`specs/03`](specs/03-lexical-retrieval.md)–[`specs/08`](specs/08-eligibility-reasoning.md).

## Setup

`rawdata/`, `data/`, `indexes/`, `runs/`, `results/`, `.venv/`, `.env` are gitignored and must be
rebuilt per machine.

```bash
cp .env.example .env                # fill in GEMINI_API_KEY_1 (+ _2, _3, ... optional), HF_DATASET_REPO
python -m src.fetch_data             # pulls rawdata/ from HF_DATASET_REPO
uv sync --inexact                    # never bare `uv sync` — see docs/decisions/data-fetch-recovery.md
PYTHONPATH=. .venv/bin/python -m src.corpus.build_db
PYTHONPATH=. .venv/bin/python -m src.retrieval.export_corpus
PYTHONPATH=. .venv/bin/python -m src.retrieval.build_index
```

Dense index (needed for hybrid/reasoning/demo, ~3.5h on an 8GB GPU, sharded/checkpointed):
```bash
PYTHONPATH=. .venv/bin/python -m src.dense.encode --self-test
for n in 0 1 2 3; do PYTHONPATH=. .venv/bin/python -m src.dense.encode \
    --model qwen3 --input data/jsonl/base --out indexes/dense/qwen3.base.npz --shard $n; done
PYTHONPATH=. .venv/bin/python -m src.dense.encode --model qwen3 --out indexes/dense/qwen3.base.npz --merge
```

Smoke test: `PYTHONPATH=. .venv/bin/python -m src.retrieval.bm25 --index indexes/bm25-base --year 2021 --out runs/bm25.dev.txt && PYTHONPATH=. .venv/bin/python -m src.eval.score runs/bm25.dev.txt --year 2021`

## Live demo

Hosted at https://trialmatch-rag.onrender.com.

Backend (`src/api/`) and frontend (`frontend/`) are separate deployables — split for independent
hosting, since the backend needs a GPU-capable host with `data/`/`indexes/` on disk while the
frontend is a plain static site that runs anywhere.

```bash
# backend — needs the DB + both indexes built and GEMINI_API_KEY_* set
PYTHONPATH=. .venv/bin/python -m uvicorn src.api.app:app --port 8000 --no-access-log

# frontend — any static file server; edit window.TRIALMATCH_API_BASE in
# frontend/index.html first if the backend isn't on http://localhost:8000
python -m http.server 8080 --directory frontend
```

Runs live for any typed-in narrative, streaming progress over SSE. By default
(`DEMO_REASONING=hybrid`) one whole-trial judgement (S4) ranks 10 retrieved trials, then the
criterion-level method (S5) explains the top 3; S5 never changes the ranking, and a card says so when
the two disagree. One search costs about 14 Gemini calls (`DEMO_TOP_N`, `DEMO_DETAIL_N`). S4 and S5
were evaluated separately in specs/12, not this combination. `whole` and `criterion` run one method
only. A free Gemini key allows 15 requests per minute, so on a single key a second search started
right after the first waits up to about a minute instead of failing. The hosted demo also replaces BM25 + dense retrieval with a live ClinicalTrials.gov search
(`DEMO_RETRIEVAL=ctgov`), because the indexes do not fit a 512 MB host.
Rate-limited/budget-capped (`src/api/quota.py`) — it's a real quota consumer. CORS is open by
default (`DEMO_CORS_ORIGINS` env var to restrict it). Decision support only, never a bare "eligible".

- **Privacy.** The narrative is sent as a `POST` body (`POST /match/stream`), never in the URL, and
  the uvicorn access log is off (`DEMO_ACCESS_LOG=1` to re-enable for debugging). The UI warns
  users not to enter real patient data, since the text goes to the Gemini API.
- **Recruitment status.** The corpus is the 2021-04-27 snapshot; the demo looks up each
  candidate's *current* status on the ClinicalTrials.gov API v2 (`src/api/ctgov.py`, only NCT ids
  are sent) and keeps trials open to patients today (recruiting, not yet recruiting, enrolling by
  invitation, expanded access available), scanning up to the top 300 fused candidates. If the
  registry is unreachable the results are shown unfiltered and labelled as snapshot status.
  `DEMO_RECRUITING_ONLY=0` disables the filter. This affects the demo only — the research ladder
  still scores the frozen snapshot.
- **Snapshot date** is shown on the page (`GET /meta`).

`Dockerfile` (repo root) builds the backend for deployment elsewhere — see its header comment for
the `docker build`/`docker run` commands and the volumes it expects (`data/`, `indexes/`).
