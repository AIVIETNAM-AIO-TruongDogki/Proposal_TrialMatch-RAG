[← specs index](README.md) · Phase 12 · prev: [11 — Ablation study, error analysis, write-up](11-ablation-writeup.md)

# Phase 12 — From engineering ladder to a controlled study (paper plan)

**Goal.** Turn the Phase 1–11 ladder into a paper-level study: one controlled research question, a
protocol frozen before any new number is seen, and claims scoped to what a retrospective benchmark can
support.

**Status.** Plan agreed 2026-12-14 (review by Claude + GPT-6.3-Astra, decisions by the team). This file is
the frozen hypothesis set; the configuration freeze happens later, at the end of week 2 (§10), and is
recorded by commit hash in this file.

**Amendment 1 — 2026-12-14, solo scope.** The project continues with **one person** (AI-assisted). The
plan is cut to a 5-week, short-paper scope: RQ5 dropped, full paper dropped, nice-to-have experiments
deferred, stability runs reduced, human annotation done by a single annotator validated against NIST
controls. Week 1 also finishes the web demo and the report errata, and week 2 ends with an explicit
off-ramp (§10). Changes are marked *(solo)* below.

**Amendment 2 — 2026-12-14, configuration freeze and dev outcome.** Recorded *before* any S4/S5 result
on 2022 or 2023 was computed.

- **Freeze.** Systems S0–S6, prompts and scoring are frozen at commit `6720e9b` (S4 prompt hash
  `b71d89e00b15`); later commits change analysis/reporting code only, never a system or prompt. The
  primary endpoint, H1/H2 directions, units and tests (§8) are unchanged.
- **Dev outcome (exploratory, 2021, `results/_s4_vs_s5.2021.json`).** S4 beats S5 v2 on eligible
  nDCG@10 (0.4758 vs 0.4209; diff −0.055, CI [−0.082, −0.028], p = 0.0002), on X/(E+X)@10
  (+0.046 against S5), on condensed nDCG@10, trial-level F1 (0.68 vs 0.62) and E-vs-X AUROC
  (0.77 vs 0.72), at ~7× fewer output tokens. S5's best aggregation rule is still strict (M4).
  S5 v2 vs S6 (age/sex filter, no LLM): +0.034, p = 0.098. Both H1 and H2 point **against** the
  predicted direction on dev. Per §9, nothing is re-tuned to change this: 2022 (retrospective) and
  2023 (confirmatory) run as frozen, and §8's outcome table decides the claim.
- **TREC 2023 facts (verified at ingest).** 451,538 trials; 40 questionnaire topics in 8 templates
  × 5; **37 judged** (topics 2, 11, 40 have no qrels); 33,870 qrels. The questionnaires state no age or
  sex, so S6 is vacuous on 2023 and is reported for 2021/2022 only.
- **2023 dense index (deviation, CPU-only machine).** Vectors are reused from the 2021 index for
  328,123 byte-identical trials; 45,011 edited trials keep their 2021 vector (stale); new or edited
  trials in the BM25 top-1000 union are encoded fresh (5,081); 73,323 new trials outside that union
  are absent from the dense index (BM25 can still retrieve them, RRF keeps them). This affects the
  2023 retrieval rungs only: S4 and S5 are compared on identical candidates. `scripts/dense_reuse.py`.
- **Order of work forced by API quota** (free tier, 500 requests/key/day): S4 on 2022 and S4/S5 on
  2023 may span several days; caches are resumable and every run is logged.

---

## 1. Positioning

- **Impact type: technical (IR / evaluation), with clinical motivation.** Topics are synthetic, labels are
  NIST assessor qrels, no clinician is in the loop and every endpoint is a ranking metric. The paper
  claims nothing about clinical outcomes (screening time, enrolment). Introduction may motivate with
  screening burden; conclusions speak only about ranking utility and auditability.
- **Target venue:** ECIR or SIGIR short paper (4 pages). *(solo)* The full-paper variant (8–9 pages) is
  deferred; reopen it only with a second annotator and the deferred experiments in §5.
- **Working title:** *Does Criterion-Level Reasoning Improve Clinical Trial Ranking? A Controlled
  Evaluation of Ranking Utility, Exclusion, and Evidence Support.*
- **Novelty is the controlled comparison, not the pipeline.** TrialGPT (Jin et al., 2024) already does
  criterion-level labels with a "not enough information" state and sentence-level evidence; Jullien et
  al. (2024) already compare aggregation rules. `conta@k` is a diagnostic, not a new metric:
  `conta@k = P_{E,X}@k − P_E@k`. Rename it **Excluded@k** in the paper.

## 2. Research questions

| | Question | Primary endpoint | Status |
|---|---|---|---|
| **RQ1** | Holding the LLM, patient text, criteria text and candidate set fixed, does **criterion-level** reasoning rank better than **whole-trial** scoring? | eligible nDCG@10 | confirmatory (H1) |
| **RQ2** | Does it lower the share of relevant-but-excluded trials in the top k? | `X/(E+X)@10`, ratio of sums | confirmatory (H2) |
| **RQ3** | Is the cited evidence actually supporting the decision (auditability)? | trial-level evidence-support rate, human audit | exploratory (H3) |
| **RQ4** | How much of "relevance↑ ⇒ excluded↑" survives once unjudged top-10 documents are judged? | change in Dense→Hybrid excluded gap | exploratory (H5) |
| RQ5 | Does a three-state label space reduce false exclusions? | selective accuracy, FN count | *(solo)* **dropped** — needs a fixed forced-choice ablation and criterion-level gold; the paper makes no claim that three states beat two |

Exploratory non-inferiority (H4): `H0: D1 ≤ −0.02` vs `HA: D1 > −0.02`, concluded only if the lower bound
of the two-sided 95% CI is above −0.02. With 50 topics and the observed paired SD (~0.16) power is ≈14%,
so H4 is expected to be inconclusive; the margin is **not** widened to buy power.

## 3. Data roles

| Collection | Role | Rule |
|---|---|---|
| TREC CT 2021 (75 topics) | development | all tuning, pilots, power estimate |
| TREC CT 2022 (50 topics) | retrospective evaluation + pool-bias study | already seen in Phase 11 — every new 2022 result is labelled retrospective |
| TREC CT 2023 | confirmatory, under distribution shift | qrels never used for development; questionnaire topics serialised as `field: value` in XML order, empty fields dropped, nothing imputed |

TREC 2023 uses its own corpus snapshot (2023-05-08) and questionnaire-style topics; the topic count is
reported inconsistently across sources (40 vs 50) — **verify counts and checksums at ingest**. If 2023
cannot be used, every conclusion is downgraded to "retrospective controlled evaluation" and no
independent confirmation is claimed.

## 4. Method v2 — fixes before any new run (dev only)

Audit findings, verified against code and caches on 2026-12-14:

| Finding | Where | Fix |
|---|---|---|
| Forced-choice branch reuses the system prompt that says `unverifiable` is the default → 27.4% of decisions rejected by the verifier vs 5.7% (866 vs 398 trials lose ≥1 decision). Binary macro-F1 gap is only 0.6855 vs 0.6831. | `reason.py` / `prompts/eligibility_system.txt` | separate, consistent forced prompt; report raw (pre-verifier) and verified outputs |
| A trial with no surviving decision is `DISQUALIFIED` — contradicts "missing information never disqualifies" | `aggregate.trial_score` | every criterion gets an entry; verifier failures become `unverifiable` with `failure_reason`; log `model_unverifiable` vs `verification_failed` separately |
| Rung-4 rerankers never see criteria text | `rerank.doc_texts` → `store.retrieval_text` | matched reranker run with criteria; report truncation |
| Rung-4 run truncated to top-100 → Recall@1000 artefact (§VII.9.3 argument is invalid) | rerank run writer | keep the retrieval tail to depth 1,000 in every system |
| `official/P_10` counts EXCLUDED (pytrec default threshold) | `eval/metrics.py` | official binary metrics at relevance level 2 |
| Tie-breaking may differ between run writer and evaluator (dense FP16, topic `2022_9`) | `eval/run_io`, `eval/metrics` | one deterministic tie-break everywhere |
| Strict score `(s − 0.5u)/n` ranks identically to `s/n` | `aggregate.trial_score` | write it as satisfied ratio after hard veto |
| Grounding check is verbatim match, not support | `reasoning/verify.py` | never describe substring verification as entailment |

Cache keys must include model, prompt, schema, input hash, corpus snapshot and candidate configuration.

## 5. Systems and experiments

| ID | System | Role |
|---|---|---|
| S0 | BM25 (crit_fields, prof_narr) | reference |
| S1 | Dense Qwen3 (base) | reference |
| S2 | Hybrid RRF (w_lex = 0.5) | candidate generator |
| S3 | MedCPT cross-encoder **with criteria** on S2 top-20 | matched conventional baseline |
| S4 | Gemini **whole-trial** score on S2 top-20 | **primary baseline** |
| S5 | Gemini **criterion-level v2** on S2 top-20 | **proposed** |
| S6 | Demographic (age/sex from XML) constraints + RRF | rule-based baseline |

S4 and S5 share model id, decoding settings, patient text, criteria text and metadata, candidate IDs,
tail policy and the requirement to quote evidence. S4 returns a score in [0,1], an overall decision, a
short rationale and key evidence, and may say information is missing. Calls, tokens, latency and failure
rate are logged per system.

**Must-have**

| # | Experiment | Estimated cost |
|---|---|---|
| M1 | Evaluation audit + §4 fixes; reproduce Phase 11 tables, explain every deviation | 0 API |
| M2 | S4 whole-trial baseline: dev pilot, then 2022 and 2023 | 1,400–2,500 calls |
| M3 | S3 matched reranker ± criteria; S6 demographic baseline | < 1 GPU-hour |
| M4 | Aggregation: strict / lenient / count / veto-only; disqualified policy (keep vs demote below tail); retrieval mixing {0, .25, .5, .75, 1}; depth N ∈ {10, 15, 20} — **dev only**, same tuning budget for S4 and S5 | 0 API (cache) |
| M5 | Pool sensitivity: raw, `X/J`, `X/(E+X)`, condensed lists, fully-judged-topic subset, swap analysis | 0 API |
| M6 | Stability: S4 and S5 re-run twice on *(solo)* **5** seeded dev topics; report variance, label agreement, top-10 overlap | ~400 calls |
| M7 | Human audits (§6, §7), *(solo)* single annotator | ~35–40 person-hours |

**Deferred *(solo)*:** fixed forced-choice re-run (only needed for RQ5); controlled evidence deletion;
TrialGPT-style adaptation on the same candidates; listwise Gemini (RankGPT-style); depth 20→40; a
quantized open model. None of these is needed for RQ1–RQ4 at short-paper scope.

**Dev selection rule.** Maximise eligible nDCG@10 on 2021; within 0.005, prefer lower Excluded@10, then
lower cost. Commit the final configuration table and prompts before evaluating on 2022/2023.

## 6. Supplementary judgment study (RQ4)

- Pool: union of unjudged top-10 pairs on 2022 from S1, S2, S4, S5 (currently 139 + 44 + 55 before
  de-duplication and before S4) plus **90 judged controls** (30 per NIST label).
- Pilot 30 pairs → freeze the guideline → annotate blind to system, rank, prediction and NIST label
  (shuffle pairs; controls mixed in unmarked). Labels `E` / `X` / `not_relevant` + `uncertain` flag.
- *(solo)* **Single annotator.** Validity is measured against NIST on the 90 controls (raw agreement,
  Cohen's κ vs NIST, class-wise F1, confusion matrix), not by inter-annotator κ. If a second person is
  available for 1–2 days, double-annotate ~100 pairs (incl. 30 controls) and report κ between them.
- **No LLM as annotator.** The systems under test are LLM-based, so LLM labels would be circular.
- Report the `uncertain` rate. NIST qrels stay the primary evaluation; the new labels are published
  separately as *supplementary judgments*, with sensitivity bounds (uncertain → E vs → X). Non-expert
  annotation ⇒ the study is called a *human audit*, not clinical adjudication.

## 7. Evidence audit (RQ3)

100 shared patient–trial pairs of S4 and S5, stratified by E/X/other and by S4–S5 disagreement, outputs
shown in random order. Per output: quote exists · quote relevant · quote sufficient · inference from
unstated information · decisive criterion missed. Unit of comparison is the **trial-level** decision;
criterion-level diagnostics are reported for S5 only.

## 8. Statistical analysis

- Unit of analysis: topic (2022) / questionnaire template group (2023). Trials are never independent
  observations.
- Confirmatory family = H1, H2 on 2023: two-sided paired randomization test, 100,000 permutations, seed
  `20261214`; on 2023, swap at template-group level (enumerate all `2^G` swaps when feasible) with
  per-topic and leave-one-template-out as sensitivity. Family-wise α = 0.05, **Holm**. A hypothesis is
  confirmed only in the predicted direction and past the adjusted threshold.
- Paired bootstrap 95% CIs (20,000 resamples) for every effect; exploratory results carry effect size,
  CI and an unadjusted p, labelled exploratory. A non-significant superiority test is never read as
  equivalence.
- Re-estimate the paired SD and power on the dev pilot before the configuration freeze.

**Outcome → claim (decided now, RQ unchanged in every case)**

| Outcome | Claim |
|---|---|
| H1 passes | decomposition improves ranking under a controlled comparison |
| only H2 passes | benefit limited to excluded exposure |
| H1 fails, H4 passes | exploratory non-inferiority; value argued via RQ3 |
| S4 ≥ S5 on ranking, S5 better evidence | trade-off: ranking vs auditability vs cost |
| S4 wins ranking and evidence | negative result on the value of decomposition |
| CIs too wide | insufficient evidence; report effect sizes and uncertainty |

## 9. Stopping and amendment rules

- Primary run = first valid run under this protocol. Transient API errors: up to 3 retries, then the
  pre-defined fallback (criterion → `unverifiable`), logged as a failure.
- No topic is dropped for low scores or missing judgments; no early stopping on significance; the
  primary endpoint is never changed after results are seen.
- If the model id is retired or changes behaviour mid-study, pause the affected comparison and record a
  dated amendment in this file before continuing. Every post-hoc analysis is dated and labelled
  exploratory.

## 10. Timeline *(solo)* — 5 weeks, 1 person, AI-assisted

AI assistance roughly doubles speed on code, analysis and writing only. It does not shorten API quota,
GPU time or human annotation, and every AI-produced change still has to be checked (tests, re-derived
numbers). The estimate below already accounts for that.

| Week | Work | Gate |
|---|---|---|
| **1** | **Finish the demo:** end-to-end run on the full-data machine (POST/SSE, live status filter; raise `ctgov` pool to ~1000 if top-300 often yields < 5 open trials); show criteria rejected by the verifier instead of dropping them silently (the demo passes `rejections={}` and counts only kept decisions in "X of N verified"); show "not assessed" for a trial with no surviving decision instead of ranking it as disqualified; deploy (`DEMO_CORS_ORIGINS`). **Report errata** (see §11). **§4 fixes** in code (missing → `unverifiable`, official binary metrics at level 2, retrieval tail to 1,000, one tie-break). | demo runs live end to end; report and code agree |
| **2** | M1 reproduce Phase 11 tables under v2; **M2 S4 on dev** (+ pilot SD/power); M3 S3-with-criteria + S6; M4 aggregation/demote ablations from cache; M5 pool sensitivity (0 API); ingest TREC 2023 (verify topic count) and build its indexes (5–8 GPU-h) | **configuration freeze** — `6720e9b` (Amendment 2) — and **off-ramp** |
| **3** | S4 and S5 on 2022 and 2023; M6 stability (5 topics); randomization + Holm, bootstrap CIs, cost table | RQ1/RQ2 answered |
| **4** | §7 evidence audit (100 pairs, ~10 h); §6 supplementary judgments (~240 pairs + 90 controls, ~25–30 h) | RQ3/RQ4 exploratory results |
| **5** | Short paper (4 pages), figures, artefact packaging, reproducibility check | draft ready |

**Off-ramp (end of week 2).** If time or energy runs out, stop here: the project is complete as a
system with a working live demo, a corrected report, the v2 fixes, and the S4 whole-trial baseline on
dev — enough to answer the question a reader asks first. Weeks 3–5 are the paper.

## 11. Deliverables

- *(solo, week 1)* Working live demo, deployed.
- *(solo, week 1)* **Errata** section in the report and README: "Macro F1" in README is binary F1 with
  ELIGIBLE as positive class; §VII.9.3's "does not break recall" argument is void (rung-4 recall is a
  truncation artefact); the forced-choice ablation is confounded by the shared prompt (27.4% vs 5.7%
  verifier rejections; binary macro-F1 0.6831 vs 0.6855); rerankers never saw criteria text;
  `official/P_10` counts EXCLUDED; related work corrected for TrialGPT's "not enough information"
  label and sentence-level evidence.
- `specs/12-paper-plan.md` (this file) with the configuration-freeze hash filled in.
- TREC-format runs, per-topic scores, raw and verified decisions, prompt/config hashes, token usage.
- Supplementary judgments + guideline + adjudication log; evidence-audit sheet.
- Paper (short): Table 1 (S0–S6 on 2022 and 2023), Table 2 (S4 vs S5: paired effects, CIs, cost,
  evidence support), Figure 1 (excluded-exposure gap before/after supplementary judgments).

**Exit criterion.** *Project:* the off-ramp state of §10 holds (live demo, errata, v2 fixes, S4 on dev).
*Paper:* H1 and H2 have a confirmatory answer on 2023 (or are explicitly downgraded to retrospective per
§3), every number in the paper traces to a committed run file, and every claim in the abstract maps to a
row of the outcome table in §8.

**Reading.** Jin et al. 2024 (TrialGPT); Jullien et al. 2024; TREC CT 2022 and 2023 overviews; Buckley &
Voorhees 2004 (incomplete judgments); Sakai 2007 (discriminative power); TREC Health Misinformation 2021
(helpful/harmful evaluation).

---
[← specs index](README.md) · prev: [11 — Ablation study, error analysis, write-up](11-ablation-writeup.md)
