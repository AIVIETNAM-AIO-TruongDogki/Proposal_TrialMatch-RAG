# Does Decomposing Eligibility Help? A Controlled Comparison of Criterion-Level and Whole-Trial LLM Reasoning for Clinical Trial Retrieval

*Draft. Every number below comes from `paper/tables.md`,
which `scripts/paper_tables.py` generates from committed results files, or from
`results/_sensitivity.2023.json`.*

## Abstract

Large language models (LLMs) are increasingly used to re-rank clinical trials for a patient by
judging eligibility one criterion at a time. Decomposition is attractive because each decision can
cite the criterion and the patient text it rests on, but whether it ranks better than asking the
same model for one judgement over the whole trial has not been tested with everything else held
fixed. We compare the two on TREC Clinical Trials 2021 to 2023 with the same model
(gemini-3.5-flash-lite), patient text, criteria text, candidate set and evidence rules. On the 75
development topics, whole-trial scoring outperformed criterion-level scoring on eligible nDCG@10
(0.4758 against 0.4209; difference −0.055, 95% CI −0.082 to −0.028) and placed fewer
relevant-but-excluded trials in the top 10, while producing 7 times fewer output tokens. The
criterion-level system did not differ significantly from a rule that only checks age and sex.
The same ordering held on the 50 TREC 2022 topics (−0.035, 95% CI −0.067 to −0.003). On the
preregistered 2023 test, 37 topics in 8 condition templates, whole-trial scoring again ranked
higher (0.4852 against 0.4455; difference −0.040, 95% CI −0.087 to 0.005), so neither hypothesis
in favour of decomposition was confirmed (Holm-adjusted p = 0.31 for both). Both forms of LLM
reading improved on the hybrid retriever in every year. We release runs, decisions, prompts and a
resumable pipeline.

## 1 Introduction

Matching a patient to clinical trials is a retrieval problem with an unusual relevance condition.
A trial can address exactly the patient's disease and still be the wrong answer, because one
exclusion criterion rules the patient out. The TREC Clinical Trials track encodes this distinction
in its judgments: a trial is *eligible*, *excluded* (relevant, but the patient fails a criterion)
or *not relevant* [1, 2, 3]. Standard relevance rankers do not see the distinction, and in our own
system every gain in topical retrieval quality also raised the share of excluded trials in the
top 10.

The prevailing remedy is to let an LLM read the eligibility criteria. TrialGPT [4] labels each
criterion for a patient and then aggregates the labels into a trial score; our earlier pipeline
did the same with three labels (satisfied, violated, unverifiable), verbatim evidence quotes and a
strict aggregation rule. Reported gains of such systems are measured against retrieval baselines
that do not read criteria at all. They therefore confound two changes: reading the criteria, and
decomposing the judgement into per-criterion decisions. A reader who wants to know whether the
decomposition is what helps needs a baseline that reads the same criteria with the same model and
returns one judgement per trial.

This paper provides that comparison. We make three contributions:

- a controlled comparison of criterion-level (S5) and whole-trial (S4) LLM eligibility scoring on
  identical candidates, with a configuration frozen before the held-out years were scored and a
  pre-specified confirmatory test on TREC 2023;
- two inexpensive reference points, a structured age-and-sex filter (S6) and a cross-encoder given
  the criteria text (S3), which bound how much of any gain requires an LLM at all;
- an excluded-exposure measure, X/(E+X)@10, that conditions on judged documents, and an audit
  of unjudged pairs and of the cited evidence, labelled with LLM assistance and disclosed as such.

Section 2 places the work against prior trial-matching systems. Section 3 defines the systems,
Section 4 the data and the evaluation protocol, and Section 5 reports the results.

## 2 Related work

The TREC Clinical Trials track ran from 2021 to 2023 with synthetic patient descriptions, free-text
admission notes in 2021 and 2022 [1, 2] and disease-specific questionnaires in 2023 [3]. Most
participating systems combined lexical retrieval with neural re-ranking; several used trial
criteria as part of the indexed text.

Jin et al. [4] introduce TrialGPT, which predicts a label for every criterion, including a
"not enough information" label, together with sentence-level evidence, and then asks the LLM to
aggregate the criterion predictions into relevance and eligibility scores. Our criterion-level
system follows the same decomposition with verbatim quotes checked by string matching. Neither
TrialGPT nor our earlier report compared the decomposition against a whole-trial judgement by the
same model on the same candidates, which is the comparison we add.

Retrieval components follow established practice: BM25 [5] through Pyserini [6], a general-purpose
dense embedder (Qwen3-Embedding-0.6B [7]), reciprocal rank fusion [8], and the MedCPT
cross-encoder [9]. For evaluation under incomplete judgments we use bpref [10] and condensed lists
[11], and paired randomization tests [12] with Holm's correction [13].

## 3 Systems

All systems re-rank one candidate list per patient. Systems that call an LLM re-rank only the top
20 candidates of that list and keep the remaining order unchanged; ties keep the retrieval order.

**Retrieval (S0 to S2).** S0 is BM25 (k1 = 1.8, b = 1.0) over an index of title, conditions,
summary, interventions, MeSH terms, keywords and criteria, with title and conditions repeated three
times. Its query is the patient text together with a structured profile extracted by the LLM. S1
encodes each trial in 320-word chunks with a 40-word overlap and scores a trial by its best chunk.
S2 fuses S0 and S1 by reciprocal rank fusion (k = 60). S2 is the candidate list for every system
below.

**Cross-encoder with criteria (S3).** MedCPT re-scores the top 100 candidates of S2 from the patient
text and the trial text with its criteria appended, truncated to 512 tokens; ranks 101 to 1000 keep
the order of S2.

**Whole-trial LLM (S4).** One call per patient and trial. The prompt contains the patient text and
the full numbered criteria list and asks for an eligibility score in [0, 1], a decision
(likely eligible, likely ineligible, insufficient information), up to five decisive criteria, each
with a verbatim criterion quote and a verbatim patient quote, and a short rationale. The evidence
rules are copied from S5: missing information is not a violation, and quotes must be verbatim. The
top 20 are ordered by score. An output that cannot be parsed scores 0.5.

**Criterion-level LLM (S5).** One call per trial and batch of up to 30 criteria. The model labels
every criterion satisfied, violated or unverifiable and quotes the criterion and the patient text.
A verifier drops any decision whose criterion quote is not a substring of that criterion or whose
patient quote is not a substring of the patient text, after whitespace normalisation and
lower-casing; an unverifiable label may omit the patient quote. The strict rule scores a trial 0
if any surviving decision is a violation and otherwise ranks it by the fraction of satisfied
criteria. In version 2, which we use throughout, a criterion whose decision was dropped counts as
unverifiable rather than disappearing from the denominator, and a trial whose decisions were all
dropped is no longer disqualified. Version 1 is the configuration published in our earlier report
and is shown for reference.

**Structured filter (S6).** Among the top 20, a trial is moved below all candidates if the patient's
extracted age falls outside the trial's registered age limits or the trial is restricted to the
other sex. Unknown values never trigger the rule. S6 makes no LLM call at query time beyond the
profile extraction already used by S0.

**Demote variants.** For S4 and S5 we also report a variant that moves disqualified trials (S5: any
violation; S4: likely ineligible) below the whole candidate list rather than to the bottom of the
reasoned window.

## 4 Data and evaluation

**Data roles.** TREC 2021 (75 topics) is the development set; every choice in Section 3 was made on
it. TREC 2022 (50 topics) is retrospective: our earlier report had scored a previous configuration
on it once. TREC 2023 is confirmatory. Its corpus is a separate snapshot of 451,538 trials; its 40
questionnaire topics come from 8 condition templates of 5 topics each, and 37 have judgments. We
serialise each questionnaire as `field: value` lines in document order and drop empty fields. The
questionnaires state neither age nor sex, so S6 is not applicable in 2023.

**Freeze.** Systems, prompts and scoring were frozen at commit `6720e9b` after the development
comparison and before any S4 or S5 output existed for 2022 or 2023. Later changes touch analysis
code only.

**Metrics.** The primary endpoint is nDCG@10 with only ELIGIBLE counted as relevant (eligible
nDCG@10). The secondary endpoint is the share of EXCLUDED among judged-relevant trials in the top
10, X/(E+X)@10, computed as a ratio of sums over topics; it does not reward a system for surfacing
unjudged trials. We also report the official graded nDCG@10, judged@10, nDCG@10 on condensed lists
and bpref.

**Hypotheses and tests.** H1 states that S5 exceeds S4 on eligible nDCG@10; H2 that S5 has a lower
X/(E+X)@10. The unit of analysis is the topic in 2021 and 2022 and the template group in 2023,
because the five questionnaires of one template share their candidate trials. We use two-sided
paired randomization tests that swap the two systems' outputs within whole units, exact over all
2^8 swaps in 2023 and with 100,000 Monte Carlo draws otherwise, and Holm's correction over H1 and
H2. A hypothesis is confirmed only in the predicted direction at adjusted p < 0.05. Confidence
intervals come from a paired bootstrap with 20,000 resamples of units. Results on 2021 and 2022
are exploratory and retrospective respectively.

**Deviations.** Two deviations follow from a CPU-only machine and are reported here. The 2022 S1
and S2 runs were regenerated with queries encoded on CPU; they differ from the published runs by
at most 0.004 eligible nDCG@10, and every 2022 system in this paper uses the regenerated runs. The
2023 dense index reuses the 2021 vectors of 328,123 trials whose text is unchanged and of 45,011
edited trials, encodes the 5,081 new or edited trials that appear in the BM25 top 1000, and omits
73,323 new trials outside it. This affects S1 to S3 in 2023 only; S4 and S5 are compared on the
same candidates.

## 5 Results

### 5.1 Development set (exploratory)

Table 1 (2021) lists every system on the same candidates. Reading the criteria with an LLM helped
in both forms: S4 raised eligible nDCG@10 from 0.3506 to 0.4758 and S5 to 0.4209. The whole-trial
judgement, however, outperformed the criterion-level one on every measure we report. The
difference in eligible nDCG@10 was −0.055 (95% CI −0.082 to −0.028, Holm-adjusted p = 0.0005), and
S5 left more excluded trials in the top 10 (X/(E+X)@10 0.418 against 0.372, adjusted p = 0.0009).
Both point against the predicted direction of H1 and H2.

The gap is not an artefact of unjudged documents. Both systems had a similar judged@10 (0.825 and
0.831), and on condensed lists the difference remained −0.044 (95% CI −0.069 to −0.019).

S5 also classified trials worse. Taking ELIGIBLE as the positive class over the 1,183 judged
patient–trial pairs, S4 reached an F1 of 0.682 against 0.622, and its raw scores separated eligible
from excluded trials with an AUROC of 0.772 against 0.719 (Table 3). The aggregation rule does not
explain the gap: the strict rule was the best of the three we tried for S5 (Table 1), and moving
disqualified trials below the candidate list lowered eligible nDCG@10 for both systems.

The criterion-level system did little better than the structured filter. S6 raised eligible
nDCG@10 from 0.3506 to 0.3872 by moving 280 trials, of which 126 were judged excluded and 11
eligible. Against S6, S5 gained 0.034 (95% CI −0.005 to 0.074, p = 0.100), while S4 gained 0.089
(95% CI 0.053 to 0.125).

Cost favoured S4 by a wide margin. S5 needed 1,633 calls and produced 2.03 million output tokens
for 1,499 pairs; S4 needed 1,498 calls and 0.29 million output tokens. In S5, 59.7% of all
criterion decisions were unverifiable and 5.7% of decisions failed verification. S4 cited 1.6
decisive criteria per trial on average, and 99.8% of its criterion quotes and 98.6% of its patient
quotes passed the same string checks.

### 5.2 TREC 2022 (retrospective)

The 2022 topics reproduced the development ordering (Table 1, 2022). Both LLM systems improved on
the hybrid base, S4 by 0.102 eligible nDCG@10 (95% CI 0.057 to 0.149) and S5 by 0.067 (95% CI
0.023 to 0.113), and both lowered X/(E+X)@10, from 0.391 to 0.222 and 0.267 respectively. S5
ranked below S4 by 0.035 (95% CI −0.067 to −0.003). After Holm adjustment over the two hypothesis
measures the difference was not significant (p = 0.079), nor was the higher share of excluded
trials in S5's top 10 (+0.045, 95% CI −0.006 to 0.095, p = 0.097).

The retrieval baselines behaved as on the development set. MedCPT re-ranking with the criteria
appended (S3) raised eligible nDCG@10 from 0.4031 to 0.4317, and the age and sex filter (S6) to
0.4501. S5 did not differ significantly from S6 (+0.020, 95% CI −0.022 to 0.064, p = 0.36).
S4 again classified judged pairs better, with an F1 of 0.718 against 0.650 and an AUROC between
eligible and excluded trials of 0.791 against 0.739, at 171,208 output tokens against 1.12 million
(Table 3).

### 5.3 TREC 2023 (confirmatory)

On the 37 judged 2023 topics, S4 reached an eligible nDCG@10 of 0.4852 and S5 of 0.4455
(Table 1, 2023). The difference, −0.040 (95% CI −0.087 to 0.005), lies opposite to the direction
H1 predicted, as does the difference in X/(E+X)@10 (+0.030, 95% CI −0.018 to 0.076) for H2. With
8 template groups the exact randomization test has 256 arrangements; the unadjusted p-values were
0.156 and 0.297 and the Holm-adjusted values 0.31 for both. Neither hypothesis is confirmed.

The direction did not depend on the unit of analysis or on any single template
(`results/_sensitivity.2023.json`). With the topic as unit the difference in eligible nDCG@10 had
a 95% CI of −0.084 to 0.003 (p = 0.089), and leaving out one template at a time gave differences
from −0.054 (without anxiety) to −0.022 (without sickle cell anaemia), all favouring S4.

Unlike 2021 and 2022, the two systems classified judged pairs about equally on 2023. S5 had the
higher F1 (0.657 against 0.625), and the AUROC was 0.756 for both. Both improved on the hybrid
base, S4 by 0.101 eligible nDCG@10 (95% CI 0.028 to 0.181) and S5 by 0.061 (95% CI −0.022 to
0.150). MedCPT with criteria lowered eligible nDCG@10 slightly, from 0.3846 to 0.3682. S5 again
produced about 7 times as many output tokens as S4 (922,428 against 131,847). In S5, 98.4% of
decisions survived verification; 99.6% of S4's criterion quotes and 99.9% of its patient quotes
passed the string checks.

### 5.4 Audit of unjudged pairs and cited evidence

**Supplementary judgments.** One annotator labelled 263 of 264 top-10 pairs of S1, S2, S4 and S5 on
2022 (one pair was left unlabelled), 90 of them NIST-judged controls mixed in blind. Before labelling,
two LLMs outside the systems under test (GPT-6.2-sol through the Codex CLI and Claude Opus 5.5
through the Claude Code CLI) each pre-labelled every pair, and the annotator saw both suggestions.
On the controls the annotator agreed with NIST on 77.8% of pairs (Cohen's kappa 0.667); most
disagreements were pairs the annotator called eligible that NIST judged not relevant (7) or excluded
(4). The labels follow the suggestions closely: the annotator matched Codex on 92.4% of pairs and
Claude on 98.5%, chose the shared label on all 239 pairs where the two models agreed, and sided with
Claude on 20 of the 24 pairs where they disagreed. We therefore treat these labels as a
human-checked LLM consensus, not as independent human judgments. Adding them to the NIST qrels
raises judged coverage of the top 10 to at least 99.8% for every system and leaves the ordering
unchanged: eligible nDCG@10 is 0.546 for S4, 0.520 for S5, 0.423 for S2 and 0.429 for S1 (NIST
only: 0.505, 0.471, 0.403, 0.362). X/(E+X)@10 remains lower for S4 (0.229) than for S5 (0.264).

**Evidence audit.** The audit of the evidence cited by S4 and S5 on 100 shared pairs, with system
identity hidden, was labelled mainly by LLMs. The annotator labelled 4 pairs. For the remaining
96 pairs, each of the ten yes/no checks took the shared answer of Codex and Claude where they agreed
(826 checks) and otherwise the answer of a third model, Gemini 4 Neon at high thinking level,
shown only the disputed checks (134 checks). On the 99 pairs with a complete key, quotes existed
verbatim in every case for both systems. S4's quotes bore on the attached criterion more often
(94.9% against 73.7%) and were more often sufficient for the verdict (63.6% against 43.4%), and S4
missed a decisive criterion less often (16.2% against 37.4%). S4 relied more often on a fact the
patient description does not state (23.2% against 9.1%). These rates describe LLM judgments of the
evidence and should be read as such.

## 6 Discussion

Across three collections the decomposition did not pay for itself. The development result was
significant, the 2022 and 2023 differences were not after adjustment, and all three point the same
way. On the development set, a single judgement over the whole
criteria list ranked better, classified better and cost less, under the same model, inputs and
evidence rules. One reading consistent with the per-criterion output is that most criteria cannot
be decided from a short patient description: 59.7% were unverifiable, so the satisfied fraction
that orders S5's top 20 rests on a minority of criteria and treats them as interchangeable. A
whole-trial judgement can weight the few criteria that matter, such as the target condition or a
prior treatment, and S4's higher official nDCG@10 in every year (0.596 against 0.550 on 2021,
0.629 against 0.609 on 2023) suggests that it also judges topical fit better. We did not test this
mechanism directly.

The 2023 test was underpowered for a difference of this size. With 8 template groups the smallest
attainable two-sided p-value is 1/128, and after Holm adjustment the observed differences could not
have reached significance unless nearly every template favoured the same system by a wide margin.
The confirmatory result therefore rules out a large advantage for decomposition rather than
establishing an advantage for whole-trial scoring. The pooled evidence, one significant and two
non-significant differences of similar size in the same direction, favours the simpler system.

The value usually claimed for decomposition is auditability. S4 already returns verbatim evidence
for its decisive criteria, and its quotes passed the string checks at a higher rate than S5's
decisions. In the evidence audit (Section 5.4), S4's quotes were also more often relevant and
sufficient, and S4 missed decisive criteria less often, at the cost of more inferences from facts
the patient description does not state.

Our earlier report attributed the drop in excluded trials to criterion-level reasoning. The
comparison here locates that gain in reading the criteria with an LLM, not in decomposing the
judgement.

**Limitations.** All LLM results use one model at temperature 0 and one prompt per system; S4 had
no prompt iteration beyond mirroring the S5 rules, which, if anything, disadvantages it. Patient
descriptions are synthetic, and the audit is not clinical adjudication: the supplementary judgments
come from one non-expert annotator whose labels track the LLM pre-labels almost exactly, and the
evidence audit was labelled almost entirely by LLMs. The 2023 dense index omits trials outside the BM25 top
1000, which affects the shared candidate set but not the S4 and S5 comparison.

## 7 Conclusion

Holding the model, inputs, candidates and evidence rules fixed, we found no case in which judging
eligibility criterion by criterion ranked clinical trials better than one judgement over the whole
criteria list. The preregistered 2023 test did not confirm either hypothesis in favour of
decomposition, and the whole-trial system was ahead in all three collections while producing about
one seventh of the output tokens and citing evidence that passed the same verbatim checks. Reading
the eligibility criteria with an LLM, rather than decomposing the judgement, accounts for the gain
over topical retrieval. Systems that adopt criterion-level reasoning for its auditability should
weigh that benefit against its cost in ranking quality and computation.

## References

[1] K. Roberts, D. Demner-Fushman, E. M. Voorhees, S. Bedrick, W. R. Hersh. Overview of the TREC
2021 Clinical Trials Track. TREC 2021.
[2] K. Roberts, D. Demner-Fushman, E. M. Voorhees, S. Bedrick, W. R. Hersh. Overview of the TREC
2022 Clinical Trials Track. TREC 2022.
[3] Overview of the TREC 2023 Clinical Trials Track. TREC 2023. **[verify author list]**
[4] Q. Jin, Z. Wang, C. S. Floudas, et al. Matching patients to clinical trials with large language
models. Nature Communications, 2024.
[5] S. Robertson, H. Zaragoza. The probabilistic relevance framework: BM25 and beyond. Foundations
and Trends in Information Retrieval, 2009.
[6] J. Lin, X. Ma, S.-C. Lin, J.-H. Yang, R. Pradeep, R. Nogueira. Pyserini: A Python toolkit for
reproducible information retrieval research with sparse and dense representations. SIGIR 2021.
[7] Y. Zhang et al. Qwen3 Embedding: Advancing text embedding and reranking through foundation
models. arXiv:2506.05176, 2025.
[8] G. V. Cormack, C. L. A. Clarke, S. Buettcher. Reciprocal rank fusion outperforms Condorcet and
individual rank learning methods. SIGIR 2009.
[9] Q. Jin, W. Kim, Q. Chen, et al. MedCPT: Contrastive pre-trained transformers with large-scale
PubMed search logs for zero-shot biomedical information retrieval. Bioinformatics, 2023.
[10] C. Buckley, E. M. Voorhees. Retrieval evaluation with incomplete information. SIGIR 2004.
[11] T. Sakai. Alternatives to bpref. SIGIR 2007.
[12] M. D. Smucker, J. Allan, B. Carterette. A comparison of statistical significance tests for
information retrieval evaluation. CIKM 2007.
[13] S. Holm. A simple sequentially rejective multiple test procedure. Scandinavian Journal of
Statistics, 1979.
