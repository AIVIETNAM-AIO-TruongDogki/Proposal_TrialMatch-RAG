# Human audit — annotation guideline (draft, freeze after the 30-pair pilot)

specs/12 §6 (supplementary judgments) and §7 (evidence audit). One annotator, non-expert: this is a
**human audit**, not clinical adjudication. The systems under test are LLM-based, so LLM labels alone
would be circular: the label of record is always the annotator's. To speed up the work, two models
outside the system under test (GPT-6.2-sol via Codex CLI, Claude Opus 5.5 via Claude Code CLI)
pre-label each item independently from the same guideline; `annotation/index.html` shows their
suggestions next to the item, and the annotator reviews every item and decides. The paper reports
the annotator's agreement with each model and with NIST, and discloses the possible anchoring.

## Blinding

- Work from `judgments_2022.json` / `evidence_audit_2022.json` in `annotation/index.html` only.
- Do **not** open `_key_judgments_2022.json` or `_key_evidence_2022.json`, the run files, the
  results JSON, or ClinicalTrials.gov pages for the trials until all labels are exported.
- Items are shuffled; 90 judged controls are mixed in unmarked. Output A/B order is random per pair.

## Task 1 — supplementary judgments (§6)

The TREC Clinical Trials label set, applied to the patient text and the trial as shown:

| Label | Use when |
|---|---|
| **E — eligible** | The trial targets this patient's condition and, as far as the text shows, the patient meets the inclusion criteria and no exclusion criterion applies. |
| **X — excluded** | The trial targets this patient's condition (or the patient would otherwise be a plausible candidate) but at least one criterion makes the patient ineligible: an inclusion criterion clearly not met, or an exclusion criterion clearly met. |
| **N — not relevant** | The trial is not for this patient's condition or situation at all (wrong disease, wrong population such as healthy volunteers only when the patient is ill, wrong age group by design). |

Rules:

1. **Missing information is not a violation.** If the patient text says nothing about a criterion
   (e.g. a lab value), treat it as possibly met. Only explicit contradictions make a patient `X`.
2. Age and sex limits count as criteria: a 70-year-old for an 18–65 trial on their disease is `X`.
3. Judge from the text shown — do not look things up.
4. Tick **uncertain** when two labels are defensible (typically `E` vs `X` on a vague criterion,
   or `X` vs `N` when the condition only partly matches). Still choose the more likely label.
5. Use the note box for the deciding criterion index when choosing `X` (e.g. `[7] prior chemo`).

## Task 2 — evidence audit (§7)

For each pair, two outputs (A, B) give a trial-level verdict (`ineligible` / `not ruled out`) with the
evidence they cite. For **each output**, answer yes/no:

| Check | Yes means |
|---|---|
| quote exists | every quoted span really appears in the patient text or trial criteria (paraphrase = no) |
| quote relevant | each quote is about the criterion it is attached to |
| quote sufficient | the cited evidence, taken together, is enough to justify the verdict |
| unstated inference | the verdict depends on something the patient text does not state |
| decisive missed | a criterion that settles eligibility was not cited (or was mislabelled) |

The unit compared between A and B is the **trial-level verdict and its support**, not individual
criteria.

## Pilot and freeze

1. Annotate the first 30 items of Task 1, then reread this guideline and write every rule you had to
   invent into this file. Commit it — that commit is the frozen guideline.
2. Re-label the 30 pilot items under the frozen guideline (they stay in the set).
3. Export labels regularly (`Export labels`) and commit the exported JSON under `annotation/labels/`.

Agreement with NIST is computed on the 90 controls only after all labels are exported
(`scripts/score_annotation.py`).
