---
title: TrialMatch-RAG
emoji: 🩺
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Eligibility-aware clinical trial matching (research demo)
---

# TrialMatch-RAG — live research demo

Type a synthetic patient description; the demo retrieves candidate trials (BM25 + dense
retrieval over a 2021-04-27 ClinicalTrials.gov snapshot, TREC Clinical Trials corpus), keeps
trials whose **current** status on ClinicalTrials.gov is open, and has an LLM check each
eligibility criterion with verbatim, string-checked evidence.

**Research prototype, not medical advice.** Do not enter real patient data: the text is sent
to the Gemini API. The narrative is sent in a POST body and request logging is off. Usage is
capped per day.

Code, evaluation and the controlled study behind this demo: see the project repository.
