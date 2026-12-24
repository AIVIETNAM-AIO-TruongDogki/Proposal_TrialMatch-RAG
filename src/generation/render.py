"""Phase 9 (spec) / Phase 10 (actually used) — render WITHOUT calling the LLM.

`specs/09-evidence-grounded-generation.md` specifies an LLM prose-polishing
step. This live demo deliberately SKIPS it: every request already costs 1
extraction + up to LIVE_TOP_N reasoning Gemini calls, and adding one more
call per trial for wording would double the quota cost of a feature that's
already quota-tight — see "Scope" in the plan.

The rest of specs/09 is STRUCTURE, not prose, and applies as a template:
  - step 3: `unverifiable` must show as an explanatory row, not an empty
    badge (invariant 1)
  - step 4: every claim carries its criterion citation (invariant 3)
  - step 5: language frames this as "decision support", never "eligible"
    (invariant 4)

Functions here only reshape data ALREADY produced by Phase 8
(`aggregate`/`reason`) and Phase 1 (`store`) into a dict for JSON over SSE —
no guessing, no text not already present in the source data.
"""

from __future__ import annotations

UNVERIFIABLE_NOTE = "cannot be determined from the available information"

LABEL_COPY = {
    "satisfied": "satisfied",
    "violated": "violated",
    "unverifiable": f"unverifiable — {UNVERIFIABLE_NOTE}",
}

DISCLAIMER = (
    "Decision support only — not a clinical eligibility determination. "
    "Review with a clinician or trial coordinator before acting on this output."
)


def criterion_row(d: dict) -> dict:
    """One criterion-table row, in the format already validated by `verify.check()` server-side."""
    return {
        "criterion_idx": d["criterion_idx"],
        "section": d.get("section", "unknown"),
        "label": d["label"],
        "label_display": LABEL_COPY.get(d["label"], d["label"]),
        "criterion_quote": d.get("criterion_quote", ""),
        "patient_evidence": d.get("patient_evidence", ""),
        "reasoning": d.get("reasoning", ""),
    }


def headline(n_criteria: int, n_satisfied: int, n_violated: int,
             n_not_assessed: int = 0) -> str:
    """Verdict WITH the verified fraction — never a verdict on its own.

    Measured on the Phase 9 dev sample: a trial where 9 of 71 criteria were
    verified still summarised as "potentially eligible", which reads as more
    confidence than the system has. Under the three-state design that verdict is
    correct (silence never disqualifies), so nothing here is a wrong label — the
    overstatement lives entirely in the wording. Carrying the count is the only
    fix that survives an automated check, since there is no error to detect.

    `n_criteria` is the trial's TOTAL criterion count, including criteria with
    no surviving decision (`n_not_assessed`). When nothing survived, there is
    no basis for any verdict, so the card says so instead of "potentially
    eligible — 0 of 0".
    """
    if n_criteria and n_not_assessed >= n_criteria:
        return (f"Not assessed — none of {n_criteria} criteria could be verified "
                f"— requires clinician review.")
    verdict = "Likely ineligible" if n_violated else "Potentially eligible"
    return (f"{verdict} — {n_satisfied + n_violated} of {n_criteria} criteria "
            f"verified — requires clinician review.")


def breakdown(decisions: list[dict], n_total: int | None = None,
              rejections: dict | None = None) -> dict:
    """Counts, headline and rows of an S5 (criterion-level) result.

    `decisions` is the verified output of `reason.run_batch_trial()`. No Gemini
    call happens here.

    `n_total` is the trial's total criterion count. Criteria without a
    surviving decision (skipped by the model, or a quote the verifier could
    not find in the source) are reported as `n_not_assessed`, with the
    verifier's reasons in `not_assessed_reasons`, rather than silently
    dropped from the count.
    """
    rows = [criterion_row(d) for d in sorted(decisions, key=lambda x: x["criterion_idx"])]
    n_vio = sum(1 for r in rows if r["label"] == "violated")
    n_unv = sum(1 for r in rows if r["label"] == "unverifiable")
    n_sat = sum(1 for r in rows if r["label"] == "satisfied")
    total = max(n_total if n_total is not None else len(rows), len(rows))
    n_na = total - len(rows)
    return {
        "headline": headline(total, n_sat, n_vio, n_na),
        "n_criteria": total,
        "n_satisfied": n_sat,
        "n_violated": n_vio,
        "n_unverifiable": n_unv,
        "n_not_assessed": n_na,
        "not_assessed_reasons": dict(rejections or {}),
        "criteria": rows,
    }


def _identity(trial: dict) -> dict:
    return {k: trial.get(k) or "" for k in ("nct_id", "title", "phase", "status")}


def trial_card(trial: dict, decisions: list[dict], score: float,
               n_total: int | None = None, rejections: dict | None = None) -> dict:
    """One ranked trial card from S5, ready to JSON-serialize over SSE.

    `trial` is a dict from `store.get_trial()`; see `breakdown` for the rest.
    """
    return {**_identity(trial), "mode": "criterion", "score": score,
            **breakdown(decisions, n_total, rejections)}


DECISION_COPY = {
    "likely_eligible": "Potentially eligible",
    "likely_ineligible": "Likely ineligible",
    "insufficient_information": "Insufficient information",
}


def whole_trial_card(trial: dict, rec: dict, crit: list[dict], score: float) -> dict:
    """Card for an S4 (whole-trial) judgement, from `whole_trial.judge()`.

    S4 returns one decision, a short rationale and up to five decisive criteria.
    A decisive criterion is shown only if both quotes passed the same verbatim
    checks as S5; the rest are counted in `n_decisive_unverified`. The rationale
    is the model's own wording and is NOT checked, so the UI must say so.
    """
    sections = {c["idx"]: c.get("section") or "unknown" for c in crit}
    cited = rec.get("decisive_criteria") or []
    decisive = [{"criterion_idx": it["criterion_idx"],
                 "section": sections[it["criterion_idx"]],
                 "effect": it.get("effect"),
                 "criterion_quote": it["criterion_quote"],
                 "patient_evidence": it["patient_evidence"]}
                for it, ok in zip(cited, rec.get("evidence_check") or [])
                if ok["idx_valid"] and ok["criterion_quote_ok"] and ok["patient_evidence_ok"]]
    valid = bool(rec.get("valid"))
    return {
        **_identity(trial), "mode": "whole", "score": score if valid else None,
        "decision": rec["decision"] if valid else None,
        "headline": DECISION_COPY[rec["decision"]] if valid else "Not assessed",
        "rationale": rec.get("rationale") or "",
        "decisive": decisive,
        "n_decisive_unverified": len(cited) - len(decisive),
        "n_criteria": len(crit),
    }


def trial_detail(nct_id: str, decisions: list[dict], n_total: int,
                 rejections: dict, whole_decision: str | None) -> dict:
    """S5 breakdown added to a card that S4 already ranked (demo mode "hybrid").

    The two methods judge independently and can disagree. `conflict` says so
    instead of hiding it; the ranking stays S4's either way.
    """
    out = {"nct_id": nct_id, **breakdown(decisions, n_total, rejections), "conflict": None}
    if whole_decision == "likely_ineligible":
        if not out["n_violated"]:
            out["conflict"] = "no_violation_found"
    elif whole_decision and out["n_violated"]:
        out["conflict"] = "violations_found"
    return out
