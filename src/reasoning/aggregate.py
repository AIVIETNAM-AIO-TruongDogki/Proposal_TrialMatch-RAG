"""Phase 8 step 5 — aggregate criterion-level decisions into a TRIAL-level decision.

The aggregation rule is a named, swappable parameter, not a hidden implementation
detail — it directly shapes the headline number, and Phase 11 ablates it. Treat
`unverifiable` as neither a pass nor a violation: it demotes a trial's rank but
never disqualifies it (collapsing it into `violated` would be a binary rule
wearing three-state clothing).
"""

from __future__ import annotations

import re

RULES = ("strict", "lenient", "count")

DISQUALIFIED = 0.0    # disqualified — a value no other trial's score reaches
_MIN = 1e-6           # floor for a trial that is NOT disqualified

# A criterion opening with a negation is functionally exclusionary even when
# the source has no "Exclusion Criteria:" header (older NCI-style trials list
# both under one header, e.g. "PATIENT CHARACTERISTICS:"). The parser tags
# these `unknown`, which is structurally correct but semantically wrong for
# `lenient`, which then misses real exclusion criteria.
_NEG_LEAD_RE = re.compile(r"^\s*(?:no|not|none|without|absence of|free of)\b", re.I)


def effective_section(d: dict) -> str | None:
    """Section used for aggregation — infers exclusion from negation when the parser tags `unknown`.

    Kept separate from the DB's `section` (a structural fact, not a semantic
    guess) so Phase 11 can ablate this inference via
    `trial_score(..., infer_section=False)`. Reads `criterion_quote` rather
    than the raw criterion text so this stays DB-free.
    """
    sec = d.get("section")
    if sec in ("inclusion", "exclusion"):
        return sec
    if _NEG_LEAD_RE.match(d.get("criterion_quote") or ""):
        return "exclusion"
    return sec


def _spread(raw: float, lo: float, hi: float) -> float:
    """Linearly rescale `raw` into [_MIN, 1] — monotonic, never touches 0.

    The old `max(base - penalty, 1e-6)` went negative whenever unv > 2*sat,
    collapsing most trials to the same floor score and erasing the ranking.
    """
    z = (raw - lo) / (hi - lo)
    return _MIN + (1.0 - _MIN) * min(max(z, 0.0), 1.0)


def trial_score(decisions: list[dict], rule: str = "strict",
                infer_section: bool = True, n_total: int | None = None) -> float:
    """Ranking score for one trial from its verified criterion-level decisions.

    strict  — any `violated` decision (any section) disqualifies the trial;
              otherwise rank by more `satisfied`, fewer `unverifiable`.
    lenient — only an EXCLUSION-criterion `violated` disqualifies; violating an
              inclusion criterion only costs points (matches clinical practice).
    count   — no disqualification, ranks purely by satisfied ratio; the
              no-penalty baseline for measuring what the other rules add.

    `infer_section=False` disables the negation-based section inference, to
    ablate how much of `lenient`'s behavior it accounts for.

    `n_total` (method v2, specs/12 §4) is the trial's TOTAL criterion count.
    A criterion with no surviving decision — the model skipped it, or the
    verifier rejected its quote — then counts as `unverifiable` instead of
    vanishing from the denominator, and a trial with no surviving decision at
    all is no longer disqualified: missing information never disqualifies.
    Left as None (v1, the Phase 8/11 numbers), only surviving decisions count
    and an empty list is DISQUALIFIED, exactly as before.

    Under `strict`, a surviving trial has sat + unv = n, so
    (sat - 0.5*unv)/n = 1.5*(sat/n) - 0.5: the ranking is the satisfied ratio.
    """
    missing = max(0, n_total - len(decisions)) if n_total is not None else 0
    if not decisions and not missing:
        return DISQUALIFIED
    n = len(decisions) + missing
    sat = sum(1 for d in decisions if d["label"] == "satisfied")
    unv = sum(1 for d in decisions if d["label"] == "unverifiable") + missing
    vio_any = sum(1 for d in decisions if d["label"] == "violated")
    sec_of = effective_section if infer_section else (lambda d: d.get("section"))
    vio_exc = sum(1 for d in decisions
                  if d["label"] == "violated" and sec_of(d) == "exclusion")

    if rule == "strict" and vio_any:
        return DISQUALIFIED
    if rule == "lenient" and vio_exc:
        return DISQUALIFIED

    if rule == "count":
        return _spread(sat / n, 0.0, 1.0)

    # More-verified trials rank ahead of mostly-unverifiable ones; `unverifiable`
    # only demotes rank, never disqualifies — see module docstring.
    raw = (sat - 0.5 * unv) / n
    lo = -0.5
    if rule == "lenient":
        raw -= 0.3 * ((vio_any - vio_exc) / n)
        lo = -0.8
    return _spread(raw, lo, 1.0)


def rerank_by_eligibility(base_run: dict, decisions_by: dict, rule: str = "strict",
                          keep_unjudged: bool = True,
                          demote_disqualified: bool = False,
                          n_total_by: dict | None = None) -> dict:
    """Re-rank a run by eligibility score, keeping retrieval score as tie-break.

    Trials outside the reasoned top-N keep their original relative order rather
    than being dropped — dropping would artificially deflate recall and flatter rung 5.

    `demote_disqualified` moves trials the reasoner rejected BELOW the unreasoned
    band instead of leaving them at the bottom of the reasoned one. Off by default
    so it stays an ablation, like `infer_section`: Phase 11's error analysis found
    31% of residual top-10 contamination is trials that were correctly disqualified
    and stayed visible only because every reasoned trial outranks every unreasoned
    one. They are still demoted, never dropped, for the recall reason above.

    `n_total_by` maps (topic, nct) -> total criterion count to score with the
    v2 missing-as-unverifiable policy (see `trial_score`); None keeps v1.
    """
    out: dict[str, dict[str, float]] = {}
    for tid, docs in base_run.items():
        ranked = sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))
        n = len(ranked)
        new: dict[str, float] = {}
        for i, (nct, ret_score) in enumerate(ranked):
            key = (tid, nct)
            tie = (n - i) / (n + 1)
            if key in decisions_by:
                elig = trial_score(decisions_by[key], rule,
                                   n_total=(n_total_by or {}).get(key))
                if demote_disqualified and elig == DISQUALIFIED:
                    new[nct] = -1000.0 + tie
                else:
                    # A reasoned trial always outranks an unreasoned one; retrieval
                    # order breaks ties within each group.
                    new[nct] = 1000.0 + elig * 100.0 + tie
            elif keep_unjudged:
                new[nct] = tie
        out[tid] = new
    return out
