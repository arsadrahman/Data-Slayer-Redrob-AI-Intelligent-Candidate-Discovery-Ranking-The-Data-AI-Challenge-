"""Blend the feature channels into a final fit score in [0, 1].

score = (weighted fit components) x (disqualifier penalties) x (behavioral
availability multiplier), with honeypots forced to 0.

The weights and penalties live in jd_profile.py so the whole policy is auditable
in one place against the JD text.
"""

from __future__ import annotations
from . import jd_profile as JD
from .features import Features

ROLE_TIER_SCORE = {"A": 1.0, "B": 0.62, "Z": 0.12}


def fit_components(f: Features, semantic_sim: float, engagement: float) -> dict:
    """Return the individual 0..1 component scores (pre-penalty, pre-behavioral)."""
    role = ROLE_TIER_SCORE.get(f.role_tier, 0.12)

    # must-have: coverage of the 5 required capabilities, gated by skill trust so
    # a stuffed skill list cannot fake full coverage.
    must = 0.7 * f.must_have_coverage + 0.3 * f.skill_trust

    return {
        "role_fit": role,
        "must_have": must,
        "semantic": semantic_sim,
        "experience": f.exp_score,
        "engagement": engagement,
        "nice_to_have": f.nice_to_have_coverage,
        "product_company": f.product_company_score,
        "location": f.location_score,
        "education": f.education_score,
    }


def base_fit(components: dict) -> float:
    return sum(JD.WEIGHTS[k] * components[k] for k in JD.WEIGHTS)


def penalty_factor(f: Features):
    """Multiplicative penalties for the JD's explicit disqualifiers.
    Returns (factor in (0,1], list-of-reason-strings)."""
    factor = 1.0
    reasons = []
    if f.role_tier == "Z":
        factor *= JD.PENALTY_NON_TECH_ROLE
        reasons.append("non-engineering function (keyword-stuffer pattern)")
    if f.services_only:
        factor *= JD.PENALTY_SERVICES_ONLY
        reasons.append("entire career at IT-services/consulting firms")
    if f.cv_speech_no_nlp:
        factor *= JD.PENALTY_CV_SPEECH_NO_NLP
        reasons.append("CV/speech/robotics focus without NLP/IR exposure")
    if f.job_hopper:
        factor *= JD.PENALTY_JOB_HOPPER
        reasons.append("short average tenure (title-chasing pattern)")
    if f.recent_langchain_only:
        factor *= JD.PENALTY_RECENT_LANGCHAIN_ONLY
        reasons.append("AI experience appears limited to recent LangChain/LLM-API use")
    return factor, reasons


def score_candidate(f: Features, semantic_sim: float, engagement: float) -> dict:
    if f.is_honeypot:
        return {
            "score": JD.HONEYPOT_SCORE,
            "components": {}, "fit": 0.0, "penalty": 0.0,
            "penalty_reasons": ["honeypot: " + "; ".join(f.honeypot_reasons)],
            "behavioral_mult": f.behavioral_mult,
        }
    comps = fit_components(f, semantic_sim, engagement)
    fit = base_fit(comps)
    pen, pen_reasons = penalty_factor(f)
    final = fit * pen * f.behavioral_mult
    final = max(0.0, min(final, 1.0))
    return {
        "score": final,
        "components": comps,
        "fit": fit,
        "penalty": pen,
        "penalty_reasons": pen_reasons,
        "behavioral_mult": f.behavioral_mult,
    }
