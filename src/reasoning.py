"""Fact-grounded reasoning generator.

Stage-4 manual review samples 10 rows and checks each reasoning for: specific
facts, JD connection, honest acknowledgement of concerns, NO hallucination,
variation across rows, and rank-consistent tone.

We therefore build every sentence ONLY from values actually present in the
candidate's profile/features, vary the phrasing by which signals dominate, and
explicitly surface concerns for weaker candidates. No LLM, no templated name
insertion, no invented skills.
"""

from __future__ import annotations
from .features import Features

CAP_LABEL = {
    "embedding_retrieval": "embeddings/retrieval",
    "vector_db_hybrid_search": "vector-search/hybrid infra",
    "ranking_recsys_search": "ranking/recsys/search",
    "python": "Python",
    "eval_frameworks": "ranking-evaluation (NDCG/MAP/A-B)",
}


def _present_capabilities(f: Features):
    return [CAP_LABEL[k] for k, v in f.must_have_hits.items() if v > 0]


def _strengths(f: Features):
    s = []
    caps = _present_capabilities(f)
    if "ranking/recsys/search" in caps or f.recent_role_codes_evidence:
        s.append("hands-on ranking/retrieval work in their career")
    if "vector-search/hybrid infra" in caps:
        s.append("vector-search/hybrid infra experience")
    if "embeddings/retrieval" in caps:
        s.append("embeddings-based retrieval")
    if "ranking-evaluation (NDCG/MAP/A-B)" in caps:
        s.append("rigorous ranking evaluation")
    if f.product_company_score >= 0.8:
        s.append("a product-company background")
    if f.nice_to_have_hits.get("llm_finetune", 0) > 0:
        s.append("LLM fine-tuning (LoRA/PEFT)")
    if f.nice_to_have_hits.get("hrtech_marketplace", 0) > 0:
        s.append("HR-tech/marketplace exposure")
    if f.github_score >= 30:
        s.append(f"active GitHub (score {f.github_score:.0f})")
    return s


def _concerns(f: Features):
    c = []
    if f.role_tier == "Z":
        c.append(f"current function is '{f.raw_title}', not an engineering role")
    if f.services_only:
        c.append("career entirely at services/consulting firms")
    if f.cv_speech_no_nlp:
        c.append("vision/speech focus with little NLP/IR")
    if f.months_inactive >= 3:
        c.append(f"inactive ~{f.months_inactive:.0f} months")
    if f.response_rate < 0.25:
        c.append(f"low recruiter response rate ({f.response_rate:.0%})")
    if f.job_hopper:
        c.append("short average tenure")
    if f.yoe < 3.5:
        c.append(f"only {f.yoe:.1f} yrs experience")
    elif f.yoe > 12:
        c.append(f"{f.yoe:.1f} yrs, above the senior band")
    if f.location_score < 0.5:
        c.append(f"{f.location_label}")
    if not f.must_have_hits.get("eval_frameworks"):
        c.append("no explicit ranking-evaluation experience")
    return c


def make_reasoning(f: Features, rank: int) -> str:
    """Return a 1-2 sentence, specific, honest justification."""
    if f.is_honeypot:
        return (f"Excluded from genuine fit: profile is internally inconsistent "
                f"({f.honeypot_reasons[0]}).")

    title = f.raw_title or "candidate"
    yrs = f"{f.yoe:.1f} yrs"
    strengths = _strengths(f)
    concerns = _concerns(f)
    ai_yrs = f.applied_ai_years

    lead = f"{title}, {yrs}"
    if ai_yrs >= 1:
        lead += f" (~{ai_yrs:.0f} in applied ML/AI)"

    if rank <= 10:
        body = f"{lead}: " + (", ".join(strengths[:3]) if strengths
                              else "strong overall match to the intelligence-layer role")
        body += "."
        if concerns:
            body += f" Minor concern: {concerns[0]}."
    elif rank <= 50:
        body = f"{lead}: " + (", ".join(strengths[:2]) if strengths
                              else "solid engineering fit")
        body += ". "
        body += (f"Held back by {concerns[0]}." if concerns
                 else "Good, just edged out on JD must-haves.")
    else:
        if strengths:
            body = f"{lead}: {strengths[0]}"
            if len(strengths) > 1:
                body += f", {strengths[1]}"
            body += ". "
            body += (f"Ranked here due to {concerns[0]}." if concerns
                     else "Sits lower in the shortlist on must-have depth.")
        else:
            body = f"{lead}: partial match to JD must-haves"
            body += (f"; {concerns[0]}." if concerns else " only.")

    return " ".join(body.split())[:300]
