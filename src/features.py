"""Per-candidate feature extraction.

Turns one raw candidate dict into a flat `Features` record consumed by the
scorer. Everything here is deterministic and cheap (string ops + arithmetic).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date

from . import jd_profile as JD
from .text_utils import normalize, contains_any, count_hits, parse_date
from .honeypot import honeypot_report

TODAY = parse_date(JD.DATASET_TODAY)


@dataclass
class Features:
    cid: str
    # role / function
    role_tier: str = "Z"            # "A" core-AI, "B" engineering, "Z" non-tech
    role_label: str = ""
    # capability coverage
    must_have_hits: dict = field(default_factory=dict)
    must_have_coverage: float = 0.0
    nice_to_have_hits: dict = field(default_factory=dict)
    nice_to_have_coverage: float = 0.0
    skill_trust: float = 0.0        # 0..1, endorsement+duration+assessment weighted
    # experience
    yoe: float = 0.0
    applied_ai_years: float = 0.0
    exp_score: float = 0.0
    # company / career
    product_company_score: float = 0.0   # 0..1 (1 = product-company career)
    services_only: bool = False
    job_hopper: bool = False
    avg_tenure_months: float = 0.0
    recent_role_codes_evidence: bool = False  # built search/rank/recsys in career text
    # disqualifier flags
    cv_speech_no_nlp: bool = False
    recent_langchain_only: bool = False
    # location
    location_score: float = 0.0
    location_label: str = ""
    # education
    education_score: float = 0.0
    top_tier_edu: bool = False
    # behavioral
    behavioral_mult: float = 1.0
    months_inactive: float = 0.0
    response_rate: float = 0.0
    open_to_work: bool = False
    github_score: float = 0.0
    notice_days: int = 0
    engagement_raw: float = 0.0
    # honeypot
    is_honeypot: bool = False
    honeypot_reasons: list = field(default_factory=list)
    # raw text blob for semantic channel
    text_blob: str = ""
    # carry a few raw bits for reasoning
    raw_title: str = ""
    raw_company: str = ""
    location_city: str = ""


def _career_text(c: dict) -> str:
    p = c.get("profile", {})
    parts = [p.get("headline", ""), p.get("summary", ""), p.get("current_title", ""),
             p.get("current_industry", "")]
    for r in c.get("career_history", []) or []:
        parts += [r.get("title", ""), r.get("description", ""), r.get("industry", "")]
    for s in c.get("skills", []) or []:
        parts.append(s.get("name", ""))
    for e in c.get("education", []) or []:
        parts += [e.get("field_of_study", ""), e.get("degree", "")]
    return normalize(" ".join(p for p in parts if p))


def _role_tier(title_norm: str, blob: str):
    # current title is the primary signal; career history can promote a generalist
    # engineer but cannot rescue a non-tech function that merely lists AI skills.
    if contains_any(title_norm, JD.ROLE_CORE_AI):
        return "A", title_norm
    if contains_any(title_norm, JD.ROLE_NON_TECH):
        # mechanical/civil engineer contain "engineer" but are non-tech here
        return "Z", title_norm
    if contains_any(title_norm, JD.ROLE_ENGINEERING):
        return "B", title_norm
    # fall back to career history evidence
    if contains_any(blob, JD.ROLE_CORE_AI):
        return "A", title_norm
    if contains_any(blob, JD.ROLE_ENGINEERING):
        return "B", title_norm
    return "Z", title_norm


def _skill_trust(c: dict) -> float:
    """Reward skills that are corroborated: endorsements, real duration, and —
    most strongly — Redrob skill-assessment scores. Penalise 'expert with 0
    months' patterns. Returns 0..1."""
    skills = c.get("skills", []) or []
    if not skills:
        return 0.0
    assess = (c.get("redrob_signals", {}) or {}).get("skill_assessment_scores", {}) or {}
    trust = 0.0
    for s in skills:
        dur = float(s.get("duration_months", 0) or 0)
        end = float(s.get("endorsements", 0) or 0)
        prof = {"beginner": 0.4, "intermediate": 0.7, "advanced": 0.9,
                "expert": 1.0}.get(s.get("proficiency", ""), 0.5)
        # duration corroboration: 0 months -> suspicious; 24+ months -> solid
        dur_factor = min(dur / 24.0, 1.0)
        end_factor = min(end / 30.0, 1.0)
        a = assess.get(s.get("name", ""))
        assess_factor = (a / 100.0) if a is not None else 0.0
        # weighted: assessment is the strongest anti-stuffing corroboration
        corroboration = 0.45 * dur_factor + 0.25 * end_factor + 0.30 * assess_factor
        # a high-proficiency claim with zero corroboration is actively discounted
        if dur == 0 and end == 0 and a is None and prof >= 0.9:
            corroboration -= 0.3
        trust += prof * max(corroboration, 0.0)
    return min(trust / 8.0, 1.0)  # ~8 well-corroborated skills saturates


def _applied_ai_years(c: dict, blob_terms) -> float:
    """Months in roles whose title/description show applied ML/AI/IR work."""
    months = 0.0
    ai_terms = (JD.ROLE_CORE_AI + JD.MUST_HAVE["embedding_retrieval"]
                + JD.MUST_HAVE["ranking_recsys_search"] + JD.NICE_TO_HAVE["nlp_ir"])
    for r in c.get("career_history", []) or []:
        rt = normalize((r.get("title", "") + " " + r.get("description", "")))
        if contains_any(rt, ai_terms):
            months += float(r.get("duration_months", 0) or 0)
    return months / 12.0


def _product_company(c: dict):
    """Fraction of career spent at product companies (vs pure services).
    Returns (score 0..1, services_only bool)."""
    hist = c.get("career_history", []) or []
    if not hist:
        return 0.5, False
    services_months = 0.0
    total_months = 0.0
    for r in hist:
        dur = float(r.get("duration_months", 0) or 0)
        total_months += dur
        comp = normalize(r.get("company", ""))
        ind = normalize(r.get("industry", ""))
        is_services = (contains_any(comp, JD.SERVICES_FIRMS)
                       or contains_any(ind, JD.SERVICES_INDUSTRIES))
        if is_services:
            services_months += dur
    if total_months == 0:
        return 0.5, False
    services_frac = services_months / total_months
    services_only = services_frac >= 0.95
    return 1.0 - services_frac, services_only


def _location(c: dict):
    loc = normalize(c["profile"].get("location", "") + " " + c["profile"].get("country", ""))
    country = normalize(c["profile"].get("country", ""))
    relocate = (c.get("redrob_signals", {}) or {}).get("willing_to_relocate", False)
    if contains_any(loc, JD.PREFERRED_CITIES):
        return 1.0, "in preferred city (Pune/Noida)"
    if contains_any(loc, JD.ACCEPTABLE_INDIA_CITIES):
        return 0.85, "in an acceptable Indian metro"
    if "india" in country:
        return 0.7 if relocate else 0.6, "India-based" + (", open to relocate" if relocate else "")
    # outside India: case-by-case, no visa sponsorship
    return (0.45 if relocate else 0.25), "outside India" + (", willing to relocate" if relocate else "")


def _education(c: dict):
    edu = c.get("education", []) or []
    best = 0.0
    top = False
    tier_score = {"tier_1": 1.0, "tier_2": 0.8, "tier_3": 0.6, "tier_4": 0.45,
                  "unknown": 0.5}
    for e in edu:
        s = tier_score.get(e.get("tier", "unknown"), 0.5)
        best = max(best, s)
        if e.get("tier") == "tier_1":
            top = True
    return (best if edu else 0.5), top


def _behavioral_multiplier(c: dict):
    """JD: 'a perfect-on-paper candidate who hasn't logged in for 6 months and
    has a 5% recruiter response rate is, for hiring purposes, not actually
    available. Down-weight them appropriately.' Returns (mult, months_inactive)."""
    sig = c.get("redrob_signals", {}) or {}
    la = parse_date(sig.get("last_active_date"))
    months_inactive = 0.0
    if la and TODAY:
        months_inactive = max((TODAY - la).days, 0) / 30.0

    # recency: full credit < 1 month; decays to floor by ~6 months
    if months_inactive <= 1:
        recency = 1.0
    elif months_inactive >= 6:
        recency = 0.0
    else:
        recency = 1.0 - (months_inactive - 1) / 5.0

    resp = float(sig.get("recruiter_response_rate", 0) or 0)           # 0..1
    open_w = 1.0 if sig.get("open_to_work_flag") else 0.0
    interview = float(sig.get("interview_completion_rate", 0) or 0)    # 0..1
    saved = min(float(sig.get("saved_by_recruiters_30d", 0) or 0) / 5.0, 1.0)
    completeness = float(sig.get("profile_completeness_score", 0) or 0) / 100.0
    verified = 0.5 * (1.0 if sig.get("verified_email") else 0.0) + \
               0.5 * (1.0 if sig.get("verified_phone") else 0.0)

    # availability composite in 0..1
    avail = (0.30 * recency + 0.22 * resp + 0.16 * open_w + 0.12 * interview
             + 0.08 * saved + 0.07 * completeness + 0.05 * verified)

    # map availability 0..1 -> multiplier [MIN, MAX]
    mult = JD.BEHAVIORAL_MULT_MIN + avail * (JD.BEHAVIORAL_MULT_MAX - JD.BEHAVIORAL_MULT_MIN)
    return mult, months_inactive, resp


def extract(c: dict) -> Features:
    p = c.get("profile", {})
    sig = c.get("redrob_signals", {}) or {}
    f = Features(cid=c["candidate_id"])
    f.raw_title = p.get("current_title", "")
    f.raw_company = p.get("current_company", "")
    f.location_city = p.get("location", "")
    f.yoe = float(p.get("years_of_experience", 0) or 0)

    blob = _career_text(c)
    f.text_blob = blob
    title_norm = normalize(p.get("current_title", ""))

    # honeypot first — short-circuits scoring
    hp = honeypot_report(c)
    f.is_honeypot = hp["is_honeypot"]
    f.honeypot_reasons = hp["reasons"]

    # role
    f.role_tier, f.role_label = _role_tier(title_norm, blob)

    # must-have coverage
    mh_hits = {}
    for k, terms in JD.MUST_HAVE.items():
        mh_hits[k] = count_hits(blob, terms)
    f.must_have_hits = mh_hits
    f.must_have_coverage = sum(1 for v in mh_hits.values() if v > 0) / len(mh_hits)

    # nice-to-have
    nh_hits = {}
    for k, terms in JD.NICE_TO_HAVE.items():
        nh_hits[k] = count_hits(blob, terms)
    f.nice_to_have_hits = nh_hits
    f.nice_to_have_coverage = sum(1 for v in nh_hits.values() if v > 0) / len(nh_hits)

    f.skill_trust = _skill_trust(c)

    # experience
    f.applied_ai_years = _applied_ai_years(c, blob)
    f.exp_score = _experience_score(f.yoe, f.applied_ai_years)

    # company / career
    f.product_company_score, f.services_only = _product_company(c)
    f.avg_tenure_months, f.job_hopper = _tenure_stats(c)
    f.recent_role_codes_evidence = contains_any(
        blob, JD.MUST_HAVE["ranking_recsys_search"] + JD.MUST_HAVE["embedding_retrieval"])

    # CV/speech without NLP/IR
    cv_hits = count_hits(blob, JD.CV_SPEECH_ROBOTICS)
    nlp_hits = count_hits(blob, JD.NLP_IR_TERMS)
    f.cv_speech_no_nlp = (cv_hits >= 3 and nlp_hits == 0)

    # recent LangChain-only signal (very light heuristic)
    f.recent_langchain_only = ("langchain" in blob and f.applied_ai_years < 1.0
                               and f.yoe < 3.5)

    # location & education
    f.location_score, f.location_label = _location(c)
    f.education_score, f.top_tier_edu = _education(c)

    # behavioral
    f.behavioral_mult, f.months_inactive, f.response_rate = _behavioral_multiplier(c)
    f.open_to_work = bool(sig.get("open_to_work_flag"))
    f.github_score = float(sig.get("github_activity_score", 0) or 0)
    f.notice_days = int(sig.get("notice_period_days", 0) or 0)

    # Continuous engagement / recruiter-demand signal (used as a fine-grained
    # tie-breaker so equally-capable top candidates are ordered the way a
    # recruiter would: more in-demand and more responsive ranks higher).
    f.engagement_raw = (
        0.30 * min(float(sig.get("saved_by_recruiters_30d", 0) or 0) / 8.0, 1.0)
        + 0.20 * min(float(sig.get("profile_views_received_30d", 0) or 0) / 60.0, 1.0)
        + 0.18 * float(sig.get("interview_completion_rate", 0) or 0)
        + 0.12 * min(max(float(sig.get("github_activity_score", 0) or 0), 0.0) / 60.0, 1.0)
        + 0.10 * min(float(sig.get("endorsements_received", 0) or 0) / 60.0, 1.0)
        + 0.10 * min(float(sig.get("search_appearance_30d", 0) or 0) / 300.0, 1.0)
    )

    return f


def _experience_score(yoe: float, ai_years: float) -> float:
    """Triangular preference around the 6-8 sweet spot inside the 5-9 band, with
    soft shoulders, blended with applied-AI years (target ~4-5)."""
    if JD.IDEAL_YOE_SWEET_MIN <= yoe <= JD.IDEAL_YOE_SWEET_MAX:
        band = 1.0
    elif JD.IDEAL_YOE_MIN <= yoe <= JD.IDEAL_YOE_MAX:
        band = 0.85
    elif JD.YOE_SOFT_FLOOR <= yoe < JD.IDEAL_YOE_MIN:
        band = 0.55 + 0.30 * (yoe - JD.YOE_SOFT_FLOOR) / (JD.IDEAL_YOE_MIN - JD.YOE_SOFT_FLOOR)
    elif JD.IDEAL_YOE_MAX < yoe <= JD.YOE_SOFT_CEIL:
        band = 0.85 - 0.45 * (yoe - JD.IDEAL_YOE_MAX) / (JD.YOE_SOFT_CEIL - JD.IDEAL_YOE_MAX)
    else:
        band = 0.25
    ai = min(ai_years / JD.IDEAL_AI_YEARS, 1.0)
    return 0.6 * band + 0.4 * ai


def _tenure_stats(c: dict):
    hist = c.get("career_history", []) or []
    if not hist:
        return 0.0, False
    durs = [float(r.get("duration_months", 0) or 0) for r in hist]
    avg = sum(durs) / len(durs)
    # job hopper: many short stints. "switching companies every 1.5 years"
    short = sum(1 for d in durs if d < 18)
    hopper = len(hist) >= 3 and short >= len(hist) - 1 and avg < 20
    return avg, hopper
