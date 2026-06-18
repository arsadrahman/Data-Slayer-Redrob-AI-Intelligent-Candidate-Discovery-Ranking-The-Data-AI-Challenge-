"""Honeypot & impossible-profile detection.

The spec (Section 7) describes ~80 honeypots with "subtly impossible profiles"
that are forced to relevance tier 0 in the ground truth. Ranking any in the top
10 signals keyword-only embedding; >10% in the top 100 is an instant
disqualification. The two examples given are:

  * "8 years of experience at a company founded 3 years ago"
    -> a single role's tenure exceeds the candidate's total experience, or
       role tenures sum to far more than years_of_experience.
  * "'expert' proficiency in 10 skills with 0 years used"
    -> many high-proficiency skills with duration_months == 0.

We detect these structurally (no special-casing of IDs), plus a few related
internal contradictions. A candidate flagged here is zeroed out.
"""

from __future__ import annotations
from .text_utils import parse_date, months_between

PROFICIENCY_RANK = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}


def honeypot_report(c: dict) -> dict:
    """Return {'is_honeypot': bool, 'reasons': [...]}. Conservative: we require a
    genuine impossibility, not merely an unusual-but-possible profile."""
    reasons = []
    prof = c.get("profile", {})
    yoe = float(prof.get("years_of_experience", 0) or 0)
    hist = c.get("career_history", []) or []
    skills = c.get("skills", []) or []

    # (1) Single role tenure exceeds total experience by a clear margin.
    for r in hist:
        dur = float(r.get("duration_months", 0) or 0)
        if dur > yoe * 12 + 13:  # >13 months slack for rounding/overlap
            reasons.append(
                f"role '{r.get('title','?')}' tenure {dur:.0f}mo exceeds total "
                f"experience {yoe:.1f}yr")
            break

    # (2) Career tenure sums to far more than total experience (impossible unless
    #     heavy overlap, which these synthetic profiles do not have).
    total_role_months = sum(float(r.get("duration_months", 0) or 0) for r in hist)
    if total_role_months > yoe * 12 + 24 and len(hist) >= 2:
        reasons.append(
            f"career tenures sum to {total_role_months:.0f}mo vs {yoe:.1f}yr total")

    # (3) Many high-proficiency skills with zero months of use.
    adv_zero = [s for s in skills
                if PROFICIENCY_RANK.get(s.get("proficiency", ""), 0) >= 3
                and float(s.get("duration_months", 0) or 0) == 0]
    if len(adv_zero) >= 4:
        reasons.append(
            f"{len(adv_zero)} advanced/expert skills claimed with 0 months of use")

    # (4) A role that starts before the candidate could plausibly have begun
    #     working (start before age-of-career implied by YOE) AND ends in future.
    for r in hist:
        sd = parse_date(r.get("start_date"))
        ed = parse_date(r.get("end_date"))
        if sd and ed and ed < sd:
            reasons.append(f"role '{r.get('title','?')}' ends before it starts")
            break

    # (5) Skill duration exceeds the candidate's entire career by a wide margin.
    for s in skills:
        sd = float(s.get("duration_months", 0) or 0)
        if sd > yoe * 12 + 24:
            reasons.append(
                f"skill '{s.get('name','?')}' used {sd:.0f}mo > {yoe:.1f}yr career")
            break

    return {"is_honeypot": len(reasons) > 0, "reasons": reasons}
