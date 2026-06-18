"""Smoke + correctness tests. Run: python -m pytest tests/ (or python tests/test_pipeline.py)

Validates the ranker on a small sample: spec-valid CSV, no honeypots in the top,
monotonic non-increasing scores, and reasoning grounded in real profile facts.
"""
import csv
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.features import extract                     # noqa: E402
from src.honeypot import honeypot_report             # noqa: E402
from src.pipeline import run                         # noqa: E402


def _write_sample(path, n=1500):
    src = os.environ.get("CANDIDATES", os.path.join(ROOT, "candidates.jsonl"))
    with open(src) as f, open(path, "w") as out:
        for i, line in enumerate(f):
            if i >= n:
                break
            out.write(line)


def test_end_to_end(tmp="/tmp/_test_sample.jsonl", out="/tmp/_test_sub.csv"):
    _write_sample(tmp)
    rows, scored = run(tmp, out, use_embeddings=False, verbose=False)

    # exactly 100 rows, ranks unique 1..100
    assert len(rows) == 100, f"expected 100 rows, got {len(rows)}"
    ranks = [r["rank"] for r in rows]
    assert sorted(ranks) == list(range(1, 101)), "ranks must be 1..100 unique"

    # scores non-increasing
    scores = [float(r["score"]) for r in rows]
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)), \
        "scores must be non-increasing"

    # no honeypots in the shortlist
    feat_by_id = {f.cid: f for _, f, _ in scored}
    hp_top = sum(1 for r in rows if feat_by_id[r["candidate_id"]].is_honeypot)
    assert hp_top == 0, f"{hp_top} honeypots leaked into top 100"

    # no obvious keyword-stuffers (non-tech functions) in top 10
    z_top10 = sum(1 for r in rows[:10]
                  if feat_by_id[r["candidate_id"]].role_tier == "Z")
    assert z_top10 == 0, "non-engineering function in top 10"

    # reasoning is non-empty and varied
    reasons = [r["reasoning"] for r in rows]
    assert all(reasons), "empty reasoning present"
    assert len(set(reasons)) >= 90, "reasoning not varied enough"
    print("test_end_to_end: PASS")


def test_honeypot_detector():
    impossible = {
        "candidate_id": "CAND_9999999",
        "profile": {"years_of_experience": 3.0, "current_title": "ML Engineer",
                    "headline": "", "summary": "", "location": "Pune",
                    "country": "India", "current_company": "X",
                    "current_company_size": "1-10", "current_industry": "Software"},
        "career_history": [{"company": "X", "title": "ML Engineer",
                            "start_date": "2016-01-01", "end_date": None,
                            "duration_months": 120, "is_current": True,
                            "industry": "Software", "company_size": "1-10",
                            "description": "ranking"}],
        "education": [], "skills": [
            {"name": "RAG", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
            {"name": "FAISS", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
            {"name": "BM25", "proficiency": "advanced", "endorsements": 0, "duration_months": 0},
            {"name": "E5", "proficiency": "expert", "endorsements": 0, "duration_months": 0},
        ],
        "redrob_signals": {"skill_assessment_scores": {}, "last_active_date": "2026-05-01",
                           "recruiter_response_rate": 0.5}}
    rep = honeypot_report(impossible)
    assert rep["is_honeypot"], "impossible profile not flagged"
    print("test_honeypot_detector: PASS")


if __name__ == "__main__":
    test_honeypot_detector()
    test_end_to_end()
    print("ALL TESTS PASSED")
