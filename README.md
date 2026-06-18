# Redrob Intelligent Candidate Ranker

A transparent, CPU-only, no-network ranking system for the Redrob
**Intelligent Candidate Discovery & Ranking** challenge. It ranks the top 100
candidates from a 100,000-profile pool for the released *Senior AI Engineer —
Founding Team* job description.

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

Runs end-to-end in **~75 seconds on a 16 GB CPU machine with no network** and no
GPU — comfortably inside the challenge's 5-minute budget.

---

## The core idea

> The job description **is** the ground-truth labelling function — written in prose.

The released JD is unusually explicit. It states the *ideal profile* ("6–8 years
total, of which 4–5 in applied ML/AI at product companies"), the *must-have
capabilities* (embeddings retrieval, vector/hybrid search, strong Python,
ranking-evaluation frameworks), the *hard disqualifiers* (services-only careers,
title-chasers, CV/speech-only, pure-research, recent-LangChain-only), and — in
its closing note to participants — **the exact traps planted in the data**:

- *Keyword stuffers*: a "Marketing Manager" who lists every AI buzzword is **not** a fit.
- *Plain-language Tier-5s*: an engineer who **built** a recommendation/search system
  at a product company **is** a fit, even if they never write "RAG" or "Pinecone".
- *Behavioral availability*: "a perfect-on-paper candidate who hasn't logged in for
  6 months ... is, for hiring purposes, not actually available. Down-weight them."
- *Honeypots (~80)*: subtly impossible profiles, forced to relevance tier 0.

So we don't guess what a good candidate looks like — we **reverse-engineer the
labeller**. Every rule in `src/jd_profile.py` cites the JD clause it implements,
which makes the whole system auditable and defensible in the Stage-5 interview.

## Why not "just embed and cosine"?

Pure embedding similarity is exactly the failure mode the dataset punishes: it
ranks keyword-stuffers high (their skill lists are dense with the right words)
and can miss plain-language fits. Our data check confirms the asymmetry — only
~891 of 100,000 profiles have genuinely relevant titles, while tens of thousands
of non-engineering profiles carry AI skill keywords. We therefore combine
**structured reasoning** (which catches the traps) with **semantic similarity**
(which catches the plain-language fits).

## Architecture — a two-stage, multi-signal funnel

![System architecture](docs/architecture.png)

```
candidates.jsonl
      │
      ▼
[1] Feature extraction        src/features.py
      • functional role tier (A core-AI / B engineering / Z non-tech)  ← anti keyword-stuffer
      • must-have capability coverage (over skills AND career text)
      • skill-trust (endorsements × duration × Redrob assessment scores)
      • experience band (5–9 yrs, sweet-spot 6–8) + applied-AI years
      • product-vs-services career, job-hopping, location, education
      • behavioral availability + continuous engagement signal
      • honeypot / impossible-profile detection                        src/honeypot.py
      │
      ▼
[2] Semantic channel          src/semantic.py
      • TF-IDF (Hashing at scale) cosine vs the JD intent  ← plain-language Tier-5 fits
      • optional pre-computed dense embeddings (bge-small), loaded offline
      │
      ▼
[3] Scoring                   src/scoring.py
      score = Σ wᵢ·componentᵢ  ×  disqualifier_penalties  ×  behavioral_availability
      honeypots → 0
      │
      ▼
[4] Rank + reasoning          src/reasoning.py
      top-100, spec-compliant tie-break, fact-grounded honest reasoning per row
      │
      ▼
submission.csv
```

### Scoring weights (auditable, in `src/jd_profile.py`)

| Component | Weight | JD basis |
|---|---|---|
| role_fit | 0.25 | "a candidate whose title is Marketing Manager is not a fit" |
| must_have | 0.20 | "Things you absolutely need" |
| semantic | 0.15 | "reasoning about the gap between what the JD says and means" |
| experience | 0.11 | "6–8 years ... 4–5 in applied ML/AI" |
| engagement | 0.07 | recruiter-demand / activity (continuous tie-breaker) |
| nice_to_have | 0.07 | "Things we'd like you to have" |
| product_company | 0.07 | "product companies (not pure services)" |
| location | 0.04 | "Pune/Noida ... Hyderabad, Mumbai, Delhi NCR" |
| education | 0.04 | minor — "skills are teachable" |

Disqualifiers apply as **multiplicative penalties** (the JD hedges with "we will
*probably* not move forward"), and behavioral availability is a **down-weighting
multiplier only** — availability can lower a strong candidate but never inflate a
weak one above their capability fit.

## Results on the released pool (100,000 candidates)

- Validator: **PASS** (`python validate_submission.py submission.csv`).
- Top-100: **100% genuine AI/ML/IR roles**; **0 keyword-stuffers**.
- Honeypots in top-10 / top-100: **0 / 0** (disqualification threshold is >10 in top-100).
- Scores: smoothly differentiated (93 distinct values in the top 100; 0.937 → 0.840),
  so NDCG@10 is driven by real quality ordering, not tie-break noise.
- #1 = Senior NLP Engineer, 7.8 yrs, OpenSearch/FAISS/PEFT/Weaviate, 0.89 response rate.

## Repository layout

```
rank.py                      # single-command entrypoint
src/
  jd_profile.py              # the JD parsed into a weighted, cited rubric
  features.py                # per-candidate feature extraction
  honeypot.py                # impossible-profile / honeypot detection
  semantic.py                # TF-IDF (+ optional dense-embedding) channel
  scoring.py                 # weighted blend + penalties + behavioral multiplier
  reasoning.py               # fact-grounded, honest, varied reasoning
  pipeline.py                # orchestration
scripts/
  precompute_embeddings.py   # OPTIONAL offline dense-embedding enhancement
tests/
  test_pipeline.py           # spec-validity, honeypot, variation checks
validate_submission.py       # official validator (copy, for convenience)
submission_metadata.yaml     # portal metadata
requirements.txt
```

## Reproduce

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
python validate_submission.py submission.csv      # -> "Submission is valid."
python tests/test_pipeline.py                      # CANDIDATES=./candidates.jsonl
```

### Optional dense-embedding upgrade (offline)

`rank.py` uses TF-IDF by default (no model, no network — guaranteed to reproduce
inside the Stage-3 sandbox). For an extra-quality semantic channel you may run,
**offline and ahead of time**:

```bash
pip install sentence-transformers torch
python scripts/precompute_embeddings.py --candidates ./candidates.jsonl
```

This writes `artifacts/embeddings.npz`. `rank.py` then loads it automatically and
still makes **no network calls and uses no GPU at ranking time**.

## Compute & constraints

CPU-only, no network during ranking, ~75 s wall-clock, <2 GB RAM peak, well under
the 5-min / 16 GB / no-GPU / no-network budget. `rank.py` never imports any
hosted-LLM client or `torch`/`sentence-transformers`.
