"""End-to-end ranking pipeline.

load candidates -> extract features -> semantic similarity + engagement ->
blend score -> sort with spec-compliant tie-break -> top 100 -> reasoning -> CSV.
"""

from __future__ import annotations
import csv
import gzip
import json
import sys
import time

from .features import extract
from .semantic import tfidf_similarity, embedding_similarity, _rank_normalize
from .scoring import score_candidate
from .reasoning import make_reasoning

TOP_N = 100


def _open(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_candidates(path):
    with _open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def run(candidates_path, out_path, use_embeddings=True, verbose=True):
    t0 = time.time()

    # Pass 1: feature extraction (keeps only lightweight Features, not raw dicts)
    feats = [extract(c) for c in load_candidates(candidates_path)]
    n = len(feats)
    if verbose:
        print(f"[rank] extracted features for {n} candidates "
              f"({time.time()-t0:.1f}s)", file=sys.stderr)

    # Semantic channel: dense embeddings if a precomputed artifact exists and is
    # requested; otherwise TF-IDF. Both are offline / no-network.
    sims = None
    channel = "tfidf"
    if use_embeddings:
        sims = embedding_similarity([f.cid for f in feats])
        if sims is not None:
            channel = "dense-embeddings (precomputed)"
    if sims is None:
        sims = tfidf_similarity([f.text_blob for f in feats])

    # Engagement channel: rank-normalised recruiter-demand/activity composite.
    engagement = _rank_normalize([f.engagement_raw for f in feats])

    if verbose:
        print(f"[rank] semantic channel = {channel} ({time.time()-t0:.1f}s)",
              file=sys.stderr)

    # Score
    scored = []
    for f, sim, eng in zip(feats, sims, engagement):
        res = score_candidate(f, float(sim), float(eng))
        scored.append((res["score"], f, res))

    # Rank: primary score desc, tie-break candidate_id ascending (spec Section 3)
    scored.sort(key=lambda x: (-x[0], x[1].cid))
    top = scored[:TOP_N]

    # Display scores rounded to 4 dp; re-sort the top-100 by (rounded desc, cid asc)
    # so the validator's monotonicity + tie-break checks pass exactly.
    rows = [[round(raw, 4), f, res] for raw, f, res in top]
    rows.sort(key=lambda r: (-r[0], r[1].cid))

    out = []
    for rank, (disp, f, res) in enumerate(rows, start=1):
        out.append({
            "candidate_id": f.cid,
            "rank": rank,
            "score": f"{disp:.4f}",
            "reasoning": make_reasoning(f, rank),
        })

    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, quoting=csv.QUOTE_MINIMAL)
        w.writerow(["candidate_id", "rank", "score", "reasoning"])
        for r in out:
            w.writerow([r["candidate_id"], r["rank"], r["score"], r["reasoning"]])

    if verbose:
        print(f"[rank] wrote {len(out)} rows to {out_path} "
              f"(total {time.time()-t0:.1f}s)", file=sys.stderr)
    return out, scored
