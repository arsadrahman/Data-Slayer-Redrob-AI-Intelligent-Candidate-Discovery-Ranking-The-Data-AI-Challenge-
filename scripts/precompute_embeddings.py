#!/usr/bin/env python3
"""OPTIONAL offline pre-computation of dense embeddings.

Run this ONCE, offline, before ranking. It may use the network and a GPU (it is
NOT part of the timed ranking step). It writes artifacts/embeddings.npz which
rank.py then loads with no network and no model dependency.

    python scripts/precompute_embeddings.py --candidates ./candidates.jsonl

Model: BAAI/bge-small-en-v1.5 (384-d, CPU-friendly, strong on retrieval).
This keeps rank.py free of torch / sentence-transformers entirely.
"""

from __future__ import annotations
import argparse
import gzip
import json
import os
import sys

import numpy as np

# Make 'src' importable when run from repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import jd_profile as JD          # noqa: E402
from src.features import _career_text     # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "artifacts", "embeddings.npz")


def _open(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") \
        else open(path, "r", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model)

    cids, texts = [], []
    with _open(args.candidates) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            c = json.loads(line)
            cids.append(c["candidate_id"])
            texts.append(_career_text(c))

    print(f"Encoding {len(texts)} candidate documents with {args.model} ...",
          file=sys.stderr)
    emb = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True,
                       normalize_embeddings=True).astype(np.float32)
    jd_emb = model.encode([JD.JD_SEMANTIC_TEXT], normalize_embeddings=True
                          ).astype(np.float32)[0]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, embeddings=emb, candidate_ids=np.array(cids),
                        jd_embedding=jd_emb)
    print(f"Saved {emb.shape} embeddings -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
