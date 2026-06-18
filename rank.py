#!/usr/bin/env python3
"""Redrob Intelligent Candidate Ranker — single-command entrypoint.

    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Constraints honoured (submission_spec Section 3): CPU-only, no network calls,
<= 5 min wall-clock, <= 16 GB RAM. The default semantic channel is TF-IDF, which
needs no model download and no network. If you ran the optional offline
precompute (scripts/precompute_embeddings.py), rank.py automatically uses the
cached dense embeddings instead — still with no network at ranking time.
"""

from __future__ import annotations
import argparse
import sys

from src.pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Rank candidates for the Redrob JD.")
    ap.add_argument("--candidates", required=True,
                    help="Path to candidates.jsonl or candidates.jsonl.gz")
    ap.add_argument("--out", default="submission.csv",
                    help="Output CSV path (default: submission.csv)")
    ap.add_argument("--no-embeddings", action="store_true",
                    help="Force TF-IDF even if precomputed embeddings exist.")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress logs.")
    args = ap.parse_args()

    run(args.candidates, args.out,
        use_embeddings=not args.no_embeddings,
        verbose=not args.quiet)


if __name__ == "__main__":
    sys.exit(main())
