"""Redrob Intelligent Candidate Ranker.

A transparent, CPU-only, no-network ranking system for the Redrob
"Intelligent Candidate Discovery & Ranking" challenge.

Design thesis: the released job description is, in effect, the ground-truth
labelling function written in prose. It states the ideal profile, the hard
disqualifiers, and explicitly names the traps planted in the data. This package
reverse-engineers that labeller into an auditable, multi-signal scorer.
"""

__version__ = "1.0.0"
