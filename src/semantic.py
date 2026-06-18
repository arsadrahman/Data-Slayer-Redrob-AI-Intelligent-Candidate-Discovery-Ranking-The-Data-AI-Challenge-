"""Semantic similarity channel.

Catches the "plain-language Tier 5" trap: candidates who never write "RAG" or
"Pinecone" but whose career text describes building search / ranking /
recommendation systems. Pure keyword rules miss them; semantic similarity to the
JD intent does not.

Default channel = TF-IDF cosine (scikit-learn): offline, deterministic, fast,
reproducible. For large pools (>= 20k docs) a HashingVectorizer avoids building a
huge vocabulary (faster + memory-stable at 100K).

Optional channel = pre-computed dense embeddings (sentence-transformers),
produced OFFLINE by scripts/precompute_embeddings.py and loaded from
artifacts/embeddings.npz. rank.py never imports sentence-transformers and never
touches the network; if the artifact is absent we fall back to TF-IDF.
"""

from __future__ import annotations
import os
import numpy as np

from . import jd_profile as JD

ARTIFACT = os.path.join(os.path.dirname(__file__), "..", "artifacts", "embeddings.npz")


def tfidf_similarity(text_blobs, large_threshold=20000):
    """Return a 0..1 similarity score per document vs the JD intent text."""
    blobs = list(text_blobs)
    if len(blobs) >= large_threshold:
        return _hashing_similarity(blobs)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    corpus = [JD.JD_SEMANTIC_TEXT] + blobs
    vec = TfidfVectorizer(
        sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_df=0.6,
        max_features=60000, stop_words="english",
    )
    mat = vec.fit_transform(corpus)
    sims = linear_kernel(mat[0:1], mat[1:]).ravel()
    return _rank_normalize(sims)


def _hashing_similarity(blobs):
    from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
    from sklearn.metrics.pairwise import linear_kernel

    corpus = [JD.JD_SEMANTIC_TEXT] + blobs
    hv = HashingVectorizer(
        ngram_range=(1, 2), n_features=2 ** 18, alternate_sign=False,
        norm=None, stop_words="english",
    )
    counts = hv.transform(corpus)
    tfidf = TfidfTransformer(sublinear_tf=True).fit_transform(counts)
    sims = linear_kernel(tfidf[0:1], tfidf[1:]).ravel()
    del counts, tfidf
    return _rank_normalize(sims)


def embedding_similarity(cids):
    """Load pre-computed dense embeddings keyed by candidate_id and score them
    against the pre-computed JD embedding. Returns None if artifact missing."""
    path = os.path.normpath(ARTIFACT)
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)
    emb = data["embeddings"].astype(np.float32)
    ids = list(data["candidate_ids"])
    jd = data["jd_embedding"].astype(np.float32).ravel()
    idx = {cid: i for i, cid in enumerate(ids)}
    sims = np.zeros(len(cids), dtype=np.float32)
    for j, cid in enumerate(cids):
        i = idx.get(cid)
        if i is not None:
            sims[j] = float(np.dot(emb[i], jd))
    return _rank_normalize(sims)


def _rank_normalize(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    order = x.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(x.size)
    return ranks / max(x.size - 1, 1)
