"""Maximal Marginal Relevance — greedy diversified reranking.

Reference: Carbonell, J. & Goldstein, J. (1998). *The Use of MMR,
Diversity-Based Reranking for Reordering Documents and Producing Summaries*.
SIGIR.

    MMR(d) = λ · sim(d, q) − (1−λ) · max_{d_j ∈ S} sim(d, d_j)

    λ = 1 → pure relevance (no diversity)
    λ = 0 → pure diversity (ignores relevance)
"""

from __future__ import annotations

import numpy as np

from mmr_rerank.similarity import cosine_sim_matrix


def mmr_rerank(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    lam: float = 0.7,
    top_k: int | None = None,
) -> list[int]:
    """Greedy MMR selection over document embeddings.

    Parameters
    ----------
    query_vec:
        Query embedding of shape ``(D,)``.
    doc_vecs:
        Document embeddings of shape ``(N, D)``.
    lam:
        Trade-off between relevance and diversity.
        ``0.7`` (default) = 70 % relevance, 30 % diversity.
    top_k:
        Number of indices to return. Defaults to *N* (all documents).

    Returns
    -------
    list[int]
        Document indices ordered by descending MMR score.
    """
    n = len(doc_vecs)
    if n == 0:
        return []

    top_k = top_k or n

    # ── Similarity: query ↔ each document ──────────────────────────
    q_norm = np.linalg.norm(query_vec)
    if q_norm == 0:
        q_norm = 1.0
    c_norms = np.linalg.norm(doc_vecs, axis=1)
    c_norms = np.where(c_norms == 0, 1.0, c_norms)
    sim_to_query: np.ndarray = (doc_vecs @ query_vec) / (c_norms * q_norm)

    # ── Similarity: inter-document (N, N) ──────────────────────────
    sim_matrix = cosine_sim_matrix(doc_vecs)

    # ── Greedy selection ───────────────────────────────────────────
    selected: list[int] = []
    remaining = set(range(n))

    for _ in range(min(top_k, n)):
        best_idx = -1
        best_score = -np.inf

        for idx in remaining:
            relevance = sim_to_query[idx]

            if selected:
                redundancy = float(np.max(sim_matrix[idx, selected]))
            else:
                redundancy = 0.0

            score = lam * relevance - (1.0 - lam) * redundancy
            if score > best_score:
                best_score = score
                best_idx = idx

        selected.append(best_idx)
        remaining.discard(best_idx)

    return selected
