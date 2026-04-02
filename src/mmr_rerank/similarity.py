"""Cosine similarity helpers."""

from __future__ import annotations

import numpy as np


def cosine_sim_matrix(vectors: np.ndarray) -> np.ndarray:
    """Compute the (N, N) pairwise cosine-similarity matrix.

    Parameters
    ----------
    vectors:
        Array of shape ``(N, D)`` — one row per document embedding.

    Returns
    -------
    np.ndarray
        Symmetric ``(N, N)`` matrix where entry ``[i, j]`` is the cosine
        similarity between vectors *i* and *j*.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
    normed = vectors / norms
    return normed @ normed.T
