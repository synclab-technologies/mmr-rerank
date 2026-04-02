"""Tests for mmr-rerank package."""

import numpy as np
import pytest

from mmr_rerank import cosine_sim_matrix, mmr_rerank


# ── Fixtures ───────────────────────────────────────────────────

@pytest.fixture
def clustered_docs():
    """Two clusters: docs 0-2 (x-axis), docs 3-5 (y-axis)."""
    return np.array([
        [1.0, 0.0, 0.0],   # cluster A
        [0.95, 0.1, 0.0],   # cluster A
        [0.9, 0.15, 0.0],   # cluster A
        [0.0, 1.0, 0.0],   # cluster B
        [0.0, 0.95, 0.1],   # cluster B
        [0.0, 0.9, 0.15],   # cluster B
    ], dtype=np.float32)


@pytest.fixture
def query_a():
    """Query aligned with cluster A."""
    return np.array([1.0, 0.0, 0.0], dtype=np.float32)


# ── cosine_sim_matrix ──────────────────────────────────────────

class TestCosineSimilarityMatrix:
    def test_shape(self):
        vecs = np.random.randn(5, 8).astype(np.float32)
        sim = cosine_sim_matrix(vecs)
        assert sim.shape == (5, 5)

    def test_diagonal_is_one(self):
        vecs = np.random.randn(4, 6).astype(np.float32)
        sim = cosine_sim_matrix(vecs)
        np.testing.assert_allclose(np.diag(sim), 1.0, atol=1e-6)

    def test_symmetric(self):
        vecs = np.random.randn(4, 6).astype(np.float32)
        sim = cosine_sim_matrix(vecs)
        np.testing.assert_allclose(sim, sim.T, atol=1e-6)

    def test_orthogonal_vectors(self):
        vecs = np.eye(3, dtype=np.float32)
        sim = cosine_sim_matrix(vecs)
        expected = np.eye(3, dtype=np.float32)
        np.testing.assert_allclose(sim, expected, atol=1e-6)

    def test_zero_vector_handled(self):
        vecs = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        sim = cosine_sim_matrix(vecs)
        assert sim.shape == (2, 2)
        # zero vector normalized to itself → similarity with others is 0
        assert sim[0, 1] == pytest.approx(0.0, abs=1e-6)


# ── mmr_rerank ─────────────────────────────────────────────────

class TestMMRRerank:
    def test_empty_corpus(self):
        q = np.array([1.0, 0.0])
        assert mmr_rerank(q, np.empty((0, 2))) == []

    def test_single_document(self):
        q = np.array([1.0, 0.0])
        docs = np.array([[0.5, 0.5]])
        assert mmr_rerank(q, docs) == [0]

    def test_returns_all_indices(self, clustered_docs, query_a):
        result = mmr_rerank(query_a, clustered_docs, lam=0.7)
        assert len(result) == 6
        assert set(result) == {0, 1, 2, 3, 4, 5}

    def test_top_k(self, clustered_docs, query_a):
        result = mmr_rerank(query_a, clustered_docs, lam=0.7, top_k=3)
        assert len(result) == 3

    def test_lam_1_pure_relevance(self, clustered_docs, query_a):
        """λ=1 → pure relevance, cluster A docs should all rank first."""
        result = mmr_rerank(query_a, clustered_docs, lam=1.0)
        # Top 3 should be cluster A (indices 0, 1, 2)
        assert set(result[:3]) == {0, 1, 2}

    def test_lam_07_promotes_diversity(self, clustered_docs, query_a):
        """λ=0.7 → cluster B docs should appear earlier than with λ=1."""
        pure = mmr_rerank(query_a, clustered_docs, lam=1.0)
        diverse = mmr_rerank(query_a, clustered_docs, lam=0.7)

        # In pure relevance, first cluster-B doc appears at position 3
        # With diversity, it should appear no later
        first_b_pure = next(i for i, idx in enumerate(pure) if idx >= 3)
        first_b_diverse = next(i for i, idx in enumerate(diverse) if idx >= 3)
        assert first_b_diverse <= first_b_pure

        # The diversity ordering should differ from pure relevance
        assert diverse != pure

    def test_most_relevant_doc_stays_first(self, clustered_docs, query_a):
        """Regardless of λ, the most relevant doc should be first."""
        result = mmr_rerank(query_a, clustered_docs, lam=0.7)
        assert result[0] == 0  # doc 0 is perfectly aligned with query

    def test_lam_0_pure_diversity(self, clustered_docs, query_a):
        """λ=0 → pure diversity, should alternate between clusters."""
        result = mmr_rerank(query_a, clustered_docs, lam=0.0)
        # After first pick, the 2nd pick should be from the other cluster
        first_cluster = 0 if result[0] < 3 else 1
        second_cluster = 0 if result[1] < 3 else 1
        assert first_cluster != second_cluster

    def test_identical_documents(self):
        """All identical docs → any order is valid, should not crash."""
        q = np.array([1.0, 0.0, 0.0])
        docs = np.tile([1.0, 0.0, 0.0], (5, 1)).astype(np.float32)
        result = mmr_rerank(q, docs, lam=0.7)
        assert len(result) == 5
        assert set(result) == {0, 1, 2, 3, 4}

    def test_zero_query_vector(self):
        """Zero query → should not crash, returns valid indices."""
        q = np.zeros(3)
        docs = np.random.randn(4, 3).astype(np.float32)
        result = mmr_rerank(q, docs, lam=0.7)
        assert len(result) == 4
        assert set(result) == {0, 1, 2, 3}

    def test_high_dimensional(self):
        """Smoke test with realistic dimensions (1024d)."""
        rng = np.random.default_rng(42)
        q = rng.standard_normal(1024).astype(np.float32)
        docs = rng.standard_normal((60, 1024)).astype(np.float32)
        result = mmr_rerank(q, docs, lam=0.7)
        assert len(result) == 60
        assert set(result) == set(range(60))
