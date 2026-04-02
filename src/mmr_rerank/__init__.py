"""mmr-rerank — Maximal Marginal Relevance reranking for RAG pipelines."""

from mmr_rerank.similarity import cosine_sim_matrix
from mmr_rerank.mmr import mmr_rerank

__all__ = ["cosine_sim_matrix", "mmr_rerank"]
