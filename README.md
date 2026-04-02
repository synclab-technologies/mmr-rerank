# mmr-rerank

Maximal Marginal Relevance (Carbonell & Goldstein, 1998) reranking for RAG pipelines. Greedy diversified selection with configurable λ — breaks volumetric dominance when a single large file floods the top results.

## Installation

```bash
pip install git+https://github.com/synclab-technologies/mmr-rerank.git
```

## Quick start

```python
import numpy as np
from mmr_rerank import mmr_rerank

# 6 document embeddings (dimension 4 for demo)
doc_vecs = np.array([
    [1.0, 0.0, 0.0, 0.0],   # doc 0
    [0.99, 0.1, 0.0, 0.0],   # doc 1 — very similar to doc 0
    [0.0, 1.0, 0.0, 0.0],   # doc 2 — different topic
    [0.0, 0.0, 1.0, 0.0],   # doc 3 — different topic
    [0.98, 0.05, 0.0, 0.0],  # doc 4 — similar to doc 0
    [0.0, 0.0, 0.0, 1.0],   # doc 5 — different topic
])

query_vec = np.array([1.0, 0.0, 0.0, 0.0])

# Pure relevance (λ=1.0) → docs 0, 1, 4 dominate (all similar to query)
pure = mmr_rerank(query_vec, doc_vecs, lam=1.0)

# MMR (λ=0.7) → doc 0 first, then diverse docs promoted
diverse = mmr_rerank(query_vec, doc_vecs, lam=0.7)
```

### Cosine similarity matrix

```python
from mmr_rerank import cosine_sim_matrix

sim = cosine_sim_matrix(doc_vecs)  # (N, N) symmetric matrix
```

### Top-k selection

```python
# Only return the top 3 most relevant & diverse indices
top3 = mmr_rerank(query_vec, doc_vecs, lam=0.7, top_k=3)
```

## How it works

1. **Compute** cosine similarity between each document and the query
2. **Compute** the (N, N) inter-document cosine similarity matrix (one-time, BLAS-backed)
3. **Greedily select** the document that maximizes:

$$\text{MMR}(d) = \lambda \cdot \text{sim}(d, q) - (1-\lambda) \cdot \max_{d_j \in S} \text{sim}(d, d_j)$$

Where *S* is the set of already-selected documents.

4. **Repeat** until `top_k` documents are selected

With λ=0.7, the first ~5 positions stay close to the relevance-only order, but from rank ~10 onwards, redundant documents from the same source are demoted in favor of under-represented sources.

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `lam` | 0.7 | λ ∈ [0, 1]. 1 = pure relevance, 0 = pure diversity |
| `top_k` | N (all) | Number of indices to return |

## References

- Carbonell, J. & Goldstein, J. (1998). *The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries*. SIGIR.

## License

MIT
