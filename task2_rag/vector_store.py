"""
vector_store.py
----------------
A simple in-memory vector store: holds chunk texts + metadata alongside
their embedding vectors, and supports top-k cosine-similarity search.

An in-memory numpy-based store is used here (rather than FAISS/Chroma)
because the corpus is small (a few dozen chunks) — for this scale a plain
numpy array gives identical retrieval quality with zero extra dependencies,
while remaining a drop-in concept that would swap cleanly for FAISS/Chroma
at larger scale.
"""

from typing import List, Dict
import numpy as np


class InMemoryVectorStore:
    def __init__(self):
        self._chunks: List[Dict] = []   # metadata: source, chunk_id, text
        self._embeddings: np.ndarray = None  # shape (n_chunks, dim)

    def add(self, chunks: List[Dict], embeddings: np.ndarray):
        """Adds chunk metadata and their corresponding embedding vectors."""
        assert len(chunks) == embeddings.shape[0], "chunks/embeddings length mismatch"
        self._chunks = chunks
        self._embeddings = embeddings

    def _cosine_similarity(self, query_vec: np.ndarray) -> np.ndarray:
        """Returns cosine similarity of query_vec against every stored embedding."""
        emb_norms = np.linalg.norm(self._embeddings, axis=1, keepdims=True)
        emb_norms[emb_norms == 0] = 1e-10
        normalized_embeddings = self._embeddings / emb_norms

        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            query_norm = 1e-10
        normalized_query = query_vec / query_norm

        return normalized_embeddings @ normalized_query

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        """
        Returns the top_k most similar chunks to query_embedding, each as
        {"source", "chunk_id", "text", "score"}, sorted by descending score.
        """
        if self._embeddings is None or len(self._chunks) == 0:
            return []

        scores = self._cosine_similarity(query_embedding)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            result = dict(self._chunks[idx])
            result["score"] = float(scores[idx])
            results.append(result)
        return results


if __name__ == "__main__":
    # tiny smoke test
    from chunking import chunk_corpus
    from embedding import embed_texts

    chunks = chunk_corpus()
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts, backend="fallback_tfidf")

    store = InMemoryVectorStore()
    store.add(chunks, embeddings)

    query_vec = embed_texts(["How do I stay productive at home?"], backend="fallback_tfidf")[0]
    results = store.search(query_vec, top_k=3)
    for r in results:
        print(f"[{r['score']:.3f}] {r['source']} chunk#{r['chunk_id']}: {r['text'][:80]}...")
