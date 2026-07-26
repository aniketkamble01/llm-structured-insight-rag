"""
embedding.py
------------
Generates embedding vectors for text chunks.

Primary backend: sentence-transformers (free, local, no API key needed).
Model used: "all-MiniLM-L6-v2" - small, fast, and a strong general-purpose
choice for semantic similarity search on short text chunks.

A lightweight offline fallback (pure Python bag-of-words hashing vector) is
included so this file — and the rest of the pipeline — can still be
demonstrated in environments where sentence-transformers cannot be
installed (e.g. no internet access to download the model weights).
Real usage should rely on the sentence-transformers backend.
"""

from typing import List
import numpy as np

_MODEL = None
_MODEL_NAME = "all-MiniLM-L6-v2"
_TFIDF_VECTORIZER = None
_TFIDF_CORPUS_TEXTS = None  # cache: the texts _TFIDF_VECTORIZER was fit on


def _load_model():
    """Lazily loads the sentence-transformers model (downloads on first use)."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(_MODEL_NAME)
    return _MODEL


def embed_texts(texts: List[str], backend: str = "sentence-transformers") -> np.ndarray:
    """
    Returns a 2D numpy array of shape (len(texts), embedding_dim).

    backend="sentence-transformers" (default, recommended): uses the local
        all-MiniLM-L6-v2 model, no API key required. Requires the model
        weights to be downloaded on first use (needs network access once).
    backend="fallback_tfidf": a scikit-learn TF-IDF vector, used as an
        offline fallback when sentence-transformers / the model download
        is unavailable (e.g. a fully offline sandbox). Much stronger than
        raw hashing for keyword-driven retrieval, though still not a true
        semantic embedding.
    """
    if backend == "sentence-transformers":
        model = _load_model()
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings
    elif backend == "fallback_tfidf":
        return _fallback_tfidf_embed(texts)
    else:
        raise ValueError(f"Unknown embedding backend: {backend}")


def _fallback_tfidf_embed(texts: List[str]) -> np.ndarray:
    """
    TF-IDF based embedding used only as an offline fallback. The vectorizer
    is fit once on the first batch of texts it sees (typically the full
    corpus of chunks) and reused for subsequent calls (e.g. embedding a
    new query) so that query and corpus vectors live in the same vector
    space.
    """
    global _TFIDF_VECTORIZER, _TFIDF_CORPUS_TEXTS
    from sklearn.feature_extraction.text import TfidfVectorizer

    if _TFIDF_VECTORIZER is None:
        _TFIDF_VECTORIZER = TfidfVectorizer(stop_words="english")
        _TFIDF_VECTORIZER.fit(texts)
        _TFIDF_CORPUS_TEXTS = texts

    vectors = _TFIDF_VECTORIZER.transform(texts)
    return vectors.toarray()


def _fallback_hash_embed(texts: List[str], dim: int = 256) -> np.ndarray:
    """
    Deterministic, dependency-free bag-of-words hashing embedding.
    NOT a substitute for a real semantic embedding model in production —
    included only so the pipeline can run end-to-end without network
    access or heavyweight downloads, for offline demonstration purposes.
    """
    vectors = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            idx = hash(word) % dim
            vectors[i, idx] += 1.0
        norm = np.linalg.norm(vectors[i])
        if norm > 0:
            vectors[i] /= norm
    return vectors


if __name__ == "__main__":
    sample = ["Remote work improves flexibility.", "VPNs secure remote connections."]
    vecs = embed_texts(sample, backend="fallback_tfidf")
    print("Embedding shape:", vecs.shape)
