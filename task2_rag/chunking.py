"""
chunking.py
-----------
Loads all .txt documents from the corpus/ folder and splits them into
overlapping word-based chunks, suitable for embedding.
"""

import os
from pathlib import Path
from typing import List, Dict

CORPUS_DIR = Path(__file__).parent / "corpus"


def load_corpus() -> List[Dict]:
    """Reads every .txt file in corpus/ and returns a list of {source, text}."""
    documents = []
    for file_path in sorted(CORPUS_DIR.glob("*.txt")):
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        documents.append({"source": file_path.name, "text": text})
    return documents


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> List[str]:
    """
    Splits `text` into word-based chunks of `chunk_size` words each,
    with `overlap` words shared between consecutive chunks so that
    context is not lost at chunk boundaries.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
        start = end - overlap  # step forward, keeping `overlap` words of context
    return chunks


def chunk_corpus(chunk_size: int = 120, overlap: int = 20) -> List[Dict]:
    """
    Loads every document in the corpus and returns a flat list of chunk
    records, each with: {"source": <filename>, "chunk_id": <int>, "text": <str>}.
    """
    documents = load_corpus()
    all_chunks = []
    for doc in documents:
        pieces = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for i, piece in enumerate(pieces):
            all_chunks.append({
                "source": doc["source"],
                "chunk_id": i,
                "text": piece,
            })
    return all_chunks


if __name__ == "__main__":
    chunks = chunk_corpus()
    print(f"Loaded and chunked corpus into {len(chunks)} chunks.")
    print("Example chunk:")
    print(chunks[0])
