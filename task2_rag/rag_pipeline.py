"""
rag_pipeline.py
----------------
Ties together chunking.py, embedding.py, and vector_store.py into a single
Retrieval-Augmented Generation pipeline:

    query -> embed query -> retrieve top-k chunks -> build grounded prompt
          -> call LLM -> return answer

Two LLM backends are supported, same pattern as task1_extraction/extract.py:
  --backend gemini  : uses Google Gemini's free API tier (GEMINI_API_KEY env var)
  --backend mock    : offline extractive fallback, no network/API key needed,
                       used for demonstration purposes in environments without
                       internet access.

Usage:
    python rag_pipeline.py --backend mock
    python rag_pipeline.py --backend gemini
"""

import os
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

import argparse
from typing import List, Dict

from chunking import chunk_corpus
from embedding import embed_texts
from vector_store import InMemoryVectorStore

EMBED_BACKEND = "fallback_tfidf"  # switch to "sentence-transformers" when network/model available
TOP_K = 3


def build_index():
    """Runs chunking + embedding + vector-store steps and returns a ready store."""
    chunks = chunk_corpus(chunk_size=120, overlap=20)
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts, backend=EMBED_BACKEND)

    store = InMemoryVectorStore()
    store.add(chunks, embeddings)
    return store


def retrieve(store: InMemoryVectorStore, query: str, top_k: int = TOP_K) -> List[Dict]:
    query_embedding = embed_texts([query], backend=EMBED_BACKEND)[0]
    return store.search(query_embedding, top_k=top_k)


def build_grounded_prompt(query: str, retrieved_chunks: List[Dict]) -> str:
    context_block = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in retrieved_chunks
    )
    prompt = f"""You are a helpful assistant that answers questions using ONLY the
context provided below. If the context does not contain the answer, say
"I don't have enough information in the provided documents to answer that."
Do not use outside knowledge.

CONTEXT:
{context_block}

QUESTION:
{query}

ANSWER (concise, grounded strictly in the context above):"""
    return prompt


def call_gemini(prompt: str) -> str:
    from google import genai
    
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Please ensure your .env file exists in the parent directory with a valid key."
        )
    
    client = genai.Client(api_key=api_key)
    
    response = client.models.generate_content(
        model="gemini-2.0-flash", 
        contents=prompt,
    )
    return response.text.strip()


def call_mock(query: str, retrieved_chunks: List[Dict]) -> str:
    """
    Offline stand-in for the generation step. Rather than calling a real
    LLM, it extracts the most relevant sentence(s) from the top retrieved
    chunk to produce a grounded, defensible answer. This lets the full
    retrieval -> generation pipeline be demonstrated with no network
    access or API key.
    """
    if not retrieved_chunks:
        return "I don't have enough information in the provided documents to answer that."

    best_chunk = retrieved_chunks[0]["text"]
    sentences = [s.strip() for s in best_chunk.split(".") if s.strip()]
    answer_sentences = sentences[:2]
    answer = ". ".join(answer_sentences).strip()
    if answer and not answer.endswith("."):
        answer += "."
    source = retrieved_chunks[0]["source"]
    return f"{answer} (grounded in: {source})"


def answer_query(store: InMemoryVectorStore, query: str, backend: str = "mock") -> Dict:
    retrieved = retrieve(store, query, top_k=TOP_K)
    prompt = build_grounded_prompt(query, retrieved)

    if backend == "gemini":
        answer = call_gemini(prompt)
    elif backend == "mock":
        answer = call_mock(query, retrieved)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    return {"query": query, "retrieved_chunks": retrieved, "answer": answer}


DEMO_QUERIES = [
    "What are the main challenges of remote work for new employees?",
    "What tools do remote teams typically use for communication?",
    "How can remote employees avoid burnout?",
    "Why do companies require a VPN for remote employees?",
    "What should managers focus on when managing remote teams?",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the RAG pipeline on demo queries.")
    parser.add_argument("--backend", choices=["gemini", "mock"], default="mock")
    args = parser.parse_args()

    print("Building index (chunking + embedding + vector store)...")
    store = build_index()
    print("Index built.\n")

    for q in DEMO_QUERIES:
        result = answer_query(store, q, backend=args.backend)
        print("=" * 80)
        print(f"QUERY: {result['query']}")
        print("-" * 80)
        print("RETRIEVED CHUNKS:")
        for c in result["retrieved_chunks"]:
            print(f"  [{c['score']:.3f}] {c['source']} (chunk#{c['chunk_id']}): {c['text'][:100]}...")
        print("-" * 80)
        print(f"ANSWER: {result['answer']}")
        print()