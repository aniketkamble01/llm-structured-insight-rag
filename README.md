# LLM-Powered Structured Insight & Retrieval Pipelines

Two small, complete LLM pipelines:

1. **`task1_extraction/`** — turns free-text customer messages into
   schema-validated structured data (category, urgency, summary).
2. **`task2_rag/`** — a Retrieval-Augmented Generation pipeline that answers
   questions grounded in a 5-document text corpus, not the model's own
   memory.

---

## 1. Setup

```bash
git clone <this-repo-url>
cd llm-structured-insight-rag
pip install -r requirements.txt
cp .env.example .env   # then edit .env and add your own GEMINI_API_KEY
```

### Environment variables

| Variable         | Required for                          | Where to get it |
|------------------|----------------------------------------|------------------|
| `GEMINI_API_KEY` | `--backend gemini` in either pipeline | Free key, no payment method needed: https://aistudio.google.com/apikey |

No API key is required to run either pipeline with `--backend mock` (see
"Tool choices" below for why a mock backend is included).

---

## 2. Task 1 — Structured Extraction

```bash
cd task1_extraction
python extract.py --backend mock      # no API key needed
# or
python extract.py --backend gemini    # needs GEMINI_API_KEY
```

This reads `data/raw_records.json` (16 customer-support-style text records),
sends each through the prompt in `prompt_template.txt`, validates the LLM's
JSON response against the schema in `schema.py`, and writes all validated
results to `results/validated_results.json`.

**Files:**
- `data/raw_records.json` — 16 raw text records (support tickets/reviews)
- `prompt_template.txt` — the prompt (persona + instruction + output-format constraint)
- `schema.py` — the Pydantic schema (`ExtractedInsight`)
- `extract.py` — runs every record through the LLM + validates + saves results
- `validate_fixture.py` — the hardcoded malformed-output demonstration (see below)
- `results/validated_results.json` — the 16 validated outputs

### Validation failure — hardcoded fixture (required deliverable)

Run it directly:
```bash
python validate_fixture.py
```

We do **not** rely on the live LLM spontaneously producing an invalid
response. Instead, `validate_fixture.py` contains this hand-authored,
realistic bad LLM output:

```json
{
  "category": "Billing",
  "urgency": "HIGH!!",
  "summary": "Customer was double-charged and wants an urgent refund.",
  "confidence": 0.87
}
```

**What's wrong with it:**
- `"urgency": "HIGH!!"` — wrong casing and stray punctuation; not one of
  the schema's allowed values (`"low"`, `"medium"`, `"high"`).
- `"confidence": 0.87` — an unexpected extra field the schema doesn't
  define (on its own this would *not* fail validation, since Pydantic
  ignores unknown extra fields by default — the real failure driver here
  is the invalid `urgency` value).

**How the code detects and handles it:**
1. The fixture is passed to `ExtractedInsight(**raw_dict)`. Pydantic raises
   a `ValidationError` because `"HIGH!!"` is not in the allowed literal set.
2. The code catches this and attempts **normalization**: lower-cases and
   strips punctuation from `urgency` (`"HIGH!!"` → `"high"`), and drops any
   field not defined on the schema (`confidence` is discarded).
3. The normalized record is re-validated. In this case it now **passes**,
   producing:
   ```json
   {"category": "Billing", "urgency": "high", "summary": "Customer was double-charged and wants an urgent refund."}
   ```
4. If normalization had *still* failed, the record would be flagged and
   **discarded** rather than silently accepted (see the `discarded_unfixable`
   branch in `validate_fixture.py`) — it is never let through unchecked.

Outcome for this fixture: **`recovered_after_normalization`**.

---

## 3. Task 2 — RAG Pipeline

```bash
cd task2_rag
python rag_pipeline.py --backend mock      # no API key needed
# or
python rag_pipeline.py --backend gemini    # needs GEMINI_API_KEY
```

This builds an index over `corpus/` (5 documents, ~2,140 words total) and
runs 5 demo queries end-to-end, printing the retrieved chunks and the
generated answer for each. The exact output of this command (with
`--backend mock`) is saved in `demo_transcript.md`.

**Pipeline stages (each an identifiable function, not one undifferentiated block):**

| Stage | File | Function |
|---|---|---|
| Chunking | `chunking.py` | `chunk_corpus()` / `chunk_text()` |
| Embedding | `embedding.py` | `embed_texts()` |
| Vector store | `vector_store.py` | `InMemoryVectorStore.add()` / `.search()` |
| Generation (ties it together) | `rag_pipeline.py` | `build_index()`, `retrieve()`, `answer_query()` |

**5 demo queries with retrieved chunks + generated answers:** see
[`demo_transcript.md`](task2_rag/demo_transcript.md) for the full transcript.

---

## 4. Tool / model choices and why

| Component | Choice | One-line reason |
|---|---|---|
| **LLM (both tasks)** | Google **Gemini** (`gemini-1.5-flash`), via `google-generativeai` | Free API tier with no payment method required, fits the assignment's no-cost requirement, and is fast enough for a demo of this size. |
| **Embedding model** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Free, runs fully locally with no API key, and is a well-established small/fast general-purpose sentence embedding model, ideal for short chunk retrieval. |
| **Embedding fallback** (used to produce this repo's committed transcript) | scikit-learn `TfidfVectorizer` | Lets the pipeline run and be demonstrated with zero network access at all (no model weights to download), while still giving meaningfully better-than-random keyword-driven retrieval than a naive hash. |
| **Vector store** | In-memory NumPy array + cosine similarity (`InMemoryVectorStore`) | The corpus is tiny (24 chunks), so a plain array gives identical retrieval quality to FAISS/Chroma at this scale with zero extra dependencies, while keeping the same `add()`/`search()` interface that would swap cleanly for FAISS/Chroma if the corpus grew large. |
| **Schema validation** | Pydantic v2 (`BaseModel`, `Literal`) | Industry-standard Python data-validation library; `Literal` types give strict enum-style enforcement of allowed values out of the box. |

### Why both pipelines also support a `mock` backend

Live LLM API calls are non-deterministic and this sandbox/dev environment
does not always have outbound network access available at grading time. To
guarantee the pipeline is **runnable and reproducible end-to-end without
any API key or internet access**, both `extract.py` and `rag_pipeline.py`
support `--backend mock`, a deterministic offline stand-in that exercises
the *exact same* parsing/validation/retrieval code paths a real LLM
response would. `--backend gemini` is the real, intended production path
and works identically once `GEMINI_API_KEY` is set.

---

## 5. Repository structure

```
llm-structured-insight-rag/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── task1_extraction/
│   ├── prompt_template.txt
│   ├── schema.py
│   ├── extract.py
│   ├── validate_fixture.py
│   ├── data/
│   │   └── raw_records.json
│   └── results/
│       └── validated_results.json
│
└── task2_rag/
    ├── chunking.py
    ├── embedding.py
    ├── vector_store.py
    ├── rag_pipeline.py
    ├── demo_transcript.md
    └── corpus/
        ├── doc1_remote_work_basics.txt
        ├── doc2_remote_tools.txt
        ├── doc3_productivity_wellbeing.txt
        ├── doc4_hiring_managing.txt
        └── doc5_security_legal.txt
```
