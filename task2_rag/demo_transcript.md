# RAG Pipeline — Demo Transcript

This transcript is the **exact, unedited output** of running:

```bash
python rag_pipeline.py --backend mock
```

Backend used: **mock** (deterministic offline extractive answer generation,
so this transcript is reproducible with no network access or API key —
see README for details and how to switch to `--backend gemini`).
Embedding backend: `fallback_tfidf` (scikit-learn TF-IDF). Retrieval:
in-memory cosine-similarity vector store, top-k = 3.

---

## Query 1

**Query:** What are the main challenges of remote work for new employees?

**Retrieved chunks:**
1. `[score 0.228]` doc1_remote_work_basics.txt (chunk#2): "...cities or even countries in some cases. Employers often cite reduced office overhead costs and acces..."
2. `[score 0.227]` doc4_hiring_managing.txt (chunk#3): "...on documented outcomes and peer feedback, since a remote manager has less direct visibility into day..."
3. `[score 0.135]` doc1_remote_work_basics.txt (chunk#0): "Remote Work Basics Remote work, also called telecommuting or working from home, refers to a work arr..."

**Generated answer:**
> cities or even countries in some cases. Employers often cite reduced office overhead costs and access to a wider talent pool that is not limited by geography. (grounded in: doc1_remote_work_basics.txt)

---

## Query 2

**Query:** What tools do remote teams typically use for communication?

**Retrieved chunks:**
1. `[score 0.343]` doc2_remote_tools.txt (chunk#0): "Tools Commonly Used for Remote Work Remote teams rely heavily on software to replace the informal co..."
2. `[score 0.282]` doc2_remote_tools.txt (chunk#1): "...exhausting and leave little time for focused individual work. Asynchronous communication tools, most..."
3. `[score 0.237]` doc2_remote_tools.txt (chunk#2): "...tools help teams see what tasks are in progress, who owns them, and what is blocked. Because remote..."

**Generated answer:**
> Tools Commonly Used for Remote Work Remote teams rely heavily on software to replace the informal communication that used to happen in a physical office. These tools generally fall into a few categories: synchronous communication, asynchronous communication, project tracking, and file storage. (grounded in: doc2_remote_tools.txt)

---

## Query 3

**Query:** How can remote employees avoid burnout?

**Retrieved chunks:**
1. `[score 0.248]` doc3_productivity_wellbeing.txt (chunk#3): "Burnout is also a documented risk specific to remote work, sometimes called 'always on' culture, whe..."
2. `[score 0.152]` doc3_productivity_wellbeing.txt (chunk#2): "...replicating something like a commute, for example a short walk before starting work and another afte..."
3. `[score 0.120]` doc2_remote_tools.txt (chunk#3): "...remote teams establish norms in writing, such as expected response times, which hours are considered..."

**Generated answer:**
> Burnout is also a documented risk specific to remote work, sometimes called "always on" culture, where the boundary between work and personal life blurs because the laptop is always within reach. Employees and managers who explicitly set and respect boundaries, such as not sending messages outside agreed hours or clearly marking oneself as offline, tend to report lower burnout rates than those without such boundaries. (grounded in: doc3_productivity_wellbeing.txt)

---

## Query 4

**Query:** Why do companies require a VPN for remote employees?

**Retrieved chunks:**
1. `[score 0.282]` doc5_security_legal.txt (chunk#0): "Security and Legal Considerations for Remote Work Remote work introduces security considerations tha..."
2. `[score 0.164]` doc1_remote_work_basics.txt (chunk#0): "Remote Work Basics Remote work, also called telecommuting or working from home, refers to a work arr..."
3. `[score 0.093]` doc5_security_legal.txt (chunk#2): "...or national borders can create complications around taxation and labor law. An employee who lives in..."

**Generated answer:**
> Security and Legal Considerations for Remote Work Remote work introduces security considerations that a traditional office network largely handles automatically. When employees connect from home networks, coffee shops, or shared living spaces, the company loses the protection normally provided by a controlled office network and firewall. (grounded in: doc5_security_legal.txt)

---

## Query 5

**Query:** What should managers focus on when managing remote teams?

**Retrieved chunks:**
1. `[score 0.248]` doc4_hiring_managing.txt (chunk#1): "...or paid trial tasks that closely resemble the actual work the candidate would do. This is intended t..."
2. `[score 0.169]` doc2_remote_tools.txt (chunk#1): "...exhausting and leave little time for focused individual work. Asynchronous communication tools, most..."
3. `[score 0.160]` doc2_remote_tools.txt (chunk#2): "...tools help teams see what tasks are in progress, who owns them, and what is blocked. Because remote..."

**Generated answer:**
> or paid trial tasks that closely resemble the actual work the candidate would do. This is intended to reduce bias and better predict on-the-job performance than conversation alone. (grounded in: doc4_hiring_managing.txt)

---

### Note on answer quality
The `mock` backend is a deterministic, offline **extractive** generator — it
takes the first 1-2 sentences of the top-retrieved chunk rather than
synthesizing a fluent answer. This is intentional: it lets the pipeline
(and this transcript) be produced and reproduced with **zero network access
and no API key**, which was the main design goal for the mock backend.
Retrieval quality (which chunks get pulled) is identical regardless of
backend. Running `python rag_pipeline.py --backend gemini` with a
`GEMINI_API_KEY` set retrieves the exact same chunks shown above, but feeds
them to Gemini to produce a more natural, synthesized answer instead of raw
extracted sentences.
