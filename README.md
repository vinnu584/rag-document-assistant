# 📚 RAG Document Assistant: ask questions about Python's PEPs

![CI](https://github.com/vinnu584/rag-document-assistant/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.11-blue) ![RAG](https://img.shields.io/badge/RAG-Claude%20API-informational) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A retrieval-augmented generation (RAG) assistant that answers questions from **27 official Python Enhancement Proposals**, with **cited sources** and a **measured retrieval evaluation**. It compares keyword search (BM25), vector search (TF-IDF) and a hybrid of both.

![App screenshot](reports/figures/app_screenshot.png)

## Why RAG?

LLMs can hallucinate and don't know your documents. RAG first **retrieves** the relevant passages from a trusted document set, then asks the LLM to answer **only from those passages** and cite them. This is how most company knowledge-base assistants work, and the same pipeline would work for HR policies, contracts or technical manuals.

## How it works

```
PEP documents ──► ingest.py ──► chunks (936) ──► retriever.py ──► top-k passages ──► generate.py ──► answer + [citations]
                  parse sections,                BM25 + TF-IDF                         Claude API,
                  220-word chunks,               fused with RRF                        grounded prompt
                  50-word overlap
```

1. **Ingestion:** downloads 27 PEPs from the official `python/peps` repository, strips reStructuredText markup, splits them by section heading, then into 220-word chunks with a 50-word overlap. Every chunk keeps its PEP number, title and section for citations.
2. **Retrieval:** three methods:
   - **BM25:** classic keyword ranking (term frequency, inverse document frequency, length normalisation)
   - **TF-IDF + cosine similarity:** sparse vector search with unigrams and bigrams
   - **Hybrid:** combines both rankings with **Reciprocal Rank Fusion**: `score = Σ 1 / (60 + rank)`
3. **Generation:** the top passages go to Claude with a system prompt that requires answers only from the context, with citations, and an "I couldn't find that" reply when the answer is missing. Without an API key the app falls back to showing the best passage, so the retrieval demo still works.

## Retrieval evaluation

I wrote **30 test questions**, each labelled with the PEP(s) that contain the answer (`eval/questions.json`). A retriever gets a hit@k if a chunk from a correct PEP is in its top k results.

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.80 | 0.93 | 0.97 | 0.87 |
| TF-IDF | **0.87** | 0.97 | **1.00** | **0.92** |
| Hybrid (RRF) | 0.77 | **1.00** | **1.00** | 0.88 |

![Retrieval comparison](reports/figures/retrieval_comparison.png)

### What I learned

- **Hybrid wins where it matters for RAG.** It's the only method that puts a correct passage in the **top 3 for every question**. The LLM sees 5 passages, so recall@k matters more than whether the right chunk is ranked first.
- **There's a trade-off at rank 1.** TF-IDF is better at hit@1. RRF averages ranks, so when BM25 confidently ranks a wrong chunk first, the fused ranking can be pulled away from the best one. Weighting the retrievers, or adding a reranker, would be the next step.
- **Typical failure:** questions phrased differently from the document vocabulary (for example "walrus operator" vs "assignment expressions"), or concepts that are mentioned in several PEPs. Dense embeddings would help with synonyms.
- **Evaluation caveat:** 30 self-written questions is a small set, and the label is PEP-level rather than exact-passage level. A larger, independently written test set would make the comparison more reliable.

## Project structure

```
├── src/
│   ├── ingest.py      # download, parse, clean and chunk the PEPs
│   ├── retriever.py   # BM25, TF-IDF and hybrid (RRF) retrieval
│   ├── generate.py    # grounded answer generation with Claude + citations
│   └── evaluate.py    # hit@k / MRR evaluation and chart
├── app/streamlit_app.py   # chat UI with sources
├── eval/questions.json    # 30 labelled test questions
├── data/                  # PEP source files + chunks.jsonl
├── reports/               # metrics, per-question results, figures
└── tests/
```

## Run it

```bash
pip install -r requirements.txt
python src/ingest.py                    # builds data/chunks.jsonl
python src/evaluate.py                  # retrieval metrics + chart
cp .env.example .env                    # add your ANTHROPIC_API_KEY for generated answers
streamlit run app/streamlit_app.py      # http://localhost:8501
python src/generate.py "How do I merge two dictionaries?"   # command-line answer
pytest
```

## Next steps

- Add dense embeddings and a cross-encoder reranker, and compare them against this baseline
- Evaluate answer quality (faithfulness, citation accuracy) as well as retrieval
- Let users upload their own PDFs and index them on the fly

## Licence

MIT. See [`LICENSE`](LICENSE). Data sources and their licences are listed in [`data/README.md`](data/README.md).

---

**Vinay Kumar Dachepalli** · M.Sc. Data Science & Business Intelligence, ISM Munich · [LinkedIn](https://linkedin.com/in/vinay-kumar-dachepalli-653278287)
