"""Tests for chunking and retrieval (run with: pytest)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ingest import chunk_words, clean, parse_pep  # noqa: E402
from retriever import Retriever, tokenize  # noqa: E402

SAMPLE = """PEP: 9999
Title: A Test PEP

Abstract
========

This PEP is about bananas and ``code``.

Motivation
==========

Apples are discussed here at length.
"""


def test_parse_pep_title_and_sections():
    title, sections = parse_pep(SAMPLE)
    assert title == "A Test PEP"
    assert [h for h, _ in sections] == ["Abstract", "Motivation"]


def test_clean_removes_rst_markup():
    assert clean("see :pep:`8` and ``x``") == "see 8 and x"


def test_chunks_overlap_and_cover_text():
    words = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_words(words, size=200, overlap=50)
    assert len(chunks) == 3
    assert chunks[0].split()[-50:] == chunks[1].split()[:50]  # overlap preserved
    assert chunks[-1].split()[-1] == "w499"  # nothing lost at the end


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Walrus operator?") == ["walrus", "operator"]


def test_retriever_finds_relevant_chunk():
    chunks = [
        {"pep": 1, "title": "Fruit", "section": "Bananas", "text": "yellow bananas are tasty"},
        {"pep": 2, "title": "Cars", "section": "Engines", "text": "engines burn fuel quickly"},
    ]
    r = Retriever(chunks)
    for method in ("bm25", "tfidf", "hybrid"):
        assert r.search("tasty bananas", k=1, method=method)[0]["pep"] == 1


def test_evaluate_perfect_retriever_scores_one():
    from evaluate import evaluate

    chunks = [
        {"pep": 1, "title": "Fruit", "section": "Bananas", "text": "yellow bananas are tasty"},
        {"pep": 2, "title": "Cars", "section": "Engines", "text": "engines burn fuel quickly"},
        {"pep": 3, "title": "Music", "section": "Guitars", "text": "guitars have six strings"},
        {"pep": 4, "title": "Weather", "section": "Rain", "text": "rain falls from grey clouds"},
        {"pep": 5, "title": "Space", "section": "Planets", "text": "planets orbit the sun"},
    ]
    questions = [{"question": "tasty bananas", "pep": [1]}, {"question": "engines fuel", "pep": [2]}]
    summary, per_q = evaluate(Retriever(chunks), questions)
    assert (summary["hit@1"] == 1.0).all()
    assert (summary["MRR"] == 1.0).all()
    assert len(per_q) == 2 * len(summary)


def test_context_is_numbered_for_citations():
    from generate import build_context

    ctx = build_context([{"pep": 8, "title": "Style", "section": "Length", "text": "79 characters"}] * 2)
    assert ctx.startswith("[1] PEP 8")
    assert "\n\n[2] PEP 8" in ctx


def test_answer_without_api_key_falls_back_to_extractive(monkeypatch):
    from generate import answer

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    chunks = [{"pep": 1, "title": "Fruit", "section": "Bananas", "text": "yellow bananas are tasty"}]
    out = answer("bananas", Retriever(chunks), k=1)
    assert out["mode"] == "extractive"
    assert out["sources"][0]["pep"] == 1
