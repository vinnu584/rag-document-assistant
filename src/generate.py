"""Answer questions from retrieved chunks with the Claude API, citing sources.

If no ANTHROPIC_API_KEY is set, the assistant falls back to an extractive answer (the most
relevant passages), so the app still works for retrieval demos.

Usage:
    python src/generate.py "What is the maximum recommended line length?"
"""

import os
import sys
from pathlib import Path

try:  # load ANTHROPIC_API_KEY from a .env file if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retriever import Retriever, load_chunks  # noqa: E402

MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = """You answer questions about Python Enhancement Proposals (PEPs).
Use ONLY the numbered context passages. Cite the passages you use like [1] or [2][3].
If the context does not contain the answer, say "I couldn't find that in the documents."
Be concise: 2-5 sentences, with a short code example only if it helps."""


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] PEP {c['pep']} – {c['title']} › {c['section']}\n{c['text']}" for i, c in enumerate(chunks, 1)
    )


def answer(question: str, retriever: Retriever, k: int = 5) -> dict:
    chunks = retriever.search(question, k=k)
    sources = [
        {"n": i, "pep": c["pep"], "title": c["title"], "section": c["section"], "text": c["text"]}
        for i, c in enumerate(chunks, 1)
    ]

    if not os.getenv("ANTHROPIC_API_KEY"):
        top = chunks[0]
        text = (
            f"(No API key set, so here is the most relevant passage.)\n\n"
            f"From PEP {top['pep']} › {top['section']}: {top['text'][:600]}... [1]"
        )
        return {"answer": text, "sources": sources, "mode": "extractive"}

    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL,
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {question}"}],
    )
    text = "".join(block.text for block in msg.content if block.type == "text")
    return {"answer": text, "sources": sources, "mode": "generative"}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the maximum recommended line length?"
    result = answer(q, Retriever(load_chunks()))
    print(result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  [{s['n']}] PEP {s['pep']} › {s['section']}")
