"""Streamlit chat UI for the PEP document assistant.

Run:  streamlit run app/streamlit_app.py
Set ANTHROPIC_API_KEY for generated answers; without it the app shows extractive answers.
"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generate import MODEL, answer  # noqa: E402
from retriever import Retriever, load_chunks  # noqa: E402

st.set_page_config(page_title="PEP Document Assistant", page_icon="📚", layout="wide")


@st.cache_resource
def get_retriever():
    return Retriever(load_chunks())


if not (ROOT / "data" / "chunks.jsonl").exists():
    st.error("No index found. Run `python src/ingest.py` first.")
    st.stop()

retriever = get_retriever()
peps = sorted({(c["pep"], c["title"]) for c in retriever.chunks})

with st.sidebar:
    st.header("📚 Knowledge base")
    st.write(f"{len(peps)} Python Enhancement Proposals · {len(retriever.chunks)} chunks")
    k = st.slider("Passages to retrieve", 3, 10, 5)
    st.caption(f"Retrieval: hybrid BM25 + TF-IDF (RRF) · Generation: {MODEL}")
    with st.expander("Documents"):
        for n, title in peps:
            st.write(f"PEP {n}: {title}")

st.title("📚 Ask the Python PEPs")
st.caption("Answers are grounded in the official PEP documents and cite their sources.")

examples = [
    "What is the maximum recommended line length?",
    "How do I write a match statement?",
    "Can I write a union type as int | str?",
]
cols = st.columns(len(examples))
clicked = None
for col, ex in zip(cols, examples, strict=True):
    if col.button(ex, use_container_width=True):
        clicked = ex

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    st.chat_message("user").write(turn["q"])
    st.chat_message("assistant").write(turn["a"])

question = st.chat_input("Ask a question about Python's PEPs...") or clicked
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents..."):
            result = answer(question, retriever, k=k)
        st.write(result["answer"])
        with st.expander("Sources"):
            for s in result["sources"]:
                st.markdown(f"**[{s['n']}] PEP {s['pep']} – {s['title']}** › {s['section']}")
                st.caption(s["text"][:400] + "...")
    st.session_state.history.append({"q": question, "a": result["answer"]})
