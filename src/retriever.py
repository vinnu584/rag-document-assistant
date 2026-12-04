"""Retrieval over document chunks: BM25 (keyword), TF-IDF (vector) and a hybrid of both.

The hybrid uses Reciprocal Rank Fusion (RRF): each retriever ranks the chunks, and a chunk's
fused score is the sum of 1 / (k + rank) over retrievers. RRF needs no score normalisation,
which is why it is a common default for hybrid search.
"""

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"

STOPWORDS = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in STOPWORDS]


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Retriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        # include title and section in the indexed text: they are strong signals
        docs = [f"{c['title']} {c['section']} {c['text']}" for c in chunks]
        self.bm25 = BM25Okapi([tokenize(d) for d in docs])
        self.tfidf = TfidfVectorizer(
            tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True, min_df=1
        )
        self.matrix = self.tfidf.fit_transform(docs)

    def _rank_bm25(self, query: str) -> np.ndarray:
        return np.argsort(-self.bm25.get_scores(tokenize(query)))

    def _rank_tfidf(self, query: str) -> np.ndarray:
        scores = (self.matrix @ self.tfidf.transform([query]).T).toarray().ravel()
        return np.argsort(-scores)

    def search(self, query: str, k: int = 5, method: str = "hybrid", rrf_k: int = 60) -> list[dict]:
        if method == "bm25":
            order = self._rank_bm25(query)
        elif method == "tfidf":
            order = self._rank_tfidf(query)
        elif method == "hybrid":
            fused = np.zeros(len(self.chunks))
            for ranking in (self._rank_bm25(query), self._rank_tfidf(query)):
                fused[ranking] += 1.0 / (rrf_k + np.arange(1, len(ranking) + 1))
            order = np.argsort(-fused)
        else:
            raise ValueError(f"unknown method {method!r}")
        return [self.chunks[i] for i in order[:k]]
