"""Retrieval over the multilingual agronomy knowledge base.

Uses character n-gram TF-IDF so that English, Hindi and Punjabi queries work
without downloading any embedding model. The `KnowledgeBase.search` interface
is deliberately small so a dense-embedding retriever (e.g. multilingual-e5)
can be dropped in later and compared in your evaluation chapter.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"


@dataclass
class Hit:
    doc: dict
    score: float


class KnowledgeBase:
    def __init__(self, path: Path = KB_PATH):
        self.docs: list[dict] = json.loads(Path(path).read_text(encoding="utf-8"))
        corpus = [self._doc_text(d) for d in self.docs]
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, lowercase=True
        )
        self.matrix = self.vectorizer.fit_transform(corpus)

    @staticmethod
    def _doc_text(d: dict) -> str:
        # Keywords are repeated so they weigh more than body text.
        kw = " ".join(d.get("keywords", []))
        return " ".join([d["title"], kw, kw, d["text_en"], d.get("text_hi", ""), d.get("text_pa", "")])

    def search(self, query: str, k: int = 3, min_score: float = 0.04) -> list[Hit]:
        if not query.strip():
            return []
        q = self.vectorizer.transform([query])
        scores = linear_kernel(q, self.matrix).ravel()
        order = np.argsort(-scores)[:k]
        return [Hit(self.docs[i], float(scores[i])) for i in order if scores[i] >= min_score]
