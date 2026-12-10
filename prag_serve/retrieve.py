"""BM25 retrieval over library passages."""

from pathlib import Path

import bm25s


class BM25:
    def __init__(self, retriever):
        self.retriever = retriever

    @classmethod
    def build(cls, texts: list[str]) -> "BM25":
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
        return cls(retriever)

    @classmethod
    def load(cls, path: Path) -> "BM25":
        return cls(bm25s.BM25.load(str(path)))

    def save(self, path: Path) -> None:
        self.retriever.save(str(path))

    def search(self, query: str, k: int) -> list[int]:
        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        k = min(k, self.retriever.scores["num_docs"])
        results, _ = self.retriever.retrieve(tokens, k=k, show_progress=False)
        return results[0].tolist()
