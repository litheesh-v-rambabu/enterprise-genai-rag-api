"""Hybrid retrieval: TF-IDF cosine (scikit-learn) fused with BM25.

Dense-style lexical vectors catch paraphrases; BM25 catches exact terms,
IDs and error codes that embeddings often miss. Scores are min-max
normalised per query and fused with a configurable weight, which is the
standard hybrid-search pattern used in enterprise RAG systems.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float
    tfidf_score: float
    bm25_score: float


class HybridRetriever:
    def __init__(self, alpha: float = 0.6, k1: float = 1.5, b: float = 0.75):
        """alpha = weight on TF-IDF; (1-alpha) = weight on BM25."""
        self.alpha = alpha
        self.k1 = k1
        self.b = b
        self.chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._doc_tokens: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0

    def index(self, chunks: list[Chunk]) -> int:
        self.chunks = list(chunks)
        texts = [c.text for c in self.chunks]
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform(texts)
        self._doc_tokens = [tokenize(t) for t in texts]
        self._avg_len = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens else 0.0
        )
        n = len(self._doc_tokens)
        df: Counter = Counter()
        for tokens in self._doc_tokens:
            df.update(set(tokens))
        self._idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }
        return len(self.chunks)

    def _bm25(self, query_tokens: list[str]) -> list[float]:
        scores = []
        for tokens in self._doc_tokens:
            counts = Counter(tokens)
            length = len(tokens) or 1
            score = 0.0
            for term in query_tokens:
                if term not in counts:
                    continue
                tf = counts[term]
                denom = tf + self.k1 * (1 - self.b + self.b * length / (self._avg_len or 1))
                score += self._idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
            scores.append(score)
        return scores

    @staticmethod
    def _normalise(values: list[float]) -> list[float]:
        if not values:
            return values
        lo, hi = min(values), max(values)
        if hi == lo:
            return [0.0] * len(values)
        return [(v - lo) / (hi - lo) for v in values]

    def search(self, query: str, top_k: int = 4) -> list[Hit]:
        if not self.chunks or self._vectorizer is None:
            return []
        query_vec = self._vectorizer.transform([query])
        tfidf = cosine_similarity(query_vec, self._matrix)[0].tolist()
        bm25 = self._bm25(tokenize(query))
        tfidf_n, bm25_n = self._normalise(tfidf), self._normalise(bm25)
        hits = [
            Hit(
                chunk=self.chunks[i],
                score=self.alpha * tfidf_n[i] + (1 - self.alpha) * bm25_n[i],
                tfidf_score=float(tfidf[i]),
                bm25_score=float(bm25[i]),
            )
            for i in range(len(self.chunks))
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        return [h for h in hits[:top_k] if h.score > 0]
