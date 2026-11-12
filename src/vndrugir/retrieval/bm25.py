"""Baseline BM25 (Okapi) cài đặt thuần Python trên corpus hồ sơ thuốc."""
import math
from collections import Counter
from collections.abc import Iterable
from typing import overload

from vndrugir.normalize import tokenize
from vndrugir.retrieval.fusion import Ranking


class BM25:
    def __init__(self, corpus: dict[str, str], k1: float = 1.5, b: float = 0.75):
        """corpus: ánh xạ doc_id -> văn bản đại diện của hồ sơ thuốc."""
        self.k1 = k1
        self.b = b
        self.doc_ids = list(corpus)
        self._doc_indices = {
            doc_id: index for index, doc_id in enumerate(self.doc_ids)
        }
        self.docs = [tokenize(corpus[i]) for i in self.doc_ids]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / len(self.docs) if self.docs else 0.0
        self.tf = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(self.docs)
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _score_document(self, query: str, doc_index: int) -> float:
        score = 0.0
        counts = self.tf[doc_index]
        length = self.doc_len[doc_index]
        for term in tokenize(query):
            freq = counts.get(term, 0)
            if not freq:
                continue
            denom = freq + self.k1 * (1 - self.b + self.b * length / self.avgdl)
            score += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / denom
        return score

    @overload
    def score(self, query: str, doc_ids: int) -> float: ...

    @overload
    def score(self, query: str, doc_ids: Iterable[str]) -> Ranking: ...

    def score(
        self,
        query: str,
        doc_ids: int | Iterable[str],
    ) -> float | Ranking:
        if isinstance(doc_ids, int):
            return self._score_document(query, doc_ids)
        scored = [
            (doc_id, self._score_document(query, self._doc_indices[doc_id]))
            for doc_id in doc_ids
        ]
        return sorted(scored, key=lambda item: (-item[1], item[0]))

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        scored = [
            (self.doc_ids[i], self._score_document(query, i))
            for i in range(len(self.docs))
        ]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
