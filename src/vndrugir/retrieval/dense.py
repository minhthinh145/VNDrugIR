"""Dense cosine retrieval with an injectable sentence encoder."""

from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


FloatMatrix = NDArray[np.float32]


class SentenceEncoder(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> NDArray[np.floating]: ...


class DenseSearch:
    def __init__(
        self,
        doc_ids: list[str],
        embeddings: NDArray[np.floating],
        encoder: SentenceEncoder,
    ):
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(doc_ids):
            raise ValueError("Embedding rows must match document ids")
        self.doc_ids = doc_ids
        self.embeddings: FloatMatrix = matrix
        self.encoder = encoder

    @classmethod
    def build(
        cls,
        corpus: dict[str, str],
        encoder: SentenceEncoder,
        batch_size: int = 32,
    ) -> "DenseSearch":
        doc_ids = sorted(corpus)
        embeddings = encoder.encode(
            [corpus[doc_id] for doc_id in doc_ids],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return cls(doc_ids, embeddings, encoder)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            doc_ids=np.asarray(self.doc_ids, dtype=np.str_),
            embeddings=self.embeddings,
        )

    @classmethod
    def load(cls, path: Path, encoder: SentenceEncoder) -> "DenseSearch":
        with np.load(path, allow_pickle=False) as index:
            doc_ids = [str(value) for value in index["doc_ids"]]
            embeddings = np.asarray(index["embeddings"], dtype=np.float32)
        return cls(doc_ids, embeddings, encoder)

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        if top_k <= 0 or not self.doc_ids:
            return []
        query_embedding = self.encoder.encode(
            [query], batch_size=1, normalize_embeddings=True, show_progress_bar=False,
        )
        query_vector = np.asarray(query_embedding[0], dtype=np.float32)
        if query_vector.shape != (self.embeddings.shape[1],):
            raise ValueError("Query and document embedding dimensions differ")
        scores = self.embeddings @ query_vector
        limit = min(top_k, len(self.doc_ids))
        threshold = np.partition(scores, len(scores) - limit)[len(scores) - limit]
        candidate_indices = np.flatnonzero(scores >= threshold)
        ranked = sorted(
            ((self.doc_ids[index], float(scores[index])) for index in candidate_indices),
            key=lambda item: (-item[1], item[0]),
        )
        return ranked[:limit]
