"""Dense and hybrid retrieval helpers for ViMedAQA chunks."""

import hashlib
from pathlib import Path
from typing import Protocol, Sequence

import faiss
import numpy as np
from numpy.typing import NDArray

from vndrugir.retrieval.fusion import Ranking, reciprocal_rank_fusion
from vndrugir.vimedaqa.data import Chunk


class TextEncoder(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        show_progress_bar: bool,
    ) -> NDArray[np.floating]: ...


class FaissDenseSearch:
    """Exact cosine retrieval using normalized vectors and IndexFlatIP."""

    def __init__(
        self,
        doc_ids: list[str],
        embeddings: NDArray[np.floating],
        encoder: TextEncoder,
    ) -> None:
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(doc_ids):
            raise ValueError("Embedding rows must match document ids")
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("FAISS requires a non-empty embedding matrix")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        normalized = matrix / np.maximum(norms, np.finfo(np.float32).tiny)
        self.doc_ids = doc_ids
        self.embeddings = np.ascontiguousarray(normalized, dtype=np.float32)
        self.encoder = encoder
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def search(self, query: str, top_k: int = 100) -> Ranking:
        if top_k <= 0 or not self.doc_ids:
            return []
        embedded = self.encoder.encode(
            [query],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vector = np.asarray(embedded[0], dtype=np.float32)
        if vector.shape != (self.embeddings.shape[1],):
            raise ValueError("Query and document embedding dimensions differ")
        norm = float(np.linalg.norm(vector))
        if norm:
            vector = vector / norm
        scores, indices = self.index.search(
            np.ascontiguousarray(vector.reshape(1, -1)),
            min(top_k, len(self.doc_ids)),
        )
        ranked = [
            (self.doc_ids[int(index)], float(score))
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        ]
        return sorted(ranked, key=lambda item: (-item[1], item[0]))


def embedding_fingerprint(chunks: Sequence[Chunk], revision: str) -> str:
    digest = hashlib.sha256()
    digest.update(revision.encode())
    for chunk in sorted(chunks, key=lambda item: item.chunk_id):
        digest.update(chunk.chunk_id.encode())
        digest.update(b"\0")
        digest.update(chunk.indexed_text.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def load_or_encode_embeddings(
    cache_path: Path,
    chunks: Sequence[Chunk],
    encoder: TextEncoder,
    revision: str,
    batch_size: int = 8,
) -> tuple[list[str], NDArray[np.float32], bool]:
    doc_ids = sorted(chunk.chunk_id for chunk in chunks)
    fingerprint = embedding_fingerprint(chunks, revision)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            cached_ids = [str(value) for value in cache["doc_ids"]]
            cached_fingerprint = str(cache["fingerprint"][0])
            embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
        if cached_ids == doc_ids and cached_fingerprint == fingerprint:
            return cached_ids, embeddings, True

    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    sentences = [by_id[chunk_id].indexed_text for chunk_id in doc_ids]
    embeddings = np.asarray(
        encoder.encode(
            sentences,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        ),
        dtype=np.float32,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(doc_ids):
        raise ValueError("Encoder output rows do not match chunk count")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        doc_ids=np.asarray(doc_ids, dtype=np.str_),
        embeddings=embeddings,
        fingerprint=np.asarray([fingerprint], dtype=np.str_),
        revision=np.asarray([revision], dtype=np.str_),
    )
    return doc_ids, embeddings, False


def hybrid_ranking(
    bm25_ranking: Ranking,
    dense_ranking: Ranking,
    top_k: int = 100,
) -> Ranking:
    return reciprocal_rank_fusion(
        [bm25_ranking, dense_ranking],
        k=60,
        top_k=top_k,
    )
