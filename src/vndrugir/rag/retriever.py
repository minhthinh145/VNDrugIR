"""Live BM25, dense, and RRF retrieval over the pinned ViMedAQA chunks."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from vndrugir.retrieval.bm25 import BM25
from vndrugir.retrieval.dahr import DahrConfig, extract_anchors, rerank
from vndrugir.vimedaqa.data import Chunk
from vndrugir.vimedaqa.retrieval import (
    FaissDenseSearch,
    TextEncoder,
    embedding_fingerprint,
    hybrid_ranking,
)

RetrievalSystem = Literal["bm25", "dense", "hybrid", "dahr"]

MODEL_ID = "BAAI/bge-m3"
MODEL_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
MODEL_MAX_LENGTH = 512
RETRIEVAL_DEPTH = 100


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    title: str
    section_title: str
    content: str
    url: str


def load_bge_encoder() -> TextEncoder:
    os.environ["OMP_NUM_THREADS"] = "8"
    os.environ["MKL_NUM_THREADS"] = "8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(8)
    torch.set_num_interop_threads(8)
    model = SentenceTransformer(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=False,
        device="cpu",
    )
    model.max_seq_length = MODEL_MAX_LENGTH
    return model


class LiveRetriever:
    """In-memory retrieval index with the same scoring path as the benchmark."""

    def __init__(
        self,
        chunks: list[Chunk],
        doc_ids: list[str],
        embeddings: NDArray[np.floating],
        encoder: TextEncoder,
        dahr_config: DahrConfig | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("The chunk collection is empty")
        self._chunks = {
            chunk.chunk_id: RetrievedChunk(
                chunk_id=chunk.chunk_id,
                title=chunk.title,
                section_title=chunk.section_title,
                content=chunk.content,
                url=chunk.source_url,
            )
            for chunk in chunks
        }
        if len(self._chunks) != len(chunks):
            raise ValueError("Chunk ids must be unique")
        self._bm25 = BM25(
            {chunk.chunk_id: chunk.indexed_text for chunk in chunks},
        )
        self._dense = FaissDenseSearch(doc_ids, embeddings, encoder)
        self._dahr = dahr_config
        self._dahr_passage_text = (
            {
                chunk.chunk_id: f"{chunk.title} {chunk.content}"
                for chunk in chunks
            }
            if dahr_config is not None
            else None
        )

    @classmethod
    def from_files(
        cls,
        chunks_path: Path,
        embeddings_path: Path,
        encoder: TextEncoder,
        model_revision: str = MODEL_REVISION,
        dahr_config: DahrConfig | None = None,
    ) -> LiveRetriever:
        chunks = _load_chunks(chunks_path)
        expected_ids = sorted(chunk.chunk_id for chunk in chunks)
        with np.load(embeddings_path, allow_pickle=False) as cache:
            doc_ids = [str(value) for value in cache["doc_ids"]]
            fingerprint = str(cache["fingerprint"][0])
            embeddings = np.asarray(cache["embeddings"], dtype=np.float32)
        expected_fingerprint = embedding_fingerprint(chunks, model_revision)
        if doc_ids != expected_ids:
            raise ValueError("Stored embedding ids do not match the chunk file")
        if fingerprint != expected_fingerprint:
            raise ValueError("Stored embeddings do not match the pinned chunks/model")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(doc_ids):
            raise ValueError("Stored embedding matrix has an invalid shape")
        return cls(chunks, doc_ids, embeddings, encoder, dahr_config=dahr_config)

    def chunk(self, chunk_id: str) -> RetrievedChunk:
        return self._chunks[chunk_id]

    def search(
        self,
        query: str,
        system: RetrievalSystem,
        top_k: int = RETRIEVAL_DEPTH,
    ) -> list[tuple[str, float]]:
        ranking, _ = self.search_with_gate(query, system, top_k=top_k)
        return ranking

    def search_with_gate(
        self,
        query: str,
        system: RetrievalSystem,
        top_k: int = RETRIEVAL_DEPTH,
    ) -> tuple[list[tuple[str, float]], float]:
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if system == "bm25":
            ranking = self._bm25.search(query, top_k=top_k)
            return ranking, ranking[0][1] if ranking else 0.0
        if system == "dense":
            ranking = self._dense.search(query, top_k=top_k)
            return ranking, ranking[0][1] if ranking else 0.0
        if system == "hybrid":
            return self._hybrid(query, top_k)
        if system == "dahr":
            # §6: DAHR-RAG context = DAHR re-ranking of the live hybrid
            # top-100; the gate is identical to hybrid's (dense top-1).
            if self._dahr is None or self._dahr_passage_text is None:
                raise ValueError(
                    "system 'dahr' requires a DahrConfig on the retriever",
                )
            ranking, gate_score = self._hybrid(query, RETRIEVAL_DEPTH)
            anchors = extract_anchors(
                query, self._dahr.lexicon,
                lexicon_pattern=self._dahr.lexicon_pattern,
            )
            reranked = rerank(
                ranking,
                anchors,
                self._dahr_passage_text,
                self._dahr.lambdas,
            )
            return reranked[:top_k], gate_score
        raise ValueError(f"Unknown retrieval system: {system!r}")

    def _hybrid(
        self,
        query: str,
        top_k: int = RETRIEVAL_DEPTH,
    ) -> tuple[list[tuple[str, float]], float]:
        bm25_ranking = self._bm25.search(
            query,
            top_k=RETRIEVAL_DEPTH,
        )
        dense_ranking = self._dense.search(
            query,
            top_k=RETRIEVAL_DEPTH,
        )
        ranking = hybrid_ranking(
            bm25_ranking,
            dense_ranking,
            top_k=top_k,
        )
        gate_score = dense_ranking[0][1] if dense_ranking else 0.0
        return ranking, gate_score


def _load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            chunks.append(
                Chunk(
                    chunk_id=str(row["chunk_id"]),
                    document_id=str(row["document_id"]),
                    title=str(row["title"]),
                    section_title=str(row["section_title"]),
                    content=str(row["content"]),
                    source_url=str(row["source_url"]),
                    start_char=int(row["start_char"]),
                    end_char=int(row["end_char"]),
                ),
            )
    return chunks
