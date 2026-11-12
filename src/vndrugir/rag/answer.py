"""RAG orchestration, abstention and citation handling."""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Protocol

from vndrugir.rag.idscope import ABSTENTION, IDENTITY_INSTRUCTION, IDScope
from vndrugir.rag.prompt import build_messages
from vndrugir.rag.retriever import RetrievalSystem, RetrievedChunk

_CITATION_GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
ANSWER_SYSTEMS = ("bm25", "hybrid", "dahr")
SHOWN_CHUNKS = 5


class Retriever(Protocol):
    def search_with_gate(
        self,
        query: str,
        system: RetrievalSystem,
        top_k: int = 100,
    ) -> tuple[list[tuple[str, float]], float]: ...

    def chunk(self, chunk_id: str) -> RetrievedChunk: ...


class Generator(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> tuple[str, float]: ...


def is_abstention(text: str) -> bool:
    normalized = unicodedata.normalize("NFC", text).lower()
    return "không đủ thông tin" in normalized


def parse_citations(text: str) -> list[int]:
    return [
        int(number.strip())
        for group in _CITATION_GROUP.findall(text)
        for number in group.split(",")
    ]


def citation_is_valid(citations: list[int], shown_count: int = SHOWN_CHUNKS) -> bool:
    return bool(citations) and all(1 <= number <= shown_count for number in citations)


def gate_abstains(score: float, tau: float) -> bool:
    return score < tau


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    citations: list[int]
    citation_valid: bool
    shown_chunk_ids: list[str]
    shown_chunks: list[RetrievedChunk]
    gate_score: float
    gate_abstain: bool
    llm_abstain: bool
    final_abstain: bool
    retrieval_ms: float
    generation_ms: float
    scope_abstain: bool = False
    scope_status: str = "disabled"
    scope_relations: tuple[str, ...] = ()
    scope_ms: float = 0.0

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [
            self.shown_chunk_ids[number - 1]
            for number in self.citations
            if 1 <= number <= len(self.shown_chunk_ids)
        ]


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        gate: dict[str, float],
        idscope: IDScope | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.gate = gate
        self.idscope = idscope

    def answer(self, question: str, system: str) -> RAGAnswer:
        if system not in ANSWER_SYSTEMS:
            raise ValueError(f"RAG system must be one of {ANSWER_SYSTEMS}")

        retrieval_started = time.perf_counter()
        ranking, gate_score = self.retriever.search_with_gate(
            question,
            system,  # type: ignore[arg-type]
            top_k=100,
        )
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1_000
        shown_chunk_ids = [chunk_id for chunk_id, _ in ranking[:SHOWN_CHUNKS]]
        shown_chunks = [
            self.retriever.chunk(chunk_id) for chunk_id in shown_chunk_ids
        ]
        scope_started = time.perf_counter()
        scoped = self.idscope.select(question, shown_chunks) if self.idscope else None
        if scoped is not None:
            shown_chunks = scoped.chunks
            shown_chunk_ids = [chunk.chunk_id for chunk in shown_chunks]
        scope_ms = (time.perf_counter() - scope_started) * 1_000 if scoped else 0.0
        scope_abstain = scoped is not None and not shown_chunks
        if scope_abstain:
            answer, generation_ms = ABSTENTION, 0.0
        else:
            messages = build_messages(question, shown_chunks)
            if scoped is not None:
                messages[0]["content"] += IDENTITY_INSTRUCTION
            answer, generation_ms = self.generator.generate(messages)
        citations = parse_citations(answer)
        gate_abstain = gate_abstains(gate_score, self.gate[system])
        llm_abstain = not scope_abstain and is_abstention(answer)
        return RAGAnswer(
            answer=answer,
            citations=citations,
            citation_valid=citation_is_valid(
                citations, len(shown_chunks) if scoped is not None else SHOWN_CHUNKS,
            ),
            shown_chunk_ids=shown_chunk_ids,
            shown_chunks=shown_chunks,
            gate_score=gate_score,
            gate_abstain=gate_abstain,
            llm_abstain=llm_abstain,
            final_abstain=gate_abstain or llm_abstain or scope_abstain,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            scope_abstain=scope_abstain,
            scope_status=scoped.status if scoped else "disabled",
            scope_relations=tuple(scoped.relations) if scoped else (),
            scope_ms=scope_ms,
        )
