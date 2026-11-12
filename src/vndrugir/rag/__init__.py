"""Retrieval-augmented generation for ViMedAQA."""

from vndrugir.rag.answer import (
    RAGAnswer,
    RAGPipeline,
    citation_is_valid,
    gate_abstains,
    is_abstention,
    parse_citations,
)
from vndrugir.rag.generator import LlamaGenerator
from vndrugir.rag.prompt import SYSTEM_PROMPT, build_messages
from vndrugir.rag.retriever import LiveRetriever, RetrievedChunk

__all__ = [
    "LlamaGenerator",
    "LiveRetriever",
    "RAGAnswer",
    "RAGPipeline",
    "RetrievedChunk",
    "SYSTEM_PROMPT",
    "build_messages",
    "citation_is_valid",
    "gate_abstains",
    "is_abstention",
    "parse_citations",
]