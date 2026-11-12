"""Lexical evidence verification for existing RAG answers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import Any

from vndrugir.rag.answer import is_abstention

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION = re.compile(r"\[\d+\]")
_SYLLABLE = re.compile(r"\w+")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def syllable_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold()
    return _SYLLABLE.findall(normalized)


def extract_verifiable_sentences(answer: str, question: str) -> list[str]:
    question_tokens = set(syllable_tokens(question))
    sentences: list[str] = []
    for fragment in _SENTENCE_SPLIT.split(answer):
        sentence = unicodedata.normalize("NFC", _CITATION.sub("", fragment)).strip()
        if not sentence or is_abstention(sentence):
            continue
        if set(syllable_tokens(sentence)) - question_tokens:
            sentences.append(sentence)
    return sentences


def _number_occurs_verbatim(number: str, passage: str) -> bool:
    pattern = re.compile(rf"(?<![\d.,]){re.escape(number)}(?![\d.,])")
    return pattern.search(passage) is not None


def verify_answer(
    answer: str,
    question: str,
    passages: Sequence[str],
    tau: float,
    *,
    original_final_abstain: bool = False,
    check_numbers: bool = True,
) -> dict[str, Any]:
    question_tokens = set(syllable_tokens(question))
    passage_tokens = [set(syllable_tokens(passage)) for passage in passages]
    sentence_results: list[dict[str, Any]] = []
    for sentence in extract_verifiable_sentences(answer, question):
        answer_tokens = set(syllable_tokens(sentence)) - question_tokens
        support = max(
            (
                len(answer_tokens & candidate_tokens) / len(answer_tokens)
                for candidate_tokens in passage_tokens
            ),
            default=0.0,
        )
        numbers = _NUMBER.findall(sentence)
        numeric_ok = not check_numbers or all(
            any(_number_occurs_verbatim(number, passage) for passage in passages)
            for number in numbers
        )
        sentence_results.append(
            {
                "sentence": sentence,
                "answer_syllables": sorted(answer_tokens),
                "support": support,
                "numbers": numbers,
                "numeric_ok": numeric_ok,
            },
        )

    answer_support = min(
        (float(result["support"]) for result in sentence_results),
        default=1.0,
    )
    numeric_ok = all(bool(result["numeric_ok"]) for result in sentence_results)
    verifier_abstain = answer_support < tau or not numeric_ok
    return {
        "answer_support": answer_support,
        "numeric_ok": numeric_ok,
        "verifier_abstain": verifier_abstain,
        "final_abstain": bool(original_final_abstain or verifier_abstain),
        "kept_sentences": [result["sentence"] for result in sentence_results],
        "sentence_results": sentence_results,
    }
