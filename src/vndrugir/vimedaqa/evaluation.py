"""Retrieval metrics and evidence coverage for ViMedAQA."""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence

from vndrugir.vimedaqa.data import Chunk, Occurrence, normalized_context


def exclude_empty_context_questions(
    questions: Sequence[Mapping[str, str]],
) -> list[Mapping[str, str]]:
    return [
        question
        for question in questions
        if normalized_context(question["context"])
    ]


def hit_at_k(ranking: Sequence[str], qrels: Mapping[str, int], k: int) -> float:
    if k <= 0:
        return 0.0
    return float(any(qrels.get(document_id, 0) >= 1 for document_id in ranking[:k]))


def _covered_overlap(
    intervals: Sequence[tuple[int, int]],
    start_char: int,
    end_char: int,
) -> int:
    clipped = sorted(
        (max(start_char, start), min(end_char, end))
        for start, end in intervals
        if end > start_char and start < end_char
    )
    total = 0
    current_start = -1
    current_end = -1
    for start, end in clipped:
        if start > current_end:
            if current_end > current_start:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end > current_start:
        total += current_end - current_start
    return total


def evidence_coverage_at_budget(
    ranking: Sequence[str],
    chunks: Mapping[str, Chunk],
    occurrences: Sequence[Occurrence],
    budget_words: int = 1_000,
) -> float:
    if budget_words <= 0 or not occurrences:
        return 0.0
    remaining = budget_words
    intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for chunk_id in ranking:
        chunk = chunks[chunk_id]
        words = list(re.finditer(r"\S+", chunk.content))
        take = min(remaining, len(words))
        if take:
            intervals[chunk.document_id].append(
                (
                    chunk.start_char + words[0].start(),
                    chunk.start_char + words[take - 1].end(),
                ),
            )
            remaining -= take
        if not remaining:
            break

    best = 0.0
    for occurrence in occurrences:
        length = occurrence.end_char - occurrence.start_char
        if length <= 0:
            continue
        covered = _covered_overlap(
            intervals.get(occurrence.document_id, ()),
            occurrence.start_char,
            occurrence.end_char,
        )
        best = max(best, covered / length)
    return best
