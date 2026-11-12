from vndrugir.vimedaqa.data import Chunk, Occurrence
from vndrugir.vimedaqa.evaluation import (
    evidence_coverage_at_budget,
    exclude_empty_context_questions,
)


def test_empty_context_questions_are_excluded_from_metrics():
    questions = [
        {"question_id": "q-empty", "context": ""},
        {"question_id": "q-whitespace", "context": " \n "},
        {"question_id": "q-context", "context": "drug information"},
    ]

    assert [
        question["question_id"]
        for question in exclude_empty_context_questions(questions)
    ] == ["q-context"]


def test_evidence_coverage_respects_word_truncation():
    chunk = Chunk(
        "d1:0000",
        "d1",
        "title",
        "",
        "alpha beta gamma delta",
        "url",
        0,
        22,
    )
    occurrence = Occurrence("d1", 11, 16)

    assert evidence_coverage_at_budget(
        ["d1:0000"],
        {"d1:0000": chunk},
        [occurrence],
        budget_words=2,
    ) == 0.0
    assert evidence_coverage_at_budget(
        ["d1:0000"],
        {"d1:0000": chunk},
        [occurrence],
        budget_words=3,
    ) == 1.0


def test_evidence_coverage_does_not_double_count_overlapping_chunks():
    chunks = {
        chunk_id: Chunk(
            chunk_id,
            "d1",
            "title",
            "",
            "abc",
            "url",
            0,
            3,
        )
        for chunk_id in ("d1:0000", "d1:0001")
    }

    assert evidence_coverage_at_budget(
        ["d1:0000", "d1:0001"],
        chunks,
        [Occurrence("d1", 0, 5)],
        budget_words=2,
    ) == 0.6
