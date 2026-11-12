"""Preregistered descriptive automatic measures for ViMedAQA RAG."""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

VARIANTS = {
    "llm_only": "llm_abstain",
    "gate_only": "gate_abstain",
    "gate_or_llm": "final_abstain",
}


def syllable_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).lower()
    tokens: list[str] = []
    current: list[str] = []
    for character in normalized:
        if character.isspace() or unicodedata.category(character).startswith("P"):
            if current:
                tokens.append("".join(current))
                current = []
        else:
            current.append(character)
    if current:
        tokens.append("".join(current))
    return tokens


def token_f1(prediction: str, reference: str) -> float:
    predicted_tokens = Counter(syllable_tokens(prediction))
    reference_tokens = Counter(syllable_tokens(reference))
    predicted_count = sum(predicted_tokens.values())
    reference_count = sum(reference_tokens.values())
    if not predicted_count or not reference_count:
        return 0.0
    overlap = sum((predicted_tokens & reference_tokens).values())
    precision = overlap / predicted_count
    recall = overlap / reference_count
    return 2 * precision * recall / (precision + recall) if overlap else 0.0


def cited_gold(row: Mapping[str, Any]) -> bool:
    citations = row.get("citations", [])
    grades = row.get("shown_chunk_grades", [])
    if not isinstance(citations, list) or not isinstance(grades, list):
        return False
    return any(
        isinstance(number, int)
        and 1 <= number <= len(grades)
        and isinstance(grades[number - 1], (int, float))
        and grades[number - 1] >= 1
        for number in citations
    )


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    import numpy as np

    return float(np.percentile(values, percentile))


def calculate_auto_metrics(
    eval_rows: Sequence[Mapping[str, Any]],
    answer_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    eval_by_id = {str(row["question_id"]): row for row in eval_rows}
    if len(eval_by_id) != len(eval_rows):
        raise ValueError("Evaluation question ids must be unique")

    rows_by_system: dict[str, dict[str, Mapping[str, Any]]] = {
        "bm25": {},
        "hybrid": {},
    }
    for row in answer_rows:
        system = str(row["system"])
        if system not in rows_by_system:
            raise ValueError(f"Unexpected RAG system: {system}")
        question_id = str(row["question_id"])
        if question_id not in eval_by_id:
            raise ValueError(f"Answer row has unknown question id: {question_id}")
        if question_id in rows_by_system[system]:
            raise ValueError(f"Duplicate answer row: {system}/{question_id}")
        if row.get("group") != eval_by_id[question_id].get("group"):
            raise ValueError(f"Question group mismatch for {question_id}")
        rows_by_system[system][question_id] = row

    metrics: dict[str, Any] = {
        "measure_type": "descriptive; no combined score",
        "n_eval_questions": len(eval_by_id),
        "complete": all(
            len(system_rows) == len(eval_by_id)
            for system_rows in rows_by_system.values()
        ),
        "systems": {},
    }
    for system, by_id in rows_by_system.items():
        available = [
            row
            for question_id, row in by_id.items()
            if question_id in eval_by_id
        ]
        answerable_ids = [
            question_id
            for question_id, question in eval_by_id.items()
            if question.get("group") == "answerable"
            and question_id in by_id
        ]
        unanswerable_ids = [
            question_id
            for question_id, question in eval_by_id.items()
            if question.get("group") == "unanswerable"
            and question_id in by_id
        ]
        answerable = [by_id[question_id] for question_id in answerable_ids]
        unanswerable = [by_id[question_id] for question_id in unanswerable_ids]
        retrieval_latencies = [
            float(row["retrieval_ms"])
            for row in available
            if row.get("retrieval_ms") is not None
        ]
        generation_latencies = [
            float(row["generation_ms"])
            for row in available
            if row.get("generation_ms") is not None
        ]
        system_metrics: dict[str, Any] = {}
        for variant, abstention_field in VARIANTS.items():
            non_abstained = [
                row
                for question_id, row in zip(answerable_ids, answerable)
                if not bool(row[abstention_field])
            ]
            system_metrics[variant] = {
                "n_answerable": len(answerable),
                "n_unanswerable": len(unanswerable),
                "gold_in_context_rate": _mean(
                    [
                        float(any(grade >= 1 for grade in row.get(
                            "shown_chunk_grades", [],
                        )))
                        for row in answerable
                    ],
                ),
                "false_refusal_rate": _mean(
                    [float(bool(row[abstention_field])) for row in answerable],
                ),
                "citation_validity_rate": _mean(
                    [float(bool(row["citation_valid"])) for row in answerable],
                ),
                "cited_gold_rate_non_abstained": _mean(
                    [float(cited_gold(row)) for row in non_abstained],
                ),
                "syllable_token_f1": _mean(
                    [
                        token_f1(
                            str(row["answer"]),
                            str(eval_by_id[question_id]["answer"]),
                        )
                        for question_id, row in zip(answerable_ids, answerable)
                    ],
                ),
                "correct_abstention_rate_unanswerable": _mean(
                    [
                        float(bool(row[abstention_field]))
                        for row in unanswerable
                    ],
                ),
                "retrieval_latency_p50_ms": _percentile(
                    retrieval_latencies,
                    50,
                ),
                "retrieval_latency_p95_ms": _percentile(
                    retrieval_latencies,
                    95,
                ),
                "generation_latency_p50_ms": _percentile(
                    generation_latencies,
                    50,
                ),
                "generation_latency_p95_ms": _percentile(
                    generation_latencies,
                    95,
                ),
            }
        metrics["systems"][system] = {
            "n_answer_rows": len(available),
            "complete": len(available) == len(eval_by_id),
            "variants": system_metrics,
        }
    return metrics


def render_markdown(metrics: Mapping[str, Any]) -> str:
    columns = (
        "n_answerable",
        "n_unanswerable",
        "gold_in_context_rate",
        "false_refusal_rate",
        "citation_validity_rate",
        "cited_gold_rate_non_abstained",
        "syllable_token_f1",
        "correct_abstention_rate_unanswerable",
        "retrieval_latency_p50_ms",
        "retrieval_latency_p95_ms",
        "generation_latency_p50_ms",
        "generation_latency_p95_ms",
    )
    header = ["System", "Variant", *columns]
    lines = [
        "# ViMedAQA RAG automatic measures",
        "",
        "Descriptive measures only; no combined score is computed.",
        "",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for system, system_data in metrics["systems"].items():
        for variant, values in system_data["variants"].items():
            rendered = [
                str(values[column])
                if isinstance(values[column], int)
                else (
                    "NA"
                    if values[column] is None
                    else f"{float(values[column]):.4f}"
                )
                for column in columns
            ]
            lines.append(
                "| " + " | ".join([system, variant, *rendered]) + " |",
            )
    lines.append("")
    return "\n".join(lines)
