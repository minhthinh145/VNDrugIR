"""Context construction for exploratory RAG-v2 conditions."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

ConditionName = Literal["C0", "C1", "C2-ctrl", "C3", "C4"]


@dataclass(frozen=True)
class V2Contexts:
    r: int
    c1: list[str]
    c4: list[str] | None
    c2_ctrl: list[str] | None
    backfill: list[str]


def build_condition(
    name: ConditionName,
    ranking: list[str],
    qrels: dict[str, int],
    k: int = 5,
    rng: random.Random | None = None,
) -> list[str]:
    """Build context; C2-ctrl matches C4's top-k removal count, up to availability.

    It removes the same number of top-k non-relevant chunks as C4 removes relevant
    chunks, limited by the available non-relevant candidates.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    if name not in {"C0", "C1", "C2-ctrl", "C3", "C4"}:
        raise ValueError(f"Unknown condition: {name}")

    ranked = list(dict.fromkeys(ranking))
    if name == "C0" or k == 0:
        return []
    if name == "C1":
        return ranked[:k]

    grade_two = [chunk_id for chunk_id in ranked if qrels.get(chunk_id, 0) >= 2]
    if name == "C3":
        ranked_gold = set(grade_two)
        absent_gold = sorted(
            chunk_id
            for chunk_id, grade in qrels.items()
            if grade >= 2 and chunk_id not in ranked_gold
        )
        oracle = grade_two + absent_gold
        oracle_set = set(oracle)
        return (oracle + [
            chunk_id for chunk_id in ranked if chunk_id not in oracle_set
        ])[:k]

    if name == "C4":
        return [
            chunk_id for chunk_id in ranked if qrels.get(chunk_id, 0) < 1
        ][:k]

    top = ranked[:k]
    relevant_count = sum(qrels.get(chunk_id, 0) >= 1 for chunk_id in top)
    top_non_relevant = [
        chunk_id for chunk_id in top if qrels.get(chunk_id, 0) < 1
    ]
    removed_count = min(relevant_count, len(top_non_relevant))
    generator = rng if rng is not None else random.Random(0)
    removed = set(generator.sample(top_non_relevant, removed_count))
    return [chunk_id for chunk_id in ranked if chunk_id not in removed][:k]


def build_v2_contexts(
    ranking: list[str],
    qrels: dict[str, int],
    k: int = 5,
) -> V2Contexts:
    if k <= 0:
        raise ValueError("k must be positive")

    ranked = list(dict.fromkeys(ranking))
    top = ranked[:k]
    if len(top) != k:
        raise ValueError(f"Expected at least {k} unique ranked chunks")

    relevant = [chunk_id for chunk_id in top if qrels.get(chunk_id, 0) >= 1]
    non_relevant = [chunk_id for chunk_id in top if qrels.get(chunk_id, 0) < 1]
    r = len(relevant)
    grade_zero_count = sum(qrels.get(chunk_id, 0) < 1 for chunk_id in ranked)
    if grade_zero_count < k + r:
        raise ValueError(
            f"Expected at least {k + r} grade-0 chunks in the ranking, "
            f"found {grade_zero_count}"
        )

    backfill = [
        chunk_id
        for chunk_id in ranked[k:]
        if qrels.get(chunk_id, 0) < 1
    ][:r]
    if len(backfill) != r:
        raise ValueError(
            f"Expected {r} grade-0 backfill chunks, found {len(backfill)}"
        )

    c4 = non_relevant + backfill if r else None
    c2_ctrl = None
    if r in {1, 2}:
        removed = set(non_relevant[:r])
        c2_ctrl = [chunk_id for chunk_id in top if chunk_id not in removed]
        c2_ctrl.extend(backfill)

    return V2Contexts(
        r=r,
        c1=top,
        c4=c4,
        c2_ctrl=c2_ctrl,
        backfill=backfill,
    )
