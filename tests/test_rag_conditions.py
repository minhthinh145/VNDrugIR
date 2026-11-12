from __future__ import annotations

import random

import pytest

from vndrugir.rag.conditions import build_condition, build_v2_contexts


def test_c0_is_closed_book():
    assert build_condition("C0", ["a", "b"], {"a": 2}) == []


def test_c1_returns_standard_ranked_top_k():
    assert build_condition("C1", ["a", "b", "a", "c"], {}, k=2) == ["a", "b"]


def test_c3_prioritizes_all_grade_two_chunks_then_fills_by_rank():
    ranking = ["a", "gold-ranked", "b", "c", "d"]
    qrels = {
        "gold-ranked": 2,
        "gold-absent": 2,
        "gold-one": 1,
    }

    assert build_condition("C3", ranking, qrels, k=4) == [
        "gold-ranked",
        "gold-absent",
        "a",
        "b",
    ]


def test_c3_without_gold_uses_the_ranking():
    assert build_condition("C3", ["a", "b"], {}, k=5) == ["a", "b"]


def test_c4_removes_all_relevant_chunks_and_can_return_fewer_than_k():
    ranking = ["gold-one", "a", "gold-two", "b"]
    qrels = {"gold-one": 1, "gold-two": 2}

    assert build_condition("C4", ranking, qrels, k=5) == ["a", "b"]


def test_c2_control_removes_top_window_nonrelevant_and_backfills():
    ranking = ["gold-one", "a", "gold-two", "b", "c", "d", "e"]
    qrels = {"gold-one": 1, "gold-two": 2}

    first = build_condition(
        "C2-ctrl",
        ranking,
        qrels,
        k=5,
        rng=random.Random(17),
    )
    second = build_condition(
        "C2-ctrl",
        ranking,
        qrels,
        k=5,
        rng=random.Random(17),
    )
    top_non_relevant = set(ranking[:5]) - {"gold-one", "gold-two"}

    assert first == second
    assert "gold-one" in first
    assert "gold-two" in first
    assert len(top_non_relevant - set(first)) == 2
    assert set(first) & set(ranking[5:]) == set(ranking[5:])
    assert len(first) == 5


def test_c2_control_with_no_top_window_relevant_matches_c1():
    ranking = ["a", "b", "c", "d", "e", "f"]
    qrels = {"a": 0, "f": 2}

    assert build_condition("C2-ctrl", ranking, qrels, k=5) == build_condition(
        "C1",
        ranking,
        qrels,
        k=5,
    )


def test_c2_control_with_more_relevant_than_nonrelevant_keeps_all_relevant():
    ranking = ["gold-one", "gold-two", "gold-three", "a", "b", "backfill"]
    qrels = {"gold-one": 1, "gold-two": 2, "gold-three": 1}

    assert build_condition(
        "C2-ctrl",
        ranking,
        qrels,
        k=5,
        rng=random.Random(0),
    ) == ["gold-one", "gold-two", "gold-three", "backfill"]


def test_zero_k_returns_no_context_for_each_condition():
    for name in ("C0", "C1", "C2-ctrl", "C3", "C4"):
        assert build_condition(name, ["a"], {"a": 2}, k=0) == []


def test_invalid_k_and_condition_are_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        build_condition("C1", [], {}, k=-1)
    with pytest.raises(ValueError, match="Unknown condition"):
        build_condition("invalid", [], {}, k=1)  # type: ignore[arg-type]


def test_v2_r0_has_only_the_original_context():
    contexts = build_v2_contexts([f"c{i}" for i in range(1, 12)], {})

    assert contexts.r == 0
    assert contexts.c1 == [f"c{i}" for i in range(1, 6)]
    assert contexts.c4 is None
    assert contexts.c2_ctrl is None
    assert contexts.backfill == []


def test_v2_r1_swaps_the_highest_ranked_nonrelevant_chunk():
    ranking = [f"c{i}" for i in range(1, 12)]
    contexts = build_v2_contexts(ranking, {"c1": 2})

    assert contexts.r == 1
    assert contexts.c1 == ranking[:5]
    assert contexts.backfill == ["c6"]
    assert contexts.c4 == ["c2", "c3", "c4", "c5", "c6"]
    assert contexts.c2_ctrl == ["c1", "c3", "c4", "c5", "c6"]
    assert len(contexts.c4) == len(contexts.c2_ctrl) == 5


def test_v2_r2_nonadjacent_relevant_chunks_share_backfill():
    ranking = [f"c{i}" for i in range(1, 12)]
    contexts = build_v2_contexts(ranking, {"c2": 2, "c5": 1})

    assert contexts.r == 2
    assert contexts.backfill == ["c6", "c7"]
    assert contexts.c4 == ["c1", "c3", "c4", "c6", "c7"]
    assert contexts.c2_ctrl == ["c2", "c4", "c5", "c6", "c7"]
    assert len(contexts.c4) == len(contexts.c2_ctrl) == 5


def test_v2_r2_with_relevant_chunks_at_ranks_one_and_four():
    ranking = [f"c{i}" for i in range(1, 12)]
    contexts = build_v2_contexts(ranking, {"c1": 2, "c4": 1})

    assert contexts.r == 2
    assert contexts.c4 == ["c2", "c3", "c5", "c6", "c7"]
    assert contexts.c2_ctrl == ["c1", "c4", "c5", "c6", "c7"]


def test_v2_r3_has_c4_but_no_size_matched_control():
    ranking = [f"c{i}" for i in range(1, 12)]
    contexts = build_v2_contexts(
        ranking,
        {"c1": 2, "c2": 1, "c3": 1},
    )

    assert contexts.r == 3
    assert contexts.c4 == ["c4", "c5", "c6", "c7", "c8"]
    assert contexts.c2_ctrl is None
    assert len(contexts.c4) == 5


def test_v2_c4_and_control_have_expected_symmetric_difference():
    ranking = [f"c{i}" for i in range(1, 12)]
    qrels = {"c1": 2, "c3": 1}
    contexts = build_v2_contexts(ranking, qrels)

    assert contexts.c4 is not None
    assert contexts.c2_ctrl is not None
    assert contexts.backfill == ["c6", "c7"]
    assert set(contexts.c4) & set(contexts.c2_ctrl) == (
        set(contexts.backfill) | {"c5"}
    )
    assert set(contexts.c2_ctrl) - set(contexts.c4) == {"c1", "c3"}
    assert set(contexts.c4) - set(contexts.c2_ctrl) == {"c2", "c4"}
    assert {"c1", "c3"} <= set(contexts.c2_ctrl)
    assert not ({"c1", "c3"} & set(contexts.c4))
    assert len(contexts.c1) == len(contexts.c4) == len(contexts.c2_ctrl) == 5


@pytest.mark.parametrize(
    "qrels",
    [{"c1": 1, **{f"c{i}": 2 for i in range(2, 12)}}],
)
def test_v2_rejects_insufficient_grade_zero_chunks(qrels):
    ranking = [f"c{i}" for i in range(1, 12)]

    with pytest.raises(ValueError, match="grade-0 chunks"):
        build_v2_contexts(ranking, qrels)


def test_v2_rejects_fewer_than_k_unique_ranked_chunks():
    with pytest.raises(ValueError, match="at least 5 unique ranked chunks"):
        build_v2_contexts(["c1", "c1", "c2", "c3", "c4"], {})


@pytest.mark.parametrize("r", [0, 3])
def test_v2_c2_control_is_undefined_outside_r_one_or_two(r):
    ranking = [f"c{i}" for i in range(1, 12)]
    qrels = {f"c{i}": 1 for i in range(1, r + 1)}

    contexts = build_v2_contexts(ranking, qrels)
    assert contexts.c2_ctrl is None
