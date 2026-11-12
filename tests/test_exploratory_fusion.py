import math

from scripts.run_exploratory_fusion import fold_diacritics, linear_fusion


def test_linear_fusion_assigns_zero_to_missing_system_documents():
    ranking = linear_fusion(
        [("b", 10.0), ("a", 5.0)],
        [("c", 10.0), ("b", 5.0)],
        alpha=0.5,
    )

    scores = dict(ranking)
    assert scores == {"b": 0.5, "c": 0.5, "a": 0.0}


def test_alpha_zero_preserves_bm25_order():
    bm25 = [("b", 3.0), ("a", 2.0), ("c", 1.0)]
    dense = [("x", 9.0), ("c", 8.0), ("a", 7.0)]

    assert [doc for doc, _ in linear_fusion(bm25, dense, alpha=0.0)] == [
        "b", "a", "c", "x",
    ]


def test_alpha_one_preserves_dense_order():
    bm25 = [("b", 3.0), ("a", 2.0), ("c", 1.0)]
    dense = [("x", 9.0), ("c", 8.0), ("a", 7.0)]

    assert [doc for doc, _ in linear_fusion(bm25, dense, alpha=1.0)] == [
        "x", "c", "a", "b",
    ]


def test_linear_fusion_handles_constant_scores():
    ranking = linear_fusion(
        [("b", 1.0), ("a", 1.0)],
        [("c", 2.0), ("b", 2.0)],
        alpha=0.5,
    )

    assert all(math.isfinite(score) for _, score in ranking)
    assert dict(ranking) == {"b": 1.0, "c": 0.5, "a": 0.5}


def test_fold_diacritics_removes_marks_and_maps_d():
    assert fold_diacritics("Đau đầu") == "dau dau"
