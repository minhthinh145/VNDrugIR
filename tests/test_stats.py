import pytest

from vndrugir.eval.stats import (
    aggregate_by_intent,
    bootstrap_ci,
    holm,
    paired_differences,
    sign_flip_test,
)


def test_holm_adjusts_in_sorted_order_with_monotonicity_and_cap():
    assert holm({"large": 0.8, "small": 0.03, "middle": 0.04, "other": 0.7}) == pytest.approx(
        {"small": 0.12, "middle": 0.12, "other": 1.0, "large": 1.0}
    )


def test_aggregate_by_intent_averages_query_variants():
    assert aggregate_by_intent(
        {"q1": 0.2, "q2": 0.8, "q3": 0.5},
        {"q1": "i1", "q2": "i1", "q3": "i2"},
    ) == {"i1": 0.5, "i2": 0.5}


def test_aggregate_by_intent_requires_intent_for_each_query():
    with pytest.raises(ValueError, match="q2"):
        aggregate_by_intent({"q1": 0.2, "q2": 0.8}, {"q1": "i1"})


def test_paired_differences_rejects_mismatched_keys():
    with pytest.raises(ValueError):
        paired_differences({"q1": 1.0}, {"q2": 0.0})


def test_all_zero_differences_have_neutral_results():
    differences = [0.0, 0.0, 0.0]
    assert sign_flip_test(differences) == 1.0
    assert bootstrap_ci(differences) == (0.0, 0.0)


def test_consistently_positive_differences_are_significant_and_fixed():
    differences = [0.1] * 10
    assert sign_flip_test(differences) < 0.01
    assert bootstrap_ci(differences) == pytest.approx((0.1, 0.1))


def test_sign_flip_test_is_reproducible_with_same_seed():
    differences = [0.1, 0.2, -0.05, 0.3]
    assert sign_flip_test(differences, seed=17) == sign_flip_test(
        differences,
        seed=17,
    )


def test_empty_differences_raise():
    with pytest.raises(ValueError):
        sign_flip_test([])
    with pytest.raises(ValueError):
        bootstrap_ci([])
