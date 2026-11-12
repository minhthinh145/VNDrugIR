import pytest

from vndrugir.normalize import extract_strengths


@pytest.mark.parametrize("query, expected", [
    ("500mg", ["500 mg"]),
    ("100mg", ["100 mg"]),
    ("10mg", ["10 mg"]),
    ("1000 IU", ["1000 IU"]),
    ("2,50mg", ["2.5 mg"]),
    ("0,9%", ["0.9 %"]),
    ("500 mg/5 ml", ["500 mg", "5 ml"]),
    ("10mgabc", []),
])
def test_quantity_tokens_preserve_significant_integer_zeroes(query, expected):
    assert extract_strengths(query) == expected
