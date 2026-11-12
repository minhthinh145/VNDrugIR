from vndrugir.normalize import (
    extract_dosage_form,
    extract_strength_expressions,
    extract_strengths,
    parse_query,
    strip_accents,
)


def test_strength_with_multiple_thousands_groups_and_decimal():
    assert extract_strength_expressions("1.000.000IU/5ml; 3.500,5mg/gam") == [
        "1000000 IU/5 ml", "3500.5 mg/g",
    ]


def test_strip_accents():
    assert strip_accents("viên nén Đỏ") == "vien nen Do"


def test_extract_strengths_normalizes_units():
    assert extract_strengths("amlodipin 5MG") == ["5 mg"]
    assert extract_strengths("dung dịch 2,5 ml") == ["2.5 ml"]


def test_extract_dosage_form_without_accents():
    assert extract_dosage_form("amlodipin 5 mg vien nen") == "viên nén"


def test_extract_dosage_form_prefers_longest_match():
    assert extract_dosage_form("Ceftriaxon dung dịch tiêm") == "dung dịch tiêm"


def test_extract_strength_expression_preserves_denominator():
    assert extract_strength_expressions("amoxicillin 500mg/5ml") == ["500 mg/5 ml"]
    assert extract_strength_expressions("insulin 100 IU/ml") == ["100 IU/ml"]


def test_extract_strength_expression_normalizes_thousands_dot():
    assert extract_strength_expressions("3.500mg") == ["3500 mg"]
    assert extract_strength_expressions("500.000 IU") == ["500000 IU"]


def test_parse_query():
    parsed = parse_query("Amlodipin 5 mg viên nén")
    assert parsed["strengths"] == ["5 mg"]
    assert parsed["strength_expressions"] == ["5 mg"]
    assert parsed["dosage_form"] == "viên nén"
    assert "amlodipin" in parsed["tokens"]
