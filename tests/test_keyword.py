from vndrugir.retrieval.keyword import KeywordSearch
from vndrugir.schema import Drug


DRUGS = [
    Drug(
        drug_id="d1", brand="Amlodipin STADA", ingredients=["Amlodipin"],
        strength="5mg", dosage_form="Viên nén", registration_no="VD-123-20",
        manufacturer="STADA Việt Nam",
    ),
    Drug(
        drug_id="d2", brand="Amlodipin ABC", ingredients=["Amlodipin"],
        strength="10mg", dosage_form="Viên nang", registration_no="VD-456-20",
        manufacturer="ABC Pharma",
    ),
]


def test_keyword_exact_registration_number_wins():
    assert KeywordSearch(DRUGS).search("VD-456-20", 2)[0][0] == "d2"


def test_keyword_supports_unaccented_weighted_fields():
    result = KeywordSearch(DRUGS).search("amlodipin 5mg vien nen", 2)
    assert result[0][0] == "d1"


def test_keyword_does_not_require_all_natural_language_tokens():
    result = KeywordSearch(DRUGS).search("toi can tra cuu amlodipin 10mg", 2)
    assert result[0][0] == "d2"
