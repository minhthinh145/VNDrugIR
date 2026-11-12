from vndrugir.retrieval.lexical_variants import FoldedSpellBM25, folded_tokens


def test_folded_tokens_match_accented_and_unaccented_text():
    assert folded_tokens("VIÊN NÉN Paracetamol") == ["vien", "nen", "paracetamol"]

    bm25 = FoldedSpellBM25({
        "d1": "Paracetamol viên nén",
        "d2": "Ibuprofen vien nang",
    })
    assert bm25.search("paracetamol VIEN NEN", top_k=1)[0][0] == "d1"


def test_corrects_a_single_query_typo():
    bm25 = FoldedSpellBM25({"d1": "Paracetamol 500mg viên nén"})

    assert bm25.correct_token("paracetaml") == "paracetamol"
    assert bm25.correct_token("paracetmaol") == "paracetamol"


def test_numeric_query_tokens_are_never_corrected():
    bm25 = FoldedSpellBM25({"d1": "Paracetamol 500mg"})

    assert bm25.correct_token("501") == "501"
    assert bm25.corrected_tokens("501 mg") == ["501", "mg"]


def test_correction_prefers_higher_document_frequency():
    bm25 = FoldedSpellBM25({
        "d1": "cold",
        "d2": "cold",
        "d3": "bold",
    })

    assert bm25.correct_token("gold") == "cold"


def test_correction_breaks_equal_frequency_ties_lexicographically():
    bm25 = FoldedSpellBM25({
        "d1": "cart",
        "d2": "dart",
    })

    assert bm25.correct_token("bart") == "cart"
