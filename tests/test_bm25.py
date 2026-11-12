from vndrugir.retrieval.bm25 import BM25
from vndrugir.retrieval.fusion import reciprocal_rank_fusion, weighted_fusion

CORPUS = {
    "d1": "Amlodipin 5 mg viên nén Stella",
    "d2": "Paracetamol 500 mg viên sủi",
    "d3": "Amlodipin 10 mg viên nang",
}


def test_bm25_ranks_matching_drug_first():
    bm25 = BM25(CORPUS)
    top = bm25.search("amlodipin 5 mg", top_k=2)
    assert top[0][0] == "d1"


def test_fusion_combines_rankings():
    a = [("d1", 2.0), ("d2", 1.0)]
    b = [("d2", 5.0), ("d1", 1.0)]
    assert {doc for doc, _ in reciprocal_rank_fusion([a, b], top_k=2)} == {"d1", "d2"}
    assert weighted_fusion([a, b], [1.0, 0.0], top_k=1)[0][0] == "d1"
