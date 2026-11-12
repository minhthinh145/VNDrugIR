from vndrugir.eval.metrics import judged_at_k


def test_judged_at_k_counts_judged_documents_over_k():
    assert judged_at_k(["d1", "d2", "d3"], {"d1", "d3"}, k=3) == 2 / 3
    assert judged_at_k(["d1"], {"d1"}, k=3) == 1 / 3
    assert judged_at_k(["d1"], {"d1"}, k=0) == 0.0
