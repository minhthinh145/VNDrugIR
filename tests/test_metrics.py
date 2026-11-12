from vndrugir.eval.metrics import (
    evaluate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

QRELS = {"d1": 3, "d2": 2, "d5": 1}


def test_precision_and_recall():
    ranking = ["d1", "d3", "d2", "d4"]
    assert precision_at_k(ranking, QRELS, 4) == 0.5
    assert recall_at_k(ranking, QRELS, 4) == 2 / 3


def test_reciprocal_rank():
    assert reciprocal_rank(["d3", "d1"], QRELS) == 0.5
    assert reciprocal_rank(["d3", "d4"], QRELS) == 0.0


def test_ndcg_perfect_ranking_is_one():
    assert ndcg_at_k(["d1", "d2", "d5"], QRELS, 3) == 1.0
    assert ndcg_at_k(["d5", "d2", "d1"], QRELS, 3) < 1.0


def test_ndcg_with_no_relevant_documents_is_zero():
    assert ndcg_at_k(["d1"], {}, 10) == 0.0
    assert ndcg_at_k(["d1"], {"d1": 0}, 10) == 0.0


def test_evaluate_excludes_no_answer_queries_by_default():
    runs = {"q1": ["d1"], "q2": ["d2"]}
    qrels = {"q1": {"d1": 2}, "q2": {"d2": 0}}
    assert evaluate(runs, qrels, k=1) == {
        "precision@1": 1.0,
        "recall@1": 1.0,
        "mrr": 1.0,
        "ndcg@1": 1.0,
    }
    assert evaluate(runs, qrels, k=1, include_no_answer=True)["precision@1"] == 0.5
