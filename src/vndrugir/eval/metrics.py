"""Các độ đo đánh giá hệ thống truy xuất: Precision@K, Recall@K, MRR, nDCG@K."""
import math

Qrels = dict[str, int]


def judged_at_k(ranking: list[str], judged: set[str], k: int = 10) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for doc_id in ranking[:k] if doc_id in judged) / k


def precision_at_k(ranking: list[str], qrels: Qrels, k: int = 10) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for doc_id in ranking[:k] if qrels.get(doc_id, 0) > 0)
    return hits / k


def recall_at_k(ranking: list[str], qrels: Qrels, k: int = 10) -> float:
    relevant = sum(1 for grade in qrels.values() if grade > 0)
    if relevant == 0:
        return 0.0
    hits = sum(1 for doc_id in ranking[:k] if qrels.get(doc_id, 0) > 0)
    return hits / relevant


def reciprocal_rank(ranking: list[str], qrels: Qrels) -> float:
    for rank, doc_id in enumerate(ranking, start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranking: list[str], qrels: Qrels, k: int = 10) -> float:
    return sum(
        (2 ** qrels.get(doc_id, 0) - 1) / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranking[:k], start=1)
    )


def ndcg_at_k(ranking: list[str], qrels: Qrels, k: int = 10) -> float:
    ideal = sorted(qrels.values(), reverse=True)[:k]
    idcg = sum(
        (2 ** grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal, start=1)
    )
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranking, qrels, k) / idcg


def evaluate(runs: dict[str, list[str]], qrels: dict[str, Qrels],
             k: int = 10, include_no_answer: bool = False) -> dict[str, float]:
    """Tính macro-average; mặc định loại truy vấn không có đáp án khỏi retrieval."""
    eligible = {
        query_id: ranking for query_id, ranking in runs.items()
        if include_no_answer or any(grade > 0 for grade in qrels.get(query_id, {}).values())
    }
    if not eligible:
        return {}
    n = len(eligible)
    return {
        f"precision@{k}": sum(
            precision_at_k(r, qrels.get(q, {}), k) for q, r in eligible.items()) / n,
        f"recall@{k}": sum(
            recall_at_k(r, qrels.get(q, {}), k) for q, r in eligible.items()) / n,
        "mrr": sum(
            reciprocal_rank(r, qrels.get(q, {})) for q, r in eligible.items()) / n,
        f"ndcg@{k}": sum(
            ndcg_at_k(r, qrels.get(q, {}), k) for q, r in eligible.items()) / n,
    }
