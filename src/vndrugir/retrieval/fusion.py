"""Hợp nhất kết quả của nhiều bộ truy xuất (hybrid retrieval)."""
from collections import defaultdict

Ranking = list[tuple[str, float]]


def reciprocal_rank_fusion(rankings: list[Ranking], k: int = 60,
                           top_k: int = 10) -> Ranking:
    """RRF: score(d) = sum(1 / (k + rank_i(d))) trên các bảng xếp hạng."""
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top_k]


def _min_max(ranking: Ranking) -> dict[str, float]:
    if not ranking:
        return {}
    scores = [s for _, s in ranking]
    lo, hi = min(scores), max(scores)
    span = hi - lo
    if span == 0:
        return {doc_id: 1.0 for doc_id, _ in ranking}
    return {doc_id: (s - lo) / span for doc_id, s in ranking}


def weighted_fusion(rankings: list[Ranking], weights: list[float],
                    top_k: int = 10) -> Ranking:
    """Chuẩn hóa min-max từng bảng xếp hạng rồi cộng có trọng số."""
    if len(rankings) != len(weights):
        raise ValueError("Số bảng xếp hạng phải bằng số trọng số")
    fused: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for doc_id, score in _min_max(ranking).items():
            fused[doc_id] += weight * score
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top_k]
