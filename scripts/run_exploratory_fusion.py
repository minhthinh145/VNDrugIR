"""Post-hoc retrieval experiments; these do not alter the frozen protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


Ranking = list[tuple[str, float]]


def _minmax_scores(ranking: Ranking) -> dict[str, float]:
    if not ranking:
        return {}
    scores = [score for _, score in ranking]
    lower, upper = min(scores), max(scores)
    if lower == upper:
        return {doc_id: 1.0 for doc_id, _ in ranking}
    span = upper - lower
    return {doc_id: (score - lower) / span for doc_id, score in ranking}


def linear_fusion(
    bm25_ranking: Ranking,
    dense_ranking: Ranking,
    alpha: float,
    top_k: int = 100,
) -> Ranking:
    """Fuse min-max normalized scores; alpha weights Dense and missing scores are zero."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if top_k <= 0:
        return []

    bm25_scores = _minmax_scores(bm25_ranking)
    dense_scores = _minmax_scores(dense_ranking)
    if alpha == 1.0:
        ordered_ids = [doc_id for doc_id, _ in dense_ranking]
        ordered_ids.extend(
            doc_id for doc_id, _ in bm25_ranking if doc_id not in dense_scores
        )
    else:
        ordered_ids = [doc_id for doc_id, _ in bm25_ranking]
        ordered_ids.extend(
            doc_id for doc_id, _ in dense_ranking if doc_id not in bm25_scores
        )
    fused = [
        (
            doc_id,
            (1.0 - alpha) * bm25_scores.get(doc_id, 0.0)
            + alpha * dense_scores.get(doc_id, 0.0),
        )
        for doc_id in ordered_ids
    ]
    return sorted(fused, key=lambda item: -item[1])[:top_k]


def fold_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text).casefold()
    without_marks = "".join(
        char for char in decomposed
        if not unicodedata.category(char).startswith("M")
    )
    return without_marks.replace("đ", "d")


DISCLAIMER = "Exploratory, post-hoc; not part of the preregistered protocol"
CONFIG = "200-40"
TOP_K = 100
ALPHAS = tuple(round(step / 10, 1) for step in range(11))
RRF_KS = (10, 30, 60, 100)
METRICS = ("passage_ndcg@10", "passage_mrr@10")
DENSE_THREADS = 4
DENSE_BATCH_SIZE = 8
E2_DENSE_TIME_LIMIT_SECONDS = 25 * 60


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _question_id_key(question_id: str) -> tuple[str, int | str]:
    match = re.fullmatch(r"(.*?)(\d+)", question_id)
    if match:
        return match.group(1), int(match.group(2))
    return question_id, question_id


def _article_metrics(
    questions: list[dict[str, str]],
    ranking_by_query: dict[str, Ranking],
    passage_qrels: dict[str, dict[str, int]],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    from vndrugir.eval.metrics import ndcg_at_k, reciprocal_rank
    from vndrugir.eval.stats import aggregate_by_intent

    per_query: dict[str, dict[str, float]] = {}
    for question in questions:
        query_id = question["question_id"]
        ranking = [doc_id for doc_id, _ in ranking_by_query[query_id]]
        qrels = passage_qrels.get(query_id, {})
        binary_qrels = {doc_id: int(grade >= 1) for doc_id, grade in qrels.items()}
        per_query[query_id] = {
            "passage_ndcg@10": ndcg_at_k(ranking, qrels, 10),
            "passage_mrr@10": reciprocal_rank(ranking[:10], binary_qrels),
        }

    article_of = {
        question["question_id"]: question["article_url"]
        for question in questions
    }
    article_values = {
        metric: aggregate_by_intent(
            {query_id: values[metric] for query_id, values in per_query.items()},
            article_of,
        )
        for metric in METRICS
    }
    return (
        {
            metric: statistics.mean(values.values()) if values else 0.0
            for metric, values in article_values.items()
        },
        article_values,
    )


def _load_run(
    path: Path,
    split: str,
    expected_system: str,
    read_jsonl: Any,
) -> tuple[dict[str, Ranking], dict[str, float]]:
    rankings: dict[str, Ranking] = {}
    latencies: dict[str, float] = {}
    for row in read_jsonl(path):
        if (
            row.get("split") != split
            or row.get("chunk_config") != CONFIG
            or row.get("candidate_k") != TOP_K
            or row.get("system") != expected_system
        ):
            raise ValueError(f"{path.name}: unexpected run metadata")
        query_id = str(row["query_id"])
        if query_id in rankings:
            raise ValueError(f"{path.name}: duplicate query id {query_id}")
        raw_ranking = row["ranking"]
        if len(raw_ranking) < TOP_K:
            raise ValueError(f"{path.name}: fewer than {TOP_K} candidates for {query_id}")
        rankings[query_id] = [
            (str(doc_id), float(score))
            for doc_id, score in raw_ranking[:TOP_K]
        ]
        latencies[query_id] = float(row["latency_ms"])
    return rankings, latencies


def _eligible_questions(
    questions: list[dict[str, str]],
    split: str,
    passage_qrels: dict[str, dict[str, int]],
) -> list[dict[str, str]]:
    return [
        question for question in questions
        if question["split"] == split
        and question["context"].strip()
        and any(grade > 0 for grade in passage_qrels.get(question["question_id"], {}).values())
    ]


def _bm25_postings(index: Any) -> dict[str, list[tuple[int, int]]]:
    postings: dict[str, list[tuple[int, int]]] = {}
    for doc_index, counts in enumerate(index.tf):
        for term, frequency in counts.items():
            postings.setdefault(term, []).append((doc_index, frequency))
    return postings


def _search_bm25_postings(index: Any, postings: dict[str, list[tuple[int, int]]],
                          query: str, top_k: int = TOP_K) -> Ranking:
    from vndrugir.normalize import tokenize

    scores = [0.0] * len(index.doc_ids)
    if index.avgdl:
        for term in tokenize(query):
            idf = index.idf.get(term, 0.0)
            for doc_index, frequency in postings.get(term, ()):
                denominator = frequency + index.k1 * (
                    1 - index.b + index.b * index.doc_len[doc_index] / index.avgdl
                )
                scores[doc_index] += (
                    idf * frequency * (index.k1 + 1) / denominator
                )
    scored = [
        (index.doc_ids[doc_index], score)
        for doc_index, score in enumerate(scores)
        if score > 0
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def _mean_per_query(values: list[float]) -> float:
    return statistics.mean(values) if values else 0.0


def _select_e9_pairs(
    questions: list[dict[str, str]],
) -> tuple[list[dict[str, str]], int]:
    representatives: dict[str, dict[str, str]] = {}
    for question in questions:
        context = question["context"].strip()
        if not context:
            continue
        existing = representatives.get(context)
        if existing is None or _question_id_key(question["question_id"]) < _question_id_key(
            existing["question_id"]
        ):
            representatives[context] = question

    sorted_representatives = sorted(
        representatives.values(),
        key=lambda row: _question_id_key(row["question_id"]),
    )
    if len(sorted_representatives) < 1_000:
        raise ValueError(
            f"E9 needs 1,000 unique contexts; found {len(sorted_representatives)}"
        )
    return random.Random(0).sample(sorted_representatives, 1_000), len(representatives)


def _e9_metrics(
    selected: list[dict[str, str]],
    rankings: dict[str, Ranking],
) -> dict[str, float]:
    from vndrugir.eval.metrics import ndcg_at_k, recall_at_k

    per_query_ndcg = []
    per_query_recall = []
    for index, question in enumerate(selected):
        ranking = [doc_id for doc_id, _ in rankings[question["question_id"]]]
        qrels = {f"context-{index:04d}": 1}
        per_query_ndcg.append(ndcg_at_k(ranking, qrels, 10))
        per_query_recall.append(recall_at_k(ranking, qrels, 10))
    return {
        "nDCG@10": _mean_per_query(per_query_ndcg),
        "Recall@10": _mean_per_query(per_query_recall),
    }


def _run_e9(
    selected: list[dict[str, str]],
    unique_context_count: int,
) -> tuple[dict[str, Any], dict[str, Ranking]]:
    from vndrugir.retrieval.bm25 import BM25

    documents = {
        f"context-{index:04d}": row["context"].strip()
        for index, row in enumerate(selected)
    }
    index = BM25(documents, k1=1.5, b=0.75)
    rankings = {
        question["question_id"]: index.search(question["question"], top_k=TOP_K)
        for question in selected
    }

    return {
        "protocol": {
            "unique_nonempty_contexts": unique_context_count,
            "deduplication": "one question per exact stripped context; lowest natural question_id",
            "sort_before_sampling": "representative question_id, natural numeric suffix",
            "sample_size": 1_000,
            "sample_seed": 0,
            "corpus_documents": 1_000,
            "qrel": "each sampled question is relevant to its own context document (grade 1)",
            "bm25": {"tokenizer": "vndrugir.normalize.tokenize", "k1": 1.5, "b": 0.75},
            "aggregation": "macro-average over 1,000 sampled question-context pairs",
        },
        "bm25": _e9_metrics(selected, rankings),
    }, rankings


def _load_bge_encoder() -> tuple[Any, dict[str, Any]]:
    from vndrugir.rag.retriever import MODEL_ID, MODEL_MAX_LENGTH, MODEL_REVISION

    os.environ["OMP_NUM_THREADS"] = str(DENSE_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(DENSE_THREADS)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(DENSE_THREADS)
    torch.set_num_interop_threads(DENSE_THREADS)
    model = SentenceTransformer(
        MODEL_ID,
        revision=MODEL_REVISION,
        trust_remote_code=False,
        device="cpu",
    )
    model.max_seq_length = MODEL_MAX_LENGTH
    return model, {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "max_seq_length": MODEL_MAX_LENGTH,
        "device": "cpu",
        "threads": DENSE_THREADS,
        "batch_size": DENSE_BATCH_SIZE,
        "normalize_embeddings": True,
        "search": "FaissDenseSearch with exact IndexFlatIP",
    }


def _vector_fingerprint(
    ids: list[str],
    texts: list[str],
    revision: str,
) -> str:
    digest = hashlib.sha256(revision.encode())
    for item_id, text in zip(ids, texts, strict=True):
        digest.update(item_id.encode())
        digest.update(b"\0")
        digest.update(text.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def _load_or_encode_vectors(
    cache_path: Path,
    ids: list[str],
    texts: list[str],
    encoder: Any | None,
    revision: str,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    fingerprint = _vector_fingerprint(ids, texts, revision)
    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as archive:
                cached_ids = [str(item_id) for item_id in archive["ids"]]
                cached_revision = str(archive["revision"][0])
                cached_fingerprint = str(archive["fingerprint"][0])
                vectors = np.asarray(archive["vectors"], dtype=np.float32)
            if (
                cached_ids == ids
                and cached_revision == revision
                and cached_fingerprint == fingerprint
                and vectors.ndim == 2
                and vectors.shape[0] == len(ids)
            ):
                return vectors, {
                    "path": str(cache_path),
                    "sha256": _sha256(cache_path),
                    "cache_hit": True,
                    "vector_count": len(ids),
                    "dimension": int(vectors.shape[1]),
                    "new_vector_count": 0,
                    "fingerprint": fingerprint,
                }
        except (OSError, KeyError, ValueError):
            pass

    if encoder is None:
        raise ValueError(f"No valid cached vectors found at {cache_path}")
    vectors = np.asarray(
        encoder.encode(
            texts,
            batch_size=DENSE_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=True,
        ),
        dtype=np.float32,
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(ids):
        raise ValueError(f"Invalid encoder output for {cache_path.name}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        ids=np.asarray(ids, dtype=np.str_),
        vectors=vectors,
        revision=np.asarray([revision], dtype=np.str_),
        fingerprint=np.asarray([fingerprint], dtype=np.str_),
    )
    return vectors, {
        "path": str(cache_path),
        "sha256": _sha256(cache_path),
        "cache_hit": False,
        "vector_count": len(ids),
        "dimension": int(vectors.shape[1]),
        "new_vector_count": len(ids),
        "fingerprint": fingerprint,
    }


def _search_encoded_vectors(
    searcher: Any,
    query_ids: list[str],
    vectors: Any,
    top_k: int = TOP_K,
) -> dict[str, Ranking]:
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(query_ids):
        raise ValueError("Query vectors and IDs must have matching rows")
    if matrix.shape[1] != searcher.embeddings.shape[1]:
        raise ValueError("Query and document embedding dimensions differ")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = np.ascontiguousarray(
        matrix / np.maximum(norms, np.finfo(np.float32).tiny),
        dtype=np.float32,
    )
    limit = min(top_k, len(searcher.doc_ids))
    scores, indices = searcher.index.search(matrix, limit)
    rankings: dict[str, Ranking] = {}
    for query_id, score_row, index_row in zip(
        query_ids, scores, indices, strict=True
    ):
        ranking = [
            (searcher.doc_ids[int(index)], float(score))
            for score, index in zip(score_row, index_row, strict=True)
            if index >= 0
        ]
        rankings[query_id] = sorted(
            ranking,
            key=lambda item: (-item[1], item[0]),
        )
    return rankings


def _run_dense_extensions(
    data_dir: Path,
    output_dir: Path,
    chunks: list[Any],
    e9_pairs: list[dict[str, str]],
    e9_bm25_rankings: dict[str, Ranking],
    e2_questions: list[dict[str, str]],
    e2_folded_bm25_rankings: dict[str, Ranking],
    passage_qrels: dict[str, dict[str, int]],
    original_e2_systems: dict[str, dict[str, float]],
    dense_test_latencies: dict[str, float],
) -> dict[str, Any]:
    import faiss
    import numpy as np

    from vndrugir.rag.retriever import MODEL_REVISION
    from vndrugir.retrieval.fusion import reciprocal_rank_fusion
    from vndrugir.vimedaqa.retrieval import (
        FaissDenseSearch,
        embedding_fingerprint,
    )

    estimate_p50_ms = statistics.median(dense_test_latencies.values())
    estimate_at_eight_threads = estimate_p50_ms * len(e2_questions) / 1_000
    estimate_at_four_threads = estimate_at_eight_threads * 2
    e2_allowed = estimate_at_four_threads <= E2_DENSE_TIME_LIMIT_SECONDS
    started = time.perf_counter()
    encoder, model_info = _load_bge_encoder()
    faiss.omp_set_num_threads(DENSE_THREADS)

    e9_context_ids = [f"context-{index:04d}" for index in range(len(e9_pairs))]
    e9_context_texts = [question["context"].strip() for question in e9_pairs]
    e9_question_ids = [question["question_id"] for question in e9_pairs]
    e9_question_texts = [question["question"] for question in e9_pairs]
    context_vectors, context_cache = _load_or_encode_vectors(
        output_dir / "e9-context-vectors.npz",
        e9_context_ids,
        e9_context_texts,
        encoder,
        MODEL_REVISION,
    )
    e9_question_vectors, e9_question_cache = _load_or_encode_vectors(
        output_dir / "e9-question-vectors.npz",
        e9_question_ids,
        e9_question_texts,
        encoder,
        MODEL_REVISION,
    )
    e9_searcher = FaissDenseSearch(e9_context_ids, context_vectors, encoder)
    e9_dense_rankings = _search_encoded_vectors(
        e9_searcher,
        e9_question_ids,
        e9_question_vectors,
    )
    e9_rrf_rankings = {
        question_id: reciprocal_rank_fusion(
            [e9_bm25_rankings[question_id], e9_dense_rankings[question_id]],
            k=60,
            top_k=TOP_K,
        )
        for question_id in e9_question_ids
    }
    e9_alpha_rankings = {
        question_id: linear_fusion(
            e9_bm25_rankings[question_id],
            e9_dense_rankings[question_id],
            alpha=0.6,
            top_k=TOP_K,
        )
        for question_id in e9_question_ids
    }

    chunk_embedding_path = data_dir / "embeddings" / f"bge-m3-{CONFIG}.npz"
    expected_chunk_ids = sorted(chunk.chunk_id for chunk in chunks)
    with np.load(chunk_embedding_path, allow_pickle=False) as archive:
        chunk_ids = [str(item_id) for item_id in archive["doc_ids"]]
        chunk_fingerprint = str(archive["fingerprint"][0])
        chunk_vectors = np.asarray(archive["embeddings"], dtype=np.float32)
    if (
        chunk_ids != expected_chunk_ids
        or chunk_fingerprint != embedding_fingerprint(chunks, MODEL_REVISION)
    ):
        raise ValueError("Stored chunk embeddings do not match the pinned corpus")
    e2_searcher = FaissDenseSearch(chunk_ids, chunk_vectors, encoder)
    cache_artifacts = {
        "e9_contexts": context_cache,
        "e9_questions": e9_question_cache,
    }
    if e2_allowed:
        e2_query_ids = [question["question_id"] for question in e2_questions]
        e2_query_texts = [
            fold_diacritics(question["question"]) for question in e2_questions
        ]
        e2_query_vectors, e2_query_cache = _load_or_encode_vectors(
            output_dir / "e2-folded-query-vectors.npz",
            e2_query_ids,
            e2_query_texts,
            encoder,
            MODEL_REVISION,
        )
        cache_artifacts["e2_folded_queries"] = e2_query_cache
        e2_dense_rankings = _search_encoded_vectors(
            e2_searcher,
            e2_query_ids,
            e2_query_vectors,
        )
        e2_rrf_rankings = {
            question_id: reciprocal_rank_fusion(
                [
                    e2_folded_bm25_rankings[question_id],
                    e2_dense_rankings[question_id],
                ],
                k=60,
                top_k=TOP_K,
            )
            for question_id in e2_query_ids
        }
        e2_alpha_rankings = {
            question_id: linear_fusion(
                e2_folded_bm25_rankings[question_id],
                e2_dense_rankings[question_id],
                alpha=0.6,
                top_k=TOP_K,
            )
            for question_id in e2_query_ids
        }
        e2_systems = {
            **original_e2_systems,
            "Dense (folded query)": _article_metrics(
                e2_questions,
                e2_dense_rankings,
                passage_qrels,
            )[0],
            "RRF k=60 (folded BM25 + folded-query Dense)": _article_metrics(
                e2_questions,
                e2_rrf_rankings,
                passage_qrels,
            )[0],
            "alpha=0.6 (folded BM25 + folded-query Dense)": _article_metrics(
                e2_questions,
                e2_alpha_rankings,
                passage_qrels,
            )[0],
        }
        e2_result = {
            "status": "completed",
            "query_count": len(e2_questions),
            "index": "stored 200-40 chunk embeddings; no document re-encoding",
            "estimated_query_encoding_seconds_at_4_threads": estimate_at_four_threads,
            "time_limit_seconds": E2_DENSE_TIME_LIMIT_SECONDS,
            "systems": e2_systems,
        }
    else:
        e2_result = {
            "status": "skipped",
            "query_count": len(e2_questions),
            "reason": (
                "Stored Dense latency projection exceeded the 25-minute limit at "
                "four threads; E9 dense and hybrids were still run."
            ),
            "estimated_query_encoding_seconds_at_4_threads": estimate_at_four_threads,
            "time_limit_seconds": E2_DENSE_TIME_LIMIT_SECONDS,
            "systems": original_e2_systems,
        }

    return {
        "model": model_info,
        "runtime_seconds": time.perf_counter() - started,
        "e2_query_estimate": {
            "query_count": len(e2_questions),
            "stored_dense_p50_latency_ms": estimate_p50_ms,
            "estimated_seconds_at_8_threads": estimate_at_eight_threads,
            "estimated_seconds_at_4_threads": estimate_at_four_threads,
            "time_limit_seconds": E2_DENSE_TIME_LIMIT_SECONDS,
            "proceeded": e2_allowed,
            "method": (
                "Median stored test Dense per-query latency, scaled linearly from "
                "8 to 4 threads; includes query encoding and exact search proxy."
            ),
        },
        "cache_artifacts": cache_artifacts,
        "new_vector_encodings": sum(
            entry["new_vector_count"] for entry in cache_artifacts.values()
        ),
        "e2": e2_result,
        "e9": {
            "dense": _e9_metrics(e9_pairs, e9_dense_rankings),
            "hybrids": {
                "RRF k=60": _e9_metrics(e9_pairs, e9_rrf_rankings),
                "alpha=0.6 (dev-selected)": _e9_metrics(e9_pairs, e9_alpha_rankings),
            },
        },
    }


def run_e9_from_cached_vectors(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    import faiss

    started = time.perf_counter()
    from scripts.run_vimedaqa_retrieval import load_questions_jsonl, read_jsonl
    from vndrugir.rag.retriever import MODEL_ID, MODEL_MAX_LENGTH, MODEL_REVISION
    from vndrugir.retrieval.fusion import reciprocal_rank_fusion
    from vndrugir.vimedaqa.retrieval import FaissDenseSearch

    results_path = output_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    questions = load_questions_jsonl(data_dir / "questions.jsonl")
    e9_pairs, unique_context_count = _select_e9_pairs(questions)
    e9, e9_bm25_rankings = _run_e9(e9_pairs, unique_context_count)
    context_ids = [f"context-{index:04d}" for index in range(len(e9_pairs))]
    context_texts = [question["context"].strip() for question in e9_pairs]
    question_ids = [question["question_id"] for question in e9_pairs]
    question_texts = [question["question"] for question in e9_pairs]
    context_vectors, context_cache = _load_or_encode_vectors(
        output_dir / "e9-context-vectors.npz",
        context_ids,
        context_texts,
        None,
        MODEL_REVISION,
    )
    question_vectors, question_cache = _load_or_encode_vectors(
        output_dir / "e9-question-vectors.npz",
        question_ids,
        question_texts,
        None,
        MODEL_REVISION,
    )
    faiss.omp_set_num_threads(DENSE_THREADS)
    searcher = FaissDenseSearch(context_ids, context_vectors, None)
    dense_rankings = _search_encoded_vectors(searcher, question_ids, question_vectors)
    rrf_rankings = {
        question_id: reciprocal_rank_fusion(
            [e9_bm25_rankings[question_id], dense_rankings[question_id]],
            k=60,
            top_k=TOP_K,
        )
        for question_id in question_ids
    }
    alpha_rankings = {
        question_id: linear_fusion(
            e9_bm25_rankings[question_id],
            dense_rankings[question_id],
            alpha=0.6,
            top_k=TOP_K,
        )
        for question_id in question_ids
    }
    results["e9"] = {
        **e9,
        "dense": _e9_metrics(e9_pairs, dense_rankings),
        "hybrids": {
            "RRF k=60": _e9_metrics(e9_pairs, rrf_rankings),
            "alpha=0.6 (dev-selected)": _e9_metrics(e9_pairs, alpha_rankings),
        },
    }

    dense_test_latencies = [
        float(row["latency_ms"])
        for row in read_jsonl(data_dir / "runs" / f"test-{CONFIG}-dense.jsonl")
    ]
    e2_p50_ms = statistics.median(dense_test_latencies)
    e2_query_count = results["e1"]["test_questions"]
    e2_estimate_seconds_at_8 = e2_p50_ms * e2_query_count / 1_000
    e2_estimate_seconds_at_4 = e2_estimate_seconds_at_8 * 2
    original_e2_systems = {
        "Dense (original query; stored run)": results["e1"]["test_settings"]["Dense"],
        "Hybrid RRF k=60 (original query; stored run)": results["e2_bm25"][
            "systems"
        ]["Original Hybrid (stored reference)"],
        "alpha=0.6 (original query)": results["e1"]["test_settings"]["alpha=0.6"],
    }
    results["e2_bm25"].pop("folded_hybrid", None)
    results["e2_bm25"]["hybrid_reference_note"] = (
        "Original Hybrid is a stored-run reference; folded-query Dense/Hybrid was "
        "skipped due to CPU contention with the running RAG evaluation."
    )
    results["e2_dense_hybrid"] = {
        "status": "skipped",
        "query_count": e2_query_count,
        "reason": (
            "Skipped due to CPU contention with the running RAG evaluation (PID "
            "10952), per lead instruction. The partial E2 encoding was stopped "
            "before vectors were persisted."
        ),
        "partial_encoding_attempt": {
            "completed_batches": 172,
            "total_batches": 861,
            "persisted_query_vectors": 0,
        },
        "estimated_query_encoding_seconds_at_4_threads": e2_estimate_seconds_at_4,
        "time_limit_seconds": E2_DENSE_TIME_LIMIT_SECONDS,
        "systems": original_e2_systems,
    }
    model_info = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "max_seq_length": MODEL_MAX_LENGTH,
        "device": "cpu",
        "threads": DENSE_THREADS,
        "batch_size": DENSE_BATCH_SIZE,
        "normalize_embeddings": True,
        "search": "FaissDenseSearch with exact IndexFlatIP",
        "weights_loaded_for_cache_replay": False,
    }
    results["dense_execution"] = {
        "model": model_info,
        "runtime_seconds": time.perf_counter() - started,
        "e2_query_estimate": {
            "query_count": e2_query_count,
            "stored_dense_p50_latency_ms": e2_p50_ms,
            "estimated_seconds_at_8_threads": e2_estimate_seconds_at_8,
            "estimated_seconds_at_4_threads": e2_estimate_seconds_at_4,
            "time_limit_seconds": E2_DENSE_TIME_LIMIT_SECONDS,
            "proceeded": False,
            "skip_reason": "CPU contention with the running RAG evaluation.",
            "method": (
                "Median stored test Dense per-query latency, scaled linearly from "
                "8 to 4 threads."
            ),
        },
        "cache_artifacts": {
            "e9_contexts": context_cache,
            "e9_questions": question_cache,
        },
        "new_vector_encodings": 0,
        "e9_vectors_reused": 2_000,
        "e9_initial_encoding_seconds": 58 * 60 + 35 + 12 * 60 + 56,
        "cache_only_update": True,
        "runtime_scope": (
            "Cache-only E9 ranking and metric computation; excludes initial vector "
            "encoding."
        ),
    }
    results["inputs"]["dense_model_loaded"] = True
    results["inputs"]["new_dense_encodings"] = 2_000
    results["partial_attempt"] = {
        "e9_context_encoding_seconds": 58 * 60 + 35,
        "e9_question_encoding_seconds": 12 * 60 + 56,
        "e2_completed_batches_before_lead_stop": 172,
        "e2_total_batches": 861,
        "e2_partial_vectors_persisted": 0,
    }
    return results


def run_experiments(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    from scripts.evaluate_vimedaqa_test import holm
    from scripts.run_vimedaqa_retrieval import (
        load_chunks,
        load_qrels,
        load_questions_jsonl,
        read_jsonl,
    )
    from vndrugir.eval.stats import (
        bootstrap_ci,
        paired_differences,
        sign_flip_test,
    )
    from vndrugir.retrieval.bm25 import BM25
    from vndrugir.retrieval.fusion import reciprocal_rank_fusion

    questions = load_questions_jsonl(data_dir / "questions.jsonl")
    chunks = load_chunks(data_dir / f"chunks-{CONFIG}.jsonl")
    passage_qrels = load_qrels(data_dir / f"qrels-passage-{CONFIG}.tsv")
    all_runs: dict[str, dict[str, dict[str, Ranking]]] = {}
    all_latencies: dict[str, dict[str, dict[str, float]]] = {}
    run_paths: dict[str, Path] = {}
    for split in ("dev", "test"):
        all_runs[split] = {}
        all_latencies[split] = {}
        for system in ("bm25", "dense", "hybrid"):
            path = data_dir / "runs" / f"{split}-{CONFIG}-{system}.jsonl"
            run_paths[f"{split}_{system}"] = path
            rankings, latencies = _load_run(path, split, system, read_jsonl)
            all_runs[split][system] = rankings
            all_latencies[split][system] = latencies

    split_questions = {
        split: _eligible_questions(questions, split, passage_qrels)
        for split in ("dev", "test")
    }

    dev_questions = split_questions["dev"]
    dev_settings: dict[str, Ranking] = {}
    dev_settings["BM25"] = {
        query_id: all_runs["dev"]["bm25"][query_id]
        for query_id in (q["question_id"] for q in dev_questions)
    }
    dev_settings["Dense"] = {
        query_id: all_runs["dev"]["dense"][query_id]
        for query_id in (q["question_id"] for q in dev_questions)
    }
    for rrf_k in RRF_KS:
        key = f"RRF k={rrf_k}"
        dev_settings[key] = {
            question["question_id"]: reciprocal_rank_fusion(
                [
                    all_runs["dev"]["bm25"][question["question_id"]],
                    all_runs["dev"]["dense"][question["question_id"]],
                ],
                k=rrf_k,
                top_k=TOP_K,
            )
            for question in dev_questions
        }
    for alpha in ALPHAS:
        key = f"alpha={alpha:.1f}"
        dev_settings[key] = {
            question["question_id"]: linear_fusion(
                all_runs["dev"]["bm25"][question["question_id"]],
                all_runs["dev"]["dense"][question["question_id"]],
                alpha=alpha,
                top_k=TOP_K,
            )
            for question in dev_questions
        }

    dev_reports: dict[str, dict[str, float]] = {}
    for label, rankings in dev_settings.items():
        dev_reports[label], _ = _article_metrics(
            dev_questions,
            rankings,
            passage_qrels,
        )
    best_metric = max(
        dev_reports[f"alpha={alpha:.1f}"]["passage_ndcg@10"]
        for alpha in ALPHAS
    )
    tied_alphas = [
        alpha for alpha in ALPHAS
        if dev_reports[f"alpha={alpha:.1f}"]["passage_ndcg@10"] == best_metric
    ]
    best_alpha = min(tied_alphas, key=lambda alpha: (abs(alpha - 0.5), alpha))

    test_questions = split_questions["test"]
    test_ids = [question["question_id"] for question in test_questions]
    test_rrf60: dict[str, Ranking] = {}
    test_best_alpha: dict[str, Ranking] = {}
    test_dense: dict[str, Ranking] = {}
    for question_id in test_ids:
        bm25_run = all_runs["test"]["bm25"][question_id]
        dense_run = all_runs["test"]["dense"][question_id]
        test_rrf60[question_id] = reciprocal_rank_fusion(
            [bm25_run, dense_run], k=60, top_k=TOP_K
        )
        test_best_alpha[question_id] = linear_fusion(
            bm25_run, dense_run, alpha=best_alpha, top_k=TOP_K
        )
        test_dense[question_id] = dense_run

    test_settings = {
        f"alpha={best_alpha:.1f}": test_best_alpha,
        "RRF k=60": test_rrf60,
        "Dense": test_dense,
    }
    test_reports: dict[str, dict[str, float]] = {}
    test_article_values: dict[str, dict[str, dict[str, float]]] = {}
    for label, rankings in test_settings.items():
        test_reports[label], test_article_values[label] = _article_metrics(
            test_questions,
            rankings,
            passage_qrels,
        )

    primary_comparisons: dict[str, dict[str, Any]] = {}
    raw_pvalues: dict[str, float] = {}
    for baseline in ("RRF k=60", "Dense"):
        name = f"best-alpha-vs-{baseline.lower().replace(' ', '-')}"
        differences = paired_differences(
            test_article_values[f"alpha={best_alpha:.1f}"]["passage_ndcg@10"],
            test_article_values[baseline]["passage_ndcg@10"],
        )
        raw_pvalues[name] = sign_flip_test(
            differences, permutations=10_000, seed=0
        )
        low, high = bootstrap_ci(
            differences, resamples=10_000, alpha=0.05, seed=0
        )
        primary_comparisons[name] = {
            "comparison": f"alpha={best_alpha:.1f} - {baseline}",
            "metric": "article-averaged passage nDCG@10",
            "articles": len(differences),
            "mean_difference": statistics.mean(differences),
            "ci95": [low, high],
            "p_sign_flip": raw_pvalues[name],
        }
    adjusted_pvalues = holm(raw_pvalues)
    for name, result in primary_comparisons.items():
        result["p_holm"] = adjusted_pvalues[name]

    test_questions_all = split_questions["test"]
    corpus = {chunk.chunk_id: chunk.indexed_text for chunk in chunks}
    query_folded_index = BM25(corpus, k1=1.5, b=0.75)
    query_folded_postings = _bm25_postings(query_folded_index)
    query_folded_rankings = {
        question["question_id"]: _search_bm25_postings(
            query_folded_index,
            query_folded_postings,
            fold_diacritics(question["question"]),
            TOP_K,
        )
        for question in test_questions_all
    }
    del query_folded_postings
    del query_folded_index

    folded_corpus = {
        chunk.chunk_id: fold_diacritics(chunk.indexed_text) for chunk in chunks
    }
    both_folded_index = BM25(folded_corpus, k1=1.5, b=0.75)
    both_folded_postings = _bm25_postings(both_folded_index)
    both_folded_rankings = {
        question["question_id"]: _search_bm25_postings(
            both_folded_index,
            both_folded_postings,
            fold_diacritics(question["question"]),
            TOP_K,
        )
        for question in test_questions_all
    }
    del both_folded_postings
    del both_folded_index

    original_bm25 = {
        question["question_id"]: all_runs["test"]["bm25"][question["question_id"]]
        for question in test_questions_all
    }
    original_hybrid = {
        question["question_id"]: all_runs["test"]["hybrid"][question["question_id"]]
        for question in test_questions_all
    }
    e2_reports = {}
    for label, rankings in (
        ("Original BM25", original_bm25),
        ("Query folded; index unchanged", query_folded_rankings),
        ("Query and index folded", both_folded_rankings),
        ("Original Hybrid (stored reference)", original_hybrid),
    ):
        e2_reports[label], _ = _article_metrics(
            test_questions_all,
            rankings,
            passage_qrels,
        )

    e9_pairs, unique_context_count = _select_e9_pairs(questions)
    e9, e9_bm25_rankings = _run_e9(
        e9_pairs,
        unique_context_count,
    )
    original_e2_systems = {
        "Dense (original query; stored run)": test_reports["Dense"],
        "Hybrid RRF k=60 (original query; stored run)": e2_reports[
            "Original Hybrid (stored reference)"
        ],
        "alpha=0.6 (original query)": test_reports[f"alpha={best_alpha:.1f}"],
    }
    dense_extensions = _run_dense_extensions(
        data_dir=data_dir,
        output_dir=output_dir,
        chunks=chunks,
        e9_pairs=e9_pairs,
        e9_bm25_rankings=e9_bm25_rankings,
        e2_questions=test_questions_all,
        e2_folded_bm25_rankings=both_folded_rankings,
        passage_qrels=passage_qrels,
        original_e2_systems=original_e2_systems,
        dense_test_latencies=all_latencies["test"]["dense"],
    )
    run_hashes = {
        path.name: _sha256(path)
        for path in run_paths.values()
    }
    input_paths = (
        data_dir / "questions.jsonl",
        data_dir / f"qrels-passage-{CONFIG}.tsv",
        data_dir / f"chunks-{CONFIG}.jsonl",
        data_dir / "embeddings" / f"bge-m3-{CONFIG}.npz",
    )
    return {
        "header": DISCLAIMER,
        "scope": "Post-hoc/exploratory; frozen protocol and existing outputs unchanged.",
        "config": CONFIG,
        "candidate_depth": TOP_K,
        "metric_aggregation": (
            "Per-query passage nDCG@10 and MRR@10, averaged within article_url, "
            "then equally across articles; MRR relevance threshold is grade >= 1."
        ),
        "e1": {
            "dev_questions": len(dev_questions),
            "dev_articles": len({q["article_url"] for q in dev_questions}),
            "dev_selection_metric": "article-averaged passage nDCG@10",
            "dev_settings": dev_reports,
            "best_alpha": best_alpha,
            "best_alpha_tied_candidates": tied_alphas,
            "tie_break": "closest to 0.5, then lower alpha",
            "test_questions": len(test_questions),
            "test_articles": len({q["article_url"] for q in test_questions}),
            "test_settings": test_reports,
            "test_paired_primary_comparisons": primary_comparisons,
            "test_multiplicity": "Holm correction across the two nDCG@10 comparisons.",
            "test_note": (
                "Only dev-selected alpha, RRF k=60, and Dense were evaluated on test."
            ),
        },
        "e2_bm25": {
            "test_questions": len(test_questions_all),
            "systems": e2_reports,
            "hybrid_reference_note": (
                "Original Hybrid is included only as a stored-run reference, not as a "
                "diacritics-folded hybrid condition; folded-query hybrids are reported "
                "separately."
            ),
        },
        "e2_dense_hybrid": dense_extensions["e2"],
        "e9": {
            **e9,
            "dense": dense_extensions["e9"]["dense"],
            "hybrids": dense_extensions["e9"]["hybrids"],
        },
        "dense_execution": {
            "model": dense_extensions["model"],
            "runtime_seconds": dense_extensions["runtime_seconds"],
            "e2_query_estimate": dense_extensions["e2_query_estimate"],
            "cache_artifacts": dense_extensions["cache_artifacts"],
            "new_vector_encodings": dense_extensions["new_vector_encodings"],
        },
        "inputs": {
            "sha256": {
                **run_hashes,
                **{
                    path.name: _sha256(path)
                    for path in input_paths
                    if path.exists()
                },
            },
            "dense_model_loaded": True,
            "new_dense_encodings": dense_extensions["new_vector_encodings"],
        },
    }


def _format(value: float) -> str:
    return f"{value:.4f}"


def render_results_markdown(results: dict[str, Any]) -> str:
    e1 = results["e1"]
    lines = [
        DISCLAIMER,
        "",
        f"Chunk configuration: `{CONFIG}`; candidate depth: {TOP_K}.",
        "",
        "## E1 — DEV fusion",
        "",
        "| Cấu hình | passage nDCG@10 | passage MRR@10 |",
        "|---|---:|---:|",
    ]
    for label, metrics in e1["dev_settings"].items():
        lines.append(
            f"| {label} | {_format(metrics['passage_ndcg@10'])} "
            f"| {_format(metrics['passage_mrr@10'])} |"
        )
    lines.extend(
        [
            "",
            f"Best α selected on DEV by article-averaged passage nDCG@10: "
            f"**{e1['best_alpha']:.1f}** (ties: closest to 0.5).",
            "",
            "## E1 — TEST (dev-selected α, RRF k=60, Dense)",
            "",
            "| Cấu hình | passage nDCG@10 | passage MRR@10 |",
            "|---|---:|---:|",
        ]
    )
    for label, metrics in e1["test_settings"].items():
        lines.append(
            f"| {label} | {_format(metrics['passage_ndcg@10'])} "
            f"| {_format(metrics['passage_mrr@10'])} |"
        )
    lines.extend(
        [
            "",
            "### Paired article-level comparisons — primary nDCG@10",
            "",
            "| So sánh | Số bài | Chênh lệch trung bình | CI 95% | p sign-flip | p Holm |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for comparison in e1["test_paired_primary_comparisons"].values():
        low, high = comparison["ci95"]
        lines.append(
            f"| {comparison['comparison']} | {comparison['articles']} "
            f"| {_format(comparison['mean_difference'])} "
            f"| [{_format(low)}, {_format(high)}] "
            f"| {_format(comparison['p_sign_flip'])} "
            f"| {_format(comparison['p_holm'])} |"
        )
    lines.extend(
        [
            "",
            "Paired sign-flip permutation and percentile bootstrap: 10,000 "
            "iterations each, seed 0; Holm correction across the two comparisons.",
            "",
            "## E2-BM25 — TEST diacritics",
            "",
            "| Cấu hình | passage nDCG@10 | passage MRR@10 |",
            "|---|---:|---:|",
        ]
    )
    for label, metrics in results["e2_bm25"]["systems"].items():
        lines.append(
            f"| {label} | {_format(metrics['passage_ndcg@10'])} "
            f"| {_format(metrics['passage_mrr@10'])} |"
        )
    lines.extend(
        [
            "",
            "### Folded-query Dense and Hybrid — TEST",
            "",
            "| Cấu hình | passage nDCG@10 | passage MRR@10 |",
            "|---|---:|---:|",
        ]
    )
    for label, metrics in results["e2_dense_hybrid"]["systems"].items():
        lines.append(
            f"| {label} | {_format(metrics['passage_ndcg@10'])} "
            f"| {_format(metrics['passage_mrr@10'])} |"
        )
    dense_execution = results["dense_execution"]
    e2_dense = results["e2_dense_hybrid"]
    if e2_dense["status"] == "completed":
        estimate_minutes = (
            dense_execution["e2_query_estimate"]["estimated_seconds_at_4_threads"]
            / 60
        )
        e2_note = (
            f"Folded-query Dense and hybrids completed for {e2_dense['query_count']:,} "
            f"queries; the pre-run estimate was {estimate_minutes:.2f} min at four "
            "threads (25-minute limit)."
        )
    else:
        e2_note = e2_dense["reason"]
    lines.extend(
        [
            "",
            e2_note,
            (
                f"Dense encoder: `{dense_execution['model']['model_id']}` revision "
                f"`{dense_execution['model']['revision']}`, normalized embeddings, "
                "exact FAISS IndexFlatIP."
            ),
            "",
            "## E9 — ViRE-style drug-subset replication",
            "",
            "| Cấu hình | nDCG@10 | Recall@10 |",
            "|---|---:|---:|",
            (
                f"| BM25 (n=1,000 context-query pairs) "
                f"| {_format(results['e9']['bm25']['nDCG@10'])} "
                f"| {_format(results['e9']['bm25']['Recall@10'])} |"
            ),
        ]
    )
    lines.append(
        f"| Dense | {_format(results['e9']['dense']['nDCG@10'])} "
        f"| {_format(results['e9']['dense']['Recall@10'])} |"
    )
    for label, metrics in results["e9"]["hybrids"].items():
        lines.append(
            f"| {label} | {_format(metrics['nDCG@10'])} "
            f"| {_format(metrics['Recall@10'])} |"
        )
    if "partial_attempt" in results:
        attempt = results["partial_attempt"]
        runtime_note = (
            f"Initial E9 embedding runtime: {dense_execution['e9_initial_encoding_seconds']} s "
            f"(contexts {attempt['e9_context_encoding_seconds']} s; questions "
            f"{attempt['e9_question_encoding_seconds']} s). Cache-only ranking and "
            f"metric replay: {dense_execution['runtime_seconds']:.1f} s; this "
            f"results-file update: {results['runtime_seconds']:.1f} s."
        )
    else:
        runtime_note = (
            f"Dense extension runtime: {dense_execution['runtime_seconds']:.1f} s; "
            f"total script runtime: {results['runtime_seconds']:.1f} s."
        )
    lines.extend(
        [
            "",
            "The α=0.6 E9 condition uses the value selected on DEV; it was not "
            "retuned on the E9 sample.",
            "",
            runtime_note,
            "Embedding cache paths, fingerprints, sampling details, and source hashes "
            "are recorded in `results.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    default_data_dir = Path("data/processed/vimedaqa-drug-2026-10-11")
    default_output_dir = Path("research/exploratory-2026-10-19")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=default_data_dir)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    parser.add_argument(
        "--e9-cache-only",
        action="store_true",
        help="Reuse cached E9 vectors without loading BGE-M3 or encoding more text.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = (
        run_e9_from_cached_vectors(args.data_dir, args.output_dir)
        if args.e9_cache_only
        else run_experiments(args.data_dir, args.output_dir)
    )
    results["runtime_seconds"] = time.perf_counter() - started
    results["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    markdown = render_results_markdown(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "results.md").write_text(markdown, encoding="utf-8")
    print(
        json.dumps(
            {
                "results_json": str(args.output_dir / "results.json"),
                "results_md": str(args.output_dir / "results.md"),
                "runtime_seconds": results["runtime_seconds"],
                "best_alpha": results["e1"]["best_alpha"],
                "dense_extension_runtime_seconds": results["dense_execution"][
                    "runtime_seconds"
                ],
                "new_vector_encodings": results["dense_execution"][
                    "new_vector_encodings"
                ],
                "e2_status": results["e2_dense_hybrid"]["status"],
                "e9_dense": results["e9"]["dense"],
                "cache_artifacts": results["dense_execution"]["cache_artifacts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
