"""DEV selection and BM25-only evaluation of Vietnamese diacritic restoration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data/processed/vimedaqa-drug-2026-10-11"
DEFAULT_OUTPUT_DIR = DATA_DIR / "diacritics"
CHUNK_CONFIG = "200-40"
RETRIEVAL_DEPTH = 100
TEST_SYSTEMS = ("B-lex-naive", "B-lex-fold", "R-lex")
DENSE_SYSTEMS = ("B-dense-fold", "R-dense", "B-hyb-fold", "R-hyb", "R-hyb3")
SYLLABLE_RE = re.compile(r"\w+", re.UNICODE)


def fold_diacritics(text: str) -> str:
    from scripts.run_exploratory_fusion import fold_diacritics as fold

    return fold(text)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _read_questions(path: Path) -> list[dict[str, str]]:
    return [
        {str(key): str(value) for key, value in row.items()}
        for row in _read_jsonl(path)
    ]


def _read_chunks(path: Path) -> list[dict[str, str]]:
    chunks = []
    for row in _read_jsonl(path):
        chunks.append({
            "chunk_id": str(row["chunk_id"]),
            "indexed_text": f"{row['title']}\n{row['content']}",
        })
    return chunks


def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = int(row["grade"])
    return qrels


def _eligible_questions(
    questions: list[dict[str, str]],
    split: str,
    passage_qrels: dict[str, dict[str, int]],
) -> list[dict[str, str]]:
    return [
        question
        for question in questions
        if question["split"] == split
        and question["context"].strip()
        and any(
            grade > 0
            for grade in passage_qrels.get(question["question_id"], {}).values()
        )
    ]


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _accuracy(
    questions: list[dict[str, str]],
    restorer: Any,
) -> tuple[dict[str, float | int], list[float]]:
    correct_syllables = 0
    total_syllables = 0
    exact_queries = 0
    latencies_ms: list[float] = []
    for question in questions:
        original = question["question"]
        folded = fold_diacritics(original)
        started = time.perf_counter()
        restored = restorer.restore(folded)
        latencies_ms.append((time.perf_counter() - started) * 1_000)
        expected = unicodedata.normalize("NFC", original).casefold()
        actual = unicodedata.normalize("NFC", restored).casefold()
        expected_tokens = SYLLABLE_RE.findall(expected)
        actual_tokens = SYLLABLE_RE.findall(actual)
        total_syllables += len(expected_tokens)
        correct_syllables += sum(
            expected_token == actual_token
            for expected_token, actual_token in zip(expected_tokens, actual_tokens)
        )
        exact_queries += actual == expected
    return {
        "n_questions": len(questions),
        "n_syllables": total_syllables,
        "syllable_accuracy": (
            correct_syllables / total_syllables if total_syllables else 0.0
        ),
        "exact_query_accuracy": (
            exact_queries / len(questions) if questions else 0.0
        ),
    }, latencies_ms


def _article_metrics_with_recall(
    questions: list[dict[str, str]],
    rankings: dict[str, list[tuple[str, float]]],
    passage_qrels: dict[str, dict[str, int]],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    from scripts.run_exploratory_fusion import _article_metrics as e2_article_metrics
    from vndrugir.eval.metrics import recall_at_k
    from vndrugir.eval.stats import aggregate_by_intent

    means, article_values = e2_article_metrics(
        questions,
        rankings,
        passage_qrels,
    )
    per_query_recall = {
        question["question_id"]: recall_at_k(
            [doc_id for doc_id, _ in rankings[question["question_id"]]],
            passage_qrels.get(question["question_id"], {}),
            10,
        )
        for question in questions
    }
    article_of = {
        question["question_id"]: question["article_url"]
        for question in questions
    }
    article_recall = aggregate_by_intent(per_query_recall, article_of)
    article_values["passage_recall@10"] = article_recall
    means["passage_recall@10"] = (
        statistics.mean(article_recall.values()) if article_recall else 0.0
    )
    return means, article_values


def build_dense_phase_rankings(
    lexical_folded: dict[str, list[tuple[str, float]]],
    lexical_restored: dict[str, list[tuple[str, float]]],
    dense_folded: dict[str, list[tuple[str, float]]],
    dense_restored: dict[str, list[tuple[str, float]]],
) -> dict[str, dict[str, list[tuple[str, float]]]]:
    """Combine externally computed Dense rankings with the frozen lexical runs."""
    from vndrugir.retrieval.fusion import reciprocal_rank_fusion

    return {
        "B-lex-fold": lexical_folded,
        "R-lex": lexical_restored,
        "B-dense-fold": dense_folded,
        "R-dense": dense_restored,
        "B-hyb-fold": {
            query_id: reciprocal_rank_fusion(
                [lexical_folded[query_id], dense_folded[query_id]],
                k=60,
                top_k=RETRIEVAL_DEPTH,
            )
            for query_id in lexical_folded
        },
        "R-hyb": {
            query_id: reciprocal_rank_fusion(
                [lexical_restored[query_id], dense_restored[query_id]],
                k=60,
                top_k=RETRIEVAL_DEPTH,
            )
            for query_id in lexical_restored
        },
        "R-hyb3": {
            query_id: reciprocal_rank_fusion(
                [
                    lexical_restored[query_id],
                    dense_restored[query_id],
                    lexical_folded[query_id],
                ],
                k=60,
                top_k=RETRIEVAL_DEPTH,
            )
            for query_id in lexical_restored
        },
    }


def analyze_dense_phase(
    questions: list[dict[str, str]],
    passage_qrels: dict[str, dict[str, int]],
    rankings_by_system: dict[str, dict[str, list[tuple[str, float]]]],
) -> dict[str, Any]:
    """Evaluate precomputed Dense/fused runs and preregistered H-D1/H-D2."""
    from scripts.evaluate_vimedaqa_test import holm
    from vndrugir.eval.stats import (
        bootstrap_ci,
        paired_differences,
        sign_flip_test,
    )

    required = ("B-lex-fold", "R-lex", *DENSE_SYSTEMS)
    missing = [system for system in required if system not in rankings_by_system]
    if missing:
        raise ValueError(f"Missing dense-phase systems: {', '.join(missing)}")

    metrics: dict[str, dict[str, float]] = {}
    article_values: dict[str, dict[str, dict[str, float]]] = {}
    for system in required:
        metrics[system], article_values[system] = _article_metrics_with_recall(
            questions,
            rankings_by_system[system],
            passage_qrels,
        )

    hypotheses: dict[str, dict[str, Any]] = {}
    comparisons = {
        "H-D1": ("R-hyb", "B-hyb-fold"),
        "H-D2": ("R-lex", "B-lex-fold"),
    }
    for name, (system, baseline) in comparisons.items():
        differences = paired_differences(
            article_values[system]["passage_ndcg@10"],
            article_values[baseline]["passage_ndcg@10"],
        )
        lower, upper = bootstrap_ci(
            differences,
            resamples=10_000,
            alpha=0.05,
            seed=0,
        )
        hypotheses[name] = {
            "comparison": f"{system} - {baseline}",
            "mean_difference": statistics.mean(differences),
            "ci95": [lower, upper],
            "p": sign_flip_test(differences, permutations=10_000, seed=0),
        }
    adjusted = holm({name: result["p"] for name, result in hypotheses.items()})
    for name, result in hypotheses.items():
        result["p_holm"] = adjusted[name]
        result["supported"] = result["p_holm"] < 0.05 and result["ci95"][0] > 0
    return {"article_mean_metrics": metrics, "hypotheses": hypotheses}


def run_dev(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    from vndrugir.retrieval.diacritics import DiacriticRestorer

    chunks = _read_chunks(data_dir / f"chunks-{CHUNK_CONFIG}.jsonl")
    questions = _read_questions(data_dir / "questions.jsonl")
    passage_qrels = _read_qrels(data_dir / f"qrels-passage-{CHUNK_CONFIG}.tsv")
    dev_questions = _eligible_questions(questions, "dev", passage_qrels)
    corpus_texts = [chunk["indexed_text"] for chunk in chunks]

    by_order: dict[str, dict[str, Any]] = {}
    for order in (1, 2, 3):
        restorer = DiacriticRestorer.fit(corpus_texts, order=order)
        accuracy, latencies = _accuracy(dev_questions, restorer)
        by_order[str(order)] = {
            **accuracy,
            "restorer_latency_ms": {
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
            },
        }

    selected_order = min(
        (1, 2, 3),
        key=lambda order: (
            -by_order[str(order)]["syllable_accuracy"],
            order,
        ),
    )
    result = {
        "phase": "dev",
        "chunk_config": CHUNK_CONFIG,
        "corpus_chunks": len(chunks),
        "n_dev_questions": len(dev_questions),
        "fit_text": "indexed_text from all corpus chunks only",
        "orders": by_order,
        "selected_order": selected_order,
        "selection_rule": "highest syllable accuracy; ties resolve to smaller order",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "dev-selection.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def run_test_lexical(
    data_dir: Path,
    output_dir: Path,
    order: int,
    limit: int | None,
) -> dict[str, Any]:
    from vndrugir.retrieval.bm25 import BM25
    from vndrugir.retrieval.diacritics import DiacriticRestorer, is_unaccented

    chunks = _read_chunks(data_dir / f"chunks-{CHUNK_CONFIG}.jsonl")
    questions = _read_questions(data_dir / "questions.jsonl")
    passage_qrels = _read_qrels(data_dir / f"qrels-passage-{CHUNK_CONFIG}.tsv")
    test_questions = _eligible_questions(questions, "test", passage_qrels)
    if limit is not None:
        test_questions = test_questions[:limit]

    original_index = BM25({
        chunk["chunk_id"]: chunk["indexed_text"]
        for chunk in chunks
    })
    folded_index = BM25({
        chunk["chunk_id"]: fold_diacritics(chunk["indexed_text"])
        for chunk in chunks
    })
    restorer = DiacriticRestorer.fit(
        (chunk["indexed_text"] for chunk in chunks),
        order=order,
    )

    rankings_by_system: dict[str, dict[str, list[tuple[str, float]]]] = {
        system: {} for system in TEST_SYSTEMS
    }
    run_rows: dict[str, list[dict[str, Any]]] = {
        system: [] for system in TEST_SYSTEMS
    }
    correct_syllables = 0
    total_syllables = 0
    exact_queries = 0
    restoration_latencies: list[float] = []
    routed_unaccented = 0

    for question in test_questions:
        query_id = question["question_id"]
        original_query = question["question"]
        folded_query = fold_diacritics(original_query)
        routed_unaccented += is_unaccented(original_query)

        started = time.perf_counter()
        restored_query = restorer.restore(folded_query)
        restoration_latencies.append((time.perf_counter() - started) * 1_000)
        expected = unicodedata.normalize("NFC", original_query).casefold()
        actual = unicodedata.normalize("NFC", restored_query).casefold()
        expected_tokens = SYLLABLE_RE.findall(expected)
        actual_tokens = SYLLABLE_RE.findall(actual)
        total_syllables += len(expected_tokens)
        correct_syllables += sum(
            expected_token == actual_token
            for expected_token, actual_token in zip(expected_tokens, actual_tokens)
        )
        exact_queries += actual == expected

        queries = {
            "B-lex-naive": (folded_query, original_index),
            "B-lex-fold": (folded_query, folded_index),
            "R-lex": (restored_query, original_index),
        }
        for system, (query, index) in queries.items():
            started = time.perf_counter()
            ranking = index.search(query, top_k=RETRIEVAL_DEPTH)
            latency_ms = (time.perf_counter() - started) * 1_000
            rankings_by_system[system][query_id] = ranking
            run_rows[system].append({
                "query_id": query_id,
                "split": "test",
                "chunk_config": CHUNK_CONFIG,
                "system": system,
                "ranking": [[chunk_id, float(score)] for chunk_id, score in ranking],
                "latency_ms": latency_ms,
                "candidate_k": RETRIEVAL_DEPTH,
            })

    run_dir = output_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_files: dict[str, str] = {}
    for system, rows in run_rows.items():
        path = run_dir / f"test-{CHUNK_CONFIG}-{system.lower()}.jsonl"
        path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False) + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )
        run_files[system] = str(path)

    metric_results = {
        system: _article_metrics_with_recall(
            test_questions,
            rankings_by_system[system],
            passage_qrels,
        )[0]
        for system in TEST_SYSTEMS
    }
    result = {
        "phase": "test-lexical",
        "chunk_config": CHUNK_CONFIG,
        "order": order,
        "n_questions": len(test_questions),
        "limit": limit,
        "restoration_accuracy": {
            "n_syllables": total_syllables,
            "syllable_accuracy": (
                correct_syllables / total_syllables if total_syllables else 0.0
            ),
            "exact_query_accuracy": (
                exact_queries / len(test_questions) if test_questions else 0.0
            ),
            "restorer_latency_ms": {
                "p50": _percentile(restoration_latencies, 0.50),
                "p95": _percentile(restoration_latencies, 0.95),
            },
        },
        "router_false_unaccented": {
            "definition": (
                "fraction of original test questions routed as unaccented"
            ),
            "count": routed_unaccented,
            "denominator": len(test_questions),
            "rate": (
                routed_unaccented / len(test_questions) if test_questions else 0.0
            ),
        },
        "article_mean_passage_metrics": metric_results,
        "run_files": run_files,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "test-lexical.json"
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _query_vector_fingerprint(
    query_ids: list[str],
    texts: list[str],
    revision: str,
) -> str:
    from scripts.run_exploratory_fusion import _vector_fingerprint

    return _vector_fingerprint(query_ids, texts, revision)


def _read_query_vector_cache(
    path: Path,
    query_ids: list[str],
    texts: list[str],
    revision: str,
    *,
    require_completed: bool,
) -> tuple[Any | None, dict[str, Any]]:
    import numpy as np

    expected_fingerprint = _query_vector_fingerprint(query_ids, texts, revision)
    if not path.is_file():
        return None, {"path": str(path), "cache_hit": False, "reason": "missing"}
    try:
        with np.load(path, allow_pickle=False) as archive:
            cached_ids = [str(value) for value in archive["ids"]]
            cached_revision = str(archive["revision"][0])
            cached_fingerprint = str(archive["fingerprint"][0])
            vectors = np.asarray(archive["vectors"], dtype=np.float32)
            completed = (
                np.asarray(archive["completed"], dtype=bool)
                if "completed" in archive.files
                else None
            )
        valid = (
            cached_ids == query_ids
            and cached_revision == revision
            and cached_fingerprint == expected_fingerprint
            and vectors.shape == (len(query_ids), 1024)
            and np.isfinite(vectors).all()
            and (not require_completed or completed is not None)
            and (completed is None or completed.all())
        )
        if valid:
            return vectors, {
                "path": str(path),
                "sha256": _sha256(path),
                "cache_hit": True,
                "vector_count": len(query_ids),
                "dimension": int(vectors.shape[1]),
                "fingerprint": expected_fingerprint,
            }
    except (OSError, KeyError, ValueError):
        pass
    return None, {
        "path": str(path),
        "cache_hit": False,
        "reason": "ids, revision, fingerprint, shape, or completion mismatch",
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays: Any) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _encode_query_batch(encoder: Any, texts: list[str]) -> Any:
    import numpy as np

    vectors = np.asarray(
        encoder.encode(
            texts,
            batch_size=8,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError("Encoder returned an invalid query batch")
    return vectors


def _encode_query_vectors_resumable(
    path: Path,
    query_ids: list[str],
    texts: list[str],
    revision: str,
    encoder: Any,
) -> tuple[Any, dict[str, Any]]:
    import numpy as np

    cached, metadata = _read_query_vector_cache(
        path,
        query_ids,
        texts,
        revision,
        require_completed=True,
    )
    if cached is not None:
        return cached, metadata

    fingerprint = _query_vector_fingerprint(query_ids, texts, revision)
    ids_digest = hashlib.sha256("\0".join(query_ids).encode()).hexdigest()
    work_path = path.with_name(f"{path.stem}-{fingerprint[:16]}.work.npy")
    progress_path = path.with_name(f"{path.stem}-{fingerprint[:16]}.progress.json")
    batch_size = 8
    batch_count = math.ceil(len(query_ids) / batch_size)
    state: dict[str, Any] = {
        "fingerprint": fingerprint,
        "revision": revision,
        "query_ids_sha256": ids_digest,
        "query_count": len(query_ids),
        "dimension": 1024,
        "batch_size": batch_size,
        "completed_batches": [False] * batch_count,
    }

    vectors = None
    if work_path.is_file() and progress_path.is_file():
        try:
            saved = json.loads(progress_path.read_text(encoding="utf-8"))
            if all(saved.get(key) == state[key] for key in (
                "fingerprint",
                "revision",
                "query_ids_sha256",
                "query_count",
                "dimension",
                "batch_size",
            )) and len(saved["completed_batches"]) == batch_count:
                vectors = np.lib.format.open_memmap(work_path, mode="r+")
                if vectors.shape != (len(query_ids), 1024):
                    vectors = None
                else:
                    state["completed_batches"] = saved["completed_batches"]
        except (OSError, KeyError, ValueError):
            vectors = None
    if vectors is None:
        vectors = np.lib.format.open_memmap(
            work_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(query_ids), 1024),
        )
        vectors[:] = np.nan
        vectors.flush()
        _atomic_json(progress_path, state)

    completed = state["completed_batches"]
    for batch_index in range(batch_count):
        if completed[batch_index]:
            continue
        start = batch_index * batch_size
        stop = min(start + batch_size, len(query_ids))
        batch_vectors = _encode_query_batch(encoder, texts[start:stop])
        if batch_vectors.shape != (stop - start, 1024):
            raise ValueError("BGE-M3 query vectors must be 1024-dimensional")
        vectors[start:stop] = batch_vectors
        vectors.flush()
        completed[batch_index] = True
        _atomic_json(progress_path, state)
        if (batch_index + 1) % 50 == 0 or batch_index + 1 == batch_count:
            print(f"encoded query batches {batch_index + 1}/{batch_count}", flush=True)

    complete_vectors = np.asarray(vectors, dtype=np.float32)
    if not np.isfinite(complete_vectors).all():
        raise ValueError("Resumable query encoding left incomplete vector rows")
    _atomic_npz(
        path,
        ids=np.asarray(query_ids, dtype=np.str_),
        vectors=complete_vectors,
        revision=np.asarray([revision], dtype=np.str_),
        fingerprint=np.asarray([fingerprint], dtype=np.str_),
        completed=np.ones(len(query_ids), dtype=bool),
    )
    return complete_vectors, {
        "path": str(path),
        "sha256": _sha256(path),
        "cache_hit": False,
        "vector_count": len(query_ids),
        "dimension": 1024,
        "fingerprint": fingerprint,
        "resumable_work_path": str(work_path),
        "progress_path": str(progress_path),
    }


def _search_dense_vectors(
    query_ids: list[str],
    query_vectors: Any,
    doc_ids: list[str],
    corpus_vectors: Any,
    encoder: Any,
    top_k: int = RETRIEVAL_DEPTH,
) -> dict[str, list[tuple[str, float]]]:
    import faiss

    from scripts.run_exploratory_fusion import _search_encoded_vectors
    from vndrugir.vimedaqa.retrieval import FaissDenseSearch

    faiss.omp_set_num_threads(4)
    searcher = FaissDenseSearch(doc_ids, corpus_vectors, encoder)
    return _search_encoded_vectors(
        searcher,
        query_ids,
        query_vectors,
        top_k=top_k,
    )


def _load_run_file(
    path: Path,
    expected_ids: list[str],
) -> dict[str, list[tuple[str, float]]]:
    rows = _read_jsonl(path)
    rankings: dict[str, list[tuple[str, float]]] = {}
    for row in rows:
        query_id = str(row["query_id"])
        if query_id in rankings:
            raise ValueError(f"Duplicate query in lexical run: {query_id}")
        rankings[query_id] = [
            (str(chunk_id), float(score))
            for chunk_id, score in row["ranking"]
        ]
    if list(rankings) != expected_ids:
        raise ValueError(f"Lexical run question order differs: {path.name}")
    return rankings


def run_test_dense(
    data_dir: Path,
    output_dir: Path,
    order: int,
) -> dict[str, Any]:
    import numpy as np

    from scripts.run_exploratory_fusion import (
        _load_bge_encoder,
    )
    from scripts.run_vimedaqa_retrieval import load_chunks
    from vndrugir.rag.retriever import MODEL_ID, MODEL_MAX_LENGTH, MODEL_REVISION
    from vndrugir.retrieval.diacritics import DiacriticRestorer
    from vndrugir.vimedaqa.retrieval import embedding_fingerprint

    if order != 3:
        raise ValueError("The frozen TEST Dense phase requires restoration order 3")
    chunks_path = data_dir / f"chunks-{CHUNK_CONFIG}.jsonl"
    questions = _read_questions(data_dir / "questions.jsonl")
    passage_qrels = _read_qrels(data_dir / f"qrels-passage-{CHUNK_CONFIG}.tsv")
    test_questions = _eligible_questions(questions, "test", passage_qrels)
    if len(test_questions) != 6_885:
        raise ValueError(f"Expected 6,885 TEST questions, found {len(test_questions)}")
    query_ids = [question["question_id"] for question in test_questions]
    folded_texts = [fold_diacritics(question["question"]) for question in test_questions]
    restorer = DiacriticRestorer.fit(
        (chunk["indexed_text"] for chunk in _read_chunks(chunks_path)),
        order=order,
    )
    restored_texts = [restorer.restore(text) for text in folded_texts]

    lexical_results_path = output_dir / "test-lexical.json"
    lexical_results = json.loads(lexical_results_path.read_text(encoding="utf-8"))
    if (
        lexical_results.get("order") != order
        or lexical_results.get("n_questions") != len(test_questions)
        or lexical_results.get("limit") is not None
    ):
        raise ValueError("Dense phase requires the complete order-3 TEST lexical run")
    run_dir = output_dir / "runs"
    lexical_folded = _load_run_file(
        run_dir / f"test-{CHUNK_CONFIG}-b-lex-fold.jsonl",
        query_ids,
    )
    lexical_restored = _load_run_file(
        run_dir / f"test-{CHUNK_CONFIG}-r-lex.jsonl",
        query_ids,
    )

    folded_cache = ROOT / "research/exploratory-2026-10-19/e2-folded-query-vectors.npz"
    folded_fingerprint = _query_vector_fingerprint(
        query_ids,
        folded_texts,
        MODEL_REVISION,
    )
    folded_vectors, folded_metadata = _read_query_vector_cache(
        folded_cache,
        query_ids,
        folded_texts,
        MODEL_REVISION,
        require_completed=False,
    )
    if folded_vectors is None:
        folded_vectors_path = output_dir / "test-dense-folded-query-vectors.npz"
    else:
        folded_vectors_path = folded_cache
    restored_vectors_path = output_dir / "test-dense-restored-query-vectors.npz"
    restored_vectors, restored_metadata = _read_query_vector_cache(
        restored_vectors_path,
        query_ids,
        restored_texts,
        MODEL_REVISION,
        require_completed=True,
    )

    encoder = None
    if folded_vectors is None or restored_vectors is None:
        encoder, encoder_metadata = _load_bge_encoder()
    else:
        encoder_metadata = {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "max_seq_length": MODEL_MAX_LENGTH,
            "device": "cpu",
            "threads": 4,
            "batch_size": 8,
            "normalize_embeddings": True,
        }
    if folded_vectors is None:
        if encoder is None:
            encoder, encoder_metadata = _load_bge_encoder()
        folded_vectors, folded_metadata = _encode_query_vectors_resumable(
            folded_vectors_path,
            query_ids,
            folded_texts,
            MODEL_REVISION,
            encoder,
        )
    if restored_vectors is None:
        if encoder is None:
            encoder, encoder_metadata = _load_bge_encoder()
        restored_vectors, restored_metadata = _encode_query_vectors_resumable(
            restored_vectors_path,
            query_ids,
            restored_texts,
            MODEL_REVISION,
            encoder,
        )
    if folded_vectors.shape != (len(query_ids), 1024):
        raise ValueError("Folded-query vectors have an unexpected shape")

    corpus_chunks = load_chunks(chunks_path)
    corpus_ids_expected = sorted(chunk.chunk_id for chunk in corpus_chunks)
    corpus_embeddings_path = (
        data_dir / "embeddings" / f"bge-m3-{CHUNK_CONFIG}.npz"
    )
    with np.load(corpus_embeddings_path, allow_pickle=False) as archive:
        corpus_ids = [str(value) for value in archive["doc_ids"]]
        corpus_fingerprint = str(archive["fingerprint"][0])
        corpus_vectors = np.asarray(archive["embeddings"], dtype=np.float32)
    expected_corpus_fingerprint = embedding_fingerprint(
        corpus_chunks,
        MODEL_REVISION,
    )
    if (
        corpus_ids != corpus_ids_expected
        or corpus_fingerprint != expected_corpus_fingerprint
        or corpus_vectors.shape != (len(corpus_ids), 1024)
    ):
        raise ValueError("Stored corpus embeddings do not match frozen 200-40 chunks")

    if encoder is None:
        encoder = object()
    dense_folded = _search_dense_vectors(
        query_ids,
        folded_vectors,
        corpus_ids,
        corpus_vectors,
        encoder,
    )
    dense_restored = _search_dense_vectors(
        query_ids,
        restored_vectors,
        corpus_ids,
        corpus_vectors,
        encoder,
    )
    rankings = build_dense_phase_rankings(
        lexical_folded,
        lexical_restored,
        dense_folded,
        dense_restored,
    )
    analysis = analyze_dense_phase(test_questions, passage_qrels, rankings)
    r_hyb_ndcg = analysis["article_mean_metrics"]["R-hyb"]["passage_ndcg@10"]
    lexical_descriptives = lexical_results
    results = {
        "phase": "test-dense",
        "chunk_config": CHUNK_CONFIG,
        "order": order,
        "n_questions": len(test_questions),
        **analysis,
        "descriptives": {
            "stored_original_query_hybrid_ndcg@10": 0.8239,
            "R-hyb_gap_vs_stored_original_query_hybrid": r_hyb_ndcg - 0.8239,
            "router_false_unaccented": lexical_descriptives[
                "router_false_unaccented"
            ],
            "restoration_accuracy": lexical_descriptives["restoration_accuracy"],
            "restorer_latency_ms": lexical_descriptives[
                "restoration_accuracy"
            ]["restorer_latency_ms"],
        },
        "query_vector_sources": {
            "folded": folded_metadata,
            "restored": restored_metadata,
        },
        "corpus_embeddings": {
            "path": str(corpus_embeddings_path),
            "sha256": _sha256(corpus_embeddings_path),
            "revision": MODEL_REVISION,
            "fingerprint": corpus_fingerprint,
            "reencoded": False,
            "n_chunks": len(corpus_ids),
        },
        "encoder": encoder_metadata,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "test-dense.json"
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    code_paths = (
        ROOT / "scripts/run_diacritic_restoration.py",
        ROOT / "src/vndrugir/retrieval/diacritics.py",
    )
    input_paths = [
        data_dir / "questions.jsonl",
        data_dir / f"qrels-passage-{CHUNK_CONFIG}.tsv",
        chunks_path,
        corpus_embeddings_path,
        lexical_results_path,
        run_dir / f"test-{CHUNK_CONFIG}-b-lex-fold.jsonl",
        run_dir / f"test-{CHUNK_CONFIG}-r-lex.jsonl",
        folded_vectors_path,
        restored_vectors_path,
        ROOT
        / "docs/science-superpowers/preregistrations/2026-10-20-vimedaqa-diacritic-restoration.md",
    ]
    manifest = {
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),
        "created_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc,
        ).isoformat(),
        "inputs_sha256": {
            str(path.relative_to(ROOT)): _sha256(path)
            for path in input_paths
        },
        "code_sha256": {
            str(path.relative_to(ROOT)): _sha256(path)
            for path in code_paths
        },
        "folded_query_fingerprint_expected": folded_fingerprint,
        "encoder": encoder_metadata,
        "stored_corpus_reencoded": False,
    }
    (output_dir / "test-dense-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("dev", "test-lexical", "test-dense"),
        required=True,
    )
    parser.add_argument("--order", type=int, choices=(1, 2, 3))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()

    if args.phase == "dev":
        if args.order is not None or args.limit is not None:
            parser.error("--order and --limit apply only to TEST phases")
        run_dev(args.data_dir, args.out_dir)
        return

    if args.order is None:
        parser.error("--phase test-lexical requires --order")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.phase == "test-lexical":
        run_test_lexical(args.data_dir, args.out_dir, args.order, args.limit)
    else:
        if args.order != 3:
            parser.error("--phase test-dense requires --order 3")
        if args.limit is not None:
            parser.error("--limit is not supported for the full Dense phase")
        run_test_dense(args.data_dir, args.out_dir, args.order)


if __name__ == "__main__":
    main()
