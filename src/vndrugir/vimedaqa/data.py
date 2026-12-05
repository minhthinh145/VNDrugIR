"""Data preparation, article chunking, and gold-label construction for ViMedAQA."""

import ast
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet


QA_SPLITS = {
    "train": ("qa-train.parquet", 8_802),
    "validation": ("qa-validation.parquet", 489),
    "test": ("qa-test.parquet", 489),
}
CORPUS_FILENAME = "corpus-train.parquet"
EXPECTED_QUESTIONS = 9_780
SPLIT_PREFIX = "vimedaqa-split-v1:"
CHUNK_CONFIGS = ((100, 20), (200, 40))
UNUSED_CHUNK_CONFIGS = ((300, 60),)


@dataclass(frozen=True)
class SegmentOffset:
    start_char: int
    end_char: int
    section_title: str


@dataclass(frozen=True)
class ArticleText:
    document_id: str
    heading: str
    url: str
    canonical: str
    segment_offsets: tuple[SegmentOffset, ...]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    section_title: str
    content: str
    source_url: str
    start_char: int
    end_char: int

    @property
    def indexed_text(self) -> str:
        return f"{self.title}\n{self.content}"


@dataclass(frozen=True)
class Occurrence:
    document_id: str
    start_char: int
    end_char: int


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def normalized_context(text: str) -> str:
    return normalized_text(text)


def _text(value: object) -> str:
    return value if isinstance(value, str) else "" if value is None else str(value)


def _literal(value: object) -> object:
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value
    return value


def _items(value: object) -> list[object]:
    parsed = _literal(value)
    if isinstance(parsed, (list, tuple)):
        return list(parsed)
    if parsed is None:
        return []
    return [parsed]


def _section_segments(sections: object) -> list[tuple[str, str]]:
    segments: list[tuple[str, str]] = []

    def visit(items: object) -> None:
        for value in _items(items):
            if not isinstance(value, Mapping):
                continue
            title = _text(value.get("title"))
            if title:
                segments.append((title, title))
            for paragraph in _items(value.get("content")):
                text = _text(paragraph)
                if text:
                    segments.append((text, title))
            visit(value.get("subsections"))

    visit(sections)
    return segments


def canonical_article(row: Mapping[str, object]) -> ArticleText:
    heading = _text(row.get("heading"))
    abstract = _items(row.get("abstract"))
    segments = [(heading, "")]
    segments.extend((_text(value), "") for value in abstract)
    segments.extend(_section_segments(row.get("sections")))

    parts: list[str] = []
    offsets: list[SegmentOffset] = []
    position = 0
    for value, section_title in segments:
        normalized = normalized_text(value)
        if not normalized:
            continue
        if parts:
            position += 1
        start = position
        parts.append(normalized)
        position += len(normalized)
        offsets.append(SegmentOffset(start, position, section_title))

    return ArticleText(
        document_id=_text(row.get("document_id")),
        heading=heading,
        url=_text(row.get("url")),
        canonical=" ".join(parts),
        segment_offsets=tuple(offsets),
    )


def section_title_at(article: ArticleText, start_char: int) -> str:
    title = ""
    for segment in article.segment_offsets:
        if segment.start_char > start_char:
            break
        title = segment.section_title
    return title


def chunk_words(canonical: str, size: int, overlap: int) -> list[tuple[int, int]]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("size must be positive and overlap must be in [0, size)")
    words = list(re.finditer(r"\S+", canonical))
    if not words:
        return []
    stride = size - overlap
    chunks: list[tuple[int, int]] = []
    for word_start in range(0, len(words), stride):
        word_end = min(word_start + size, len(words))
        chunks.append((words[word_start].start(), words[word_end - 1].end()))
        if word_end == len(words):
            break
    return chunks


def chunks_for_article(article: ArticleText, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for index, (start, end) in enumerate(
        chunk_words(article.canonical, size, overlap),
    ):
        chunks.append(
            Chunk(
                chunk_id=f"{article.document_id}:{index:04d}",
                document_id=article.document_id,
                title=article.heading,
                section_title=section_title_at(article, start),
                content=article.canonical[start:end],
                source_url=article.url,
                start_char=start,
                end_char=end,
            ),
        )
    return chunks


def load_articles(corpus_path: Path) -> tuple[list[ArticleText], dict[str, int]]:
    rows = parquet.read_table(corpus_path).to_pylist()
    articles: list[ArticleText] = []
    seen_urls: set[str] = set()
    empty_documents = 0
    duplicate_urls = 0
    for row in rows:
        article = canonical_article(row)
        if not article.canonical:
            empty_documents += 1
            continue
        if article.url in seen_urls:
            duplicate_urls += 1
            continue
        seen_urls.add(article.url)
        articles.append(article)
    return articles, {
        "source_rows": len(rows),
        "documents": len(articles),
        "empty_documents_dropped": empty_documents,
        "duplicate_urls_dropped": duplicate_urls,
    }


def assign_split(article_url: str) -> str:
    digest = hashlib.sha256(f"{SPLIT_PREFIX}{article_url}".encode()).hexdigest()
    value = int(digest[:8], 16) / 2**32
    return "dev" if value < 0.30 else "test"


def load_questions(raw_dir: Path) -> list[dict[str, str]]:
    questions: list[dict[str, str]] = []
    split_counts: dict[str, int] = {}
    for original_split, (filename, expected_count) in QA_SPLITS.items():
        rows = parquet.read_table(raw_dir / filename).to_pylist()
        if len(rows) != expected_count:
            raise ValueError(
                f"{filename}: expected {expected_count} rows, found {len(rows)}",
            )
        split_counts[original_split] = len(rows)
        for row in rows:
            questions.append(
                {
                    "question_id": _text(row.get("question_idx")),
                    "question": _text(row.get("question")),
                    "answer": _text(row.get("answer")),
                    "context": _text(row.get("context")),
                    "article_url": _text(row.get("article_url")),
                    "orig_split": original_split,
                    "split": assign_split(_text(row.get("article_url"))),
                },
            )
    if len(questions) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} QA rows, found {len(questions)}",
        )
    if len({question["question_id"] for question in questions}) != len(questions):
        raise ValueError("question_idx values are not globally unique")
    return questions


def resolve_question_documents(
    questions: list[dict[str, str]],
    articles: Sequence[ArticleText],
) -> None:
    by_url = {article.url: article for article in articles}
    missing = sorted(
        {question["article_url"] for question in questions} - set(by_url),
    )
    if missing:
        raise ValueError(f"QA article_url values absent from corpus: {len(missing)}")
    article_by_url = by_url
    for question in questions:
        article = article_by_url[question["article_url"]]
        context = normalized_context(question["context"])
        if context not in article.canonical:
            raise ValueError(
                f"Context not found in its article for question "
                f"{question['question_id']!r}",
            )
        question["document_id"] = article.document_id


def duplicate_question_stats(
    questions: Sequence[Mapping[str, str]],
) -> dict[str, object]:
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    for question in questions:
        key = normalized_text(question["question"]).lower()
        grouped[key][question["split"]] += 1

    per_split: dict[str, dict[str, int]] = {}
    for split in ("dev", "test"):
        repeated_groups = [
            count[split] for count in grouped.values() if count[split] > 1
        ]
        per_split[split] = {
            "duplicate_groups": len(repeated_groups),
            "duplicate_records": sum(count - 1 for count in repeated_groups),
        }
    cross_split = [
        count for count in grouped.values() if count["dev"] and count["test"]
    ]
    return {
        "within_split": per_split,
        "across_splits": {
            "duplicate_groups": len(cross_split),
            "duplicate_records": sum(
                min(count["dev"], count["test"]) for count in cross_split
            ),
        },
    }


def find_occurrences(
    context: str,
    articles: Sequence[ArticleText],
) -> list[Occurrence]:
    normalized = normalized_context(context)
    if not normalized:
        return []
    occurrences: list[Occurrence] = []
    for article in articles:
        start = 0
        while True:
            start = article.canonical.find(normalized, start)
            if start < 0:
                break
            occurrences.append(
                Occurrence(article.document_id, start, start + len(normalized)),
            )
            start += 1
    return occurrences


def document_deduplicated_ranking(
    ranking: Sequence[tuple[str, float]],
    chunk_documents: Mapping[str, str],
) -> list[tuple[str, float]]:
    seen: set[str] = set()
    documents: list[tuple[str, float]] = []
    for chunk_id, score in ranking:
        document_id = chunk_documents[chunk_id]
        if document_id not in seen:
            seen.add(document_id)
            documents.append((document_id, score))
    return documents


def passage_grades(
    occurrences: Sequence[Occurrence],
    chunks_by_document: Mapping[str, Sequence[Chunk]],
    context_length: int,
    source_document_id: str,
) -> dict[str, int]:
    if context_length <= 0:
        return {}
    grades: dict[str, int] = {}
    for occurrence in occurrences:
        if occurrence.document_id != source_document_id:
            continue
        for chunk in chunks_by_document.get(occurrence.document_id, ()):
            overlap = max(
                0,
                min(chunk.end_char, occurrence.end_char)
                - max(chunk.start_char, occurrence.start_char),
            )
            coverage = overlap / context_length
            grade = 2 if coverage >= 0.8 else 1 if coverage >= 0.2 else 0
            if grade:
                grades[chunk.chunk_id] = max(grades.get(chunk.chunk_id, 0), grade)
    return grades


def build_gold_labels(
    questions: Sequence[Mapping[str, str]],
    articles: Sequence[ArticleText],
    chunks_by_config: Mapping[str, Sequence[Chunk]],
    label_splits: set[str] | None = None,
) -> tuple[
    dict[str, dict[str, int]],
    dict[str, dict[str, dict[str, int]]],
    list[dict[str, object]],
    dict[str, object],
]:
    chunks_by_config_document: dict[str, dict[str, list[Chunk]]] = {}
    for config, chunks in chunks_by_config.items():
        by_document: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            by_document[chunk.document_id].append(chunk)
        chunks_by_config_document[config] = by_document

    occurrence_cache: dict[str, list[Occurrence]] = {}
    doc_qrels: dict[str, dict[str, int]] = {}
    passage_qrels = {config: {} for config in chunks_by_config}
    occurrence_rows: list[dict[str, object]] = []
    by_split: dict[str, list[tuple[int, int, int, bool]]] = defaultdict(list)
    for question in questions:
        query_id = question["question_id"]
        context = normalized_context(question["context"])
        if context not in occurrence_cache:
            occurrence_cache[context] = find_occurrences(context, articles)
        occurrences = occurrence_cache[context]
        source_document = question["document_id"]
        docs = sorted({item.document_id for item in occurrences})
        source_occurrences = [
            item for item in occurrences if item.document_id == source_document
        ]
        if context and not source_occurrences:
            raise ValueError(
                f"Source document missing context occurrence for {query_id!r}",
            )
        cross_doc_context = len(docs) > 1
        selected_for_qrels = (
            label_splits is None or question["split"] in label_splits
        )
        if selected_for_qrels:
            doc_qrels[query_id] = {source_document: 1}
            for config, chunks_by_document in chunks_by_config_document.items():
                passage_qrels[config][query_id] = passage_grades(
                    source_occurrences,
                    chunks_by_document,
                    len(context),
                    source_document,
                )
        serialized_occurrences = [
            {
                "document_id": item.document_id,
                "start_char": item.start_char,
                "end_char": item.end_char,
            }
            for item in occurrences
        ]
        occurrence_rows.append(
            {
                "question_id": query_id,
                "context": context,
                "occurrences": serialized_occurrences,
                "n_occurrences": len(occurrences),
                "n_docs": len(docs),
                "cross_doc_context": cross_doc_context,
            },
        )
        by_split[question["split"]].append(
            (
                len(occurrences),
                len(docs),
                len(source_occurrences),
                cross_doc_context,
            ),
        )

    all_counts = [len(row["occurrences"]) for row in occurrence_rows]
    stats: dict[str, object] = {
        "questions": len(questions),
        "total_occurrences": sum(all_counts),
        "questions_without_occurrence": sum(count == 0 for count in all_counts),
        "cross_doc_context_questions": sum(
            bool(row["cross_doc_context"]) for row in occurrence_rows
        ),
        "empty_context_questions": sum(
            not normalized_context(question["context"]) for question in questions
        ),
        "by_split": {},
    }
    split_stats: dict[str, object] = {}
    for split in ("dev", "test"):
        counts = by_split[split]
        split_stats[split] = {
            "questions": len(counts),
            "total_occurrences": sum(item[0] for item in counts),
            "mean_occurrences": (
                sum(item[0] for item in counts) / len(counts) if counts else 0.0
            ),
            "mean_documents": (
                sum(item[1] for item in counts) / len(counts) if counts else 0.0
            ),
            "source_document_occurrences": sum(item[2] for item in counts),
            "cross_doc_context_questions": sum(item[3] for item in counts),
            "questions_without_occurrence": sum(item[0] == 0 for item in counts),
            "empty_context_questions": sum(
                not normalized_context(question["context"])
                for question in questions
                if question["split"] == split
            ),
        }
    stats["by_split"] = split_stats
    return doc_qrels, passage_qrels, occurrence_rows, stats


def questions_with_cross_doc_flags(
    questions: Sequence[Mapping[str, str]],
    occurrence_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    cross_doc_by_query = {
        str(row["question_id"]): bool(row["cross_doc_context"])
        for row in occurrence_rows
    }
    return [
        {
            **question,
            "cross_doc_context": cross_doc_by_query[question["question_id"]],
        }
        for question in questions
    ]


def dataset_split_stats(
    questions: Sequence[Mapping[str, str]],
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for split in ("dev", "test"):
        rows = [question for question in questions if question["split"] == split]
        result[split] = {
            "questions": len(rows),
            "articles": len({question["article_url"] for question in rows}),
        }
    return result


def chunk_word_stats(chunks: Sequence[Chunk]) -> dict[str, float | int]:
    lengths = [len(re.findall(r"\S+", chunk.content)) for chunk in chunks]
    if not lengths:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0, "max": 0}
    ordered = sorted(lengths)
    middle = len(ordered) // 2
    median = (
        float(ordered[middle])
        if len(ordered) % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    return {
        "count": len(lengths),
        "mean": sum(lengths) / len(lengths),
        "median": median,
        "min": min(lengths),
        "max": max(lengths),
    }


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_questions_jsonl(path: Path) -> list[dict[str, str]]:
    return [{key: str(value) for key, value in row.items()} for row in read_jsonl(path)]


def load_chunks(path: Path) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=str(row["chunk_id"]),
            document_id=str(row["document_id"]),
            title=str(row["title"]),
            section_title=str(row["section_title"]),
            content=str(row["content"]),
            source_url=str(row["source_url"]),
            start_char=int(row["start_char"]),
            end_char=int(row["end_char"]),
        )
        for row in read_jsonl(path)
    ]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qrels.setdefault(row["query_id"], {})[row["doc_id"]] = int(row["grade"])
    return qrels


def write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_qrels(path: Path, qrels: Mapping[str, Mapping[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("query_id", "doc_id", "grade"))
        for query_id in sorted(qrels):
            for document_id, grade in sorted(qrels[query_id].items()):
                writer.writerow((query_id, document_id, grade))


def article_to_dict(article: ArticleText) -> dict[str, object]:
    value = asdict(article)
    value["segment_offsets"] = [
        asdict(segment) for segment in article.segment_offsets
    ]
    return value


def chunk_to_dict(chunk: Chunk) -> dict[str, object]:
    return asdict(chunk)
