from vndrugir.vimedaqa.data import (
    ArticleText,
    Chunk,
    Occurrence,
    assign_split,
    canonical_article,
    chunk_to_dict,
    chunk_words,
    build_gold_labels,
    document_deduplicated_ranking,
    find_occurrences,
    load_chunks,
    load_qrels,
    load_questions_jsonl,
    passage_grades,
    questions_with_cross_doc_flags,
    section_title_at,
    write_jsonl,
)


def test_public_artifact_loaders(tmp_path):
    chunk = Chunk("chunk-1", "doc-1", "Title", "", "Text", "https://example.test", 0, 4)
    chunks = tmp_path / "chunks.jsonl"
    write_jsonl(chunks, [chunk_to_dict(chunk)])
    assert load_chunks(chunks) == [chunk]

    questions = tmp_path / "questions.jsonl"
    write_jsonl(questions, [{"question_id": "q1", "question": "Example?"}])
    assert load_questions_jsonl(questions) == [{"question_id": "q1", "question": "Example?"}]

    qrels = tmp_path / "qrels.tsv"
    qrels.write_text("query_id\tdoc_id\tgrade\nq1\tchunk-1\t2\n", encoding="utf-8")
    assert load_qrels(qrels) == {"q1": {"chunk-1": 2}}


def test_canonical_text_and_nested_section_offsets():
    article = canonical_article(
        {
            "document_id": "doc-1",
            "heading": "  Drug   label ",
            "url": "https://example.test/drug",
            "abstract": "['Abstract   item one']",
            "sections": (
                "[{'title': 'Section A', 'content': 'Paragraph A', "
                "'subsections': [{'title': 'Nested section', "
                "'content': ['nested  paragraph'], 'subsections': []}]}]"
            ),
        },
    )

    assert article.canonical == (
        "Drug label Abstract item one Section A Paragraph A "
        "Nested section nested paragraph"
    )
    assert section_title_at(article, article.canonical.index("Drug label")) == ""
    assert (
        section_title_at(article, article.canonical.index("Section A"))
        == "Section A"
    )
    assert (
        section_title_at(article, article.canonical.index("Paragraph A"))
        == "Section A"
    )
    assert (
        section_title_at(article, article.canonical.index("Nested section"))
        == "Nested section"
    )
    assert (
        section_title_at(article, article.canonical.index("nested paragraph"))
        == "Nested section"
    )


def test_chunk_word_windows_overlap_and_short_tail():
    text = "one two three four five six seven eight nine"
    offsets = chunk_words(text, size=4, overlap=2)

    assert [text[start:end] for start, end in offsets] == [
        "one two three four",
        "three four five six",
        "five six seven eight",
        "seven eight nine",
    ]
    assert all(start < end for start, end in offsets)
    assert chunk_words("   ", size=4, overlap=2) == []


def test_gold_labels_use_source_document_only_and_maximize_source_occurrences():
    articles = [
        ArticleText(
            "d1",
            "Drug 1",
            "u1",
            "abcdefghij          abcdefghij",
            (),
        ),
        ArticleText("d2", "Drug 2", "u2", "yy abcdefghij", ()),
    ]
    occurrences = find_occurrences("abcdefghij", articles)
    assert len(occurrences) == 3
    assert {occurrence.document_id for occurrence in occurrences} == {"d1", "d2"}

    chunks = {
        "d1": [
            Chunk("c80", "d1", "", "", "abcdefgh", "u1", 0, 8),
            Chunk("c20", "d1", "", "", "ij", "u1", 8, 10),
            Chunk(
                "cmulti",
                "d1",
                "",
                "",
                "ij          abcdefgh",
                "u1",
                8,
                28,
            ),
        ],
        "d2": [
            Chunk("d2-c20", "d2", "", "", "ab", "u2", 3, 5),
        ],
    }
    grade_occurrences = [
        Occurrence("d1", 20, 30),
        Occurrence("d1", 0, 10),
        Occurrence("d2", 0, 10),
    ]
    grades = passage_grades(
        grade_occurrences,
        chunks,
        context_length=10,
        source_document_id="d1",
    )

    assert grades == {
        "c80": 2,
        "c20": 1,
        "cmulti": 2,
    }

    doc_qrels, passage_qrels, rows, _ = build_gold_labels(
        [
            {
                "question_id": "q1",
                "context": "abcdefghij",
                "document_id": "d1",
                "split": "dev",
            },
        ],
        articles,
        {
            "100-20": [
                chunk
                for document_chunks in chunks.values()
                for chunk in document_chunks
            ],
        },
    )

    assert doc_qrels == {"q1": {"d1": 1}}
    assert passage_qrels["100-20"]["q1"] == {
        "c80": 2,
        "c20": 1,
        "cmulti": 2,
    }
    assert rows[0]["n_occurrences"] == 3
    assert rows[0]["n_docs"] == 2
    assert rows[0]["cross_doc_context"] is True
    assert questions_with_cross_doc_flags(
        [{"question_id": "q1", "context": "abcdefghij"}],
        rows,
    ) == [
        {
            "question_id": "q1",
            "context": "abcdefghij",
            "cross_doc_context": True,
        },
    ]


def test_document_ranking_deduplicates_in_first_occurrence_order():
    ranked = [
        ("a:0000", 4.0),
        ("a:0001", 3.0),
        ("b:0000", 2.0),
        ("c:0000", 1.0),
    ]
    document_of = {
        "a:0000": "a",
        "a:0001": "a",
        "b:0000": "b",
        "c:0000": "c",
    }

    assert document_deduplicated_ranking(ranked, document_of) == [
        ("a", 4.0),
        ("b", 2.0),
        ("c", 1.0),
    ]


def test_article_split_is_deterministic_and_never_crosses():
    urls = [
        "https://example.test/a",
        "https://example.test/b",
        "https://example.test/a",
    ]
    assignments = {url: assign_split(url) for url in urls}

    assert assignments["https://example.test/a"] == assign_split(
        "https://example.test/a",
    )
    assert len(
        {
            assignments[url]
            for url in urls
            if url == "https://example.test/a"
        },
    ) == 1


def test_empty_context_is_counted_without_fabricating_occurrences():
    article = ArticleText("d1", "Drug 1", "u1", "Some article text", ())
    question = {
        "question_id": "q1",
        "context": "",
        "document_id": "d1",
        "split": "dev",
    }

    doc_qrels, passage_qrels, rows, stats = build_gold_labels(
        [question],
        [article],
        {
            "100-20": [
                Chunk("d1:0000", "d1", "Drug 1", "", "Some article text", "u1", 0, 17),
            ],
        },
    )

    assert find_occurrences("", [article]) == []
    assert doc_qrels == {"q1": {"d1": 1}}
    assert passage_qrels == {"100-20": {"q1": {}}}
    assert rows[0]["n_occurrences"] == 0
    assert rows[0]["n_docs"] == 0
    assert rows[0]["cross_doc_context"] is False
    assert stats["empty_context_questions"] == 1
