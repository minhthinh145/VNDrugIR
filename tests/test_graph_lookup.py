from vndrugir.graph.lookup import ProductGraphLookup
from vndrugir.graph.product import ProductGraph
from vndrugir.retrieval.bm25 import BM25
from vndrugir.retrieval.drug_aware import DrugAttributeIndex
from vndrugir.schema import Drug


def _lookup():
    drugs = [
        Drug(
            drug_id="d-a",
            brand="Paracetamol Exact",
            ingredients=["Paracetamol"],
            strength="500 mg",
            dosage_form="Viên nén",
        ),
        Drug(
            drug_id="d-b",
            brand="Paracetamol Missing Strength",
            ingredients=["Paracetamol"],
            dosage_form="Viên nén",
        ),
        Drug(
            drug_id="d-c",
            brand="Paracetamol Exact 2",
            ingredients=["Paracetamol"],
            strength="500mg",
            dosage_form="Viên nén",
        ),
        Drug(
            drug_id="d-d",
            brand="Paracetamol Capsule",
            ingredients=["Paracetamol"],
            strength="500 mg",
            dosage_form="Viên nang",
        ),
    ]
    graph = ProductGraph(drugs)
    attributes = DrugAttributeIndex(drugs)
    bm25 = BM25({
        "d-c": "Paracetamol 500 mg viên nén",
        "d-b": "Paracetamol 500 mg viên nén",
        "d-a": "Paracetamol 500 mg viên nén thêm dữ liệu",
        "d-d": "Paracetamol 500 mg viên nang",
    })
    return graph, attributes, bm25


def test_lookup_intersects_every_parsed_attribute():
    graph, attributes, bm25 = _lookup()
    lookup = ProductGraphLookup(graph, attributes, bm25)
    query = "Paracetamol 500mg vien nen"
    parsed = attributes.parse(query)

    assert parsed.ingredients == {"paracetamol"}
    assert parsed.strengths == {"500 mg"}
    assert parsed.dosage_forms == {"vien nen"}
    assert graph.records_with("ingredient", "paracetamol") == {
        "d-a", "d-b", "d-c", "d-d",
    }
    assert graph.records_with("strength", "500 mg") == {"d-a", "d-c", "d-d"}
    assert graph.records_with("dosage_form", "vien nen") == {
        "d-a", "d-b", "d-c",
    }
    assert [doc_id for doc_id, _ in lookup.search(query)] == ["d-c", "d-a"]


def test_lookup_excludes_records_missing_a_parsed_strength():
    graph, attributes, bm25 = _lookup()
    lookup = ProductGraphLookup(graph, attributes, bm25)

    assert "d-b" not in {doc_id for doc_id, _ in lookup.search(
        "Paracetamol 500mg vien nen",
    )}


def test_lookup_matches_accented_attributes_from_unaccented_query():
    graph, attributes, bm25 = _lookup()
    lookup = ProductGraphLookup(graph, attributes, bm25)

    assert [doc_id for doc_id, _ in lookup.search(
        "Paracetamol 500mg vien nen",
    )] == ["d-c", "d-a"]


def test_lookup_without_graph_constraints_returns_empty():
    graph, attributes, bm25 = _lookup()

    assert ProductGraphLookup(graph, attributes, bm25).search("hồ sơ thuốc") == []


def test_lookup_orders_ties_by_doc_id_and_supports_top_k():
    drugs = [
        Drug(
            drug_id=doc_id,
            ingredients=["Paracetamol"],
            strength="500 mg",
            dosage_form="Viên nén",
        )
        for doc_id in ("d-c", "d-b", "d-a")
    ]
    graph = ProductGraph(drugs)
    attributes = DrugAttributeIndex(drugs)
    bm25 = BM25({
        "d-c": "Paracetamol 500 mg viên nén",
        "d-b": "Paracetamol 500 mg viên nén",
        "d-a": "Paracetamol 500 mg viên nén",
    })
    lookup = ProductGraphLookup(graph, attributes, bm25)

    assert [doc_id for doc_id, _ in lookup.search("Paracetamol 500mg vien nen")] == [
        "d-a", "d-b", "d-c",
    ]
    assert [doc_id for doc_id, _ in lookup.search(
        "Paracetamol 500mg vien nen",
        top_k=2,
    )] == ["d-a", "d-b"]
    ranked = lookup.search("Paracetamol 500mg vien nen")
    assert bm25.score(
        "Paracetamol 500mg vien nen",
        bm25.doc_ids.index("d-c"),
    ) == ranked[0][1]


def test_lookup_keeps_zero_score_matches_ordered_by_doc_id():
    drugs = [
        Drug(
            drug_id=doc_id,
            ingredients=["Paracetamol"],
            strength="500 mg",
            dosage_form="Viên nén",
        )
        for doc_id in ("d-b", "d-hit", "d-a")
    ]
    graph = ProductGraph(drugs)
    attributes = DrugAttributeIndex(drugs)
    bm25 = BM25({
        "d-b": "unrelated",
        "d-hit": "Paracetamol 500 mg vien nen",
        "d-a": "unrelated",
    })

    ranking = ProductGraphLookup(graph, attributes, bm25).search(
        "Paracetamol 500mg vien nen",
    )

    assert [doc_id for doc_id, _ in ranking] == ["d-hit", "d-a", "d-b"]
    assert ranking[1][1] == ranking[2][1] == 0.0
