from vndrugir.graph.product import ProductGraph
from vndrugir.schema import Drug


def test_product_graph_matches_multiple_attributes_without_inference():
    drugs = [
        Drug(
            drug_id="d1", brand="A", ingredients=["Paracetamol"],
            strength="500mg", dosage_form="Viên nén", manufacturer="M1",
        ),
        Drug(
            drug_id="d2", brand="B", ingredients=["Paracetamol"],
            strength="250mg/5ml", dosage_form="Hỗn dịch", manufacturer="M2",
        ),
    ]
    graph = ProductGraph(drugs)
    assert graph.matching_records({
        "ingredient": "Paracetamol", "strength": "500 mg",
    }) == {"d1"}
    assert graph.related_records("d1") == {"d2"}
    assert all(edge.relation != "HAS_ROUTE" for edge in graph.edges)


def test_product_graph_keeps_unknown_attributes_absent():
    graph = ProductGraph([Drug(drug_id="d1", brand="A")])
    assert graph.edges == []
