from vndrugir.retrieval.drug_aware import DrugAttributeIndex, DrugAwareReranker
from vndrugir.schema import Drug


DRUGS = [
    Drug(
        drug_id="d1", brand="A", ingredients=["Amlodipin"],
        strength="5mg", dosage_form="Viên nén",
    ),
    Drug(
        drug_id="d2", brand="B", ingredients=["Amlodipin"],
        strength="10mg", dosage_form="Viên nang",
    ),
    Drug(
        drug_id="d3", brand="C", ingredients=["Amlodipin"],
        dosage_form="Viên nén",
    ),
]


def test_drug_aware_soft_score_penalizes_conflict_not_unknown():
    index = DrugAttributeIndex(DRUGS)
    ranking = [("d2", 0.03), ("d3", 0.03), ("d1", 0.03)]
    reranked = DrugAwareReranker(index).rerank("amlodipin 5mg viên nén", ranking, 3)
    assert [doc_id for doc_id, _ in reranked] == ["d1", "d3", "d2"]


def test_attribute_filter_requires_known_matching_values():
    index = DrugAttributeIndex(DRUGS)
    ranking = [("d1", 3.0), ("d2", 2.0), ("d3", 1.0)]
    assert index.hard_filter(ranking, "amlodipin 5mg") == [("d1", 3.0)]


def test_query_attributes_survive_punctuation_and_keep_multiple_ingredients():
    index = DrugAttributeIndex([
        Drug(drug_id="combo", ingredients=["Amoxicillin", "Acid clavulanic"]),
        Drug(drug_id="single", ingredients=["Amoxicillin"]),
    ])
    attributes = index.parse("Amoxicillin, Acid clavulanic")
    assert attributes.ingredients == frozenset(["amoxicillin", "acid clavulanic"])
    assert index.states("combo", attributes)["ingredient"] == 1
    assert index.states("single", attributes)["ingredient"] == -1


def test_longer_ingredient_suppresses_nested_ingredient_only():
    index = DrugAttributeIndex([
        Drug(drug_id="salt", ingredients=["Amlodipin besilat"]),
        Drug(drug_id="base", ingredients=["Amlodipin"]),
    ])
    assert index.parse("Amlodipin besilat 5mg").ingredients == frozenset([
        "amlodipin besilat",
    ])
