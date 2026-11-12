"""Strict product-graph lookup ranked by BM25 within the matched records."""

from vndrugir.graph.product import ProductGraph
from vndrugir.retrieval.bm25 import BM25
from vndrugir.retrieval.drug_aware import DrugAttributeIndex
from vndrugir.retrieval.fusion import Ranking


class ProductGraphLookup:
    def __init__(
        self,
        graph: ProductGraph,
        attributes: DrugAttributeIndex,
        bm25: BM25,
    ):
        self.graph = graph
        self.attributes = attributes
        self.bm25 = bm25

    def search(self, query: str, top_k: int = 20) -> Ranking:
        if top_k <= 0:
            return []
        parsed = self.attributes.parse(query)
        required_values = [
            ("ingredient", value) for value in sorted(parsed.ingredients)
        ] + [
            ("strength", value) for value in sorted(parsed.strengths)
        ] + [
            ("dosage_form", value) for value in sorted(parsed.dosage_forms)
        ]
        if not required_values:
            return []

        matches: set[str] | None = None
        for kind, value in required_values:
            records = self.graph.records_with(kind, value)
            matches = records if matches is None else matches & records
            if not matches:
                return []
        return self.bm25.score(query, matches or set())[:top_k]
