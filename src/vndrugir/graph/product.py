"""A lightweight product knowledge graph built only from DAV fields."""

from collections import defaultdict
from dataclasses import dataclass

from vndrugir.normalize import (
    extract_dosage_form,
    extract_strength_expressions,
    normalize_text,
    strip_accents,
)
from vndrugir.schema import Drug


@dataclass(frozen=True)
class Edge:
    source: str
    relation: str
    target: str


def _value_id(kind: str, value: str) -> str:
    return f"{kind}:{strip_accents(normalize_text(value))}"


class ProductGraph:
    """Record-to-attribute graph without inferred clinical relations."""

    def __init__(self, drugs: list[Drug]):
        self.drugs = {drug.drug_id: drug for drug in drugs}
        self.edges: list[Edge] = []
        self.labels: dict[str, str] = {drug.drug_id: drug.brand for drug in drugs}
        self._records_by_value: dict[str, set[str]] = defaultdict(set)
        self._build(drugs)

    def _add(self, drug_id: str, relation: str, kind: str, value: str) -> None:
        normalized = normalize_text(value)
        if not normalized or normalized in {"-", "--", "."}:
            return
        target = _value_id(kind, normalized)
        self.labels.setdefault(target, normalized)
        self.edges.append(Edge(drug_id, relation, target))
        self._records_by_value[target].add(drug_id)

    def _build(self, drugs: list[Drug]) -> None:
        for drug in drugs:
            for ingredient in drug.ingredients:
                self._add(drug.drug_id, "HAS_INGREDIENT", "ingredient", ingredient)
            expressions = extract_strength_expressions(drug.strength)
            for expression in expressions or ([drug.strength] if drug.strength else []):
                self._add(drug.drug_id, "HAS_STRENGTH", "strength", expression)
            dosage_form = extract_dosage_form(drug.dosage_form) or drug.dosage_form
            self._add(drug.drug_id, "HAS_DOSAGE_FORM", "dosage_form", dosage_form)
            self._add(drug.drug_id, "MADE_BY", "manufacturer", drug.manufacturer)
            self._add(drug.drug_id, "MADE_IN", "country", drug.country)

    def records_with(self, kind: str, value: str) -> set[str]:
        return set(self._records_by_value.get(_value_id(kind, value), set()))

    def matching_records(self, constraints: dict[str, str]) -> set[str]:
        matches: list[set[str]] = []
        for kind, value in constraints.items():
            if value:
                matches.append(self.records_with(kind, value))
        return set.intersection(*matches) if matches else set(self.drugs)

    def related_records(self, drug_id: str) -> set[str]:
        values = {edge.target for edge in self.edges if edge.source == drug_id}
        related: set[str] = set()
        for value in values:
            related.update(self._records_by_value[value])
        related.discard(drug_id)
        return related
