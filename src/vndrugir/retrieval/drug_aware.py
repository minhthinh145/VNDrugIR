"""Missingness-aware reranking and hard-filter control for drug attributes."""

from dataclasses import dataclass
from collections.abc import Iterable

from vndrugir.normalize import (
    extract_dosage_form,
    extract_strength_expressions,
    normalize_text,
    strip_accents,
)
from vndrugir.retrieval.fusion import Ranking
from vndrugir.schema import Drug


def _plain(value: str) -> str:
    return strip_accents(normalize_text(value))


@dataclass(frozen=True)
class QueryAttributes:
    brands: frozenset[str] = frozenset()
    ingredients: frozenset[str] = frozenset()
    strengths: frozenset[str] = frozenset()
    dosage_forms: frozenset[str] = frozenset()
    registration_numbers: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _DocumentAttributes:
    brands: frozenset[str]
    ingredients: frozenset[str]
    strengths: frozenset[str]
    dosage_forms: frozenset[str]
    registration_numbers: frozenset[str]


class DrugAttributeIndex:
    def __init__(self, drugs: list[Drug]):
        self.drugs = {drug.drug_id: drug for drug in drugs}
        self.documents = {drug.drug_id: self._document_attributes(drug) for drug in drugs}
        self.brands = self._lexicon(drug.brand for drug in drugs)
        self.ingredients = self._lexicon(
            ingredient for drug in drugs for ingredient in drug.ingredients
        )
        self.registration_numbers = self._lexicon(
            drug.registration_no for drug in drugs
        )

    @staticmethod
    def _lexicon(values: Iterable[str]) -> tuple[str, ...]:
        normalized = {_plain(value) for value in values if isinstance(value, str) and value}
        return tuple(sorted(normalized, key=lambda item: (-len(item), item)))

    @staticmethod
    def _document_attributes(drug: Drug) -> _DocumentAttributes:
        strengths = extract_strength_expressions(drug.strength)
        dosage_form = extract_dosage_form(drug.dosage_form)
        return _DocumentAttributes(
            brands=frozenset([_plain(drug.brand)]) if drug.brand else frozenset(),
            ingredients=frozenset(_plain(value) for value in drug.ingredients if value),
            strengths=frozenset(_plain(value) for value in strengths),
            dosage_forms=frozenset([_plain(dosage_form)]) if dosage_form else frozenset(),
            registration_numbers=(
                frozenset([_plain(drug.registration_no)])
                if drug.registration_no else frozenset()
            ),
        )

    @staticmethod
    def _contains_phrase(query: str, phrase: str) -> bool:
        start = query.find(phrase)
        while start >= 0:
            end = start + len(phrase)
            if (
                (start == 0 or not query[start - 1].isalnum())
                and (end == len(query) or not query[end].isalnum())
            ):
                return True
            start = query.find(phrase, start + 1)
        return False

    @staticmethod
    def _phrases_in_query(query: str, lexicon: tuple[str, ...]) -> frozenset[str]:
        matches = [
            value for value in lexicon
            if DrugAttributeIndex._contains_phrase(query, value)
        ]
        return frozenset(
            value for value in matches
            if not any(
                value != other and DrugAttributeIndex._contains_phrase(other, value)
                for other in matches
            )
        )

    def parse(self, query: str) -> QueryAttributes:
        plain_query = _plain(query)
        dosage_form = extract_dosage_form(query)
        return QueryAttributes(
            brands=self._phrases_in_query(plain_query, self.brands),
            ingredients=self._phrases_in_query(plain_query, self.ingredients),
            strengths=frozenset(
                _plain(value) for value in extract_strength_expressions(query)
            ),
            dosage_forms=(
                frozenset([_plain(dosage_form)]) if dosage_form else frozenset()
            ),
            registration_numbers=self._phrases_in_query(
                plain_query, self.registration_numbers,
            ),
        )

    @staticmethod
    def _state(query_values: frozenset[str], document_values: frozenset[str]) -> int:
        if not query_values:
            return 0
        if not document_values:
            return 0
        return 1 if query_values <= document_values else -1

    def states(self, doc_id: str, query: QueryAttributes) -> dict[str, int]:
        document = self.documents[doc_id]
        return {
            "brand": self._state(query.brands, document.brands),
            "ingredient": self._state(query.ingredients, document.ingredients),
            "strength": self._state(query.strengths, document.strengths),
            "dosage_form": self._state(query.dosage_forms, document.dosage_forms),
            "registration_no": self._state(
                query.registration_numbers, document.registration_numbers,
            ),
        }

    def hard_filter(self, ranking: Ranking, query: str) -> Ranking:
        attributes = self.parse(query)
        return [
            item for item in ranking
            if all(state >= 0 for state in self.states(item[0], attributes).values())
            and all(
                not query_values or document_values
                for query_values, document_values in (
                    (attributes.brands, self.documents[item[0]].brands),
                    (attributes.ingredients, self.documents[item[0]].ingredients),
                    (attributes.strengths, self.documents[item[0]].strengths),
                    (attributes.dosage_forms, self.documents[item[0]].dosage_forms),
                    (
                        attributes.registration_numbers,
                        self.documents[item[0]].registration_numbers,
                    ),
                )
            )
        ]


class DrugAwareReranker:
    def __init__(
        self,
        index: DrugAttributeIndex,
        match_weight: float = 0.01,
        conflict_weight: float = 0.02,
    ):
        self.index = index
        self.match_weight = match_weight
        self.conflict_weight = conflict_weight

    def rerank(self, query: str, ranking: Ranking, top_k: int = 10) -> Ranking:
        attributes = self.index.parse(query)
        reranked = []
        for doc_id, score in ranking:
            states = self.index.states(doc_id, attributes)
            matches = sum(state == 1 for state in states.values())
            conflicts = sum(state == -1 for state in states.values())
            reranked.append((
                doc_id,
                score + self.match_weight * matches - self.conflict_weight * conflicts,
            ))
        reranked.sort(key=lambda item: (-item[1], item[0]))
        return reranked[:top_k]
