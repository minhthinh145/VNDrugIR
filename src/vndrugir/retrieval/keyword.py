"""Field-aware Keyword baseline for Vietnamese drug records."""

from dataclasses import dataclass

from vndrugir.normalize import normalize_text, strip_accents, tokenize
from vndrugir.schema import Drug


FILLER_TOKENS = {
    "cho", "co", "cua", "dang", "ho", "hoat", "chat", "luong", "ham",
    "so", "dang", "ky", "tim", "tra", "cuu", "thuoc", "toi", "xem",
}


def _plain(text: str) -> str:
    return strip_accents(normalize_text(text))


def _terms(text: str) -> list[str]:
    return [token for token in tokenize(_plain(text)) if token not in FILLER_TOKENS]


@dataclass(frozen=True)
class _IndexedDrug:
    drug_id: str
    brand: str
    registration_no: str
    fields: tuple[tuple[float, tuple[str, ...]], ...]


class KeywordSearch:
    """Exact identifier/brand matches plus weighted OR field matching."""

    def __init__(self, drugs: list[Drug]):
        self.docs = [self._index(drug) for drug in drugs]

    @staticmethod
    def _index(drug: Drug) -> _IndexedDrug:
        weighted = (
            (4.0, drug.brand),
            (3.0, " ".join(drug.ingredients)),
            (3.0, drug.strength),
            (2.0, drug.dosage_form),
            (5.0, drug.registration_no),
            (1.0, drug.manufacturer),
            (0.5, drug.country),
        )
        return _IndexedDrug(
            drug_id=drug.drug_id,
            brand=_plain(drug.brand),
            registration_no=_plain(drug.registration_no),
            fields=tuple((weight, tuple(_terms(value))) for weight, value in weighted),
        )

    @staticmethod
    def _token_score(query_term: str, field_terms: tuple[str, ...]) -> float:
        if query_term in field_terms:
            return 1.0
        if len(query_term) >= 3 and any(term.startswith(query_term) for term in field_terms):
            return 0.7
        return 0.0

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        plain_query = _plain(query)
        query_terms = _terms(query)
        if not query_terms or top_k <= 0:
            return []
        scored: list[tuple[str, float]] = []
        for doc in self.docs:
            score = 0.0
            if plain_query == doc.registration_no:
                score += 100.0
            if plain_query == doc.brand:
                score += 80.0
            elif len(doc.brand) >= 4 and doc.brand in plain_query:
                score += 20.0
            for weight, field_terms in doc.fields:
                score += weight * sum(
                    self._token_score(term, field_terms) for term in query_terms
                )
            if score > 0:
                scored.append((doc.drug_id, score / len(query_terms)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
