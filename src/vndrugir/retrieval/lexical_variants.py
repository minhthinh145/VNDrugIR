"""Accent-folded BM25 with deterministic query spelling correction."""

from collections import Counter, defaultdict
from itertools import combinations

from vndrugir.normalize import strip_accents, tokenize
from vndrugir.retrieval.bm25 import BM25
from vndrugir.retrieval.fusion import Ranking


def folded_tokens(text: str) -> list[str]:
    return [strip_accents(token) for token in tokenize(text)]


def _deletion_variants(token: str, depth: int) -> set[str]:
    variants = {token}
    for count in range(1, min(depth, len(token)) + 1):
        for removed in combinations(range(len(token)), count):
            removed_positions = set(removed)
            variants.add(
                "".join(char for index, char in enumerate(token) if index not in removed_positions)
            )
    return variants


def _swapped_variants(token: str) -> set[str]:
    variants = set()
    for index in range(len(token) - 1):
        if token[index] != token[index + 1]:
            variants.add(
                token[:index] + token[index + 1] + token[index] + token[index + 2:]
            )
    return variants


def _distance_at_most(left: str, right: str, limit: int) -> int | None:
    if abs(len(left) - len(right)) > limit:
        return None
    columns = len(right) + 1
    previous_previous: list[int] | None = None
    previous = [index if index <= limit else limit + 1 for index in range(columns)]
    for row_index, left_char in enumerate(left, start=1):
        current = [limit + 1] * columns
        current[0] = row_index if row_index <= limit else limit + 1
        start = max(1, row_index - limit)
        end = min(len(right), row_index + limit)
        for column_index in range(start, end + 1):
            substitution_cost = 0 if left_char == right[column_index - 1] else 1
            distance = min(
                current[column_index - 1] + 1,
                previous[column_index] + 1,
                previous[column_index - 1] + substitution_cost,
            )
            if (
                row_index > 1
                and column_index > 1
                and left_char == right[column_index - 2]
                and left[row_index - 2] == right[column_index - 1]
                and previous_previous is not None
            ):
                distance = min(distance, previous_previous[column_index - 2] + 1)
            current[column_index] = distance
        previous_previous, previous = previous, current
    result = previous[-1]
    return result if result <= limit else None


class FoldedSpellBM25:
    def __init__(
        self,
        corpus: dict[str, str],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        folded_corpus = {
            doc_id: " ".join(folded_tokens(text))
            for doc_id, text in corpus.items()
        }
        self.bm25 = BM25(folded_corpus, k1=k1, b=b)
        document_frequency: Counter[str] = Counter()
        for text in folded_corpus.values():
            document_frequency.update(set(text.split()))
        self.document_frequency = document_frequency
        self.vocabulary = set(document_frequency)
        self._corrections: dict[str, str] = {}
        deletion_index: dict[str, set[str]] = defaultdict(set)
        for token in sorted(self.vocabulary):
            if token.isalpha():
                for variant in _deletion_variants(token, 2):
                    deletion_index[variant].add(token)
        self._deletion_index = deletion_index

    def correct_token(self, token: str) -> str:
        folded = strip_accents(token.lower())
        if not folded.isalpha() or len(folded) < 4 or folded in self.vocabulary:
            return folded
        if folded in self._corrections:
            return self._corrections[folded]

        limit = 2 if len(folded) >= 8 else 1
        signatures = _deletion_variants(folded, limit)
        swapped = _swapped_variants(folded)
        signatures.update(swapped)
        if limit == 2:
            for variant in swapped:
                signatures.update(_deletion_variants(variant, 1))
        candidates = {
            candidate
            for signature in signatures
            for candidate in self._deletion_index.get(signature, ())
            if abs(len(candidate) - len(folded)) <= limit
        }
        matches = [
            candidate
            for candidate in candidates
            if _distance_at_most(folded, candidate, limit) is not None
        ]
        corrected = min(
            matches,
            key=lambda candidate: (-self.document_frequency[candidate], candidate),
        ) if matches else folded
        self._corrections[folded] = corrected
        return corrected

    def corrected_tokens(self, query: str) -> list[str]:
        return [self.correct_token(token) for token in folded_tokens(query)]

    def search(self, query: str, top_k: int = 10) -> Ranking:
        return self.bm25.search(" ".join(self.corrected_tokens(query)), top_k=top_k)
