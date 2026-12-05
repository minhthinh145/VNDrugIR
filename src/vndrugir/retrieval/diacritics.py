"""Vietnamese diacritic restoration for folded retrieval queries."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

_SYLLABLE_RE = re.compile(r"\w+", re.UNICODE)
_CANDIDATE_LIMIT = 8
_BACKOFF = 0.4


def fold_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text).casefold()
    without_marks = "".join(
        char for char in decomposed
        if not unicodedata.category(char).startswith("M")
    )
    return without_marks.replace("đ", "d")


def is_unaccented(query: str) -> bool:
    return unicodedata.normalize("NFC", query).casefold() == fold_diacritics(query)


@dataclass(frozen=True)
class DiacriticRestorer:
    order: int
    candidates_by_fold: dict[str, tuple[str, ...]]
    unigram_counts: Counter[str]
    ngram_counts: dict[int, Counter[tuple[str, ...]]]
    context_counts: dict[int, Counter[tuple[str, ...]]]
    total_tokens: int
    vocabulary_size: int

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        order: int,
    ) -> DiacriticRestorer:
        if order not in (1, 2, 3):
            raise ValueError("order must be 1, 2, or 3")

        unigram_counts: Counter[str] = Counter()
        ngram_counts: dict[int, Counter[tuple[str, ...]]] = {
            n: Counter() for n in range(2, order + 1)
        }
        candidates: dict[str, Counter[str]] = defaultdict(Counter)
        total_tokens = 0

        for text in texts:
            normalized = unicodedata.normalize("NFC", text).casefold()
            tokens = _SYLLABLE_RE.findall(normalized)
            unigram_counts.update(tokens)
            total_tokens += len(tokens)
            for token in tokens:
                candidates[fold_diacritics(token)][token] += 1
            for n in range(2, order + 1):
                ngram_counts[n].update(
                    tuple(tokens[index - n + 1:index + 1])
                    for index in range(n - 1, len(tokens))
                )

        candidates_by_fold = {
            folded: tuple(
                token
                for token, _ in sorted(
                    counts.items(),
                    key=lambda item: (-item[1], item[0]),
                )[:_CANDIDATE_LIMIT]
            )
            for folded, counts in candidates.items()
        }
        context_counts: dict[int, Counter[tuple[str, ...]]] = {}
        for n in range(2, order + 1):
            contexts: Counter[tuple[str, ...]] = Counter()
            for gram, count in ngram_counts[n].items():
                contexts[gram[:-1]] += count
            context_counts[n] = contexts
        return cls(
            order=order,
            candidates_by_fold=candidates_by_fold,
            unigram_counts=unigram_counts,
            ngram_counts=ngram_counts,
            context_counts=context_counts,
            total_tokens=total_tokens,
            vocabulary_size=len(unigram_counts),
        )

    def _unigram_probability(self, token: str) -> float:
        return (
            self.unigram_counts[token] + 1
        ) / (self.total_tokens + self.vocabulary_size)

    def _probability(self, history: tuple[str, ...], token: str) -> float:
        if not history or self.order == 1:
            return self._unigram_probability(token)

        n = min(self.order, len(history) + 1)
        prefix = history[-(n - 1):]
        gram = (*prefix, token)
        count = self.ngram_counts[n].get(gram, 0)
        if count:
            return count / self.context_counts[n][prefix]
        return _BACKOFF * self._probability(history[1:], token)

    def _decode(self, folded_tokens: list[str]) -> list[str]:
        states: dict[tuple[str, ...], tuple[float, tuple[str, ...]]] = {
            (): (0.0, ()),
        }
        for folded in folded_tokens:
            choices = self.candidates_by_fold.get(folded)
            if not choices:
                choices = (folded,)
            next_states: dict[
                tuple[str, ...],
                tuple[float, tuple[str, ...]],
            ] = {}
            for history, (score, path) in states.items():
                for candidate in choices:
                    probability = self._probability(history, candidate)
                    candidate_score = score + math.log(probability)
                    candidate_path = (*path, candidate)
                    suffix = candidate_path[-(self.order - 1):] if self.order > 1 else ()
                    prior = next_states.get(suffix)
                    if (
                        prior is None
                        or candidate_score > prior[0] + 1e-12
                        or (
                            abs(candidate_score - prior[0]) <= 1e-12
                            and candidate_path < prior[1]
                        )
                    ):
                        next_states[suffix] = (candidate_score, candidate_path)
            states = next_states
        return list(min(states.values(), key=lambda item: (-item[0], item[1]))[1])

    def restore(self, query: str) -> str:
        if not is_unaccented(query):
            return query

        normalized = unicodedata.normalize("NFC", query)
        canonical = normalized.casefold()
        canonical_tokens = [match.group() for match in _SYLLABLE_RE.finditer(canonical)]
        original_matches = list(_SYLLABLE_RE.finditer(normalized))
        if len(canonical_tokens) != len(original_matches):
            return query

        restored = self._decode(
            [fold_diacritics(token) for token in canonical_tokens],
        )
        pieces: list[str] = []
        cursor = 0
        for match, token in zip(original_matches, restored):
            pieces.append(normalized[cursor:match.start()])
            typed = normalized[match.start():match.end()]
            if fold_diacritics(typed) in self.candidates_by_fold:
                pieces.append(token)
            else:
                pieces.append(typed)
            cursor = match.end()
        pieces.append(normalized[cursor:])
        return "".join(pieces)
