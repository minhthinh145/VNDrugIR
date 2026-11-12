"""Drug-Aware Hybrid Retrieval (DAHR) reranker — prereg 2026-10-22-fjcai-dahr §2.

S_DAHR(q,d) = S_RRF(q,d) + λ1·M_drug + λ2·M_strength + λ3·M_unit applied to the
frozen RRF top-100 candidates. Anchors come from the query; matches are computed
on strip_accents(normalize_text(x)) with word boundaries. Queries with no
anchor keep the RRF ranking exactly.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from vndrugir.normalize import (
    _STRENGTH_EXPRESSION_RE,
    extract_strength_expressions,
    normalize_text,
    strip_accents,
)

UNIT_TOKENS = frozenset({"mcg", "mg", "ug", "g", "ml", "l", "iu", "%"})
# query-side surface forms mapped onto UNIT_TOKENS (§2 unit aliases)
_UNIT_SURFACE = {
    "iu": ("iu", "ui"),
    "mcg": ("mcg", "\u00b5g", "\u03bcg"),  # µg (micro sign) and μg (Greek mu)
}

_LEAD_PREFIXES = (
    "nhung dieu can biet ve thuoc ", "thuoc nho mat ", "thuoc xit mui ",
    "thuoc ", "khang sinh ", "vien uong ", "siro ", "kem ", "gel ",
)
# §2.1 class/disease stop-list (m8): generic words, not drug names
_STOP_LIST = frozenset({
    "corticoid", "steroid", "khang viem khong steroid", "cam cum",
    "ha sot", "gout", "parkinson", "kim",
})
_RUN_END_PUNCT = ":?,;)"
_MAX_TOKENS = 4
_CUT_MARKERS = (":", "?", "(", ",", " - ", " – ", " la thuoc", " la gi",
                " co tac dung")
_WORD_L = r"(?<![a-z0-9])"
_WORD_R = r"(?![a-z0-9])"
# units also match after a digit ("500mg" counts as containing "mg");
# A9: µ/μ excluded on the left so "µg"/"μg" yield only "mcg", not "g"
_UNIT_L = r"(?<![a-z\u00b5\u03bc])"


def _plain(text: str) -> str:
    # A6: registration marks are removed before normalising
    text = re.sub(r"[\u00ae\u2122\u00a9]", "", text)
    return strip_accents(normalize_text(text))


def _strip_trailing_strength(name: str) -> str:
    """Remove a trailing strength expression using the module's regex."""
    matches = list(_STRENGTH_EXPRESSION_RE.finditer(name))
    if matches and matches[-1].end() == len(name):
        return name[: matches[-1].start()].rstrip(" ,-/").strip()
    return name


def _keep_entry(entry: str) -> bool:
    return (
        len(entry) >= 3
        and len(entry.split()) <= _MAX_TOKENS
        and not re.fullmatch(r"[\d .,/]+", entry)
        and entry not in _STOP_LIST
    )


_RUN_PUNCT = ":?,()–-"


def _capitalised_runs(title: str) -> Iterable[tuple[str, int]]:
    """§2.1 (A2): (run, start-token-index) of maximal runs of tokens each
    starting with an uppercase letter or digit."""
    tokens = title.split()
    start = None
    run: list[str] = []
    for i, tok in enumerate(tokens + [""]):
        if tok and (tok[0].isupper() or tok[0].isdigit()):
            if not run:
                start = i
            run.append(tok)
            if tok[-1] in _RUN_END_PUNCT:  # run ends at final punctuation
                yield " ".join(run), start
                run = []
        elif run:
            yield " ".join(run), start
            run = []


def _has_diacritic_free_token(run: str) -> bool:
    """A2b: ≥1 token with no Vietnamese diacritic/đ and ≥3 letters."""
    for tok in run.split():
        tok = tok.strip(_RUN_PUNCT)
        letters = sum(1 for c in tok if c.isalpha())
        if letters >= 3 and strip_accents(tok).lower() == tok.lower():
            return True
    return False


def build_drug_lexicon(titles: Iterable[str]) -> tuple[str, ...]:
    """§2.1 lexicon rule: normalised names + strength-stripped + aliases +
    capitalised runs from the original title (A2b) − ≥15-article df cut (A4)."""
    titles = list(titles)
    entries: set[str] = set()
    for title in titles:
        for run, start in _capitalised_runs(title):
            if start == 0:
                continue  # run starting at the first title token excluded
            if not _has_diacritic_free_token(run):
                continue  # A2b
            entry = _plain(run.strip(_RUN_PUNCT))
            if _keep_entry(entry):
                entries.add(entry)
        plain = _plain(title)
        for prefix in _LEAD_PREFIXES:
            if plain.startswith(prefix):
                plain = plain[len(prefix):]
                break
        cut = len(plain)
        for marker in _CUT_MARKERS:
            idx = plain.find(marker)
            if idx != -1:
                cut = min(cut, idx)
        name = plain[:cut].strip()
        if _keep_entry(name):
            entries.add(name)
        stripped = _strip_trailing_strength(name)
        if _keep_entry(stripped):
            entries.add(stripped)
        for alias in re.findall(r"\(([^()]*)\)", plain):
            # A9: multi-ingredient aliases split at "," and "+"
            for part in re.split(r"[,+]", alias):
                part = part.strip()
                if _keep_entry(part):
                    entries.add(part)
    # A4: drop entries occurring (word-boundary) in ≥15 distinct titles
    plains = [_plain(t) for t in titles]
    return tuple(sorted(
        entry for entry in entries
        if sum(1 for p in plains if _contains(entry, p)) < 15
    ))


def _contains(needle: str, text: str, unit: bool = False) -> bool:
    if needle == "%":
        return "%" in text
    left = _UNIT_L if unit else _WORD_L
    return re.search(left + re.escape(needle) + _WORD_R, text) is not None


@dataclass(frozen=True)
class DahrConfig:
    """Frozen DAHR setting for RAG wiring: lexicon + selected λ (prereg §7)."""
    lexicon: tuple[str, ...]
    lambdas: tuple[float, float, float]
    lexicon_sha256: str = ""
    lexicon_pattern: re.Pattern | None = None


def build_lexicon_sha(lexicon: Iterable[str]) -> str:
    import hashlib

    return hashlib.sha256(
        "\n".join(sorted(lexicon)).encode()).hexdigest()


@dataclass(frozen=True)
class Anchors:
    drug: frozenset[str]
    strength: frozenset[str]
    unit: frozenset[str]

    def any(self) -> bool:
        return bool(self.drug or self.strength or self.unit)


def compile_lexicon_pattern(lexicon: Iterable[str]) -> re.Pattern:
    """M5/N3: one longest-first alternation inside a lookahead so every
    start position is tried (overlapping matches included); group(1) is the
    matched entry, then the substring rule applies as in the per-entry path."""
    entries = sorted(set(lexicon), key=lambda e: (-len(e), e))
    body = "|".join(re.escape(e) for e in entries)
    return re.compile("(?=" + _WORD_L + "(" + body + ")" + _WORD_R + ")")


def extract_anchors(
    query: str,
    lexicon: Iterable[str],
    lexicon_pattern: re.Pattern | None = None,
) -> Anchors:
    """§2 anchors: drug-lexicon phrases, strength expressions, unit tokens."""
    plain = _plain(query)
    if lexicon_pattern is not None:
        found = {m.group(1) for m in lexicon_pattern.finditer(plain)}
    else:
        found = {entry for entry in lexicon if _contains(entry, plain)}
    drug = {
        entry for entry in found
        if not any(entry != other and entry in other for other in found)
    }
    strength = frozenset(extract_strength_expressions(plain))
    unit = set()
    for tok in UNIT_TOKENS:
        surfaces = _UNIT_SURFACE.get(tok, (tok,))
        if any(_contains(s, plain, unit=True) for s in surfaces):
            unit.add(tok)
    return Anchors(frozenset(drug), strength, frozenset(unit))


def match_scores(
    anchors: Anchors, passage_text: str
) -> tuple[float, float, float]:
    """§2 M_type(q,d): fraction of each anchor type present in the passage."""
    plain = _plain(passage_text)
    passage_strengths = set(extract_strength_expressions(plain))

    def frac(anchors_: frozenset[str], unit: bool = False) -> float:
        if not anchors_:
            return 0.0

        def present(anchor: str) -> bool:
            surfaces = (
                _UNIT_SURFACE.get(anchor, (anchor,)) if unit else (anchor,)
            )
            return any(
                _contains(s, plain, unit=unit) for s in surfaces
            )

        return sum(1 for a in anchors_ if present(a)) / len(anchors_)

    def frac_strength(anchors_: frozenset[str]) -> float:
        # A1: set membership, so "325 mg" matches "325mg" but not "3250 mg"
        if not anchors_:
            return 0.0
        return sum(a in passage_strengths for a in anchors_) / len(anchors_)

    return (
        frac(anchors.drug),
        frac_strength(anchors.strength),
        frac(anchors.unit, unit=True),
    )


def rerank(
    ranking: list[tuple[str, float]],
    anchors: Anchors,
    passage_text: Mapping[str, str],
    lambdas: tuple[float, float, float],
) -> list[tuple[str, float]]:
    """S = rrf + λ·M; stable sort keeps RRF order on ties; no anchor → input."""
    if not anchors.any():
        return list(ranking)
    l1, l2, l3 = lambdas
    rescored = []
    for chunk_id, score in ranking:
        if chunk_id not in passage_text:
            raise KeyError(f"missing passage text for {chunk_id}")
        m_drug, m_strength, m_unit = match_scores(
            anchors, passage_text[chunk_id])
        rescored.append(
            (chunk_id, score + l1 * m_drug + l2 * m_strength + l3 * m_unit)
        )
    return sorted(rescored, key=lambda item: item[1], reverse=True)
