"""DEV prototype: conservative source-product scoping before generation."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from vndrugir.normalize import (
    ROUTES,
    extract_dosage_form,
    extract_strength_expressions,
    normalize_text,
    strip_accents,
)
from vndrugir.rag.retriever import RetrievedChunk
from vndrugir.retrieval.drug_aware import DrugAttributeIndex

ABSTENTION = "Không đủ thông tin trong tài liệu để trả lời câu hỏi này."
IDENTITY_INSTRUCTION = (
    " Chỉ dùng bằng chứng đúng danh tính thuốc. Khi dùng nguồn cùng hoạt chất "
    "nhưng khác sản phẩm, phải nêu tên sản phẩm nguồn và nói rõ khác sản phẩm, "
    "cùng hoạt chất; không gán thuộc tính riêng của nguồn cho thuốc được hỏi."
)


def plain(text: str) -> str:
    text = strip_accents(normalize_text(text))
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def attribute_type(question: str) -> str:
    query = plain(question)
    if (
        extract_strength_expressions(question)
        or extract_dosage_form(question)
        or any(DrugAttributeIndex._contains_phrase(query, route) for route in ROUTES)
        or any(DrugAttributeIndex._contains_phrase(query, cue) for cue in (
            "ham luong", "dang bao che", "ta duoc", "quy cach", "lieu dung",
            "lieu luong", "lieu cho",
            "so dang ky", "gia", "dong goi", "bao quan", "chong chi dinh",
        ))
    ):
        return "product"
    if any(DrugAttributeIndex._contains_phrase(query, cue) for cue in (
        "chi dinh", "cong dung", "co che", "tuong tac", "tac dung phu",
    )):
        return "ingredient"
    return "product"


@dataclass(frozen=True)
class ProductIdentity:
    product: str
    ingredients: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    product_id: str | None = None


@dataclass(frozen=True)
class ScopedEvidence:
    chunks: list[RetrievedChunk]
    relations: list[str]
    target: str | None
    attribute: str
    status: str


class IDScope:
    def __init__(self, identities: dict[str, ProductIdentity]):
        self.identities = dict(identities)
        self._products: dict[str, ProductIdentity] = {}
        self._aliases: dict[str, set[str]] = {}
        for identity in identities.values():
            key = self._key(identity)
            if not plain(identity.product):
                raise ValueError("Product identity must not be blank")
            if key in self._products and (
                self._ingredients(self._products[key]) != self._ingredients(identity)
                or plain(self._products[key].product) != plain(identity.product)
            ):
                raise ValueError("Conflicting identity for the same product ID")
            self._products[key] = identity
            for alias in (identity.product, *identity.aliases):
                if plain(alias):
                    self._aliases.setdefault(plain(alias), set()).add(key)
        self._lexicon = tuple(sorted(self._aliases, key=lambda s: (-len(s), s)))

    @staticmethod
    def _key(identity: ProductIdentity) -> str:
        return ("id:" + identity.product_id if identity.product_id is not None
                else "name:" + plain(identity.product))

    @staticmethod
    def _ingredients(identity: ProductIdentity) -> frozenset[str]:
        return frozenset(plain(i) for i in identity.ingredients if plain(i))

    def select(self, question: str, chunks: list[RetrievedChunk]) -> ScopedEvidence:
        attribute = attribute_type(question)
        query = plain(question)
        spans = [
            (match.start(), match.end(), alias)
            for alias in self._lexicon for match in re.finditer(re.escape(alias), query)
            if (match.start() == 0 or not query[match.start() - 1].isalnum())
            and (match.end() == len(query) or not query[match.end()].isalnum())
        ]
        matches = {
            alias for start, end, alias in spans
            if not any(lo <= start and end <= hi and hi - lo > end - start
                       for lo, hi, _ in spans)
        }
        products = {p for alias in matches for p in self._aliases[alias]}
        if len(products) != 1:
            return ScopedEvidence(
                [], [], None, attribute, "ambiguous" if products else "unresolved",
            )
        target = self._products[next(iter(products))]
        target_ingredients = self._ingredients(target)
        admitted, relations = [], []
        for chunk in chunks:
            source = self.identities.get(chunk.chunk_id)
            if source is None:
                continue
            if self._key(source) == self._key(target):
                relation = "same-product"
            elif (
                attribute == "ingredient" and target_ingredients
                and self._ingredients(source) == target_ingredients
            ):
                relation = "same-ingredient-other-product"
            else:
                continue
            header = (
                f"[Danh tính nguồn | sản phẩm: {source.product} | "
                f"hoạt chất: {', '.join(source.ingredients) or 'chưa rõ'} | "
                f"quan hệ: {relation}] "
            )
            admitted.append(replace(chunk, content=header + chunk.content))
            relations.append(relation)
        return ScopedEvidence(admitted, relations, target.product, attribute, "resolved")
