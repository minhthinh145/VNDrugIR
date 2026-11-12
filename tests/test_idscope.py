import pytest

from vndrugir.rag.answer import RAGPipeline
from vndrugir.rag.idscope import IDScope, ProductIdentity, attribute_type
from vndrugir.rag.prompt import build_messages
from vndrugir.rag.retriever import RetrievedChunk


def chunk(id, title="Thuốc Y", content="Thành phần và công dụng."):
    return RetrievedChunk(id, title, "", content, "https://example.org/" + id)


@pytest.fixture
def scope():
    return IDScope({
        "x": ProductIdentity("Thuốc X", ("paracetamol",), ("X-brand",)),
        "y": ProductIdentity("Thuốc Y", ("paracetamol",)),
        "z": ProductIdentity("Thuốc Z", ("ibuprofen",)),
        "combo": ProductIdentity("Thuốc C", ("paracetamol", "caffeine")),
    })


@pytest.mark.parametrize("question,expected", [
    ("Hàm lượng Thuốc X?", "product"),
    ("Liều dùng Thuốc X?", "product"),
    ("Thuốc X có công dụng gì?", "ingredient"),
    ("Chống chỉ định Thuốc X?", "product"),
    ("Thuốc X có công dụng gì khi dùng dạng tiêm?", "product"),
    ("Tương tác Thuốc X?", "ingredient"),
    ("Chỉ định Thuốc X dạng viên nén 500 mg?", "product"),
    ("Thuốc X thì sao?", "product"),
    ("Tài liệu nêu công dụng giảm đau của Thuốc X thế nào?", "ingredient"),
])
def test_attribute_defaults_conservative(question, expected):
    assert attribute_type(question) == expected


def test_product_filter_uses_source_not_incidental_mentions(scope):
    result = scope.select("Hàm lượng X-brand?", [
        chunk("y", content="Thuốc X cũng chứa paracetamol."),
        chunk("x", "Thuốc X"), chunk("z"), chunk("unknown"),
    ])
    assert [c.chunk_id for c in result.chunks] == ["x"]
    assert result.relations == ["same-product"]
    assert result.status == "resolved"


def test_ingredient_sibling_gets_header_combination_is_not_equivalent(scope):
    result = scope.select("Thuốc X có công dụng gì?", [
        chunk("y"), chunk("combo"), chunk("z"),
    ])
    assert [c.chunk_id for c in result.chunks] == ["y"]
    assert result.relations == ["same-ingredient-other-product"]
    assert "Thuốc Y" in result.chunks[0].content
    assert "paracetamol" in result.chunks[0].content


def test_unknown_and_multiple_products_fail_closed(scope):
    assert scope.select("Thuốc chưa biết?", [chunk("x")]).status == "unresolved"
    result = scope.select("So sánh Thuốc X với Thuốc Z", [chunk("x")])
    assert result.status == "ambiguous"
    assert not result.chunks


def test_shared_alias_is_ambiguous_and_longest_name_wins():
    identities = {
        "a": ProductIdentity("Alpha", ("a",), ("chung",)),
        "b": ProductIdentity("Alpha Plus", ("b",), ("chung",)),
    }
    selector = IDScope(identities)
    assert selector.select("chung?", [chunk("a")]).status == "ambiguous"
    assert selector.select("Alpha Plus?", [chunk("b")]).target == "Alpha Plus"
    assert selector.select("xAlpha?", [chunk("a")]).status == "unresolved"


@pytest.mark.parametrize("question", [
    "So sánh Alpha với Alpha Plus?", "Alpha Plus và Alpha khác gì nhau?",
])
def test_nested_alias_does_not_hide_a_separate_product_mention(question):
    selector = IDScope({
        "a": ProductIdentity("Alpha", ("a",)),
        "b": ProductIdentity("Alpha Plus", ("b",)),
    })
    result = selector.select(question, [chunk("a"), chunk("b")])
    assert result.status == "ambiguous"
    assert not result.chunks


class Retriever:
    def __init__(self, chunks):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.calls = []

    def search_with_gate(self, query, system, top_k):
        self.calls.append((query, system, top_k))
        return [(id, 1.0) for id in self.chunks], 0.9

    def chunk(self, id):
        return self.chunks[id]


class Generator:
    def __init__(self, answer="Thông tin [1]."):
        self.calls = []
        self.answer = answer

    def generate(self, messages):
        self.calls.append(messages)
        return self.answer, 7.0


def test_b0_default_prompt_and_same_retrieval_are_unchanged():
    chunks = [chunk("y")]
    retriever, generator = Retriever(chunks), Generator()
    result = RAGPipeline(retriever, generator, {"hybrid": 0.5}).answer(
        "Hàm lượng Thuốc X?", "hybrid",
    )
    assert generator.calls == [build_messages("Hàm lượng Thuốc X?", chunks)]
    assert retriever.calls == [("Hàm lượng Thuốc X?", "hybrid", 100)]
    assert result.shown_chunk_ids == ["y"]
    assert not result.scope_abstain


def test_empty_scope_skips_generator_and_is_not_llm_refusal(scope):
    generator = Generator()
    result = RAGPipeline(
        Retriever([chunk("y")]), generator, {"hybrid": 0.5}, idscope=scope,
    ).answer("Hàm lượng Thuốc X?", "hybrid")
    assert generator.calls == []
    assert result.scope_abstain and result.final_abstain
    assert not result.llm_abstain
    assert result.generation_ms == 0
    assert result.shown_chunk_ids == []
    assert "Không đủ thông tin" in result.answer


def test_scoped_citations_are_renumbered_and_bounded(scope):
    generator = Generator("Nguồn [2].")
    result = RAGPipeline(
        Retriever([chunk("y"), chunk("x", "Thuốc X")]),
        generator, {"hybrid": 0.5}, idscope=scope,
    ).answer("Hàm lượng Thuốc X?", "hybrid")
    assert result.shown_chunk_ids == ["x"]
    assert not result.citation_valid
    assert "khác sản phẩm" in generator.calls[0][0]["content"]
    assert "[1]" in generator.calls[0][1]["content"]


def test_accents_and_ingredient_order_are_normalized(scope):
    selector = IDScope({
        "a": ProductIdentity("Đỏ", ("Caffeine", "Paracetamol")),
        "b": ProductIdentity("Y", ("paracetamol", "caffeine")),
    })
    assert selector.select("DO có công dụng gì?", [chunk("b")]).relations == [
        "same-ingredient-other-product",
    ]


def test_blank_identity_is_rejected():
    with pytest.raises(ValueError):
        IDScope({"x": ProductIdentity(" ", ("a",))})


def test_stable_product_ids_do_not_merge_same_name_articles():
    selector = IDScope({
        "a": ProductIdentity("Alpha", ("a",), product_id="article-1"),
        "b": ProductIdentity("Alpha", ("a",), product_id="article-2"),
    })
    assert selector.select("Hàm lượng Alpha?", [chunk("a")]).status == "ambiguous"


def test_punctuation_variation_does_not_resolve_to_shorter_brand():
    selector = IDScope({
        "a": ProductIdentity("Alpha", ("a",)),
        "b": ProductIdentity("Alpha Plus", ("b",)),
        "c": ProductIdentity("A.T Ambroxol", ("c",)),
    })
    assert selector.select("Alpha-Plus?", []).target == "Alpha Plus"
    assert selector.select("A-T Ambroxol?", []).target == "A.T Ambroxol"


def test_generator_pinned_settings_are_the_actual_call_settings(monkeypatch):
    import sys
    from types import SimpleNamespace
    from vndrugir.rag.generator import LlamaGenerator

    calls = []

    class Llama:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def create_chat_completion(self, **kwargs):
            calls.append(kwargs)
            return {"choices": [{"message": {"content": "Nội dung [1]."}}]}

    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=Llama))
    generator = LlamaGenerator("mock.gguf")
    messages = [{"role": "user", "content": "Câu hỏi"}]
    assert generator.generate(messages)[0] == "Nội dung [1]."
    assert calls[0] == {"model_path": "mock.gguf", "n_ctx": 8192, "n_threads": 8, "verbose": False}
    assert calls[1] == {"messages": messages, "temperature": 0.0, "top_p": 1.0, "seed": 0, "max_tokens": 384}
