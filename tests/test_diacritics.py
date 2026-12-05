import subprocess
import sys
from pathlib import Path

from vndrugir.retrieval.diacritics import (
    DiacriticRestorer,
    fold_diacritics,
    is_unaccented,
)


def test_diacritics_import_does_not_need_checkout_root(tmp_path) -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; sys.path.insert(0, {str(src)!r}); "
            "from vndrugir.retrieval.diacritics import fold_diacritics; "
            "assert fold_diacritics('Đau đầu') == 'dau dau'",
        ],
        cwd=tmp_path,
        check=True,
    )


def test_router_uses_exact_fold_equality_for_diacritics_and_d() -> None:
    assert not is_unaccented("thuốc")
    assert is_unaccented("thuoc uong")
    assert not is_unaccented("đ")
    assert fold_diacritics("Đau đầu") == "dau dau"


def test_bigram_context_overrides_unigram_candidate_frequency() -> None:
    corpus = (
        ["thuốc uống"] * 5
        + ["thuộc"] * 6
        + ["ường"] * 6
    )

    bigram = DiacriticRestorer.fit(corpus, order=2)
    unigram = DiacriticRestorer.fit(corpus, order=1)

    assert bigram.restore("thuoc uong") == "thuốc uống"
    assert unigram.restore("thuoc uong") == "thuộc ường"


def test_restoration_preserves_unknown_syllables_and_punctuation() -> None:
    restorer = DiacriticRestorer.fit(["thuốc uống"], order=2)

    assert restorer.restore("ZZZ! (thuoc, uong)?") == "ZZZ! (thuốc, uống)?"
    assert restorer.restore("Thuốc") == "Thuốc"


def test_restoration_is_deterministic() -> None:
    corpus = ["thuốc uống", "thuộc đường", "đường uống"]
    first = DiacriticRestorer.fit(corpus, order=3)
    second = DiacriticRestorer.fit(corpus, order=3)
    query = "thuoc duong uong"

    assert first.restore(query) == second.restore(query)


def test_dense_phase_search_uses_fake_encoder_and_tiny_index() -> None:
    import numpy as np

    from scripts.run_diacritic_restoration import (
        _encode_query_batch,
        _search_dense_vectors,
    )

    class FakeEncoder:
        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int,
            normalize_embeddings: bool,
            show_progress_bar: bool,
        ) -> np.ndarray:
            assert batch_size == 8
            assert normalize_embeddings
            assert not show_progress_bar
            return np.asarray([[0.0, 1.0] for _ in texts], dtype=np.float32)

    encoder = FakeEncoder()
    query_vectors = _encode_query_batch(encoder, ["question"])
    rankings = _search_dense_vectors(
        ["q1"],
        query_vectors,
        ["chunk-a", "chunk-b"],
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        encoder,
        top_k=100,
    )

    assert [chunk_id for chunk_id, _ in rankings["q1"]] == [
        "chunk-b",
        "chunk-a",
    ]
