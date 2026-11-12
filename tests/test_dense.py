from pathlib import Path

import numpy as np

from vndrugir.retrieval.dense import DenseSearch


class FakeEncoder:
    VECTORS = {
        "amlodipin": [1.0, 0.0],
        "paracetamol": [0.0, 1.0],
    }

    def encode(self, sentences, **_kwargs):
        return np.asarray([self.VECTORS[value] for value in sentences], dtype=np.float32)


def test_dense_search_and_round_trip(tmp_path: Path):
    encoder = FakeEncoder()
    search = DenseSearch.build({"d2": "paracetamol", "d1": "amlodipin"}, encoder)
    assert search.search("amlodipin", 1) == [("d1", 1.0)]
    path = tmp_path / "index.npz"
    search.save(path)
    assert DenseSearch.load(path, encoder).search("paracetamol", 1) == [("d2", 1.0)]


def test_dense_search_rejects_dimension_mismatch():
    encoder = FakeEncoder()
    search = DenseSearch(["d1"], np.asarray([[1.0, 0.0, 0.0]]), encoder)
    try:
        search.search("amlodipin")
    except ValueError as error:
        assert "dimensions differ" in str(error)
    else:
        raise AssertionError("Expected a dimension mismatch")


def test_ties_at_cutoff_use_document_id():
    encoder = FakeEncoder()
    search = DenseSearch(["z", "b", "a"], np.asarray([[1.0, 0.0]] * 3), encoder)
    assert search.search("amlodipin", 2) == [("a", 1.0), ("b", 1.0)]
