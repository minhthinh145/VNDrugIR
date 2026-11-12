import numpy as np

from vndrugir.retrieval.dense import DenseSearch
from vndrugir.vimedaqa.retrieval import FaissDenseSearch


class QueryEncoder:
    def __init__(self, vector: np.ndarray):
        self.vector = vector

    def encode(self, sentences, **_kwargs):
        return np.asarray([self.vector for _ in sentences], dtype=np.float32)


def test_faiss_index_flat_ip_matches_numpy_dense_search():
    generator = np.random.default_rng(71)
    embeddings = generator.normal(size=(128, 32)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    query_vector = generator.normal(size=32).astype(np.float32)
    query_vector /= np.linalg.norm(query_vector)
    doc_ids = [f"chunk-{index:03d}" for index in range(len(embeddings))]
    encoder = QueryEncoder(query_vector)
    dense = DenseSearch(doc_ids, embeddings, encoder)
    faiss_dense = FaissDenseSearch(doc_ids, embeddings, encoder)

    numpy_ranking = dense.search("query", top_k=17)
    faiss_ranking = faiss_dense.search("query", top_k=17)

    assert [item[0] for item in faiss_ranking] == [
        item[0] for item in numpy_ranking
    ]
    np.testing.assert_allclose(
        [item[1] for item in faiss_ranking],
        [item[1] for item in numpy_ranking],
        rtol=1e-6,
        atol=1e-6,
    )
