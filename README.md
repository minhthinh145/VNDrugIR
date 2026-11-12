# VNDrugIR

VNDrugIR is a Vietnamese drug-question retrieval and retrieval-augmented generation (RAG) project. It compares BM25, BGE-M3 dense retrieval, reciprocal rank fusion (RRF), and a drug-aware DAHR reranker. Its Streamlit demo uses Qwen2.5-7B to answer from retrieved evidence, cite the supporting passages, and abstain when the evidence is insufficient.

## Architecture

- Normalize Vietnamese queries and source text for retrieval.
- Retrieve candidate passages with BM25 and BGE-M3 dense search.
- Combine ranked candidates with reciprocal rank fusion (RRF).
- Apply DAHR to rerank with detected drug-name, strength, and unit signals.
- Build evidence-grounded answers with Qwen2.5-7B; show citations and abstain when retrieval or answer checks do not support a response.
- Evaluate retrieval with passage-level ranking metrics, including nDCG@10 and MRR@10.

## Retrieval results

These are article-mean retrieval results on the article-disjoint test split.

| System or measure | nDCG@10 | MRR@10 | Source |
|---|---:|---:|---|
| BM25 | 0.7555 | 0.7525 | `data/processed/vimedaqa-drug-2026-10-11/dahr/test-stats.json`: `overall_article_mean.bm25_ndcg@10`, `overall_article_mean.bm25_mrr@10` |
| BGE-M3 dense | 0.8076 | 0.8098 | `data/processed/vimedaqa-drug-2026-10-11/dahr/test-stats.json`: `overall_article_mean.dense_ndcg@10`, `overall_article_mean.dense_mrr@10` |
| RRF (hybrid) | 0.8239 | 0.8277 | `data/processed/vimedaqa-drug-2026-10-11/dahr/test-stats.json`: `overall_article_mean.hybrid_ndcg@10`, `overall_article_mean.hybrid_mrr@10` |
| DAHR | 0.8292 | 0.8306 | `data/processed/vimedaqa-drug-2026-10-11/dahr/test-stats.json`: `overall_article_mean.dahr_ndcg@10`, `overall_article_mean.dahr_mrr@10` |
| DAHR improvement over RRF | +0.0054 (95% CI: 0.0042–0.0067) | — | `data/processed/vimedaqa-drug-2026-10-11/dahr/test-stats.json`: `HD1.mean_diff`, `HD1.ci95` |
| DAHR gain on the lexical-sensitive subset | +0.0101 | — | `data/processed/vimedaqa-drug-2026-10-11/dahr/test-stats.json`: `HD2.mean_diff` |
| Median DAHR reranking overhead | +20.78 ms | — | `data/processed/vimedaqa-drug-2026-10-11/dahr/test-grid.json`: `rerank_ms_p50` |

The test set contains 6,885 questions from 311 articles (`data/processed/vimedaqa-drug-2026-10-11/dahr/test-stats.json`: `HD1.n_questions`, `HD1.n_articles`). The article-level split rule is recorded in `data/processed/vimedaqa-drug-2026-10-11/corpus-manifest.json`: `split_rule`.

## Install and test

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e '.[vimedaqa]'
pytest -q -m "not slow"
```

The `vimedaqa` extra provides the optional FAISS-based retrieval dependency used by one unit test. Dense-model and demo dependencies are optional; see the project extras in `pyproject.toml`.

## Run the Streamlit demo

The demo requires locally available, authorized input files under `data/processed/vimedaqa-drug-2026-10-11/`, including the chunked corpus, DAHR freeze configuration, retrieval index/embeddings, and RAG gate configuration. The generated answer model is Qwen2.5-7B-Instruct in split GGUF format; both model shards must be available locally. None of these data or model artifacts is included here.

Install the optional retrieval and UI dependencies, and the llama.cpp Python binding suitable for your machine:

```bash
python -m pip install -e '.[dense,demo,vimedaqa]'
python -m pip install llama-cpp-python
```

Set `VNDRUGIR_EMBEDDINGS_NPZ` to the local BGE-M3 embedding cache if it is outside the default data path. Set `VNDRUGIR_QWEN_GGUF` to the first Qwen GGUF shard if it is outside the Hugging Face cache; keep the second shard beside it. Then start the app:

```bash
streamlit run app/streamlit_app.py
```

## Data and license

ViMedAQA, CC BY-NC 4.0 — not redistributed here; obtain it from the [original source](https://huggingface.co/datasets/tmnam20/ViMedAQA). See the [source paper](https://doi.org/10.18653/v1/2024.acl-srw.31). YouMed source terms are separate and require keeping that dataset private. Do not publish YouMed article text, corpus files, or derived dataset artifacts.

No `LICENSE` file is included because the project owner has not chosen a code license. No code license should be assumed.

Contact: minhthinh.221005@gmail.com
