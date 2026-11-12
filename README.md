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

Article-mean retrieval results on the article-disjoint test split (6,885 questions from 311 articles). Numbers are copied from the frozen evaluation outputs of the thesis, which are not included here because they contain licensed corpus text.

| System | nDCG@10 | MRR@10 |
|---|---:|---:|
| BM25 | 0.7555 | 0.7525 |
| BGE-M3 dense | 0.8076 | 0.8098 |
| RRF (BM25 + dense) | 0.8239 | 0.8277 |
| **DAHR (drug-aware reranker)** | **0.8292** | **0.8306** |

- DAHR over RRF: +0.0054 nDCG@10 (95% CI 0.0042–0.0067).
- Lexical-sensitive subset (drug name / strength queries): +0.0101 nDCG@10.
- Median reranking overhead: +20.78 ms on CPU.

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
