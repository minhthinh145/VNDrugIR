# VNDrugIR

[![CI](https://github.com/minhthinh145/VNDrugIR/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/minhthinh145/VNDrugIR/actions/workflows/ci.yml)

VNDrugIR is a Vietnamese drug-question retrieval and retrieval-augmented generation (RAG) research project. It compares BM25, BGE-M3 dense retrieval, reciprocal rank fusion (RRF), and a drug-name-aware DAHR reranker. This repository includes the Streamlit demo source, but not the artifacts needed to run it.

## Architecture

- Normalize Vietnamese queries and source text for retrieval.
- Retrieve candidate passages with BM25 and BGE-M3 dense search.
- Combine ranked candidates with reciprocal rank fusion (RRF).
- Apply DAHR to rerank candidates using drug-name matches in the reported evaluation; strength and unit weights are zero.
- Use retrieved passages as input to a language model; the demo can display passage references and withhold an answer based on retrieval or model checks.
- Evaluate retrieval with passage-level ranking metrics, including nDCG@10 and MRR@10.

## Retrieval results

Article-mean retrieval results on the article-disjoint test split (6,885 scored questions from 311 articles). This repository does not ship the frozen evaluation bundle or the benchmark inputs.

| System | nDCG@10 | MRR@10 |
|---|---:|---:|
| BM25 | 0.7555 | 0.7525 |
| BGE-M3 dense | 0.8076 | 0.8098 |
| RRF (BM25 + dense) | 0.8239 | 0.8277 |
| DAHR (full title lexicon) | 0.8292 | 0.8306 |

The DAHR nDCG@10 of **0.8292** vs RRF's **0.8239** used the full-corpus title lexicon (`L_full`, 1,149 article titles, including test-article titles; weights 0.03 for drug names and zero for strength and unit). The post-hoc controls scored **0.8235** with `L_nontest` (excluding test-article titles) and **0.8239** with `L_dev` (development titles only). These controls do not isolate the gain to DAHR.

- Full-lexicon DAHR over RRF: +0.0054 nDCG@10 (95% CI 0.0042–0.0067).
- `lexical_sensitive` subset (questions with strength or unit anchors, n = 501): +0.0101 nDCG@10 for full-lexicon DAHR over RRF.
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

The `vimedaqa` extra installs FAISS and PyArrow. Dense-model and demo dependencies are optional; see the project extras in `pyproject.toml`.

## Demo and experiment artifacts

The Streamlit demo in `app/streamlit_app.py` **cannot run end to end from this public checkout alone**. It requires the prepared chunk file, matching embedding cache and DAHR freeze configuration, the calibrated RAG gate, and both shards of the pinned Qwen GGUF model. The public repo includes neither these artifacts nor the preparation, indexing, and calibration workflow that produced them. Downloading the model or the upstream dataset alone does not supply the missing artifacts.

The exploratory fusion and diacritic restoration scripts also require prepared inputs; installing the package does not reproduce those experiments. The DAHR test descriptives runner is not included because it depends on an unreleased evaluator and saved benchmark runs.

## Data and license

ViMedAQA, CC BY-NC 4.0 — not redistributed here; obtain it from the [original source](https://huggingface.co/datasets/tmnam20/ViMedAQA). See the [source paper](https://doi.org/10.18653/v1/2024.acl-srw.31). YouMed source terms are separate and require keeping that dataset private. Do not publish YouMed article text, corpus files, or derived dataset artifacts.

The [MIT license](LICENSE) applies to the repository's code only; third-party data and leaflet text remain under their original terms and are not relicensed.

To cite this software, use [`CITATION.cff`](CITATION.cff).

Contact: minhthinh.221005@gmail.com
