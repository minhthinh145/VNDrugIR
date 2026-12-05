"""Default data/model loaders shared by the Streamlit app and CLI runners."""

from __future__ import annotations

import json
import os
from pathlib import Path

from vndrugir.rag.answer import RAGPipeline
from vndrugir.rag.generator import LlamaGenerator
from vndrugir.rag.retriever import LiveRetriever, load_bge_encoder
from vndrugir.retrieval.dahr import (
    DahrConfig,
    build_drug_lexicon,
    build_lexicon_sha,
    compile_lexicon_pattern,
)

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data/processed/vimedaqa-drug-2026-10-11"
RAG_DIR = DATA_DIR / "rag"

QWEN_REPO = "Qwen/Qwen2.5-7B-Instruct-GGUF"
QWEN_REVISION = "bb5d59e06d9551d752d08b292a50eb208b07ab1f"
QWEN_SHARDS = (
    "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
    "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf",
)
QWEN_ENV_VAR = "VNDRUGIR_QWEN_GGUF"


def _require_demo_artifacts(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Prepared demo artifacts are missing: " + ", ".join(missing)
            + ". This public repository does not include the prepared artifacts "
            "or the workflow that builds them. See the README."
        )


def default_qwen_path() -> Path:
    """Path to Qwen shard 1: ``VNDRUGIR_QWEN_GGUF`` override or the HF cache."""
    override = os.environ.get(QWEN_ENV_VAR)
    if override:
        return Path(override)
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        hub_cache = Path(HF_HUB_CACHE)
    except ImportError:  # pragma: no cover - huggingface_hub always installed
        if os.environ.get("HF_HUB_CACHE"):
            hub_cache = Path(os.environ["HF_HUB_CACHE"])
        else:
            huggingface_home = Path(
                os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
            )
            hub_cache = huggingface_home / "hub"
    return (
        hub_cache
        / "models--Qwen--Qwen2.5-7B-Instruct-GGUF"
        / "snapshots"
        / QWEN_REVISION
        / QWEN_SHARDS[0]
    )


def qwen_model_files() -> tuple[Path, Path]:
    """Shard-1 and shard-2 paths, resolved at call time."""
    shard1 = default_qwen_path()
    return shard1, shard1.with_name(QWEN_SHARDS[1])


def load_dahr_config(
    chunks_path: Path = DATA_DIR / "chunks-200-40.jsonl",
    freeze_path: Path = DATA_DIR / "dahr/freeze.json",
) -> DahrConfig:
    """Check frozen lexicon and read λ, not experiment src-tree hashes.

    Unlike run_dahr.check_freeze, the read-only demo permits source edits;
    it binds the lexicon sha/size and λ to the tracked freeze file instead.
    """
    _require_demo_artifacts(chunks_path, freeze_path)
    with chunks_path.open(encoding="utf-8") as handle:
        titles = sorted({json.loads(line)["title"] for line in handle if line.strip()})
    lexicon = build_drug_lexicon(titles)
    sha = build_lexicon_sha(lexicon)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if sha != freeze["lexicon_sha256"] or len(lexicon) != freeze["lexicon_size"]:
        raise ValueError("DAHR demo lexicon sha256/size does not match freeze.json")
    lambdas = tuple(float(value) for value in freeze["lambdas"])
    if lambdas != (0.03, 0.0, 0.0):
        raise ValueError("DAHR demo requires frozen λ (0.03, 0, 0)")
    return DahrConfig(
        lexicon=lexicon, lambdas=lambdas, lexicon_sha256=sha,
        lexicon_pattern=compile_lexicon_pattern(lexicon),
    )


def load_retriever() -> LiveRetriever:
    chunks_path = DATA_DIR / "chunks-200-40.jsonl"
    freeze_path = DATA_DIR / "dahr/freeze.json"
    embeddings_path = Path(os.environ.get(
        "VNDRUGIR_EMBEDDINGS_NPZ", DATA_DIR / "embeddings/bge-m3-200-40.npz",
    ))
    _require_demo_artifacts(chunks_path, freeze_path, embeddings_path)
    return LiveRetriever.from_files(
        chunks_path,
        embeddings_path,
        load_bge_encoder(),
        dahr_config=load_dahr_config(chunks_path, freeze_path),
    )


def load_pipeline(retriever: LiveRetriever) -> RAGPipeline:
    gate_path = RAG_DIR / "gate.json"
    _require_demo_artifacts(gate_path)
    model_path, shard2 = qwen_model_files()
    missing = [p for p in (model_path, shard2) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Qwen GGUF shard(s) not found: "
            + ", ".join(str(p) for p in missing)
            + f". Download both shards with `hf download {QWEN_REPO} "
            + f"{' '.join(QWEN_SHARDS)} --revision {QWEN_REVISION}` "
            + f"(provided by huggingface_hub), or set {QWEN_ENV_VAR} to shard 1 "
            "with shard 2 in the same directory."
        )
    gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
    thresholds = {
        system: float(gate_data["systems"][system]["tau"])
        for system in ("bm25", "hybrid")
    }
    return RAGPipeline(
        retriever=retriever,
        generator=LlamaGenerator(model_path),
        gate=thresholds,
    )
