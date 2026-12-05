import pytest

from vndrugir.rag import demo_backend


def test_missing_demo_inputs_are_reported_without_loading_model(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_backend, "DATA_DIR", tmp_path)
    monkeypatch.delenv("VNDRUGIR_EMBEDDINGS_NPZ", raising=False)

    with pytest.raises(FileNotFoundError, match="public repository") as error:
        demo_backend.load_retriever()

    for name in ("chunks-200-40.jsonl", "freeze.json", "bge-m3-200-40.npz"):
        assert name in str(error.value)


def test_missing_model_shards_point_to_public_download(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_backend, "RAG_DIR", tmp_path)
    monkeypatch.setenv(demo_backend.QWEN_ENV_VAR, str(tmp_path / demo_backend.QWEN_SHARDS[0]))
    (tmp_path / "gate.json").touch()

    with pytest.raises(FileNotFoundError, match="hf download") as error:
        demo_backend.load_pipeline(None)

    message = str(error.value)
    for value in (demo_backend.QWEN_REPO, demo_backend.QWEN_REVISION, *demo_backend.QWEN_SHARDS):
        assert value in message
