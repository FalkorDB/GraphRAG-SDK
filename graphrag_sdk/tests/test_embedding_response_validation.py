"""Regression tests for validating embedding batch response indices (#463)."""

from types import SimpleNamespace

import pytest

from graphrag_sdk.core.providers._retry import (
    EmbeddingResponseError,
    extract_ordered_embeddings,
    is_transient_embedding_error,
)
from graphrag_sdk.core.providers.litellm import LiteLLMEmbedder
from graphrag_sdk.core.providers.openrouter import OpenRouterEmbedder


def test_extract_ordered_embeddings_reorders_complete_batch():
    data = [
        {"index": 1, "embedding": [0.2, 0.3]},
        {"index": 0, "embedding": [0.1, 0.0]},
    ]
    out = extract_ordered_embeddings(
        data, 2, get_index=lambda x: x["index"], get_embedding=lambda x: x["embedding"]
    )
    assert out == [[0.1, 0.0], [0.2, 0.3]]


@pytest.mark.parametrize(
    "bad_data",
    [
        [{"index": 1, "embedding": [0.2]}],
        [{"index": 0, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}],
        [{"index": 0, "embedding": [0.1]}, {"index": 2, "embedding": [0.2]}],
        [{"index": -1, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}],
        [{"index": 0, "embedding": None}, {"index": 1, "embedding": [0.2]}],
    ],
)
def test_extract_ordered_embeddings_rejects_partial_or_invalid_indices(bad_data):
    with pytest.raises(EmbeddingResponseError):
        extract_ordered_embeddings(
            bad_data, 2, get_index=lambda x: x["index"], get_embedding=lambda x: x["embedding"]
        )


def test_embedding_response_error_is_transient_even_with_401_or_403_count():
    err = EmbeddingResponseError("Embedding response count mismatch: expected 401, got 400")
    assert is_transient_embedding_error(err) is True


def test_litellm_raw_embed_sync_rejects_partial_response(monkeypatch):
    embedder = LiteLLMEmbedder(model="text-embedding-3-small")
    fake_litellm = SimpleNamespace(
        embedding=lambda **kwargs: SimpleNamespace(
            data=[{"index": 1, "embedding": [0.9, 0.8]}]
        )
    )
    monkeypatch.setattr(embedder, "_import_litellm", lambda: fake_litellm)
    with pytest.raises(ValueError, match="count mismatch"):
        embedder._raw_embed_sync(["chunk-0", "chunk-1"])


def test_openrouter_raw_embed_sync_rejects_partial_response(monkeypatch):
    embedder = OpenRouterEmbedder(model="openai/text-embedding-3-small", api_key="test-key")
    fake_client = SimpleNamespace(
        embeddings=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                data=[SimpleNamespace(index=1, embedding=[0.9, 0.8])]
            )
        )
    )
    monkeypatch.setattr(embedder, "_get_client", lambda: fake_client)
    with pytest.raises(ValueError, match="count mismatch"):
        embedder._raw_embed_sync(["chunk-0", "chunk-1"])
