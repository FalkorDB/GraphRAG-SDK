"""Tests for retrieval/reranking_strategies/cosine.py — CosineReranker."""

from __future__ import annotations

from typing import Any

import pytest

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import RetrieverResult, RetrieverResultItem
from graphrag_sdk.retrieval.reranking_strategies.cosine import CosineReranker

from .conftest import MockEmbedder


# ── Tests ───────────────────────────────────────────────────────


class TestCosineReranker:
    async def test_rerank_sorts_by_similarity(self):
        embedder = MockEmbedder(dimension=8)
        reranker = CosineReranker(embedder=embedder, top_k=10)

        items = [
            RetrieverResultItem(content="Irrelevant text about cooking", score=0.5),
            RetrieverResultItem(content="Alice works at Acme Corp", score=0.3),
            RetrieverResultItem(content="Who is Alice?", score=0.1),
        ]
        result = RetrieverResult(items=items)
        ctx = Context(tenant_id="test")

        reranked = await reranker.rerank("Who is Alice?", result, ctx)
        assert isinstance(reranked, RetrieverResult)
        # The item most similar to "Who is Alice?" should be first
        # (exact match of query text)
        assert reranked.items[0].content == "Who is Alice?"

    def test_negative_top_k_is_rejected(self):
        """A negative limit is not a limit: -1 sliced off the last item only."""
        with pytest.raises(ValueError, match="top_k must be zero or more"):
            CosineReranker(embedder=MockEmbedder(dimension=8), top_k=-1)

    async def test_zero_top_k_returns_no_items(self):
        """Zero is a real limit: no item is returned, not every item."""
        reranker = CosineReranker(embedder=MockEmbedder(dimension=8), top_k=0)
        result = RetrieverResult(items=[RetrieverResultItem(content="Alice", score=0.5)])
        ctx = Context(tenant_id="test")

        reranked = await reranker.rerank("Who is Alice?", result, ctx)
        assert reranked.items == []

    async def test_rerank_top_k_limits(self):
        embedder = MockEmbedder(dimension=8)
        reranker = CosineReranker(embedder=embedder, top_k=2)

        items = [RetrieverResultItem(content=f"Item {i}") for i in range(5)]
        result = RetrieverResult(items=items)
        ctx = Context(tenant_id="test")

        reranked = await reranker.rerank("test query", result, ctx)
        assert len(reranked.items) <= 2

    async def test_rerank_empty(self):
        embedder = MockEmbedder(dimension=8)
        reranker = CosineReranker(embedder=embedder, top_k=5)

        result = RetrieverResult(items=[])
        ctx = Context(tenant_id="test")

        reranked = await reranker.rerank("test", result, ctx)
        assert len(reranked.items) == 0

    @pytest.mark.parametrize("missing", [[], None])
    async def test_failed_embedding_ranks_below_a_negative_score(self, missing):
        class FailingEmbedder(MockEmbedder):
            async def aembed_documents(self, texts, **kwargs):
                return [[1.0, 0.0], missing, [-0.5, 0.75**0.5]]

        reranker = CosineReranker(embedder=FailingEmbedder(), top_k=5)

        items = [
            RetrieverResultItem(content="text a"),
            RetrieverResultItem(content="text b"),
        ]
        result = RetrieverResult(items=items)
        ctx = Context(tenant_id="test")

        reranked = await reranker.rerank("query", result, ctx)

        assert [item.content for item in reranked.items] == ["text b", "text a"]
        assert reranked.items[0].score == pytest.approx(-0.5)
        assert reranked.items[1].score is None

    async def test_scores_set(self):
        embedder = MockEmbedder(dimension=8)
        reranker = CosineReranker(embedder=embedder, top_k=5)

        items = [
            RetrieverResultItem(content="Alice works at Acme"),
            RetrieverResultItem(content="Bob is a manager"),
        ]
        result = RetrieverResult(items=items)
        ctx = Context(tenant_id="test")

        reranked = await reranker.rerank("Who is Alice?", result, ctx)
        for item in reranked.items:
            assert item.score is not None
            assert isinstance(item.score, float)

    async def test_candidate_without_embedding_ranks_after_scored_ones(self):
        vectors = {"query": [1.0, 0.0], "opposite": [-1.0, 0.0], "missing": []}

        class FixedEmbedder(MockEmbedder):
            async def aembed_documents(self, texts, **kwargs):
                return [vectors[t] for t in texts]

        items = [RetrieverResultItem(content=c) for c in ("missing", "opposite")]
        ctx = Context(tenant_id="test")

        for top_k, expected in ((1, ["opposite"]), (2, ["opposite", "missing"])):
            reranker = CosineReranker(embedder=FixedEmbedder(dimension=2), top_k=top_k)
            result = await reranker.rerank("query", RetrieverResult(items=items), ctx)
            assert [item.content for item in result.items] == expected
