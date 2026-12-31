"""Tests for ingestion/extraction_strategies/cached_chunk_extraction.py.

Unit tests use a fake graph store + recording inner extractor and cover the
full split/remap/merge/fallback matrix. Integration tests (RUN_INTEGRATION=1,
real FalkorDB) prove end-to-end that unchanged chunks skip LLM extraction —
the scripted LLM records any unexpected extraction and the tests assert
there was none.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Any
from unittest.mock import AsyncMock

import pytest

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.exceptions import (
    DatabaseError,
    DatabaseUnavailableError,
    LatencyBudgetExceededError,
)
from graphrag_sdk.core.models import (
    ChunkEntityRow,
    ChunkRelationshipRow,
    EntityMention,
    GraphData,
    GraphNode,
    GraphRelationship,
    LLMResponse,
    Ontology,
    TextChunk,
    TextChunks,
)
from graphrag_sdk.ingestion.extraction_strategies.base import ExtractionStrategy
from graphrag_sdk.ingestion.extraction_strategies.cached_chunk_extraction import (
    CachedChunkExtraction,
)
from graphrag_sdk.ingestion.resolution_strategies.base import remap_relationships
from graphrag_sdk.storage.graph_store import GraphStore, _said_records

from .conftest import MockLLM


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FakeGraphStore:
    """Minimal in-memory stand-in for the three cache read accessors."""

    def __init__(
        self,
        chunk_texts: list[tuple[str, str]] | None = None,
        entity_rows: list[ChunkEntityRow] | None = None,
        rel_rows: list[ChunkRelationshipRow] | None = None,
    ) -> None:
        self.chunk_texts = chunk_texts or []
        self.entity_rows = entity_rows or []
        self.rel_rows = rel_rows or []

    async def get_document_chunk_texts(self, document_id: str) -> list[tuple[str, str]]:
        return self.chunk_texts

    async def get_entities_mentioned_in_chunks(self, chunk_ids: list[str]) -> list[ChunkEntityRow]:
        wanted = set(chunk_ids)
        return [r for r in self.entity_rows if r.chunk_id in wanted]

    async def get_relationships_for_chunks(
        self, chunk_ids: list[str]
    ) -> list[ChunkRelationshipRow]:
        wanted = set(chunk_ids)
        return [r for r in self.rel_rows if r.chunk_id in wanted]


class RecordingExtractor(ExtractionStrategy):
    """Inner extractor that records every call and returns a canned result."""

    def __init__(self, result: GraphData | None = None) -> None:
        self.calls: list[TextChunks] = []
        self.result = result or GraphData()

    async def extract(self, chunks: TextChunks, ontology: Ontology, ctx: Context) -> GraphData:
        self.calls.append(chunks)
        return self.result


@pytest.fixture
def ontology() -> Ontology:
    return Ontology()


@pytest.fixture
def ctx() -> Context:
    return Context()


def _chunk(text: str, index: int = 0, uid: str | None = None) -> TextChunk:
    kwargs = {"text": text, "index": index}
    if uid is not None:
        kwargs["uid"] = uid
    return TextChunk(**kwargs)


class TestConstructor:
    def test_rejects_empty_document_id(self):
        with pytest.raises(ValueError, match="document_id"):
            CachedChunkExtraction(RecordingExtractor(), FakeGraphStore(), "")

    def test_rejects_whitespace_document_id(self):
        with pytest.raises(ValueError, match="document_id"):
            CachedChunkExtraction(RecordingExtractor(), FakeGraphStore(), "   ")


class TestPrepare:
    async def test_prepares_the_inner_strategy(self):
        class Preparing(RecordingExtractor):
            prepared = 0

            async def prepare(self) -> None:
                self.prepared += 1

        inner = Preparing()
        await CachedChunkExtraction(inner, FakeGraphStore(), "doc").prepare()
        assert inner.prepared == 1

    async def test_an_inner_prepare_error_propagates(self):
        class Broken(RecordingExtractor):
            async def prepare(self) -> None:
                raise RuntimeError("client not configured")

        with pytest.raises(RuntimeError, match="client not configured"):
            await CachedChunkExtraction(Broken(), FakeGraphStore(), "doc").prepare()

    async def test_a_synchronous_inner_prepare_is_called(self):
        class SyncDuck:
            prepared = False

            def prepare(self) -> None:
                self.prepared = True

        inner = SyncDuck()
        await CachedChunkExtraction(inner, FakeGraphStore(), "doc").prepare()  # type: ignore[arg-type]
        assert inner.prepared


class TestSplit:
    async def test_all_chunks_cached_inner_never_called(self, ontology, ctx):
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha"), ("old-2", "beta")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="alice__person",
                    label="Person",
                    name="Alice",
                    type="Person",
                    description="Engineer",
                    source_chunk_ids=["old-1"],
                ),
                ChunkEntityRow(
                    chunk_id="old-2",
                    entity_id="acme__organization",
                    label="Organization",
                    name="Acme",
                    type="Organization",
                    source_chunk_ids=["old-2"],
                ),
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        new_chunks = TextChunks(chunks=[_chunk("alpha", 0, "new-1"), _chunk("beta", 1, "new-2")])
        result = await strategy.extract(new_chunks, ontology, ctx)

        assert inner.calls == []
        assert strategy.cached_chunk_count == 2
        assert strategy.extracted_chunk_count == 0
        assert {m.chunk_id for m in result.mentions} == {"new-1", "new-2"}
        assert {m.entity_id for m in result.mentions} == {
            "alice__person",
            "acme__organization",
        }
        by_id = {n.id: n for n in result.nodes}
        assert by_id["alice__person"].label == "Person"
        assert by_id["alice__person"].properties["source_chunk_ids"] == ["new-1"]
        assert by_id["alice__person"].properties["description"] == "Engineer"
        assert by_id["acme__organization"].properties["source_chunk_ids"] == ["new-2"]

    async def test_all_chunks_new_everything_extracted(self, ontology, ctx):
        store = FakeGraphStore(chunk_texts=[("old-1", "something else entirely")])
        node = GraphNode(id="e1", label="Person", properties={"name": "Bob"})
        inner = RecordingExtractor(GraphData(nodes=[node]))
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        new_chunks = TextChunks(chunks=[_chunk("alpha"), _chunk("beta", 1)])
        result = await strategy.extract(new_chunks, ontology, ctx)

        assert len(inner.calls) == 1
        assert [c.text for c in inner.calls[0].chunks] == ["alpha", "beta"]
        assert strategy.cached_chunk_count == 0
        assert strategy.extracted_chunk_count == 2
        assert result.nodes == [node]

    async def test_mixed_split_only_changed_chunk_extracted(self, ontology, ctx):
        store = FakeGraphStore(
            chunk_texts=[("old-1", "unchanged text")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="e-cached",
                    label="Person",
                    name="Cached",
                    source_chunk_ids=["old-1"],
                )
            ],
        )
        inner = RecordingExtractor(
            GraphData(nodes=[GraphNode(id="e-new", label="Person", properties={})])
        )
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        new_chunks = TextChunks(
            chunks=[_chunk("unchanged text", 0, "new-1"), _chunk("brand new", 1, "new-2")]
        )
        result = await strategy.extract(new_chunks, ontology, ctx)

        assert len(inner.calls) == 1
        assert [c.text for c in inner.calls[0].chunks] == ["brand new"]
        assert strategy.cached_chunk_count == 1
        assert strategy.extracted_chunk_count == 1
        ids = {n.id for n in result.nodes}
        assert ids == {"e-cached", "e-new"}

    async def test_empty_input_returns_empty_graph_data(self, ontology, ctx):
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, FakeGraphStore(), "doc-1")
        result = await strategy.extract(TextChunks(chunks=[]), ontology, ctx)
        assert inner.calls == []
        assert result.nodes == [] and result.mentions == [] and result.relationships == []
        assert strategy.cached_chunk_count == 0
        assert strategy.extracted_chunk_count == 0


class TestProvenanceRemap:
    async def test_own_old_ids_remap_other_docs_pass_through(self, ontology, ctx):
        """source_chunk_ids: this doc's cached old id → new uid; this doc's
        dropped old id → removed; other documents' chunk ids → unchanged."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "kept"), ("old-2", "dropped content")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="e1",
                    label="Person",
                    name="Alice",
                    source_chunk_ids=["old-1", "old-2", "other-doc-chunk"],
                )
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        new_chunks = TextChunks(
            chunks=[_chunk("kept", 0, "new-1"), _chunk("replacement", 1, "new-2")]
        )
        result = await strategy.extract(new_chunks, ontology, ctx)

        node = next(n for n in result.nodes if n.id == "e1")
        srcs = node.properties["source_chunk_ids"]
        assert "new-1" in srcs  # remapped
        assert "other-doc-chunk" in srcs  # passes through
        assert "old-1" not in srcs and "old-2" not in srcs  # old ids die

    async def test_duplicate_chunk_texts_all_get_mentions(self, ontology, ctx):
        """Two identical new chunks map to one old chunk — every new uid must
        get its own mention and appear in provenance (the server-side
        original collapsed these; the SDK port must not)."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "same text")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="e1",
                    label="Person",
                    name="Alice",
                    source_chunk_ids=["old-1"],
                )
            ],
        )
        strategy = CachedChunkExtraction(RecordingExtractor(), store, "doc-1")

        new_chunks = TextChunks(
            chunks=[_chunk("same text", 0, "new-1"), _chunk("same text", 1, "new-2")]
        )
        result = await strategy.extract(new_chunks, ontology, ctx)

        assert strategy.cached_chunk_count == 2
        assert {m.chunk_id for m in result.mentions} == {"new-1", "new-2"}
        node = next(n for n in result.nodes if n.id == "e1")
        assert set(node.properties["source_chunk_ids"]) == {"new-1", "new-2"}

    async def test_duplicate_old_chunk_texts_are_extracted_again(self, ontology, ctx):
        """Two identical old chunks may hold different extractions, so neither
        can stand in for the other: a text hit must not drop one of them."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "same text"), ("old-2", "same text")],
            entity_rows=[
                ChunkEntityRow(chunk_id="old-1", entity_id="e1", label="Person", name="Alice"),
                ChunkEntityRow(chunk_id="old-2", entity_id="e2", label="Person", name="Bob"),
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        new_chunks = TextChunks(
            chunks=[_chunk("same text", 0, "new-1"), _chunk("same text", 1, "new-2")]
        )
        await strategy.extract(new_chunks, ontology, ctx)

        assert strategy.cached_chunk_count == 0
        assert [[c.uid for c in call.chunks] for call in inner.calls] == [["new-1", "new-2"]]


class TestRelationshipRebuild:
    async def test_relationships_reemitted_with_remapped_provenance(self, ontology, ctx):
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="a",
                    label="Person",
                    name="A",
                    source_chunk_ids=["old-1"],
                ),
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="b",
                    label="Person",
                    name="B",
                    source_chunk_ids=["old-1"],
                ),
            ],
            rel_rows=[
                ChunkRelationshipRow(
                    chunk_id="old-1",
                    start_entity_id="a",
                    end_entity_id="b",
                    rel_type="KNOWS",
                    description="A knows B",
                    fact="(A, KNOWS, B)",
                    src_name="A",
                    tgt_name="B",
                )
            ],
        )
        strategy = CachedChunkExtraction(RecordingExtractor(), store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0, "new-1")]), ontology, ctx
        )

        assert len(result.relationships) == 1
        rel = result.relationships[0]
        assert rel.type == "RELATES"
        assert rel.start_node_id == "a" and rel.end_node_id == "b"
        assert rel.properties["rel_type"] == "KNOWS"
        assert rel.properties["fact"] == "(A, KNOWS, B)"
        assert rel.properties["source_chunk_ids"] == ["new-1"]
        assert "description_piece_count" not in rel.properties

    async def test_joined_description_keeps_its_piece_count(self, ontology, ctx):
        """A description a dedup merge joined is replayed with its piece
        count. Written without it, the edge write clears the count, and the
        next merge reads "A | B" as one piece and adds "B" again."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id=eid,
                    label="Person",
                    name=eid,
                    source_chunk_ids=["old-1"],
                )
                for eid in ("a", "b")
            ],
            rel_rows=[
                ChunkRelationshipRow(
                    chunk_id="old-1",
                    start_entity_id="a",
                    end_entity_id="b",
                    rel_type="KNOWS",
                    description="met at work | old friends",
                    description_piece_count=2,
                )
            ],
        )
        strategy = CachedChunkExtraction(RecordingExtractor(), store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0, "new-1")]), ontology, ctx
        )

        (rel,) = result.relationships
        assert rel.properties["description"] == "met at work | old friends"
        assert rel.properties["description_piece_count"] == 2

    async def test_relationship_between_same_pair_deduped(self, ontology, ctx):
        """Two cached chunks supporting the same (a, b) edge produce ONE
        relationship whose provenance lists both new uids."""
        rows = [
            ChunkEntityRow(
                chunk_id=cid,
                entity_id=eid,
                label="Person",
                name=eid,
                source_chunk_ids=[cid],
            )
            for cid in ("old-1", "old-2")
            for eid in ("a", "b")
        ]
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha"), ("old-2", "beta")],
            entity_rows=rows,
            rel_rows=[
                ChunkRelationshipRow(
                    chunk_id="old-1", start_entity_id="a", end_entity_id="b", rel_type="KNOWS"
                ),
                ChunkRelationshipRow(
                    chunk_id="old-2", start_entity_id="a", end_entity_id="b", rel_type="KNOWS"
                ),
            ],
        )
        strategy = CachedChunkExtraction(RecordingExtractor(), store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0, "new-1"), _chunk("beta", 1, "new-2")]),
            ontology,
            ctx,
        )

        assert len(result.relationships) == 1
        assert set(result.relationships[0].properties["source_chunk_ids"]) == {
            "new-1",
            "new-2",
        }

    async def test_distinct_facts_between_same_pair_kept(self, ontology, ctx):
        """Two facts between one pair are two edges, not one.

        Every edge is RELATES, so keying on the pair alone dropped the second
        fact from the rebuilt GraphData — and update()'s stale-edge sweep then
        deleted it from the graph. Each must keep its own properties and its
        remapped provenance, so the sweep sees both as supported.
        """
        rows = [
            ChunkEntityRow(
                chunk_id=cid,
                entity_id=eid,
                label="Person",
                name=eid,
                source_chunk_ids=[cid],
            )
            for cid in ("old-1", "old-2")
            for eid in ("alice", "acme")
        ]
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha"), ("old-2", "beta")],
            entity_rows=rows,
            rel_rows=[
                ChunkRelationshipRow(
                    chunk_id="old-1",
                    start_entity_id="alice",
                    end_entity_id="acme",
                    rel_type="WORKS_AT",
                    fact="(Alice, WORKS_AT, Acme)",
                ),
                ChunkRelationshipRow(
                    chunk_id="old-1",
                    start_entity_id="alice",
                    end_entity_id="acme",
                    rel_type="FOUNDED",
                    fact="(Alice, FOUNDED, Acme)",
                ),
                ChunkRelationshipRow(
                    chunk_id="old-2",
                    start_entity_id="alice",
                    end_entity_id="acme",
                    rel_type="FOUNDED",
                    fact="(Alice, FOUNDED, Acme)",
                ),
            ],
        )
        strategy = CachedChunkExtraction(RecordingExtractor(), store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0, "new-1"), _chunk("beta", 1, "new-2")]),
            ontology,
            ctx,
        )

        by_type = {r.properties["rel_type"]: r.properties for r in result.relationships}
        assert set(by_type) == {"WORKS_AT", "FOUNDED"}
        assert by_type["WORKS_AT"]["fact"] == "(Alice, WORKS_AT, Acme)"
        assert by_type["WORKS_AT"]["source_chunk_ids"] == ["new-1"]
        assert by_type["FOUNDED"]["fact"] == "(Alice, FOUNDED, Acme)"
        assert by_type["FOUNDED"]["source_chunk_ids"] == ["new-1", "new-2"]

    async def test_missing_rel_type_rows_fold_together(self, ontology, ctx):
        """None and "" are one key, as in the store's coalesce(rel_type, '')."""
        rows = [
            ChunkEntityRow(
                chunk_id=cid,
                entity_id=eid,
                label="Person",
                name=eid,
                source_chunk_ids=[cid],
            )
            for cid in ("old-1", "old-2")
            for eid in ("a", "b")
        ]
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha"), ("old-2", "beta")],
            entity_rows=rows,
            rel_rows=[
                ChunkRelationshipRow(
                    chunk_id="old-1", start_entity_id="a", end_entity_id="b", rel_type=None
                ),
                ChunkRelationshipRow(
                    chunk_id="old-2", start_entity_id="a", end_entity_id="b", rel_type=""
                ),
            ],
        )
        strategy = CachedChunkExtraction(RecordingExtractor(), store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0, "new-1"), _chunk("beta", 1, "new-2")]),
            ontology,
            ctx,
        )

        assert len(result.relationships) == 1
        assert result.relationships[0].properties["source_chunk_ids"] == ["new-1", "new-2"]


class TestLabelLessEntity:
    async def test_label_less_entity_falls_back_to_extraction(self, ontology, ctx):
        """A stored entity with no concrete label cannot be re-emitted:
        writing it would mint a duplicate node, and skipping it makes the
        pipeline's quality filter drop its relationships, which the
        post-cutover sweep then deletes. Rebuild must give way to real
        extraction rather than lose edges."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="ghost",
                    label=None,
                    name="Ghost",
                    source_chunk_ids=["old-1"],
                )
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(TextChunks(chunks=[_chunk("alpha", 0, "new-1")]), ontology, ctx)

        assert len(inner.calls) == 1
        assert [c.uid for c in inner.calls[0].chunks] == ["new-1"]
        assert strategy.cached_chunk_count == 0
        assert strategy.extracted_chunk_count == 1

    async def test_relationship_endpoint_not_mentioned_falls_back(self, ontology, ctx):
        """A stored edge whose endpoint no cached chunk mentions cannot be
        re-emitted: IngestionPipeline._filter_quality drops relationships
        whose endpoints are absent from the same batch, so the rebuilt
        provenance would never land and the post-cutover sweep would then
        delete an edge the unchanged chunk still supports."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="known",
                    label="Person",
                    name="Known",
                    source_chunk_ids=["old-1"],
                )
            ],
            rel_rows=[
                ChunkRelationshipRow(
                    chunk_id="old-1",
                    start_entity_id="known",
                    end_entity_id="stranger",  # never mentioned by old-1
                    rel_type="knows",
                )
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(TextChunks(chunks=[_chunk("alpha", 0, "new-1")]), ontology, ctx)

        assert len(inner.calls) == 1
        assert strategy.cached_chunk_count == 0
        assert strategy.extracted_chunk_count == 1

    async def test_relationship_with_both_endpoints_mentioned_is_cached(self, ontology, ctx):
        """The guard must not fire on the normal case."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id=eid,
                    label="Person",
                    name=eid,
                    source_chunk_ids=["old-1"],
                )
                for eid in ("a", "b")
            ],
            rel_rows=[
                ChunkRelationshipRow(
                    chunk_id="old-1",
                    start_entity_id="a",
                    end_entity_id="b",
                    rel_type="knows",
                )
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0, "new-1")]), ontology, ctx
        )

        assert inner.calls == []
        assert strategy.cached_chunk_count == 1
        assert len(result.relationships) == 1
        assert result.relationships[0].properties["source_chunk_ids"] == ["new-1"]


class TestFailOpen:
    async def test_chunk_lookup_failure_extracts_everything(self, ontology, ctx):
        store = FakeGraphStore()
        store.get_document_chunk_texts = AsyncMock(side_effect=RuntimeError("boom"))
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(
            TextChunks(chunks=[_chunk("alpha"), _chunk("beta", 1)]), ontology, ctx
        )

        assert len(inner.calls) == 1
        assert len(inner.calls[0].chunks) == 2
        assert strategy.cached_chunk_count == 0
        assert strategy.extracted_chunk_count == 2

    async def test_cache_rebuild_failure_falls_back_to_extraction(self, ontology, ctx):
        store = FakeGraphStore(chunk_texts=[("old-1", "alpha")])
        store.get_entities_mentioned_in_chunks = AsyncMock(side_effect=RuntimeError("boom"))
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0), _chunk("beta", 1)]), ontology, ctx
        )

        # Both the changed chunk AND the failed cached chunk get extracted.
        assert len(inner.calls) == 1
        assert sorted(c.text for c in inner.calls[0].chunks) == ["alpha", "beta"]
        assert strategy.cached_chunk_count == 0
        assert strategy.extracted_chunk_count == 2

    async def test_stats_reset_between_calls(self, ontology, ctx):
        store = FakeGraphStore(chunk_texts=[("old-1", "alpha")])
        strategy = CachedChunkExtraction(RecordingExtractor(), store, "doc-1")

        await strategy.extract(TextChunks(chunks=[_chunk("alpha")]), ontology, ctx)
        assert (strategy.cached_chunk_count, strategy.extracted_chunk_count) == (1, 0)

        await strategy.extract(TextChunks(chunks=[_chunk("other")]), ontology, ctx)
        assert (strategy.cached_chunk_count, strategy.extracted_chunk_count) == (0, 1)


class TestMerge:
    async def test_entity_in_cached_and_extracted_chunk_unions_provenance(self, ontology, ctx):
        """Same entity in an unchanged chunk (cached) and a changed chunk
        (extracted): fresh properties win, provenance is the union, and so
        are the descriptions — both chunks are in the new version."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "unchanged")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="e1",
                    label="Person",
                    name="Alice",
                    description="Old description",
                    source_chunk_ids=["old-1"],
                )
            ],
        )
        fresh = GraphData(
            nodes=[
                GraphNode(
                    id="e1",
                    label="Person",
                    properties={
                        "name": "Alice",
                        "description": "New description",
                        "source_chunk_ids": ["new-2"],
                    },
                )
            ],
            mentions=[EntityMention(chunk_id="new-2", entity_id="e1")],
        )
        strategy = CachedChunkExtraction(RecordingExtractor(fresh), store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("unchanged", 0, "new-1"), _chunk("changed", 1, "new-2")]),
            ontology,
            ctx,
        )

        assert len(result.nodes) == 1
        node = result.nodes[0]
        assert node.properties["name"] == "Alice"
        # One string holds both pieces; no list beside it.
        assert node.properties["description"] == "Old description | New description"
        assert "descriptions" not in node.properties
        assert set(node.properties["source_chunk_ids"]) == {"new-1", "new-2"}  # union
        assert {m.chunk_id for m in result.mentions} == {"new-1", "new-2"}

    def test_a_chunk_an_earlier_version_mentioned_is_extracted_again(self):
        """Its edge never recorded what the chunk said; copied, the new edge
        would claim to while holding nothing."""
        rows = [
            ChunkEntityRow(chunk_id="old", entity_id="alice", label="Person", recorded=False),
            ChunkEntityRow(chunk_id="kept", entity_id="bob", label="Person"),
        ]
        assert CachedChunkExtraction._usable_chunks(["old", "kept"], rows, []) == {"kept"}

    def test_a_fresh_description_is_added_to_a_cached_list(self):
        """A cached part from a graph an earlier version wrote can hand a
        ``descriptions`` list, which the store reads before ``description``:
        overlaid, the fresh description never reached the node. The merge
        keeps every piece in the one string and drops the list."""
        cached = GraphData(
            nodes=[
                GraphNode(
                    id="e1",
                    label="Person",
                    properties={"description": "CEO | Founder", "descriptions": ["CEO", "Founder"]},
                )
            ]
        )
        fresh = GraphData(
            nodes=[GraphNode(id="e1", label="Person", properties={"description": "Investor"})]
        )
        (node,) = CachedChunkExtraction._merge([cached, fresh]).nodes
        assert node.properties["description"] == "CEO | Founder | Investor"
        assert "descriptions" not in node.properties

    async def test_extracted_entities_and_relations_pass_through(self, ontology, ctx):
        from graphrag_sdk.core.models import ExtractedEntity

        fresh = GraphData(
            extracted_entities=[ExtractedEntity(name="Alice", type="Person")],
        )
        strategy = CachedChunkExtraction(RecordingExtractor(fresh), FakeGraphStore(), "doc-1")
        result = await strategy.extract(TextChunks(chunks=[_chunk("anything")]), ontology, ctx)
        assert len(result.extracted_entities) == 1


class TestGraphStoreCacheAccessors:
    """Unit tests for the three GraphStore read accessors backing the cache."""

    @pytest.fixture
    def graph_store(self, mock_connection):
        return GraphStore(mock_connection)

    async def test_get_document_chunk_texts_filters_bad_rows(self, graph_store, mock_connection):
        from unittest.mock import MagicMock

        mock_connection.query = AsyncMock(
            return_value=MagicMock(
                result_set=[
                    ["c1", "hello"],
                    [None, "orphan text"],  # missing id → skipped
                    ["c2", None],  # missing text → skipped
                    ["c3", 42],  # non-string text → skipped
                ]
            )
        )
        rows = await graph_store.get_document_chunk_texts("doc-1")
        assert rows == [("c1", "hello")]
        cypher = mock_connection.query.call_args[0][0]
        assert "PART_OF" in cypher and "c.text" in cypher

    async def test_get_entities_mentioned_in_chunks_maps_rows(self, graph_store, mock_connection):
        from unittest.mock import MagicMock

        mock_connection.query = AsyncMock(
            return_value=MagicMock(
                result_set=[
                    [
                        "c1",
                        "alice__person",
                        ["Person", "__Entity__"],
                        "Alice",
                        "Person",
                        "Engineer | Founder | Acme",
                        ["c1", "x"],
                        [3, 8],
                        ["Engineer", "Founder | Acme"],
                        False,
                        [["badge_number", 1000000000001]],
                        False,
                    ],
                    ["c1", None, ["Person"], "NoId", None, None, [], [], None, True, None, False],
                ]
            )
        )
        rows = await graph_store.get_entities_mentioned_in_chunks(["c1"])
        assert len(rows) == 1
        row = rows[0]
        assert row.entity_id == "alice__person"
        assert row.label == "Person"  # __Entity__ filtered out
        assert row.source_chunk_ids == ["c1", "x"]
        # What this chunk's own edge holds — not the entity's description.
        # An earlier version's list: each item one piece, its "|" made " ¦ ".
        assert row.description == "Engineer | Founder | Acme" and row.spans == [3, 8]
        assert row.descriptions == ["Engineer", "Founder \u00a6 Acme"]
        # An earlier version wrote this edge: it never recorded what the chunk said.
        assert row.recorded is False
        # A later attribute backfill can add evidence without claiming the older
        # edge recorded everything.
        assert row.attributes == [("badge_number", 1000000000001)]
        assert row.attributes_recorded is False
        assert "said_version" in mock_connection.query.call_args[0][0]
        cypher = mock_connection.query.call_args[0][0]
        assert "m.description" in cypher and "e.description" not in cypher

    async def test_get_entities_label_none_when_no_concrete_label(
        self, graph_store, mock_connection
    ):
        """No fallback to e.type: a MERGE on a label the node doesn't carry
        would mint a duplicate node — the consumer must skip the node write
        (label=None triggers CachedChunkExtraction's skip guard)."""
        from unittest.mock import MagicMock

        mock_connection.query = AsyncMock(
            return_value=MagicMock(
                result_set=[
                    ["c1", "e1", ["__Entity__"], "X", "Widget", None, None, None, None, True,
                     None, False]
                ]
            )
        )
        rows = await graph_store.get_entities_mentioned_in_chunks(["c1"])
        assert rows[0].label is None

    async def test_get_relationships_for_chunks_maps_rows(self, graph_store, mock_connection):
        from unittest.mock import MagicMock

        mock_connection.query = AsyncMock(
            return_value=MagicMock(
                result_set=[
                    # Edge supported by c1 and an out-of-batch chunk: one row
                    # per matching cid, foreign provenance ignored.
                    ["a", "b", "KNOWS", "desc | more", "fact", "A", "B", ["c1", "other"], 2],
                    [None, "b", "KNOWS", None, None, None, None, ["c1"], None],  # skipped
                ]
            )
        )
        rows = await graph_store.get_relationships_for_chunks(["c1"])
        assert len(rows) == 1
        assert rows[0].chunk_id == "c1"
        assert rows[0].start_entity_id == "a"
        assert rows[0].rel_type == "KNOWS"
        assert rows[0].description_piece_count == 2
        cypher = mock_connection.query.call_args[0][0]
        assert "RELATES" in cypher and "source_chunk_ids" in cypher
        assert "r.description_piece_count" in cypher
        # Single edge scan per batch — no per-chunk UNWIND re-scan.
        assert "UNWIND" not in cypher

    async def test_get_relationships_one_row_per_matching_chunk(self, graph_store, mock_connection):
        from unittest.mock import MagicMock

        mock_connection.query = AsyncMock(
            return_value=MagicMock(
                result_set=[
                    # A count that is not a number is not trusted.
                    ["a", "b", "KNOWS", None, None, None, None, ["c1", "c2", "foreign"], "2"],
                ]
            )
        )
        rows = await graph_store.get_relationships_for_chunks(["c1", "c2"])
        assert {(r.chunk_id, r.start_entity_id, r.end_entity_id) for r in rows} == {
            ("c1", "a", "b"),
            ("c2", "a", "b"),
        }
        assert {r.description_piece_count for r in rows} == {None}

    async def test_scalar_where_list_expected_treated_as_empty(self, graph_store, mock_connection):
        """Tampered graphs may hold a scalar where a list is expected —
        it must not iterate as characters into bogus labels/provenance."""
        from unittest.mock import MagicMock

        mock_connection.query = AsyncMock(
            return_value=MagicMock(
                result_set=[
                    ["c1", "e1", "Person", "Alice", "Person", None, "abc", "xy", "z", True,
                     "not an array", False]
                ]
            )
        )
        rows = await graph_store.get_entities_mentioned_in_chunks(["c1"])
        assert len(rows) == 1
        assert rows[0].label is None  # scalar labels → no concrete label
        assert rows[0].source_chunk_ids == []  # "abc" must not become ['a','b','c']
        assert rows[0].spans == []
        assert rows[0].attributes == []

    async def test_relationship_scalar_provenance_skipped(self, graph_store, mock_connection):
        from unittest.mock import MagicMock

        mock_connection.query = AsyncMock(
            return_value=MagicMock(
                result_set=[
                    ["a", "b", "KNOWS", None, None, None, None, "c1", None],  # scalar → skipped
                    ["a", "b", "KNOWS", None, None, None, None, ["c1"], None],
                ]
            )
        )
        rows = await graph_store.get_relationships_for_chunks(["c1"])
        assert len(rows) == 1
        assert rows[0].chunk_id == "c1"

    async def test_empty_chunk_ids_no_query(self, graph_store, mock_connection):
        assert await graph_store.get_entities_mentioned_in_chunks([]) == []
        assert await graph_store.get_relationships_for_chunks([]) == []
        mock_connection.query.assert_not_called()


# ── Integration: real FalkorDB (RUN_INTEGRATION=1) ───────────────


def _first_n_chars_stable(part1: str, size: int) -> str:
    """Sanity helper: ensure part1 is exactly ``size`` chars so FixedSize
    chunking yields a byte-identical first chunk across updates."""
    assert len(part1) == size, f"part1 must be exactly {size} chars, got {len(part1)}"
    return part1


class _ChunkScriptedLLM(MockLLM):
    """Step-2 LLM that answers by the chunk a prompt carries, not by call order.

    ``GraphExtraction`` sends every chunk's step-2 prompt through
    ``abatch_invoke``, which runs each call on a worker thread, so which
    chunk reaches ``invoke`` first changes from run to run. The ``scripted_llm``
    fixture answers in call order, so with two chunks per document it handed
    chunk 1's entities to chunk 2 on some runs, and the update then
    orphan-cleaned them along with chunk 2.

    ``script`` maps a phrase found in exactly one chunk to that chunk's
    answers, one per extraction, in order. A call for a chunk with no answer
    left (an update extracting the unchanged chunk again) or for no single
    known chunk is recorded in ``unexpected_calls`` and raises. The raise alone
    does not fail a test: ``ainvoke`` retries it, ``abatch_invoke`` turns it
    into a failed chunk and extraction keeps the step-1 entities. So each test
    asserts ``unexpected_calls`` is empty.

    ``relationships`` maps the same phrases to the ``(source, type, target)``
    facts each of that chunk's answers carries; a chunk left out has none.
    """

    def __init__(
        self,
        script: dict[str, list[list[tuple[str, str, str]]]],
        relationships: dict[str, list[tuple[str, str, str]]] | None = None,
    ) -> None:
        super().__init__(strict=True)
        relationships = relationships or {}
        assert relationships.keys() <= script.keys(), "relationships for an unscripted chunk"
        self._answers = {
            phrase: [
                json.dumps(
                    {
                        "entities": [
                            {"name": n, "type": t, "description": d} for (n, t, d) in entities
                        ],
                        "relationships": [
                            {"source": s, "target": o, "type": r, "description": f"{s} {r} {o}"}
                            for (s, r, o) in relationships.get(phrase, [])
                        ],
                    }
                )
                for entities in answers
            ]
            for phrase, answers in script.items()
        }
        # invoke() runs on abatch_invoke's worker threads.
        self._lock = threading.Lock()
        self.unexpected_calls: list[str] = []

    @property
    def unused_answers(self) -> dict[str, int]:
        with self._lock:
            return {phrase: len(left) for phrase, left in self._answers.items() if left}

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        with self._lock:
            phrases = [phrase for phrase in self._answers if phrase in prompt]
            if len(phrases) == 1 and self._answers[phrases[0]]:
                return LLMResponse(content=self._answers[phrases[0]].pop(0))
            call = f"{phrases[0]!r} again" if len(phrases) == 1 else f"chunk matching {phrases}"
            self.unexpected_calls.append(call)
        raise AssertionError(f"unscripted LLM call: {call}")


@pytest.mark.asyncio
@pytest.mark.integration
class TestCachedUpdateIntegration:
    """End-to-end proof against real FalkorDB. The scripted LLM answers each
    chunk only as many times as the test expects it to be extracted and
    records any other call, which the tests assert never happened: passing
    tests ARE the proof that caching skips extraction."""

    CHUNK = 64

    def _texts(self):
        # part1 is padded to exactly CHUNK chars → chunk 1 is byte-identical
        # across both versions; only chunk 2 changes. FixedSizeChunking cuts
        # pure character windows without stripping, so padding is stable.
        part1 = _first_n_chars_stable(
            "Alice works at Acme Corporation with her colleague Bob today.".ljust(self.CHUNK, "|"),
            self.CHUNK,
        )
        v1 = part1 + "Carol manages the Berlin office of Acme Corporation."
        v2 = part1 + "Dave now manages the Munich office of Acme Corporation."
        return v1, v2

    def _chunker(self):
        from graphrag_sdk.ingestion.chunking_strategies.fixed_size import (
            FixedSizeChunking,
        )

        return FixedSizeChunking(chunk_size=self.CHUNK, chunk_overlap=0)

    async def test_cached_update_skips_llm_for_unchanged_chunk(self, real_falkordb_rag_factory):
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        v1, v2 = self._texts()
        # One answer per chunk: the ingest extracts chunk 1 and chunk 2, the
        # update only the changed chunk 2. Extracting chunk 1 again is
        # recorded as unexpected.
        llm = _ChunkScriptedLLM(
            {
                "Alice works": [
                    [
                        ("Alice", "Person", "Engineer at Acme"),
                        ("Acme Corporation", "Organization", "Tech company"),
                    ]
                ],
                "Carol manages": [[("Carol", "Person", "Manager in Berlin")]],
                "Dave now manages": [[("Dave", "Person", "Manager in Munich")]],
            }
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=ExactMatchResolution())

        await rag.ingest(text=v1, document_id="doc-cache", chunker=self._chunker())

        result = await rag.update(
            text=v2,
            document_id="doc-cache",
            chunker=self._chunker(),
            cache_unchanged_chunks=True,
        )

        assert llm.unexpected_calls == [], "the LLM was called for an already-extracted chunk"
        assert result.no_op is False
        assert result.metadata["cache_stats"] == {
            "cached_chunks": 1,
            "extracted_chunks": 1,
        }

        # Entity from the unchanged chunk survives; entity from the replaced
        # chunk is orphan-cleaned; new entity present.
        async def count(name):
            r = await rag._graph_store.query_raw(
                "MATCH (e:__Entity__) WHERE e.name = $n RETURN count(e)", {"n": name}
            )
            return r.result_set[0][0] if r.result_set else 0

        assert await count("Alice") == 1, "unchanged-chunk entity must survive"
        assert await count("Carol") == 0, "replaced-chunk entity must be orphan-cleaned"
        assert await count("Dave") == 1, "new-chunk entity must be extracted"

        # Provenance: Alice's mention edges must point only at LIVE chunks.
        r = await rag._graph_store.query_raw(
            "MATCH (e:__Entity__ {name: 'Alice'})-[:MENTIONED_IN]->(c:Chunk) RETURN collect(c.id)"
        )
        alice_srcs = r.result_set[0][0] or []
        r = await rag._graph_store.query_raw(
            "MATCH (:Document {id: 'doc-cache'})-[:PART_OF]->(c:Chunk) RETURN collect(c.id)"
        )
        live_chunk_ids = set(r.result_set[0][0] or [])
        assert alice_srcs, "Alice must retain chunk provenance"
        assert set(alice_srcs) <= live_chunk_ids, (
            f"stale provenance survived the update: {set(alice_srcs) - live_chunk_ids}"
        )

        # Alice's MENTIONED_IN edge must target a live chunk.
        r = await rag._graph_store.query_raw(
            "MATCH (e:__Entity__ {name: 'Alice'})-[:MENTIONED_IN]->(c:Chunk) RETURN collect(c.id)"
        )
        assert set(r.result_set[0][0] or []) <= live_chunk_ids

    async def test_manually_deleted_entity_not_resurrected(self, real_falkordb_rag_factory):
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        v1, v2 = self._texts()
        llm = _ChunkScriptedLLM(
            {
                "Alice works": [[("Alice", "Person", "Engineer"), ("Bob", "Person", "Colleague")]],
                "Carol manages": [[("Carol", "Person", "Manager")]],
                "Dave now manages": [[("Dave", "Person", "Manager")]],
            }
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=ExactMatchResolution())
        await rag.ingest(text=v1, document_id="doc-del", chunker=self._chunker())

        # Curate: manually delete Bob from the graph.
        await rag._graph_store.query_raw(
            "MATCH (e:__Entity__) WHERE e.name = 'Bob' DETACH DELETE e"
        )

        await rag.update(
            text=v2,
            document_id="doc-del",
            chunker=self._chunker(),
            cache_unchanged_chunks=True,
        )

        assert llm.unexpected_calls == [], "the LLM was called for an already-extracted chunk"
        r = await rag._graph_store.query_raw(
            "MATCH (e:__Entity__) WHERE e.name = 'Bob' RETURN count(e)"
        )
        assert r.result_set[0][0] == 0, (
            "cached update must respect manual deletion, not resurrect Bob"
        )
        # But Alice (also from the unchanged chunk, not deleted) survives.
        r = await rag._graph_store.query_raw(
            "MATCH (e:__Entity__) WHERE e.name = 'Alice' RETURN count(e)"
        )
        assert r.result_set[0][0] == 1

    async def test_default_off_extracts_all_chunks(self, real_falkordb_rag_factory):
        """cache_unchanged_chunks defaults to False → both chunks hit the
        LLM on update (4 scripted responses, all consumed)."""
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        v1, v2 = self._texts()
        llm = _ChunkScriptedLLM(
            {
                "Alice works": [
                    [("Alice", "Person", "Engineer")],
                    [("Alice", "Person", "Engineer")],
                ],
                "Carol manages": [[("Carol", "Person", "Manager")]],
                "Dave now manages": [[("Dave", "Person", "Manager")]],
            }
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=ExactMatchResolution())
        await rag.ingest(text=v1, document_id="doc-off", chunker=self._chunker())

        result = await rag.update(text=v2, document_id="doc-off", chunker=self._chunker())

        assert llm.unexpected_calls == []
        assert llm.unused_answers == {}
        assert "cache_stats" not in result.metadata
        r = await rag._graph_store.query_raw(
            "MATCH (e:__Entity__) WHERE e.name = 'Dave' RETURN count(e)"
        )
        assert r.result_set[0][0] == 1

    async def test_no_op_short_circuit_unaffected(self, real_falkordb_rag_factory):
        """An unchanged re-``update()`` short-circuits on the stored hash.

        The hash is only stamped when every write completed, and a chunk
        whose extraction failed counts as incomplete — so step-1 NER is
        stubbed: the default GLiNER extractor cannot load its tokenizer on
        every CI runner, which would withhold the hash and fail this test
        for a reason unrelated to caching. Step 2 still runs the scripted
        LLM, as in the sibling tests.
        """
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import (
            EntityExtractor,
        )
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import (
            GraphExtraction,
        )
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        class _NoLocalNER(EntityExtractor):
            async def extract_entities(self, text, entity_types, source_chunk_id):
                return []

        v1, _ = self._texts()
        llm = _ChunkScriptedLLM(
            {
                "Alice works": [[("Alice", "Person", "Engineer")]],
                "Carol manages": [[("Carol", "Person", "Manager")]],
            }
        )
        extractor = GraphExtraction(llm, entity_extractor=_NoLocalNER())
        rag = real_falkordb_rag_factory(llm=llm, resolver=ExactMatchResolution())
        await rag.ingest(
            text=v1, document_id="doc-noop", chunker=self._chunker(), extractor=extractor
        )

        result = await rag.update(
            text=v1,
            document_id="doc-noop",
            chunker=self._chunker(),
            cache_unchanged_chunks=True,
            extractor=extractor,
        )
        assert result.no_op is True

    async def test_cached_update_keeps_every_fact_between_one_pair(self, real_falkordb_rag_factory):
        """Two facts between Alice and Acme in the unchanged chunk both
        survive a cached update instead of one being swept as stale (#361)."""
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import (
            EntityExtractor,
        )
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import (
            GraphExtraction,
        )
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        class _NoLocalNER(EntityExtractor):
            async def extract_entities(self, text, entity_types, source_chunk_id):
                return []

        alice_acme = [
            ("Alice", "Person", "Engineer"),
            ("Acme Corporation", "Organization", "Tech company"),
        ]
        llm = _ChunkScriptedLLM(
            {
                "Alice works": [alice_acme],
                "Carol manages": [alice_acme + [("Carol", "Person", "Manager")]],
                "Dave now manages": [[("Dave", "Person", "Manager")]],
            },
            relationships={
                "Alice works": [
                    ("Alice", "WORKS_AT", "Acme Corporation"),
                    ("Alice", "FOUNDED", "Acme Corporation"),
                ],
                "Carol manages": [("Alice", "ADVISES", "Acme Corporation")],
            },
        )
        extractor = GraphExtraction(llm, entity_extractor=_NoLocalNER())
        rag = real_falkordb_rag_factory(llm=llm, resolver=ExactMatchResolution())
        v1, v2 = self._texts()

        async def facts():
            r = await rag._graph_store.query_raw(
                "MATCH (:__Entity__ {name: 'Alice'})-[r:RELATES]->"
                "(:__Entity__ {name: 'Acme Corporation'}) RETURN r.rel_type ORDER BY r.rel_type"
            )
            return [row[0] for row in r.result_set]

        await rag.ingest(
            text=v1, document_id="doc-facts", chunker=self._chunker(), extractor=extractor
        )
        assert await facts() == ["ADVISES", "FOUNDED", "WORKS_AT"]

        result = await rag.update(
            text=v2,
            document_id="doc-facts",
            chunker=self._chunker(),
            cache_unchanged_chunks=True,
            extractor=extractor,
        )

        assert llm.unexpected_calls == [], "the LLM was called for an already-extracted chunk"
        assert result.metadata["cache_stats"]["cached_chunks"] == 1
        assert await facts() == ["FOUNDED", "WORKS_AT"]


class TestSelfMappingGuard:
    """A chunk must never be treated as its own cache entry.

    ``update()`` writes new chunks under a pending document id, so its read
    set (``resolved_id``) and write set are disjoint and this cannot fire
    today. But the pipeline persists chunks in Step 3 *before* extraction
    runs in Step 4, and ``CachedChunkExtraction`` is publicly exported — so
    any caller whose read id equals the id being written (e.g. wiring it
    into ``ingest()``) would read back the chunks just written.

    Each chunk would then hash to itself, the rebuild would find no mentions
    for a chunk nothing has been extracted from yet, and the strategy would
    return empty ``GraphData`` while reporting a cache hit. No exception is
    raised, so the fail-open path cannot catch it: entities vanish silently.
    """

    async def test_self_referential_chunk_is_extracted_not_cached(self, ontology, ctx):
        # Store returns the SAME uid the pipeline is writing, with no
        # extracted entities behind it yet.
        store = FakeGraphStore(chunk_texts=[("new-1", "alpha")], entity_rows=[])
        inner = RecordingExtractor(
            result=GraphData(
                nodes=[GraphNode(id="alice__person", label="Person", properties={"name": "Alice"})],
                mentions=[EntityMention(chunk_id="new-1", entity_id="alice__person")],
            )
        )
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0, "new-1")]), ontology, ctx
        )

        assert strategy.cached_chunk_count == 0, "chunk was cached against itself"
        assert strategy.extracted_chunk_count == 1
        assert len(inner.calls) == 1, "extractor was skipped — entities would be lost"
        assert [n.id for n in result.nodes] == ["alice__person"]
        assert len(result.mentions) == 1

    async def test_genuine_old_chunk_still_cached_alongside_self_reference(self, ontology, ctx):
        """The guard must drop only the self-reference, not real cache hits."""
        store = FakeGraphStore(
            chunk_texts=[("new-1", "alpha"), ("old-2", "beta")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-2",
                    entity_id="acme__organization",
                    label="Organization",
                    name="Acme",
                    type="Organization",
                    source_chunk_ids=["old-2"],
                ),
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("alpha", 0, "new-1"), _chunk("beta", 1, "new-2")]),
            ontology,
            ctx,
        )

        assert strategy.cached_chunk_count == 1
        assert strategy.extracted_chunk_count == 1
        assert [c.text for c in inner.calls[0].chunks] == ["alpha"]
        assert [n.id for n in result.nodes] == ["acme__organization"]
        # Provenance for the cached chunk is remapped onto the new uid.
        assert result.nodes[0].properties["source_chunk_ids"] == ["new-2"]


class TestInfrastructureErrorsPropagate:
    """Fail-open covers a cache that can't answer, not a graph that isn't there.

    Extraction only needs the LLM, so on an unreachable graph it succeeds and
    bills in full, then the write phase hits the same dead connection and
    fails anyway. The error is better raised before that spend.
    """

    async def test_lookup_database_error_propagates(self, ontology, ctx):
        store = FakeGraphStore()

        async def _boom(document_id):
            raise DatabaseUnavailableError("connection refused")

        store.get_document_chunk_texts = _boom
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        with pytest.raises(DatabaseUnavailableError):
            await strategy.extract(TextChunks(chunks=[_chunk("a")]), ontology, ctx)
        assert inner.calls == [], "extraction must not run once the graph is unreachable"

    async def test_rejected_query_falls_open(self, ontology, ctx):
        """A *rejected* query is not an outage. The server answered, so the
        write phase will work and full extraction is the correct fallback —
        otherwise a cache-only query the server dislikes would break an
        update that ``cache_unchanged_chunks=False`` handles fine."""
        store = FakeGraphStore()

        async def _boom(document_id):
            raise DatabaseError("syntax error near 'any'")

        store.get_document_chunk_texts = _boom
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(TextChunks(chunks=[_chunk("a")]), ontology, ctx)
        assert len(inner.calls) == 1
        assert strategy.cached_chunk_count == 0

    async def test_lookup_budget_error_propagates(self, ontology, ctx):
        store = FakeGraphStore()

        async def _boom(document_id):
            raise LatencyBudgetExceededError("out of time")

        store.get_document_chunk_texts = _boom
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        with pytest.raises(LatencyBudgetExceededError):
            await strategy.extract(TextChunks(chunks=[_chunk("a")]), ontology, ctx)
        assert inner.calls == []

    async def test_rebuild_database_error_propagates(self, ontology, ctx):
        """Same rule at the second fallback, which runs after a cache hit."""
        store = FakeGraphStore(chunk_texts=[("old-1", "a")])

        async def _boom(chunk_ids):
            raise DatabaseUnavailableError("connection reset")

        store.get_entities_mentioned_in_chunks = _boom
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        with pytest.raises(DatabaseUnavailableError):
            await strategy.extract(TextChunks(chunks=[_chunk("a", uid="new-1")]), ontology, ctx)
        assert inner.calls == []

    async def test_rebuild_rejected_query_falls_open(self, ontology, ctx):
        """Same distinction at the rebuild step."""
        store = FakeGraphStore(chunk_texts=[("old-1", "a")])

        async def _boom(chunk_ids):
            raise DatabaseError("unknown function 'any'")

        store.get_entities_mentioned_in_chunks = _boom
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(TextChunks(chunks=[_chunk("a", uid="new-1")]), ontology, ctx)
        assert len(inner.calls) == 1
        assert strategy.cached_chunk_count == 0
        assert strategy.extracted_chunk_count == 1

    async def test_other_errors_still_fail_open(self, ontology, ctx):
        """A cache that merely misbehaves must not block the update."""
        store = FakeGraphStore()

        async def _boom(document_id):
            raise ValueError("malformed row")

        store.get_document_chunk_texts = _boom
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(TextChunks(chunks=[_chunk("a")]), ontology, ctx)
        assert len(inner.calls) == 1, "fail-open path must still extract"
        assert strategy.cached_chunk_count == 0


class TestMergePreservesExtractionReport:
    """Review finding: ``_merge`` rebuilt ``GraphData`` field-by-field, so the
    inner strategy's ``chunks_attempted`` / ``failed_chunks`` never reached
    ``update()``. The cached part reports nothing attempted; the fresh part's
    numbers must come through unchanged."""

    def test_report_fields_are_summed_across_parts(self):
        cached = GraphData(nodes=[], relationships=[])
        fresh = GraphData(
            nodes=[],
            relationships=[],
            chunks_attempted=3,
            chunks_skipped=2,
            failed_chunks=["n1"],
            relation_failed_chunks=["n2"],
        )
        merged = CachedChunkExtraction._merge([cached, fresh])
        assert merged.chunks_attempted == 3
        assert merged.chunks_skipped == 2
        assert merged.failed_chunks == ["n1"]
        assert merged.relation_failed_chunks == ["n2"]
        assert merged.extraction_failed is False

    def test_total_failure_survives_merge(self):
        cached = GraphData(nodes=[], relationships=[])
        fresh = GraphData(chunks_attempted=2, failed_chunks=["n1", "n2"])
        merged = CachedChunkExtraction._merge([cached, fresh])
        assert merged.extraction_failed is True


class TestRelationshipMergeUnion:
    """A fact carried by both a cached and a freshly extracted chunk must
    survive as ONE edge with both provenances.

    ExactMatchResolution keys relationships on (start, type, end), keeps the
    first occurrence and rebuilds from it — it does not merge properties the
    way the node path does. So two rows for one fact means the second row is
    discarded outright: the fresh chunk's corrected description is lost, and
    its chunk id never reaches source_chunk_ids, leaving the edge to be
    swept as unsupported on a later update. Full re-extraction never hits
    this because _aggregate_relations collapses duplicates upstream.
    """

    def _rel(self, fact, srcs):
        return GraphRelationship(
            start_node_id="alice",
            end_node_id="acme",
            type="RELATES",
            properties={"fact": fact, "source_chunk_ids": list(srcs)},
        )

    def test_same_edge_from_cached_and_extracted_is_unioned(self):
        cached = GraphData(nodes=[], relationships=[self._rel("old fact", ["newA"])])
        fresh = GraphData(nodes=[], relationships=[self._rel("corrected fact", ["newB"])])

        merged = CachedChunkExtraction._merge([cached, fresh])

        assert len(merged.relationships) == 1
        props = merged.relationships[0].properties
        assert props["fact"] == "corrected fact", "fresh extraction must win on properties"
        assert props["source_chunk_ids"] == ["newA", "newB"], "both provenances must survive"

    def test_a_fresh_write_keeps_the_cached_chunks_said_entries(self):
        """A cached write records its chunks' own entries, not the text it
        replays. Merged with a fresh write, the cached chunks keep their
        entries and the fresh chunk records the fresh text."""
        cached = self._rel("edge text", ["newA"])
        cached.properties["said_entry"] = [["newA", "own text", "", 0]]
        fresh = GraphData(nodes=[], relationships=[self._rel("fresh text", ["newB"])])

        (merged,) = CachedChunkExtraction._merge(
            [GraphData(nodes=[], relationships=[cached]), fresh]
        ).relationships

        assert merged.properties["said_entry"] == [
            ["newA", "own text", "", 0],
            ["newB", "fresh text", None, 0],
        ]

    def test_fresh_writes_folded_together_each_keep_their_chunks_text(self):
        """Two fresh writes of one edge fold into the later one's text; each
        chunk still records what its own write said."""
        fresh = GraphData(
            nodes=[],
            relationships=[self._rel("engineer", ["c1"]), self._rel("CEO", ["c2"])],
        )

        (merged,) = CachedChunkExtraction._merge([GraphData(nodes=[]), fresh]).relationships

        assert _said_records([merged.properties])["f"] == ["engineer", "CEO"]

    def test_a_resolver_collapse_keeps_each_cached_chunks_entries(self):
        """Resolution collapsing two cached edges onto one keeps the second
        edge's chunk entries, not only its chunk ids."""
        rels = []
        for target, chunk, text in (("acme", "c1", "engineer"), ("acme_corp", "c2", "CEO")):
            rel = self._rel("edge text", [chunk])
            rel.end_node_id = target
            rel.properties["said_entry"] = [[chunk, text, "", 0]]
            rels.append(rel)

        (out,) = remap_relationships(rels, {"acme_corp": "acme"})

        assert _said_records([out.properties])["f"] == ["engineer", "CEO"]

    def test_a_resolver_collapse_of_many_edges_keeps_every_entry_in_linear_time(self):
        """Copying the collected entries on every fold made n edges
        collapsing onto one cost O(n²): 5 s for 50,000."""
        import time

        n = 50_000
        rels = []
        for i in range(n):
            rel = self._rel(f"f{i}", [f"c{i}"])
            rel.end_node_id = f"acme{i}"
            rels.append(rel)
        id_remap = {f"acme{i}": "acme0" for i in range(1, n)}

        start = time.perf_counter()
        (out,) = remap_relationships(rels, id_remap)

        assert time.perf_counter() - start < 2.0
        assert [e[1] for e in out.properties["said_entry"]] == [f"f{i}" for i in range(n)]

    def test_fresh_description_brings_its_own_piece_count(self):
        """A cached joined description carries its piece count. A fresh
        description replacing it brings its own (none for one piece); kept,
        the cached count would split the fresh text at ``|``. A fresh part
        without a description leaves the cached text and count."""

        def rel(**props):
            return GraphData(
                nodes=[],
                relationships=[
                    GraphRelationship(
                        start_node_id="alice",
                        end_node_id="acme",
                        type="RELATES",
                        properties={"rel_type": "LEADS", **props},
                    )
                ],
            )

        cached = rel(description="A | B", description_piece_count=2, source_chunk_ids=["n1"])

        (replaced,) = CachedChunkExtraction._merge(
            [cached, rel(description="CEO | founder", source_chunk_ids=["n2"])]
        ).relationships
        assert replaced.properties["description"] == "CEO | founder"
        assert "description_piece_count" not in replaced.properties

        (kept,) = CachedChunkExtraction._merge([cached, rel(source_chunk_ids=["n2"])]).relationships
        assert kept.properties["description"] == "A | B"
        assert kept.properties["description_piece_count"] == 2

    def test_different_edge_types_stay_separate(self):
        a = GraphData(
            nodes=[],
            relationships=[
                GraphRelationship(
                    start_node_id="alice",
                    end_node_id="acme",
                    type="RELATES",
                    properties={"source_chunk_ids": ["c1"]},
                )
            ],
        )
        b = GraphData(
            nodes=[],
            relationships=[
                GraphRelationship(
                    start_node_id="alice",
                    end_node_id="acme",
                    type="MENTIONS",
                    properties={"source_chunk_ids": ["c2"]},
                )
            ],
        )
        merged = CachedChunkExtraction._merge([a, b])
        assert len(merged.relationships) == 2

    def _typed(self, rel_type, fact, srcs):
        props = {"fact": fact, "source_chunk_ids": list(srcs)}
        if rel_type is not None:
            props["rel_type"] = rel_type
        return GraphRelationship(
            start_node_id="alice", end_node_id="acme", type="RELATES", properties=props
        )

    def test_distinct_rel_types_between_same_pair_stay_separate(self):
        cached = GraphData(nodes=[], relationships=[self._typed("WORKS_AT", "works at", ["newA"])])
        fresh = GraphData(nodes=[], relationships=[self._typed("FOUNDED", "founded", ["newB"])])

        merged = CachedChunkExtraction._merge([cached, fresh])

        by_type = {r.properties["rel_type"]: r.properties for r in merged.relationships}
        assert by_type["WORKS_AT"] == {
            "rel_type": "WORKS_AT",
            "fact": "works at",
            "source_chunk_ids": ["newA"],
        }
        assert by_type["FOUNDED"] == {
            "rel_type": "FOUNDED",
            "fact": "founded",
            "source_chunk_ids": ["newB"],
        }

    def test_same_rel_type_still_unioned(self):
        cached = GraphData(nodes=[], relationships=[self._typed("FOUNDED", "old", ["newA"])])
        fresh = GraphData(nodes=[], relationships=[self._typed("FOUNDED", "new", ["newB"])])

        merged = CachedChunkExtraction._merge([cached, fresh])

        assert len(merged.relationships) == 1
        props = merged.relationships[0].properties
        assert props["fact"] == "new"
        assert props["source_chunk_ids"] == ["newA", "newB"]

    @pytest.mark.parametrize("rel_type", [None, ""])
    def test_none_empty_and_missing_rel_type_are_one_key(self, rel_type):
        a = GraphData(nodes=[], relationships=[self._typed(None, "x", ["c1"])])
        b = GraphData(nodes=[], relationships=[self._typed("", "x", ["c2"])])
        b.relationships[0].properties["rel_type"] = rel_type

        merged = CachedChunkExtraction._merge([a, b])

        assert len(merged.relationships) == 1
        assert merged.relationships[0].properties["source_chunk_ids"] == ["c1", "c2"]

    def test_rel_type_dict_key_ignores_key_order_and_mixed_types(self):
        odd = {"label": "WORKS_AT", 1: "alt", "nested": {2: "x", "y": 3}}
        reordered = {"nested": {"y": 3, 2: "x"}, 1: "alt", "label": "WORKS_AT"}
        a = GraphData(nodes=[], relationships=[self._typed(odd, "x", ["c1"])])
        b = GraphData(nodes=[], relationships=[self._typed(reordered, "x", ["c2"])])

        merged = CachedChunkExtraction._merge([a, b])

        assert len(merged.relationships) == 1
        assert merged.relationships[0].properties["source_chunk_ids"] == ["c1", "c2"]

    async def test_extracted_only_facts_survive_merge(self, ontology, ctx):
        """extract() routes the inner result through _merge even with zero
        cache hits, so two fresh facts between one pair must both come out."""
        inner = RecordingExtractor(
            GraphData(
                nodes=[],
                relationships=[
                    self._typed("WORKS_AT", "works at", ["new-1"]),
                    self._typed("FOUNDED", "founded", ["new-1"]),
                ],
            )
        )
        strategy = CachedChunkExtraction(inner, FakeGraphStore(), "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("fresh", 0, "new-1")]), ontology, ctx
        )

        assert strategy.cached_chunk_count == 0
        assert sorted(r.properties["rel_type"] for r in result.relationships) == [
            "FOUNDED",
            "WORKS_AT",
        ]

    def test_direction_is_not_collapsed(self):
        fwd = GraphData(
            nodes=[],
            relationships=[
                GraphRelationship(
                    start_node_id="a",
                    end_node_id="b",
                    type="RELATES",
                    properties={"source_chunk_ids": ["c1"]},
                )
            ],
        )
        rev = GraphData(
            nodes=[],
            relationships=[
                GraphRelationship(
                    start_node_id="b",
                    end_node_id="a",
                    type="RELATES",
                    properties={"source_chunk_ids": ["c2"]},
                )
            ],
        )
        merged = CachedChunkExtraction._merge([fwd, rev])
        assert len(merged.relationships) == 2


class TestPerChunkFallbackScope:
    """An unrebuildable chunk must not cost the whole document its cache."""

    async def test_only_the_bad_chunk_is_extracted(self, ontology, ctx):
        store = FakeGraphStore(
            chunk_texts=[("old-1", "good"), ("old-2", "bad")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="ok",
                    label="Person",
                    name="Ok",
                    source_chunk_ids=["old-1"],
                ),
                ChunkEntityRow(
                    chunk_id="old-2",
                    entity_id="broken",
                    label="",  # no concrete label
                    name="Broken",
                    source_chunk_ids=["old-2"],
                ),
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        result = await strategy.extract(
            TextChunks(chunks=[_chunk("good", 0, "new-1"), _chunk("bad", 1, "new-2")]),
            ontology,
            ctx,
        )

        assert strategy.cached_chunk_count == 1
        assert strategy.extracted_chunk_count == 1
        assert [c.uid for c in inner.calls[0].chunks] == ["new-2"]
        assert any(n.id == "ok" for n in result.nodes), "the good chunk keeps its cache"

    async def test_dropping_a_chunk_cascades_to_edges_that_needed_it(self, ontology, ctx):
        """Removing a chunk removes the entities only it mentioned, which can
        strand an edge cited by another chunk. The fixpoint must catch that."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "a"), ("old-2", "b")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="known",
                    label="Person",
                    name="Known",
                    source_chunk_ids=["old-1"],
                ),
                # only old-2 mentions 'shared', and old-2 is unrebuildable
                ChunkEntityRow(
                    chunk_id="old-2",
                    entity_id="shared",
                    label="",
                    name="Shared",
                    source_chunk_ids=["old-2"],
                ),
            ],
            rel_rows=[
                ChunkRelationshipRow(
                    chunk_id="old-1",
                    start_entity_id="known",
                    end_entity_id="shared",
                    rel_type="knows",
                )
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(
            TextChunks(chunks=[_chunk("a", 0, "new-1"), _chunk("b", 1, "new-2")]),
            ontology,
            ctx,
        )

        assert strategy.cached_chunk_count == 0, "both chunks must fall back"
        assert strategy.extracted_chunk_count == 2
        assert sorted(c.uid for c in inner.calls[0].chunks) == ["new-1", "new-2"]


class TestIncompleteStoredDocument:
    async def test_document_without_hash_is_extracted_again(self, ontology, ctx):
        """CodeRabbit on #489: an ingest whose chunk extraction failed keeps the
        chunk but withholds the content_hash. That chunk has no mention rows,
        like a chunk that succeeded with no entities, so reusing it would report
        no failure and the update cutover would stamp the hash."""
        store = FakeGraphStore(
            chunk_texts=[("old-1", "alpha")],
            entity_rows=[
                ChunkEntityRow(
                    chunk_id="old-1",
                    entity_id="alice__person",
                    label="Person",
                    name="Alice",
                    type="Person",
                    source_chunk_ids=["old-1"],
                ),
            ],
        )
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1", reuse_stored_chunks=False)

        await strategy.extract(TextChunks(chunks=[_chunk("alpha", 0, "new-1")]), ontology, ctx)

        assert len(inner.calls) == 1
        assert [c.uid for c in inner.calls[0].chunks] == ["new-1"]
        assert (strategy.cached_chunk_count, strategy.extracted_chunk_count) == (0, 1)

    async def test_reuse_stays_on_by_default(self, ontology, ctx):
        store = FakeGraphStore(chunk_texts=[("old-1", "alpha")])
        inner = RecordingExtractor()
        strategy = CachedChunkExtraction(inner, store, "doc-1")

        await strategy.extract(TextChunks(chunks=[_chunk("alpha", 0, "new-1")]), ontology, ctx)

        assert inner.calls == []
        assert strategy.cached_chunk_count == 1
