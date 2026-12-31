"""Integration tests — verify top-level imports and cross-module interactions."""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from graphrag_sdk.core.models import LLMResponse
from graphrag_sdk.core.providers import Embedder
from graphrag_sdk.ingestion.pipeline import content_hash

from .conftest import MockLLM, falkordb_test_server
from .dedup_sim import SameSpellingJudge


class TestTopLevelImports:
    """Verify all public API exports are importable."""

    def test_version(self):
        import re

        from graphrag_sdk import __version__

        # Accept stable (1.0.0) and pre-release (1.0.0rc1, 1.0.0a1, 1.0.0b1) forms.
        assert re.match(r"^1\.\d+\.\d+(rc\d+|a\d+|b\d+)?$", __version__), (
            f"__version__ {__version__!r} does not look like a valid 1.x release"
        )

    def test_facade(self):
        from graphrag_sdk import GraphRAG

        assert GraphRAG is not None

    def test_core_models(self):
        from graphrag_sdk import (
            DataModel,
            GraphNode,
            GraphRelationship,
            TextChunk,
            TextChunks,
            DocumentInfo,
            DocumentOutput,
            Entity,
            Relation,
            Ontology,
            GraphData,
            ResolutionResult,
            RetrieverResult,
            RetrieverResultItem,
            RagResult,
            IngestionResult,
            SearchType,
        )

        # All should be importable
        assert DataModel is not None
        assert SearchType.VECTOR == "vector"

    def test_core_contracts(self):
        from graphrag_sdk import (
            Embedder,
            LLMInterface,
            Context,
            ConnectionConfig,
            FalkorDBConnection,
            GraphRAGError,
        )

        assert Embedder is not None
        assert LLMInterface is not None

    def test_strategy_abcs(self):
        from graphrag_sdk import (
            LoaderStrategy,
            ChunkingStrategy,
            ExtractionStrategy,
            ResolutionStrategy,
            RetrievalStrategy,
            RerankingStrategy,
        )

        assert LoaderStrategy is not None

    def test_pipeline(self):
        from graphrag_sdk import IngestionPipeline

        assert IngestionPipeline is not None

    def test_storage(self):
        from graphrag_sdk import GraphStore, VectorStore

        assert GraphStore is not None
        assert VectorStore is not None


class TestCrossCuttingConcerns:
    """Test interactions across module boundaries."""

    def test_context_flows_through_chunking(self):
        """Context is accepted by every strategy interface."""
        from graphrag_sdk.core.context import Context
        from graphrag_sdk.ingestion.chunking_strategies.base import ChunkingStrategy
        import inspect

        sig = inspect.signature(ChunkingStrategy.chunk)
        assert "ctx" in sig.parameters

    def test_context_flows_through_extraction(self):
        from graphrag_sdk.ingestion.extraction_strategies.base import ExtractionStrategy
        import inspect

        sig = inspect.signature(ExtractionStrategy.extract)
        assert "ctx" in sig.parameters

    def test_context_flows_through_resolution(self):
        from graphrag_sdk.ingestion.resolution_strategies.base import ResolutionStrategy
        import inspect

        sig = inspect.signature(ResolutionStrategy.resolve)
        assert "ctx" in sig.parameters

    def test_context_flows_through_retrieval(self):
        from graphrag_sdk.retrieval.strategies.base import RetrievalStrategy
        import inspect

        sig = inspect.signature(RetrievalStrategy.search)
        assert "ctx" in sig.parameters

    def test_context_flows_through_reranking(self):
        from graphrag_sdk.retrieval.reranking_strategies.base import RerankingStrategy
        import inspect

        sig = inspect.signature(RerankingStrategy.rerank)
        assert "ctx" in sig.parameters


class TestSubmoduleImports:
    """Verify concrete implementations are importable."""

    def test_text_loader(self):
        from graphrag_sdk.ingestion.loaders.text_loader import TextLoader

        assert TextLoader is not None

    def test_pdf_loader(self):
        from graphrag_sdk.ingestion.loaders.pdf_loader import PdfLoader

        assert PdfLoader is not None

    def test_fixed_size_chunking(self):
        from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking

        assert FixedSizeChunking is not None

    def test_graph_extraction(self):
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import GraphExtraction

        assert GraphExtraction is not None

    def test_exact_match_resolution(self):
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

        assert ExactMatchResolution is not None

    def test_local_retrieval(self):
        from graphrag_sdk.retrieval.strategies.local import LocalRetrieval

        assert LocalRetrieval is not None

    def test_semantic_router(self):
        from graphrag_sdk.retrieval.router import SemanticRouter

        assert SemanticRouter is not None

    def test_tracer(self):
        from graphrag_sdk.telemetry.tracer import Tracer, Span

        assert Tracer is not None
        assert Span is not None

    def test_graph_visualizer(self):
        from graphrag_sdk.utils.graph_viz import GraphVisualizer

        assert GraphVisualizer is not None


# ── v1.1.0 incremental-update invariants (real FalkorDB) ────────
#
# These tests are env-gated: they only run when ``RUN_INTEGRATION=1``
# is set. They drive ``update`` / ``delete_document`` / ``apply_changes``
# against a real FalkorDB and assert the load-bearing correctness
# property — scoped orphan cleanup preserves shared entities.
#
# Each test is parametrized across two resolvers:
#
#   - ``ExactMatchResolution`` — the default; mention IDs and node IDs
#     align without remapping.
#   - ``LLMVerifiedResolution(embedder=…)`` — fuzzy resolver. Tripwire for
#     the v1.1.0 mention-remap fix; without that fix, MENTIONED_IN
#     edges silently fail to write for any merged entity, breaking
#     orphan-cleanup correctness for fuzzy-resolver users.
#
# All assertions go through direct Cypher (``MATCH … RETURN count(e)``)
# rather than retrieval, to keep ranking variance out of the test.


def _resolver_param_ids():
    return ["ExactMatch", "LLMVerified"]


class OrthogonalNameEmbedder(Embedder):
    """Same name → identical vector (cosine 1.0, merges); different name →
    orthogonal vector (cosine 0.0, never merges).

    The integration assertions below are all ``_entity_count(...) == 1``, so
    they need both halves to be deterministic: a resolver that silently fused
    two distinct entities and one that silently fused nothing would otherwise
    be indistinguishable from a passing run.
    """

    DIMENSION = 64

    def __init__(self) -> None:
        self._basis: dict[str, int] = {}

    @property
    def model_name(self) -> str:
        return "orthogonal-name-embedder"

    def embed_query(self, text: str, **kwargs) -> list[float]:
        key = text.strip().lower()
        index = self._basis.setdefault(key, len(self._basis))
        # Fixed width: hnswlib requires every vector in an index to agree on
        # dimension, so this cannot grow with the basis.
        assert index < self.DIMENSION, "more distinct names than basis vectors"
        vector = [0.0] * self.DIMENSION
        vector[index] = 1.0
        return vector


@pytest.fixture(params=_resolver_param_ids())
def resolver(request, embedder):
    """Direct parametrize over the two resolvers (replaces the old
    ``resolvers`` + ``resolver_index`` index dance). Each test that
    declares this fixture runs once per resolver."""
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
        ExactMatchResolution,
    )
    from graphrag_sdk.ingestion.resolution_strategies.llm_verified_resolution import (
        LLMVerifiedResolution,
    )

    if request.param == "ExactMatch":
        return ExactMatchResolution()
    # No llm: the surrounding tests script their LLM for extraction, so a
    # resolver that also calls it would consume those scripted responses.
    # Without an llm only the >=hard_threshold tier can merge, so the
    # embedder decides what this tripwire actually exercises — hence
    # OrthogonalNameEmbedder rather than the hash-derived MockEmbedder,
    # whose all-positive vectors put unrelated names at an arbitrary,
    # PYTHONHASHSEED-dependent similarity that could merge Alice into Bob.
    return LLMVerifiedResolution(embedder=OrthogonalNameEmbedder())


async def _entity_count(rag, name: str) -> int:
    """Count :__Entity__ nodes by name.

    Used by integration tests with ``== 1`` assertions: a healthy graph
    has exactly one entity per unique name (ExactMatch dedupes by id;
    Semantic merges by similarity). A returned count >1 is a resolver
    bug surfacing — do not weaken to ``>= 1`` to make a flaky test pass.
    """
    result = await rag._graph_store.query_raw(
        "MATCH (e:__Entity__) WHERE e.name = $name RETURN count(e) AS n",
        {"name": name},
    )
    if not result.result_set:
        return 0
    return result.result_set[0][0]


class _SwitchableLLM(MockLLM):
    """Answers step-1 NER and step-2 prompts with ``step1`` / ``step2``,
    which a test can change between ingests, and counts the calls."""

    def __init__(self, step1: str, step2: str) -> None:
        super().__init__(responses=[step2])
        self.step1 = step1
        self.step2 = step2
        self.calls = 0

    def invoke(self, prompt: str, **kwargs):
        from graphrag_sdk.core.models import LLMResponse

        self.calls += 1
        is_step2 = '"relationships"' in prompt
        return LLMResponse(content=self.step2 if is_step2 else self.step1)


@pytest.mark.asyncio
@pytest.mark.integration
class TestMalformedExtractionReplyStaysRetryable:
    """Issue #425: an ingest whose LLM answered with malformed JSON was stored
    as a successful, empty extraction, and the next ingest of the same text
    skipped extraction even once the LLM worked again."""

    async def test_reingest_after_malformed_reply_extracts(self, real_falkordb_rag_factory):
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import LLMExtractor
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import (
            GraphExtraction,
        )
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        llm = _SwitchableLLM("not json at all {", "not json at all {")
        rag = real_falkordb_rag_factory(llm=llm, resolver=ExactMatchResolution())
        extractor = GraphExtraction(llm=llm, entity_extractor=LLMExtractor(llm))
        text = "Alice works at Acme Corp."

        first = await rag.ingest(text=text, document_id="doc-A", extractor=extractor)
        assert first.metadata["extraction"]["failed_chunks"]
        assert first.metadata.get("incomplete_writes")
        record = await rag._graph_store.get_document_record("doc-A")
        assert record is not None and not record.content_hash

        llm.step1 = json.dumps(
            [
                {"name": "Alice", "type": "Person", "description": "An engineer"},
                {"name": "Acme Corp", "type": "Organization", "description": "A company"},
            ]
        )
        llm.step2 = json.dumps({"entities": [], "relationships": []})
        calls_before = llm.calls
        second = await rag.ingest(text=text, document_id="doc-A", extractor=extractor)

        assert "skipped_unchanged" not in second.metadata
        assert llm.calls > calls_before
        assert second.metadata["extraction"]["failed_chunks"] == []
        assert await _entity_count(rag, "Alice") == 1
        assert await _entity_count(rag, "Acme Corp") == 1
        record = await rag._graph_store.get_document_record("doc-A")
        assert record is not None and record.content_hash

    @pytest.mark.parametrize(
        "reply",
        ['No entities of type "Person" were found.', "[]\nThere are no entities in this text."],
        ids=["prose_with_quote", "array_then_prose"],
    )
    async def test_update_with_no_entities_reply_certifies_document(
        self, real_falkordb_rag_factory, reply
    ):
        """A chunk answered with "no entities" in words around a quote or an
        empty array is a chunk without entities: update() records the hash
        and a second update of the same text is a no-op, not an error."""
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import LLMExtractor
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import (
            GraphExtraction,
        )
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        llm = _SwitchableLLM(reply, json.dumps({"entities": [], "relationships": []}))
        rag = real_falkordb_rag_factory(llm=llm, resolver=ExactMatchResolution())
        extractor = GraphExtraction(llm=llm, entity_extractor=LLMExtractor(llm))
        await rag.ingest(text="The weather is mild.", document_id="doc-A", extractor=extractor)

        result = await rag.update(
            text="The weather is cold today.", document_id="doc-A", extractor=extractor
        )
        assert result.metadata["extraction"]["failed_chunks"] == []
        record = await rag._graph_store.get_document_record("doc-A")
        assert record is not None and record.content_hash
        again = await rag.update(
            text="The weather is cold today.", document_id="doc-A", extractor=extractor
        )
        assert again.no_op


@pytest.mark.asyncio
@pytest.mark.integration
class TestIncrementalUpdateInvariants:
    """v1.1.0 load-bearing correctness: scoped orphan cleanup preserves
    entities shared across documents. Run against real FalkorDB.

    Parametrized across resolver families to exercise both the default
    code path and the mention-remap path used by fuzzy resolvers.
    """

    async def test_shared_entity_preserved_when_one_doc_deleted(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """doc-A and doc-B both mention Alice. Deleting doc-A must not
        touch Alice — she's still referenced by doc-B's chunks.
        """
        # Two ingest calls → 2 entity sets scripted into the LLM.
        llm = scripted_llm(
            [
                ("Alice", "Person", "Software engineer at Acme"),
                ("Acme Corp", "Organization", "A tech company"),
            ],
            [
                ("Alice", "Person", "Software engineer at Acme"),
                ("Bob", "Person", "Alice's colleague"),
            ],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)

        await rag.ingest(
            text="Alice works at Acme Corp.",
            document_id="doc-A",
            resolver=resolver,
        )
        await rag.ingest(
            text="Alice and Bob collaborate.",
            document_id="doc-B",
            resolver=resolver,
        )

        # Sanity: pre-deletion, all three are in the graph exactly once.
        assert await _entity_count(rag, "Alice") == 1
        assert await _entity_count(rag, "Acme Corp") == 1
        assert await _entity_count(rag, "Bob") == 1

        await rag.delete_document("doc-A")

        # Alice is still mentioned by doc-B → preserved.
        assert await _entity_count(rag, "Alice") == 1, (
            "Shared entity must survive when one referencing doc is deleted "
            "— the load-bearing correctness property of v1.1.0."
        )
        # Acme Corp was only in doc-A → orphaned.
        assert await _entity_count(rag, "Acme Corp") == 0
        # Bob was only in doc-B → preserved.
        assert await _entity_count(rag, "Bob") == 1

    async def test_entity_orphaned_when_only_doc_deleted(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        llm = scripted_llm(
            [("Bob", "Person", "Standalone entity")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)

        await rag.ingest(text="Bob is a person.", document_id="doc-A", resolver=resolver)
        assert await _entity_count(rag, "Bob") == 1

        await rag.delete_document("doc-A")

        assert await _entity_count(rag, "Bob") == 0, (
            "Entity must be orphan-deleted when its only referencing doc is removed."
        )

    async def test_entity_orphaned_when_update_drops_mention(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """Update replaces content. Entity from old content with no other
        references must be removed; entity introduced by new content present."""
        llm = scripted_llm(
            [("Carol", "Person", "Original entity")],
            [("Other", "Person", "Replacement entity")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)

        await rag.ingest(text="Carol is here.", document_id="doc-A", resolver=resolver)
        assert await _entity_count(rag, "Carol") == 1

        await rag.update(
            text="A different person named Other appears.",
            document_id="doc-A",
            resolver=resolver,
        )

        assert await _entity_count(rag, "Carol") == 0, (
            "Entity orphaned by an update must be removed."
        )
        assert await _entity_count(rag, "Other") == 1

    @pytest.mark.parametrize("content", [b"", b"\xef\xbb\xbf"], ids=["empty", "bom_only"])
    async def test_update_to_empty_file_clears_document(
        self, real_falkordb_rag_factory, scripted_llm, tmp_path, content
    ):
        """A file that is empty once decoded (0 bytes, or only a BOM) chunks
        to nothing. update() to it used to fail at the commit point, because
        no pending Document was written, and kept the old content."""
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        resolver = ExactMatchResolution()
        llm = scripted_llm([("Carol", "Person", "Original entity")])
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)
        path = tmp_path / "notes.txt"
        path.write_text("Carol is here.", encoding="utf-8")
        await rag.ingest(str(path), document_id="doc-A", resolver=resolver)
        assert await _entity_count(rag, "Carol") == 1

        path.write_bytes(content)
        result = await rag.update(str(path), document_id="doc-A", resolver=resolver)

        assert result.chunks_indexed == 0
        assert result.chunks_deleted == 1
        assert await _entity_count(rag, "Carol") == 0
        rows = await rag._graph_store.query_raw(
            "MATCH (d:Document {id: 'doc-A'}) "
            "OPTIONAL MATCH (d)-[:PART_OF]->(c:Chunk) "
            "RETURN d.content_hash IS NOT NULL, count(c)"
        )
        assert rows.result_set == [[True, 0]]
        pending = await rag._graph_store.query_raw(
            "MATCH (d:Document) WHERE d.id CONTAINS '__pending__' RETURN count(d)"
        )
        assert pending.result_set == [[0]]
        # The recorded hash is the empty text's: the same file is now a no-op.
        assert (await rag.update(str(path), document_id="doc-A", resolver=resolver)).no_op

    async def test_update_with_no_chunks_from_nonempty_text_keeps_document(
        self, real_falkordb_rag_factory, scripted_llm, tmp_path
    ):
        """Non-empty text that a chunker turns into no chunks is not an empty
        document: update() must fail and keep the old content, without
        recording the new hash."""
        from graphrag_sdk.ingestion.chunking_strategies.callable_chunking import (
            CallableChunking,
        )
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        resolver = ExactMatchResolution()
        llm = scripted_llm([("Carol", "Person", "Original entity")])
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)
        path = tmp_path / "notes.txt"
        path.write_text("Carol is here.", encoding="utf-8")
        await rag.ingest(str(path), document_id="doc-A", resolver=resolver)
        old_hash = (
            await rag._graph_store.query_raw(
                "MATCH (d:Document {id: 'doc-A'}) RETURN d.content_hash"
            )
        ).result_set

        path.write_text("Carol has left.", encoding="utf-8")
        drop_all = CallableChunking(lambda text: [])
        with pytest.raises(ValueError, match="produced no chunks"):
            await rag.update(str(path), document_id="doc-A", chunker=drop_all, resolver=resolver)

        assert await _entity_count(rag, "Carol") == 1
        rows = await rag._graph_store.query_raw(
            "MATCH (d:Document {id: 'doc-A'}) "
            "OPTIONAL MATCH (d)-[:PART_OF]->(c:Chunk) "
            "RETURN d.content_hash, count(c)"
        )
        assert rows.result_set == [[old_hash[0][0], 1]]

    async def test_concurrent_updates_preserve_shared_entity(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """Tripwire for the pipeline-ordering invariant.

        doc-A and doc-B both mention Dave. Both are updated via
        ``asyncio.gather`` with new text that *also* mentions Dave.
        Dave must survive both updates — orphan cleanup on each side
        observes Dave's MENTIONED_IN from the other side's old chunks
        (pre-cutover) or new chunks (post-pipeline.run()).

        Note on "concurrent": this test exercises **asyncio-coroutine
        interleaving**, not necessarily DB-level parallelism — both
        updates share the same FalkorDB connection and the driver may
        serialize Cypher per-connection. The orphan-cleanup invariant
        the test protects is correct under either model, so the test
        is still meaningful, but a future driver change that exposes
        true parallelism could surface additional races this test
        wouldn't catch.

        If ``apply_changes(update_concurrency=…)`` is silently raised
        without re-verifying this invariant, OR if a future refactor
        defers MENTIONED_IN writes past pipeline.run() return, this
        test fails.
        """
        import asyncio

        llm = scripted_llm(
            [
                ("Dave", "Person", "Shared by both docs"),
                ("Xena", "Person", "doc-A only"),
            ],  # initial doc-A
            [
                ("Dave", "Person", "Shared by both docs"),
                ("Yara", "Person", "doc-B only"),
            ],  # initial doc-B
            [
                ("Dave", "Person", "Still in updated A"),
                ("Xena", "Person", "Still in A"),
            ],  # updated doc-A
            [
                ("Dave", "Person", "Still in updated B"),
                ("Yara", "Person", "Still in B"),
            ],  # updated doc-B
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)

        await rag.ingest(text="Dave knows Xena.", document_id="doc-A", resolver=resolver)
        await rag.ingest(text="Dave likes Yara.", document_id="doc-B", resolver=resolver)
        assert await _entity_count(rag, "Dave") == 1

        # Now interleave two updates, both still mentioning Dave.
        await asyncio.gather(
            rag.update(
                text="Dave still knows Xena, but more.",
                document_id="doc-A",
                resolver=resolver,
            ),
            rag.update(
                text="Dave still likes Yara, in a new way.",
                document_id="doc-B",
                resolver=resolver,
            ),
        )

        assert await _entity_count(rag, "Dave") == 1, (
            "Coroutine-interleaved updates that both still mention a shared "
            "entity must NOT orphan-delete it. If this fails, either the "
            "pipeline step-8 ordering invariant has been broken or "
            "apply_changes update_concurrency was raised above 1 "
            "without re-verifying this property."
        )

    # ── D8: ontology-mode coverage ──────────────────────────────────
    # The four invariant tests above all run with ontology=None (open
    # mode). Schema-constrained extraction (with explicit entity types
    # and relation patterns) takes a different code path through the
    # pipeline's _prune step, so we add one ontology-mode test that
    # exercises the same shared-entity-preserved invariant under that
    # configuration.

    async def test_shared_entity_preserved_under_schema_mode(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """Same invariant as test_shared_entity_preserved_when_one_doc_deleted,
        but with an explicit Ontology. Catches regressions where
        ontology pruning interacts badly with the orphan-cleanup
        candidate snapshot."""
        from graphrag_sdk.core.models import (
            Entity,
            Ontology,
            Relation,
        )

        ontology = Ontology(
            entities=[
                Entity(label="Person", description="A human"),
                Entity(label="Organization", description="A company"),
            ],
            relations=[
                Relation(
                    label="WORKS_AT",
                    patterns=[("Person", "Organization")],
                ),
            ],
        )
        llm = scripted_llm(
            [
                ("Alice", "Person", "Engineer at Acme"),
                ("Acme Corp", "Organization", "A tech company"),
            ],
            [("Alice", "Person", "Engineer at Acme"), ("Bob", "Person", "Colleague")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=ontology)

        await rag.ingest(
            text="Alice works at Acme Corp.",
            document_id="doc-A",
            resolver=resolver,
        )
        await rag.ingest(
            text="Alice and Bob collaborate.",
            document_id="doc-B",
            resolver=resolver,
        )
        assert await _entity_count(rag, "Alice") == 1

        await rag.delete_document("doc-A")

        # Same invariant under ontology mode: Alice survives via doc-B.
        assert await _entity_count(rag, "Alice") == 1, (
            "Schema-mode orphan cleanup must preserve shared entities exactly like open mode."
        )
        assert await _entity_count(rag, "Acme Corp") == 0
        assert await _entity_count(rag, "Bob") == 1

    # ── D2: crash-recovery end-to-end ─────────────────────────────
    # Unit tests verify Phase 0's recovery branch with mocks. This is
    # the only test that verifies the actual claim the PR makes:
    # "FalkorDB persists the ready_to_commit marker across a connection
    # drop, and Phase 0 on next call replays the cutover."
    #
    # We can't truly kill the Python process inside a test, but we can
    # construct an equivalent post-crash state by hand:
    #   1. Ingest doc-A normally → reaches FINAL.
    #   2. Manually create a __pending__ Document for doc-A with new
    #      content under it, then call mark_pending_committed — this
    #      reproduces the exact persisted state of an update() that
    #      crashed between Phase 4 (commit) and Phase 5 (rollforward).
    #   3. Drop the GraphRAG (close the connection — simulates process
    #      death) and open a fresh one against the same graph_name.
    #   4. Call rag2.update(...) for doc-A. Phase 0 must detect the
    #      COMMITTED pending and roll it forward instead of either
    #      ignoring it (silent data loss) or starting a fresh update
    #      that competes with the leftover.

    async def test_committed_pending_replays_after_simulated_crash(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """Crash-safety end-to-end: a persisted COMMITTED marker must
        survive a connection drop and be rolled forward on next call."""
        from graphrag_sdk.api.main import GraphRAG
        from graphrag_sdk.core.connection import ConnectionConfig

        # Three LLM calls scripted: initial ingest of doc-A (1 call =
        # 2 responses for two-step extraction), and a follow-up update
        # of doc-A. The simulated-crash pending content is written via
        # direct Cypher (not pipeline), so no LLM scripting needed for
        # the pending itself.
        llm = scripted_llm(
            [("Original", "Person", "Initial entity")],
            [("Recovered", "Person", "Should appear after rollforward")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)
        graph_name = rag._conn.config.graph_name

        await rag.ingest(text="Original is here.", document_id="doc-A", resolver=resolver)
        assert await _entity_count(rag, "Original") == 1

        # ── Simulate the persisted state of a crashed update() between
        # Phase 4 and Phase 5: a __pending__ Document with chunks +
        # ready_to_commit=true, alongside the still-live original doc.
        pending_id = "doc-A__pending__sim00001"
        await rag._graph_store._conn.query(
            "CREATE (p:Document {id: $pid, path: 'doc-A', content_hash: 'sim-new-hash'})",
            {"pid": pending_id},
        )
        await rag._graph_store._conn.query(
            "MATCH (p:Document {id: $pid}) "
            "CREATE (p)-[:PART_OF]->(:Chunk {"
            "  id: 'sim-chunk-1', "
            "  text: 'Recovered content from rolled-forward pending'"
            "})",
            {"pid": pending_id},
        )
        # Flip the commit marker — this is the exact instant of "crash
        # AFTER commit, BEFORE rollforward".
        committed = await rag._graph_store.mark_pending_committed(pending_id)
        assert committed == 1

        # ── Drop everything (process death). The pending COMMITTED
        # state is now persisted in FalkorDB, awaiting recovery.
        await rag.close()

        # ── Fresh GraphRAG against the same graph_name (process restart).
        rag2 = GraphRAG(
            connection=ConnectionConfig(
                **falkordb_test_server(),
                graph_name=graph_name,
            ),
            llm=llm,
            embedder=rag.embedder,
            embedding_dimension=rag.embedder.dimension,
        )
        try:
            # Calling update() on doc-A triggers Phase 0 → finds the
            # COMMITTED pending → rolls forward (without running our
            # update's pipeline, which would conflict).
            #
            # Note: this update will ITSELF run a pipeline after
            # Phase 0 completes the rollforward, so the final state
            # is the post-update content. The recovery is verified by
            # the absence of the original "Original" entity AND by
            # find_pending returning None at the end.
            await rag2.update(
                text="Final content after recovery and update.",
                document_id="doc-A",
                resolver=resolver,
            )

            # CRITICAL: the COMMITTED pending was rolled forward by
            # Phase 0 — there must be no leftover pending Document.
            still_pending = await rag2._graph_store.find_pending("doc-A")
            assert still_pending is None, (
                "Phase 0 must consume the COMMITTED pending. A leftover "
                "indicates either the recovery branch didn't fire or the "
                "rollforward didn't complete the rename — both are silent "
                "corruption."
            )
            # The original entity is gone (we updated past it).
            assert await _entity_count(rag2, "Original") == 0
        finally:
            try:
                await rag2._graph_store.delete_all()
            except Exception:
                pass
            try:
                await rag2.close()
            except Exception:
                pass

    # ── Crash-safe orphan + stale-RELATES cleanup (post-fix) ──────
    # These tests pin the invariants Naseem's PR #247 review flagged:
    # (1) orphan cleanup survives a crash between commit and cleanup;
    # (2) RELATES facts whose only provenance is the updated/deleted
    #     doc's chunks are removed even when endpoint entities live on;
    # (3) deduplicator's RELATES remap unions source_chunk_ids rather
    #     than overwriting (otherwise the cleanup in (2) silently
    #     under-cleans after any dedup pass).

    async def test_orphans_cleaned_after_crash_between_commit_and_cleanup(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """Crash after Phase 4 (commit marker set) but before Phase 6
        (orphan cleanup). On next call, Phase 0's COMMITTED-pending
        rollforward must also run the cleanup — otherwise orphan
        entities persist forever (the pre-fix bug)."""
        from graphrag_sdk.api.main import GraphRAG
        from graphrag_sdk.core.connection import ConnectionConfig

        llm = scripted_llm(
            [("Ghost", "Person", "Will be orphaned by simulated crash")],
            [("Survivor", "Person", "Replacement after recovery")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)
        graph_name = rag._conn.config.graph_name

        await rag.ingest(text="Ghost lives here.", document_id="doc-A", resolver=resolver)
        assert await _entity_count(rag, "Ghost") == 1

        # Simulate the persisted state of an update() that committed but
        # crashed before Phase 5/6: a __pending__ Document with chunks +
        # ready_to_commit=true AND cleanup_candidates persisted.
        pending_id = "doc-A__pending__crash001"
        candidate_ids = [
            row[0]
            for row in (
                await rag._graph_store._conn.query(
                    "MATCH (e:__Entity__)-[:MENTIONED_IN]->(:Chunk)<-[:PART_OF]-"
                    "(:Document {id: 'doc-A'}) RETURN DISTINCT e.id AS eid",
                    {},
                )
            ).result_set
        ]
        old_chunk_ids = [
            row[0]
            for row in (
                await rag._graph_store._conn.query(
                    "MATCH (:Document {id: 'doc-A'})-[:PART_OF]->(c:Chunk) RETURN c.id AS cid",
                    {},
                )
            ).result_set
        ]
        assert candidate_ids, "test setup: doc-A should have entity candidates"
        await rag._graph_store._conn.query(
            "CREATE (p:Document {id: $pid, path: 'doc-A', content_hash: 'h'})",
            {"pid": pending_id},
        )
        await rag._graph_store._conn.query(
            "MATCH (p:Document {id: $pid}) "
            "CREATE (p)-[:PART_OF]->(:Chunk {id: 'crash-chunk-1', text: 'new'})",
            {"pid": pending_id},
        )
        await rag._graph_store.set_pending_cleanup_state(pending_id, candidate_ids, old_chunk_ids)
        committed = await rag._graph_store.mark_pending_committed(pending_id)
        assert committed == 1

        await rag.close()

        rag2 = GraphRAG(
            connection=ConnectionConfig(
                **falkordb_test_server(),
                graph_name=graph_name,
            ),
            llm=llm,
            embedder=rag.embedder,
            embedding_dimension=rag.embedder.dimension,
        )
        try:
            # Trigger Phase 0 via update(). Recovery must:
            # 1. Roll forward the COMMITTED pending → doc-A canonical content
            #    is the simulated-crash chunk.
            # 2. Run post-cutover cleanup → Ghost is orphan-deleted because
            #    it had no MENTIONED_IN edge from the crash-chunk.
            # Then the fresh update overwrites doc-A with Survivor content.
            await rag2.update(
                text="Survivor replaces everything.",
                document_id="doc-A",
                resolver=resolver,
            )
            assert await _entity_count(rag2, "Ghost") == 0, (
                "Phase 0 recovery must run orphan cleanup after rolling "
                "forward the committed pending. Pre-fix, candidate ids "
                "lived only in Python memory and were lost on crash — "
                "leaving Ghost permanently orphaned."
            )
        finally:
            try:
                await rag2._graph_store.delete_all()
            except Exception:
                pass
            try:
                await rag2.close()
            except Exception:
                pass

    async def test_orphans_cleaned_after_crash_between_rollforward_and_cleanup(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """Crash AFTER rollforward_cutover but before _run_post_cutover_cleanup.
        The canonical Document survives with cleanup_candidates set; Phase 0's
        CLEANUP_PENDING branch (the no-pending-but-state-present case) must
        resume the cleanup."""
        from graphrag_sdk.api.main import GraphRAG
        from graphrag_sdk.core.connection import ConnectionConfig

        llm = scripted_llm(
            [("Stale", "Person", "Should be cleaned up post-rollforward")],
            [("Fresh", "Person", "Replacement")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)
        graph_name = rag._conn.config.graph_name

        await rag.ingest(text="Stale was here.", document_id="doc-B", resolver=resolver)
        assert await _entity_count(rag, "Stale") == 1

        # Snapshot what cleanup would do, delete chunks (simulating
        # rollforward), then attach cleanup state to the doc — mimicking
        # "rollforward succeeded but cleanup never ran."
        candidate_ids = await rag._graph_store.get_document_entity_candidates("doc-B")
        old_chunk_ids = await rag._graph_store.get_document_chunk_ids("doc-B")
        assert candidate_ids, "test setup: doc-B should have candidates"
        # Delete the old chunks (this is what rollforward_cutover's
        # step 1+2 does).
        await rag._graph_store.delete_document_chunks("doc-B")
        # Stash cleanup state on the live doc (what set_pending_cleanup_state
        # would have written + rollforward renamed onto the canonical id).
        await rag._graph_store.set_pending_cleanup_state("doc-B", candidate_ids, old_chunk_ids)

        await rag.close()

        rag2 = GraphRAG(
            connection=ConnectionConfig(
                **falkordb_test_server(),
                graph_name=graph_name,
            ),
            llm=llm,
            embedder=rag.embedder,
            embedding_dimension=rag.embedder.dimension,
        )
        try:
            # delete_document also runs Phase 0 first. Either route must
            # consume the leftover cleanup state. Use update() so the
            # final state is well-defined and we can assert Stale is gone.
            await rag2.update(
                text="Fresh is here now.",
                document_id="doc-B",
                resolver=resolver,
                if_missing="ingest",
            )
            assert await _entity_count(rag2, "Stale") == 0, (
                "CLEANUP_PENDING recovery branch must run when a live "
                "doc has cleanup_candidates set but no pending — i.e. "
                "the crash happened between rollforward and cleanup."
            )
            state = await rag2._graph_store.get_cleanup_state("doc-B")
            assert state is None, (
                "cleanup state must be cleared after recovery — otherwise "
                "every subsequent call would re-run the cleanup."
            )
        finally:
            try:
                await rag2._graph_store.delete_all()
            except Exception:
                pass
            try:
                await rag2.close()
            except Exception:
                pass

    async def test_stale_relates_removed_when_shared_entity_doc_updated(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """Two docs both mention Alice and Bob, but only doc-A asserts
        ``Alice KNOWS Bob``. Updating doc-A to drop that fact must
        remove the RELATES edge even though Alice and Bob remain
        (still mentioned by doc-B). Pre-fix, the edge would survive
        because delete_orphan_entities only touches nodes."""
        import json

        from .conftest import MockLLM

        # Hand-script the verify+rels (step 2) response per source.
        # Step 1 NER is handled locally by GLiNER (default extractor),
        # so each ingest/update consumes exactly ONE MockLLM response.
        # Default `scripted_llm` produces entities-only responses; this
        # test needs an explicit RELATES on the first doc.
        def _step2(entities, relationships=()):
            return json.dumps(
                {
                    "entities": [{"name": n, "type": t, "description": d} for n, t, d in entities],
                    "relationships": list(relationships),
                }
            )

        entities = [
            ("Alice", "Person", "p1"),
            ("Bob", "Person", "p2"),
        ]
        doc_a = _step2(
            entities,
            [
                {
                    "source": "Alice",
                    "target": "Bob",
                    "type": "KNOWS",
                    "description": "Alice knows Bob",
                    "keywords": "social",
                    "weight": 0.9,
                }
            ],
        )
        doc_b = _step2(entities)
        doc_a_update = _step2(entities)  # update drops the relationship
        llm = MockLLM(responses=[doc_a, doc_b, doc_a_update], strict=True)
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)

        await rag.ingest(text="Alice knows Bob.", document_id="doc-A", resolver=resolver)
        await rag.ingest(text="Alice and Bob exist.", document_id="doc-B", resolver=resolver)

        # Pre-update: one RELATES edge between Alice and Bob.
        r = await rag._graph_store._conn.query(
            "MATCH (a:__Entity__ {name: 'Alice'})-[r:RELATES]-(b:__Entity__ {name: 'Bob'}) "
            "RETURN count(r) AS n",
            {},
        )
        assert r.result_set[0][0] == 1, "test setup: expected one RELATES edge from doc-A"

        await rag.update(
            text="Alice and Bob are mentioned but no longer related.",
            document_id="doc-A",
            resolver=resolver,
        )

        # Both entities preserved (doc-B still mentions them).
        assert await _entity_count(rag, "Alice") == 1
        assert await _entity_count(rag, "Bob") == 1
        # But the stale RELATES is gone — its only provenance was
        # doc-A's old chunks, which the cutover removed.
        r = await rag._graph_store._conn.query(
            "MATCH (a:__Entity__ {name: 'Alice'})-[r:RELATES]-(b:__Entity__ {name: 'Bob'}) "
            "RETURN count(r) AS n",
            {},
        )
        assert r.result_set[0][0] == 0, (
            "RELATES edge whose only source_chunk_ids were doc-A's old chunks "
            "must be deleted by post-cutover stale-RELATES cleanup. Pre-fix, "
            "delete_orphan_entities only touched nodes — the edge survived."
        )

    async def test_dedup_remap_unions_source_chunk_ids(self, real_falkordb_rag_factory, embedder):
        """When deduplicator merges two entities, the survivor's RELATES
        edge ``source_chunk_ids`` provenance must UNION the duplicate's
        contribution rather than overwrite it. Pre-fix, ``SET nr +=
        properties(r)`` clobbered the survivor's list, breaking the
        stale-RELATES cleanup invariant on any subsequent update/delete.
        """
        from graphrag_sdk.storage.deduplicator import EntityDeduplicator

        rag = real_falkordb_rag_factory(
            llm=None,  # dedup doesn't call the LLM
            resolver=None,
        )
        conn = rag._graph_store._conn

        # Hand-construct two entities with the same normalized name+label
        # (so dedup will merge them) and outgoing RELATES to a common
        # target — each edge with a distinct source_chunk_ids list.
        await conn.query(
            "CREATE (a1:__Entity__:Person {id: 'alice-1', name: 'Alice', "
            "description: 'longer description that wins survivor'})",
            {},
        )
        await conn.query(
            "CREATE (a2:__Entity__:Person {id: 'alice-2', name: 'Alice', description: 'short'})",
            {},
        )
        await conn.query(
            "CREATE (b:__Entity__:Person {id: 'bob', name: 'Bob', description: ''})",
            {},
        )
        await conn.query(
            "MATCH (a:__Entity__ {id: 'alice-1'}), (b:__Entity__ {id: 'bob'}) "
            "CREATE (a)-[:RELATES {source_chunk_ids: ['chunk-A'], rel_type: 'KNOWS'}]->(b)",
            {},
        )
        await conn.query(
            "MATCH (a:__Entity__ {id: 'alice-2'}), (b:__Entity__ {id: 'bob'}) "
            "CREATE (a)-[:RELATES {source_chunk_ids: ['chunk-B'], rel_type: 'KNOWS'}]->(b)",
            {},
        )

        dedup = EntityDeduplicator(rag._graph_store, embedder)
        # Hand-written without a name vector, so pending like any entity
        # ingest writes: nothing has to mark them.
        merged = await dedup.deduplicate(judge=SameSpellingJudge())
        assert merged >= 1, "test setup: dedup should have merged alice-1/alice-2"

        # Survivor edge should carry BOTH chunk ids — the union.
        result = await conn.query(
            "MATCH (:__Entity__ {name: 'Alice'})-[r:RELATES]->(:__Entity__ {name: 'Bob'}) "
            "RETURN r.source_chunk_ids AS scids",
            {},
        )
        assert result.result_set, "survivor RELATES edge should exist"
        scids = result.result_set[0][0] or []
        assert set(scids) == {"chunk-A", "chunk-B"}, (
            f"dedup remap must UNION source_chunk_ids — got {scids}. "
            "Pre-fix, SET nr += properties(r) overwrote the survivor's "
            "list with the duplicate's, silently dropping provenance "
            "and breaking subsequent stale-RELATES cleanup."
        )

    async def test_relates_provenance_union_on_shared_fact_ingest(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """Two docs both extract ``Alice KNOWS Bob`` — the RELATES edge's
        ``source_chunk_ids`` must UNION both docs' chunks, not overwrite.
        Deleting one doc must leave the edge intact with the surviving
        doc's chunk in the provenance list.

        Pre-fix, ``upsert_relationships`` did ``SET r += item.properties``
        on MERGE-found edges, so doc-B's ingest replaced doc-A's chunk in
        ``source_chunk_ids``. ``delete_document("doc-B")`` then deleted
        the edge entirely even though doc-A still supports it. The fix
        special-cases RELATES in the upsert path to mirror the dedup
        remap's union idiom.
        """
        import json

        from .conftest import MockLLM

        # Both docs produce identical Alice KNOWS Bob extraction.
        def _step2_with_knows():
            return json.dumps(
                {
                    "entities": [
                        {"name": "Alice", "type": "Person", "description": "p1"},
                        {"name": "Bob", "type": "Person", "description": "p2"},
                    ],
                    "relationships": [
                        {
                            "source": "Alice",
                            "target": "Bob",
                            "type": "KNOWS",
                            "description": "Alice knows Bob",
                            "keywords": "social",
                            "weight": 0.9,
                        }
                    ],
                }
            )

        llm = MockLLM(responses=[_step2_with_knows(), _step2_with_knows()], strict=True)
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)

        await rag.ingest(text="Alice knows Bob.", document_id="doc-A", resolver=resolver)
        await rag.ingest(text="Alice also knows Bob.", document_id="doc-B", resolver=resolver)

        # After both ingests, the RELATES edge should carry BOTH chunk ids.
        result = await rag._graph_store._conn.query(
            "MATCH (:__Entity__ {name: 'Alice'})-[r:RELATES]->(:__Entity__ {name: 'Bob'}) "
            "RETURN r.source_chunk_ids AS scids",
            {},
        )
        assert result.result_set, "RELATES edge should exist after both ingests"
        scids_after_ingest = set(result.result_set[0][0] or [])
        assert len(scids_after_ingest) == 2, (
            f"upsert_relationships must UNION source_chunk_ids on shared "
            f"facts — got {scids_after_ingest!r} (expected 2 distinct chunk ids). "
            "Pre-fix, SET r += item.properties overwrote doc-A's chunk with "
            "doc-B's on the second ingest."
        )

        # Now delete doc-B. Its chunk leaves source_chunk_ids; the edge
        # survives because doc-A's chunk is still in the list.
        await rag.delete_document("doc-B")

        result = await rag._graph_store._conn.query(
            "MATCH (:__Entity__ {name: 'Alice'})-[r:RELATES]->(:__Entity__ {name: 'Bob'}) "
            "RETURN r.source_chunk_ids AS scids",
            {},
        )
        assert result.result_set, (
            "RELATES edge must SURVIVE delete_document('doc-B') because doc-A "
            "still supports the fact. Pre-fix, the edge would be removed: "
            "doc-B's ingest had clobbered doc-A's chunk in source_chunk_ids, "
            "so post-delete the list emptied and the edge dropped."
        )
        scids_after_delete = set(result.result_set[0][0] or [])
        assert len(scids_after_delete) == 1, (
            f"After deleting doc-B, RELATES.source_chunk_ids should contain "
            f"exactly one chunk (doc-A's) — got {scids_after_delete!r}."
        )

    async def test_dedup_remap_does_not_fork_survivor_into_ghost_node(
        self, real_falkordb_rag_factory, embedder
    ):
        """The remap must not create a second node carrying the survivor's id.

        Pre-fix, every ``_REMAP_QUERIES`` entry wrote the survivor inline —
        ``MERGE (s:__Entity__ {id: $survivor_id})-[nr:RELATES]->(b)`` — with
        ``s`` unbound. MERGE creates the *entire* pattern when it fails to
        match, so the survivor forked into a second, type-label-less
        ``__Entity__`` node that took the remapped edges, while the real
        labelled survivor was left with none. Nothing raised, and there is no
        uniqueness constraint on ``__Entity__.id`` to catch it.
        """
        from graphrag_sdk.storage.deduplicator import EntityDeduplicator

        rag = real_falkordb_rag_factory(llm=None, resolver=None)
        conn = rag._graph_store._conn

        await conn.query(
            "CREATE (:__Entity__:Person {id: 'alice-1', name: 'Alice', "
            "description: 'longer description that wins survivorship'})",
            {},
        )
        await conn.query(
            "CREATE (:__Entity__:Person {id: 'alice-2', name: 'Alice', description: 'short'})",
            {},
        )
        await conn.query(
            "CREATE (:__Entity__:Organization {id: 'acme', name: 'Acme', description: ''})",
            {},
        )
        await conn.query("CREATE (:Chunk {id: 'chunk-1', text: 'Alice at Acme'})", {})
        # The duplicate holds both edge kinds, so the merge query moves both.
        await conn.query(
            "MATCH (d:__Entity__ {id: 'alice-2'}), (o:__Entity__ {id: 'acme'}) "
            "CREATE (d)-[:RELATES {rel_type: 'WORKS_AT', source_chunk_ids: ['chunk-1']}]->(o)",
            {},
        )
        await conn.query(
            "MATCH (d:__Entity__ {id: 'alice-2'}), (c:Chunk {id: 'chunk-1'}) "
            "CREATE (d)-[:MENTIONED_IN]->(c)",
            {},
        )

        dedup = EntityDeduplicator(rag._graph_store, embedder)
        # Hand-written without a name vector, so pending like any entity
        # ingest writes: nothing has to mark them.
        merged = await dedup.deduplicate(judge=SameSpellingJudge())
        assert merged >= 1, "test setup: dedup should have merged alice-1/alice-2"

        # Which Alice survives is the ranking's call (the better-connected one);
        # the invariant is that exactly one node is left carrying either id.
        result = await conn.query(
            "MATCH (n:__Entity__) WHERE n.id IN ['alice-1', 'alice-2'] "
            "RETURN count(n) AS n, "
            "       sum(CASE WHEN 'Person' IN labels(n) THEN 1 ELSE 0 END) AS labelled",
            {},
        )
        node_count, labelled = result.result_set[0][0], result.result_set[0][1]
        assert node_count == 1, (
            f"exactly one node may carry the survivor id — got {node_count}. "
            "Pre-fix, the unbound MERGE forked the survivor into a "
            "label-less ghost holding the remapped edges."
        )
        assert labelled == 1, "the surviving node must keep its type label"

        # The real survivor — not a ghost — must hold the migrated edges.
        result = await conn.query(
            "MATCH (n:__Entity__) WHERE n.id IN ['alice-1', 'alice-2'] "
            "RETURN size((n)-[:RELATES]->()) AS relates, "
            "       size((n)-[:MENTIONED_IN]->()) AS mentions",
            {},
        )
        assert result.result_set[0][0] == 1, (
            "the labelled survivor must hold the remapped RELATES edge, "
            "not a ghost node with the same id"
        )
        assert result.result_set[0][1] == 1, (
            "the MENTIONED_IN remap has the same unbound-survivor shape "
            "and must also land on the real survivor"
        )

    async def test_dedup_remap_keeps_distinct_facts_between_same_pair(
        self, real_falkordb_rag_factory, embedder
    ):
        """Two different facts between the same pair must survive the merge.

        Pre-fix, the RELATES ``MERGE`` matched *any* edge between the pair
        regardless of ``rel_type``, so a survivor's ``FOUNDED`` and a
        duplicate's ``WORKS_AT`` collapsed onto one edge. ``SET nr +=
        properties(r)`` then overwrote ``rel_type`` and ``fact`` — destroying
        one fact outright and leaving *its* ``source_chunk_ids`` attached to
        the other, so a chunk vouches for a fact it never asserted.
        """
        from graphrag_sdk.storage.deduplicator import EntityDeduplicator

        rag = real_falkordb_rag_factory(llm=None, resolver=None)
        conn = rag._graph_store._conn

        await conn.query(
            "CREATE (:__Entity__:Person {id: 'alice-1', name: 'Alice', "
            "description: 'longer description that wins survivorship'})",
            {},
        )
        await conn.query(
            "CREATE (:__Entity__:Person {id: 'alice-2', name: 'Alice', description: 'short'})",
            {},
        )
        await conn.query(
            "CREATE (:__Entity__:Organization {id: 'acme', name: 'Acme', description: ''})",
            {},
        )
        await conn.query(
            "MATCH (s:__Entity__ {id: 'alice-1'}), (o:__Entity__ {id: 'acme'}) "
            "CREATE (s)-[:RELATES {rel_type: 'FOUNDED', fact: 'Alice founded Acme', "
            "source_chunk_ids: ['chunk-founded']}]->(o)",
            {},
        )
        await conn.query(
            "MATCH (d:__Entity__ {id: 'alice-2'}), (o:__Entity__ {id: 'acme'}) "
            "CREATE (d)-[:RELATES {rel_type: 'WORKS_AT', fact: 'Alice works at Acme', "
            "source_chunk_ids: ['chunk-works']}]->(o)",
            {},
        )

        dedup = EntityDeduplicator(rag._graph_store, embedder)
        # Hand-written without a name vector, so pending like any entity
        # ingest writes: nothing has to mark them.
        merged = await dedup.deduplicate(judge=SameSpellingJudge())
        assert merged >= 1, "test setup: dedup should have merged alice-1/alice-2"

        result = await conn.query(
            "MATCH (:__Entity__ {id: 'alice-1'})-[r:RELATES]->(:__Entity__ {id: 'acme'}) "
            "RETURN r.rel_type AS rel_type, r.source_chunk_ids AS scids ORDER BY r.rel_type",
            {},
        )
        by_type = {row[0]: set(row[1] or []) for row in result.result_set}
        assert set(by_type) == {"FOUNDED", "WORKS_AT"}, (
            f"both facts must survive the merge — got {sorted(by_type)}. "
            "Pre-fix, the un-keyed MERGE collapsed them onto one edge and "
            "SET nr += properties(r) overwrote rel_type, destroying a fact."
        )
        # Provenance must not cross-contaminate: each fact keeps its own chunk.
        assert by_type["FOUNDED"] == {"chunk-founded"}, (
            f"FOUNDED must keep only its own provenance — got {by_type['FOUNDED']}. "
            "The collapse mis-attributed the duplicate's chunk to the survivor's fact."
        )
        assert by_type["WORKS_AT"] == {"chunk-works"}, (
            f"WORKS_AT must keep only its own provenance — got {by_type['WORKS_AT']}."
        )

    async def test_dedup_remap_survives_relates_edge_without_rel_type(
        self, real_falkordb_rag_factory, embedder
    ):
        """A RELATES edge carrying no ``rel_type`` must not abort the remap.

        Keying the MERGE on ``rel_type`` introduces a failure mode the bug it
        fixes did not have: FalkorDB rejects a MERGE keyed on a null property
        ("Cannot merge node using null property value"), which fails the whole
        remap, so ``_remap_entity_edges`` returns False and the duplicate is
        left un-merged. ``coalesce(r.rel_type, '')`` keeps the key non-null.
        Graphs written by older versions or by hand can hold such edges.
        """
        from graphrag_sdk.storage.deduplicator import EntityDeduplicator

        rag = real_falkordb_rag_factory(llm=None, resolver=None)
        conn = rag._graph_store._conn

        await conn.query(
            "CREATE (:__Entity__:Person {id: 'alice-1', name: 'Alice', "
            "description: 'longer description that wins survivorship'})",
            {},
        )
        await conn.query(
            "CREATE (:__Entity__:Person {id: 'alice-2', name: 'Alice', description: 'short'})",
            {},
        )
        await conn.query(
            "CREATE (:__Entity__:Organization {id: 'acme', name: 'Acme', description: ''})",
            {},
        )
        # No rel_type property at all — the shape that aborts a null-keyed MERGE.
        await conn.query(
            "MATCH (d:__Entity__ {id: 'alice-2'}), (o:__Entity__ {id: 'acme'}) "
            "CREATE (d)-[:RELATES {fact: 'untyped fact'}]->(o)",
            {},
        )

        dedup = EntityDeduplicator(rag._graph_store, embedder)
        # Hand-written without a name vector, so pending like any entity
        # ingest writes: nothing has to mark them.
        merged = await dedup.deduplicate(judge=SameSpellingJudge())
        assert merged >= 1, (
            "an untyped RELATES edge must not abort the remap — the duplicate "
            "was left un-merged, which is how a null-keyed MERGE fails."
        )

        result = await conn.query(
            "MATCH (n:__Entity__) WHERE n.id IN ['alice-1', 'alice-2'] RETURN count(n) AS n", {}
        )
        assert result.result_set[0][0] == 1, "the duplicate should have been deleted"

        result = await conn.query(
            "MATCH (a:__Entity__)-[r:RELATES]->(:__Entity__ {id: 'acme'}) "
            "WHERE a.id IN ['alice-1', 'alice-2'] "
            "RETURN r.fact AS fact",
            {},
        )
        assert result.result_set, "the untyped fact must be migrated, not dropped"
        assert result.result_set[0][0] == "untyped fact"

    async def test_upsert_keeps_distinct_facts_between_same_pair(self, real_falkordb_rag_factory):
        """``upsert_relationships`` must not collapse two facts onto one edge.

        Pre-fix the write path did ``MERGE (a)-[r:RELATES]->(b)``, unkeyed, so
        one edge existed per entity pair. Writing ``Alice WORKS_AT Acme`` and
        ``Alice FOUNDED Acme`` left a single edge: one fact destroyed, and its
        ``source_chunk_ids`` folded into the survivor, so a chunk vouched for
        a fact it never asserted. This is the same defect as the dedup remap's
        un-keyed MERGE, on the path that runs for *every* ingest.
        """
        from graphrag_sdk.core.models import GraphNode, GraphRelationship

        rag = real_falkordb_rag_factory(llm=None, resolver=None)
        store = rag._graph_store

        await store.upsert_nodes(
            [
                GraphNode(id="alice", label="Person", properties={"name": "Alice"}),
                GraphNode(id="acme", label="Organization", properties={"name": "Acme"}),
            ]
        )
        await store.upsert_relationships(
            [
                GraphRelationship(
                    start_node_id="alice",
                    end_node_id="acme",
                    type="RELATES",
                    properties={
                        "rel_type": "WORKS_AT",
                        "fact": "Alice works at Acme",
                        "source_chunk_ids": ["chunk-works"],
                    },
                ),
                GraphRelationship(
                    start_node_id="alice",
                    end_node_id="acme",
                    type="RELATES",
                    properties={
                        "rel_type": "FOUNDED",
                        "fact": "Alice founded Acme",
                        "source_chunk_ids": ["chunk-founded"],
                    },
                ),
            ]
        )

        result = await store._conn.query(
            "MATCH (:__Entity__ {id: 'alice'})-[r:RELATES]->(:__Entity__ {id: 'acme'}) "
            "RETURN r.rel_type AS rel_type, r.source_chunk_ids AS scids",
            {},
        )
        by_type = {row[0]: set(row[1] or []) for row in result.result_set}
        assert set(by_type) == {"FOUNDED", "WORKS_AT"}, (
            f"both facts must be written as separate edges — got {sorted(by_type)}. "
            "The RELATES MERGE must be keyed on rel_type, not just the pair."
        )
        assert by_type["WORKS_AT"] == {"chunk-works"}
        assert by_type["FOUNDED"] == {"chunk-founded"}, (
            "each fact keeps its own provenance — the collapse used to fold "
            "both chunks onto the single surviving edge"
        )

    async def test_upsert_same_fact_twice_is_idempotent(self, real_falkordb_rag_factory):
        """Keying the MERGE on rel_type must not turn re-ingest into duplication."""
        from graphrag_sdk.core.models import GraphNode, GraphRelationship

        rag = real_falkordb_rag_factory(llm=None, resolver=None)
        store = rag._graph_store

        await store.upsert_nodes(
            [
                GraphNode(id="alice", label="Person", properties={"name": "Alice"}),
                GraphNode(id="acme", label="Organization", properties={"name": "Acme"}),
            ]
        )
        rel = GraphRelationship(
            start_node_id="alice",
            end_node_id="acme",
            type="RELATES",
            properties={
                "rel_type": "WORKS_AT",
                "fact": "Alice works at Acme",
                "source_chunk_ids": ["chunk-1"],
            },
        )
        await store.upsert_relationships([rel])
        await store.upsert_relationships([rel])

        result = await store._conn.query(
            "MATCH (:__Entity__ {id: 'alice'})-[r:RELATES]->(:__Entity__ {id: 'acme'}) "
            "RETURN count(r) AS n",
            {},
        )
        assert result.result_set[0][0] == 1, (
            "writing the same fact twice must still MERGE onto one edge"
        )


def _works_at(description: str) -> str:
    return json.dumps(
        {
            "entities": [
                {"name": "Alice", "type": "Person", "description": "a person"},
                {"name": "Acme", "type": "Organization", "description": "a company"},
            ],
            "relationships": [
                {
                    "source": "Alice",
                    "target": "Acme",
                    "type": "WORKS_AT",
                    "description": description,
                    "keywords": "work",
                    "weight": 0.9,
                }
            ],
        }
    )


class _WorksAtLLM(MockLLM):
    """Finds Alice Smith WORKS_AT Acme Corp in every chunk, answering each
    extraction step by its prompt, until ``failure`` says how to break."""

    failure: str | None = None

    def invoke(self, prompt, **kwargs):
        if self.failure == "outage":
            raise RuntimeError("503 model unavailable")
        entities = [
            {"name": "Alice Smith", "type": "Person", "description": "", "confidence": 0.99},
            {"name": "Acme Corp", "type": "Organization", "description": "", "confidence": 0.99},
        ]
        step = "step2" if "relationships" in prompt else "step1"
        works_at = {"source": "Alice Smith", "target": "Acme Corp", "type": "WORKS_AT"}
        reply = json.dumps(
            entities
            if step == "step1"
            else {"entities": entities, "relationships": [{**works_at, "description": "works"}]}
        )
        if self.failure == f"{step}_cut_off":
            reply = reply[: len(reply) // 2]
        return LLMResponse(content=reply)


async def _document_chunk_texts(rag, document_id: str) -> list[str]:
    result = await rag._graph_store.query_raw(
        "MATCH (:Document {id: $id})-[]-(c:Chunk) RETURN c.text ORDER BY c.text",
        {"id": document_id},
    )
    return [row[0] for row in result.result_set]


@pytest.mark.asyncio
@pytest.mark.integration
class TestRemovedDocumentTextLeavesSharedRelationship:
    """Two documents support one RELATES edge; removing one must not leave its
    fact or description on the edge the other keeps (issue #432)."""

    _EDGE = "MATCH (:__Entity__ {name: 'Alice'})-[r:RELATES]->(:__Entity__ {name: 'Acme'}) "

    async def _ingest_both(self, real_falkordb_rag_factory, *extra):
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import (
            ExactMatchResolution,
        )

        from .conftest import MockLLM

        llm = MockLLM(
            responses=[
                _works_at("Alice is an engineer at Acme"),
                _works_at("Alice was appointed CEO of Acme"),
                *extra,
            ],
            strict=True,
        )
        resolver = ExactMatchResolution()
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)
        await rag.ingest(text="Alice works at Acme as an engineer.", document_id="d1")
        await rag.ingest(text="Alice was appointed CEO of Acme.", document_id="d2")
        # Stands in for finalize()'s embedding of the fact the edge holds now.
        await rag._graph_store._conn.query(self._EDGE + "SET r.embedding = vecf32([0.5, 0.5])", {})
        return rag

    async def _edge(self, rag):
        rows = (
            await rag._graph_store._conn.query(
                self._EDGE + "RETURN r.fact, r.description, r.source_chunk_ids, "
                "r.embedding IS NULL",
                {},
            )
        ).result_set
        assert len(rows) == 1, rows
        return rows[0]

    async def test_deleting_the_later_document_restores_the_earlier_text(
        self, real_falkordb_rag_factory
    ):
        rag = await self._ingest_both(real_falkordb_rag_factory)
        d1_chunks = set(await rag._graph_store.get_document_chunk_ids("d1"))

        await rag.delete_document("d2")

        fact, description, chunks, unembedded = await self._edge(rag)
        assert set(chunks) == d1_chunks
        assert "CEO" not in fact and "CEO" not in description
        assert fact == "(Alice, WORKS_AT, Acme): Alice is an engineer at Acme"
        assert description == "Alice is an engineer at Acme"
        # The vector was of the removed text, so finalize() must embed again.
        assert unembedded

    async def test_deleting_the_earlier_document_keeps_the_later_text(
        self, real_falkordb_rag_factory
    ):
        rag = await self._ingest_both(real_falkordb_rag_factory)

        await rag.delete_document("d1")

        fact, description, _, unembedded = await self._edge(rag)
        assert fact == "(Alice, WORKS_AT, Acme): Alice was appointed CEO of Acme"
        assert description == "Alice was appointed CEO of Acme"
        assert not unembedded

    async def test_updating_a_document_drops_its_old_text(self, real_falkordb_rag_factory):
        rag = await self._ingest_both(
            real_falkordb_rag_factory, _works_at("Alice left the board of Acme")
        )

        await rag.update(text="Alice left the board of Acme.", document_id="d2")

        fact, description, _, _ = await self._edge(rag)
        assert description == "Alice left the board of Acme"
        assert "CEO" not in fact

        await rag.delete_document("d2")

        fact, description, _, _ = await self._edge(rag)
        assert description == "Alice is an engineer at Acme"
        assert "board" not in fact and "CEO" not in fact

    async def test_retrieval_does_not_return_the_deleted_text(self, real_falkordb_rag_factory):
        rag = await self._ingest_both(real_falkordb_rag_factory)

        await rag.delete_document("d2")

        rows = (
            await rag._graph_store._conn.query(
                "MATCH ()-[r:RELATES]->() WHERE r.fact CONTAINS 'CEO' "
                "OR r.description CONTAINS 'CEO' RETURN count(r)",
                {},
            )
        ).result_set
        assert rows[0][0] == 0


@pytest.mark.asyncio
@pytest.mark.integration
class TestProseAttributeCleanup:
    """Issue #579: a surviving entity must not keep an unsupported value."""

    @staticmethod
    def _reply(badge: int | str | None) -> list[str]:
        entity = {"name": "Ada Example", "type": "Person", "description": "A staff member"}
        attributes = {"badge_number": badge} if badge is not None else {}
        return [
            json.dumps([entity]),
            json.dumps({"entities": [{**entity, "attributes": attributes}], "relationships": []}),
        ]

    def _setup(self, factory, *badges, attribute_type="INTEGER", responses=None, **options):
        from graphrag_sdk.core.models import Attribute, Entity, Ontology
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import LLMExtractor
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import GraphExtraction
        from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

        llm = MockLLM(
            responses=responses or [r for badge in badges for r in self._reply(badge)],
            strict=True,
        )
        props = [Attribute(name="badge_number", type=attribute_type)] if attribute_type else []
        ontology = Ontology(entities=[Entity(label="Person", properties=props)], **options)
        rag = factory(llm=llm, resolver=ExactMatchResolution(), ontology=ontology)
        return rag, GraphExtraction(llm=llm, entity_extractor=LLMExtractor(llm), max_concurrency=1)

    @staticmethod
    async def _badge(rag, name="badge_number"):
        result = await rag._graph_store.query_raw(
            "MATCH (p:Person {name: 'Ada Example'}) RETURN properties(p)"
        )
        (node,) = result.result_set
        return node[0].get(name)

    @staticmethod
    async def _ingest(rag, extractor, document_id, badge=None):
        text = (
            f"Ada Example wears badge {badge}."
            if badge is not None
            else f"Ada Example helps at desk {document_id}."
        )
        return await rag.ingest(text=text, document_id=document_id, extractor=extractor)

    @pytest.mark.parametrize(
        "operation,surviving,removed,replacement,expected",
        [
            ("delete", None, "43149", None, None),
            ("update", None, "43149", None, None),
            ("delete", 43149, "43149", None, 43149),
            ("delete", 2**63 - 2, 2**63 - 1, None, 2**63 - 2),
            ("update", 43148, "43149", 43150, 43150),
        ],
        ids=["delete-only", "update-omits", "same-value", "restore-exact-integer", "update-value"],
    )
    async def test_reconciles_the_badge(
        self, real_falkordb_rag_factory, operation, surviving, removed, replacement, expected
    ):
        rag, extractor = self._setup(real_falkordb_rag_factory, surviving, removed, replacement)
        await self._ingest(rag, extractor, "d1", surviving)
        await self._ingest(rag, extractor, "d2", removed)
        await rag.finalize()
        assert await self._badge(rag) == int(removed)

        retrieval = None
        if operation == "delete" and surviving is None:
            from graphrag_sdk.retrieval.strategies.local import LocalRetrieval

            retrieval = LocalRetrieval(rag._graph_store, rag._vector_store, rag.embedder)
            before = await rag.retrieve("Who is Ada Example?", strategy=retrieval)
            assert any("badge_number: 43149" in item.content for item in before.items)

        if operation == "delete":
            await rag.delete_document("d2")
        else:
            text = (
                f"Ada Example now wears badge {replacement}."
                if replacement is not None
                else "Ada Example helps at the front desk."
            )
            await rag.update(text=text, document_id="d2", extractor=extractor)
        assert await self._badge(rag) == expected

        if retrieval:
            after = await rag.retrieve("Who is Ada Example?", strategy=retrieval)
            assert any("Ada Example" in item.content for item in after.items)
            assert all("43149" not in item.content for item in after.items)

    async def test_cached_chunk_keeps_its_own_value(self, real_falkordb_rag_factory):
        from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking

        first, second, replacement = self._reply(111), self._reply(222), self._reply(None)
        rag, extractor = self._setup(
            real_falkordb_rag_factory,
            responses=[first[0], second[0], first[1], second[1], *replacement],
        )
        chunker = FixedSizeChunking(chunk_size=64, chunk_overlap=0)
        prefix = "Ada Example wears badge 111 at the desk.".ljust(64)
        kwargs = {"document_id": "memo", "extractor": extractor, "chunker": chunker}
        await rag.ingest(text=prefix + "Ada Example wears badge 222 at the office.", **kwargs)
        assert await self._badge(rag) == 222

        result = await rag.update(
            text=prefix + "Ada Example helps at the office.", cache_unchanged_chunks=True, **kwargs
        )
        assert result.metadata["cache_stats"] == {"cached_chunks": 1, "extracted_chunks": 1}
        assert await self._badge(rag) == 111

    @pytest.mark.parametrize("legacy_id", ["d1", "d2"])
    async def test_legacy_evidence_is_not_assumed(self, real_falkordb_rag_factory, legacy_id):
        rag, extractor = self._setup(real_falkordb_rag_factory, None, 43149)
        await self._ingest(rag, extractor, "d1")
        await self._ingest(rag, extractor, "d2", 43149)
        await rag._graph_store.query_raw(
            "MATCH (:Document {id: $id})-[:PART_OF]->(:Chunk)<-[m:MENTIONED_IN]-(:Person) "
            "REMOVE m.prose_attributes, m.prose_attributes_recorded",
            {"id": legacy_id},
        )
        await rag.delete_document("d2")
        assert await self._badge(rag) == 43149

    @pytest.mark.parametrize("backfilled", [None, "30"], ids=["retired-type", "backfilled"])
    async def test_drop_and_redeclare_replaces_attribute_evidence(
        self, real_falkordb_rag_factory, backfilled
    ):
        from graphrag_sdk.core.models import Attribute

        backfill = json.dumps({"results": {"Ada Example": backfilled}})
        rag, extractor = self._setup(
            real_falkordb_rag_factory,
            attribute_type="STRING",
            responses=[*self._reply("obsolete"), backfill, *self._reply(40)],
        )
        await self._ingest(rag, extractor, "d1", "obsolete")
        await rag.drop_attribute("Person", "badge_number")
        await rag.add_attribute("Person", Attribute(name="badge_number", type="INTEGER"))
        await self._ingest(rag, extractor, "d2", 40)
        assert await self._badge(rag) == 40
        await rag.delete_document("d2")
        assert await self._badge(rag) == (int(backfilled) if backfilled else None)

    async def test_entity_backfill_records_values_on_an_existing_mention(
        self, real_falkordb_rag_factory
    ):
        _, backfill = self._reply(111)
        rag, extractor = self._setup(
            real_falkordb_rag_factory, responses=[*self._reply(None), backfill, *self._reply(222)]
        )
        await self._ingest(rag, extractor, "d1", 111)
        await rag.backfill_entity("Person")
        await self._ingest(rag, extractor, "d2", 222)
        assert await self._badge(rag) == 222
        await rag.delete_document("d2")
        assert await self._badge(rag) == 111

    @pytest.mark.parametrize(
        "renamed,second_client",
        [(False, False), (True, False), (True, True)],
        ids=["signed", "table-override", "table-declared-after-client-start"],
    )
    async def test_prose_cleanup_leaves_table_columns(
        self, real_falkordb_rag_factory, tmp_path, renamed, second_client
    ):
        from graphrag_sdk.api.main import GraphRAG
        from graphrag_sdk.core.tables import Column, TableMapping

        csv = tmp_path / "staff.csv"
        badge = 43149 if renamed else 12
        csv.write_text(f"person_id,name,badge_number\nP-1,Ada Example,{badge}\n")
        table = TableMapping(
            source=csv.name,
            label="Person",
            key="person_id",
            name="name",
            properties={"badge_number": Column("badge_number", "INTEGER")},
            stored_as={"badge_number": "badge_number"} if renamed else {},
        )
        rag, extractor = self._setup(real_falkordb_rag_factory, 43149, tables=[table])
        deletion_client = rag
        if second_client:
            deletion_client = GraphRAG(
                connection=rag._conn.config,
                embedder=rag.embedder,
                embedding_dimension=rag.embedder.dimension,
                llm=MockLLM(strict=True),
            )
        try:
            if second_client:
                assert not (await deletion_client.get_ontology()).tables
            await self._ingest(rag, extractor, "memo", 43149)
            await rag.ingest(str(csv))
            await deletion_client.delete_document("memo")
        finally:
            if second_client:
                await deletion_client.close()
        assert await self._badge(rag, table.signed_name("badge_number")) == badge
        assert await self._badge(rag) == (badge if renamed else None)

    async def test_rename_and_retry_a_failed_cleanup(self, real_falkordb_rag_factory, monkeypatch):
        from graphrag_sdk.core.exceptions import DatabaseError

        rag, extractor = self._setup(real_falkordb_rag_factory, 111, 222)
        await self._ingest(rag, extractor, "d1", 111)
        await self._ingest(rag, extractor, "d2", 222)
        store = rag._graph_store
        query = store._conn.query

        async def fail_attribute_write(cypher, *args, **kwargs):
            if "head(collect(head(vals)))" in cypher:
                raise DatabaseError("injected attribute cleanup failure")
            return await query(cypher, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(store._conn, "query", fail_attribute_write)
            with pytest.raises(DatabaseError, match="injected attribute cleanup failure"):
                await rag.delete_document("d2")
        assert await store.has_pending_delete("d2")
        assert await self._badge(rag) == 222

        await rag.rename_attribute("Person", "badge_number", "pass_number")
        await rag.delete_document("d2", if_missing="ignore")
        assert await self._badge(rag, "pass_number") == 111
        assert await self._badge(rag) is None

    async def test_concurrent_deletes_do_not_restore_removed_evidence(
        self, real_falkordb_rag_factory, monkeypatch
    ):
        from graphrag_sdk.api.main import GraphRAG

        rag, extractor = self._setup(real_falkordb_rag_factory, None, 111, 222)
        await self._ingest(rag, extractor, "no-badge")
        await self._ingest(rag, extractor, "d1", 111)
        await self._ingest(rag, extractor, "d2", 222)
        second = GraphRAG(
            connection=rag._conn.config,
            embedder=rag.embedder,
            embedding_dimension=rag.embedder.dimension,
            llm=MockLLM(strict=True),
        )
        before_write, resume = asyncio.Event(), asyncio.Event()
        query = rag._conn.query

        async def pause_before_attribute_write(cypher, *args, **kwargs):
            if "head(collect(head(vals)))" in cypher:
                before_write.set()
                await resume.wait()
            return await query(cypher, *args, **kwargs)

        monkeypatch.setattr(rag._conn, "query", pause_before_attribute_write)
        deletion = asyncio.create_task(rag.delete_document("d2"))
        try:
            await asyncio.wait_for(before_write.wait(), timeout=30)
            await second.delete_document("d1")
            assert await self._badge(rag) == 222
        finally:
            resume.set()
            try:
                await deletion
            finally:
                await second.close()
        assert await self._badge(rag) is None


@pytest.mark.asyncio
@pytest.mark.integration
class TestIngestOfChangedDocument:
    """``ingest()`` of changed content under an existing id replaces it (#370).

    Before the fix the new chunks were written beside the old ones, so the
    Document held both versions and the old version's entities stayed.
    """

    async def test_changed_text_replaces_old_chunks_and_entities(
        self, real_falkordb_rag_factory, scripted_llm
    ):
        from graphrag_sdk.core.models import UpdateResult

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1"), ("Old Auditor", "Person", "v1 only")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        v1 = "Acme Corp reported revenue of 5 million dollars in 2024."
        v2 = "Acme Corp reported revenue of 6 million dollars in 2024."

        await rag.ingest(text=v1, document_id="report")
        assert await _document_chunk_texts(rag, "report") == [v1]

        result = await rag.ingest(text=v2, document_id="report")

        assert await _document_chunk_texts(rag, "report") == [v2]
        assert await _entity_count(rag, "Old Auditor") == 0
        assert await _entity_count(rag, "Acme Corp") == 1
        assert isinstance(result, UpdateResult)
        assert result.replaced_existing and not result.no_op
        assert result.chunks_deleted == 1
        record = await rag._graph_store.get_document_record("report")
        assert record.content_hash == content_hash(v2)

        # Unchanged content is still the ingest no-op, not an update.
        again = await rag.ingest(text=v2, document_id="report")
        assert again.metadata.get("skipped_unchanged") is True
        assert await _document_chunk_texts(rag, "report") == [v2]

    async def test_changed_file_replaces_old_chunks(
        self, real_falkordb_rag_factory, scripted_llm, tmp_path, monkeypatch
    ):
        from graphrag_sdk.ingestion.loaders.text_loader import TextLoader

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        path = tmp_path / "report.txt"
        path.write_text("Acme Corp opened an office in Paris.")
        await rag.ingest(str(path))

        loads: list[str] = []
        original_load = TextLoader.load

        async def counting_load(self_loader, source, ctx):
            loads.append(source)
            return await original_load(self_loader, source, ctx)

        monkeypatch.setattr(TextLoader, "load", counting_load)
        path.write_text("Acme Corp opened an office in Berlin.")
        result = await rag.ingest(str(path))

        assert len(loads) == 1, "the edited file must be loaded once, not again by update()"

        doc_id = result.document_info.uid
        assert await _document_chunk_texts(rag, doc_id) == ["Acme Corp opened an office in Berlin."]
        record = await rag._graph_store.get_document_record(doc_id)
        assert os.path.normpath(record.path) == os.path.normpath(str(path))

    async def test_changed_text_with_auto_plan_replaces_old_chunks(
        self, real_falkordb_rag_factory, scripted_llm
    ):
        from graphrag_sdk.ingestion.ingestion_planner import HeuristicIngestionPlanner

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        planner = HeuristicIngestionPlanner()
        await rag.ingest(
            text="Acme Corp hired Alice.", document_id="memo", auto=True, planner=planner
        )

        result = await rag.ingest(
            text="Acme Corp hired Bob.", document_id="memo", auto=True, planner=planner
        )

        assert await _document_chunk_texts(rag, "memo") == ["Acme Corp hired Bob."]
        assert result.metadata["plan"]["plan"] is not None

    async def test_batch_ingest_of_changed_file_replaces_old_chunks(
        self, real_falkordb_rag_factory, scripted_llm, tmp_path
    ):
        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        path = tmp_path / "notes.txt"
        path.write_text("Acme Corp sells widgets.")
        await rag.ingest([str(path)])

        path.write_text("Acme Corp sells gadgets.")
        [result] = await rag.ingest([str(path)])

        assert not isinstance(result, Exception), result
        assert await _document_chunk_texts(rag, result.document_info.uid) == [
            "Acme Corp sells gadgets."
        ]

    async def test_batch_runs_replacements_after_its_other_ingests(
        self, real_falkordb_rag_factory, scripted_llm, tmp_path, monkeypatch
    ):
        # The edited file drops Dave and the new one adds him. Run beside the
        # new file's ingest, the replacement's orphan cleanup could delete Dave
        # after that ingest wrote him but before it linked him to its chunk.
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1"), ("Dave", "Person", "auditor")],
            [("Dave", "Person", "auditor")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        edited = tmp_path / "edited.txt"
        fresh = tmp_path / "fresh.txt"
        edited.write_text("Acme Corp was audited by Dave.")
        await rag.ingest([str(edited)])
        edited.write_text("Acme Corp was audited.")
        fresh.write_text("Dave audits companies.")

        running = 0
        seen_by_updates: list[int] = []
        original_run = IngestionPipeline.run
        original_update = rag._update

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            nonlocal running
            if "__pending__" in kwargs["document_info"].uid:
                return await original_run(self_pipeline, source, ctx, **kwargs)
            running += 1
            try:
                await asyncio.sleep(0.3)
                return await original_run(self_pipeline, source, ctx, **kwargs)
            finally:
                running -= 1

        async def watched_update(*args, **kwargs):
            seen_by_updates.append(running)
            return await original_update(*args, **kwargs)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)
        monkeypatch.setattr(rag, "_update", watched_update)

        results = await rag.ingest([str(edited), str(fresh)])

        assert not [r for r in results if isinstance(r, Exception)], results
        assert seen_by_updates == [0], "the replacement must start after the other ingests"
        assert await _document_chunk_texts(rag, results[0].document_info.uid) == [
            "Acme Corp was audited."
        ]
        assert await _entity_count(rag, "Dave") == 1

    @pytest.mark.parametrize("replace_with", ["ingest", "update"])
    async def test_replacement_waits_for_a_separate_running_ingest(
        self, real_falkordb_rag_factory, scripted_llm, replace_with, monkeypatch
    ):
        # As in the batch case, but the two writes are separate calls on the
        # same GraphRAG: the replacement starts while the other ingest is
        # mid-write, and must wait for it before its orphan cleanup.
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1"), ("Dave", "Person", "auditor")],
            [("Dave", "Person", "auditor")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        await rag.ingest(text="Acme Corp was audited by Dave.", document_id="edited")

        running = 0
        writing = asyncio.Event()
        seen_by_updates: list[int] = []
        original_run = IngestionPipeline.run
        original_update = rag._update

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            nonlocal running
            if kwargs["document_info"].uid != "fresh":
                return await original_run(self_pipeline, source, ctx, **kwargs)
            running += 1
            writing.set()
            try:
                await asyncio.sleep(0.3)
                return await original_run(self_pipeline, source, ctx, **kwargs)
            finally:
                running -= 1

        async def watched_update(*args, **kwargs):
            seen_by_updates.append(running)
            return await original_update(*args, **kwargs)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)
        monkeypatch.setattr(rag, "_update", watched_update)

        async def replace():
            await writing.wait()
            await getattr(rag, replace_with)(text="Acme Corp was audited.", document_id="edited")

        await asyncio.gather(
            rag.ingest(text="Dave audits companies.", document_id="fresh"), replace()
        )

        assert seen_by_updates == [0], "the replacement must wait for the running ingest"
        assert await _document_chunk_texts(rag, "edited") == ["Acme Corp was audited."]
        assert await _entity_count(rag, "Dave") == 1

    async def test_recovery_cleanup_waits_for_a_separate_running_ingest(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch
    ):
        # A replacement of "edited" crashed after its cutover, so the retry's
        # Phase 0 deletes the orphans it left, Dave among them. That cleanup
        # must not run while another ingest has written Dave but not linked him.
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1"), ("Dave", "Person", "auditor")],
            [("Dave", "Person", "auditor")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        await rag.ingest(text="Acme Corp was audited by Dave.", document_id="edited")
        store = rag._graph_store
        candidates = await store.get_document_entity_candidates("edited")
        old_chunks = await store.get_document_chunk_ids("edited")
        await store.delete_document_chunks("edited")
        await store.set_pending_cleanup_state("edited", candidates, old_chunks)

        running = 0
        writing = asyncio.Event()
        seen_by_cleanups: list[int] = []
        original_run = IngestionPipeline.run
        original_cleanup = rag._run_post_cutover_cleanup

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            nonlocal running
            if kwargs["document_info"].uid != "fresh":
                return await original_run(self_pipeline, source, ctx, **kwargs)
            running += 1
            writing.set()
            try:
                await asyncio.sleep(0.3)
                return await original_run(self_pipeline, source, ctx, **kwargs)
            finally:
                running -= 1

        async def watched_cleanup(document_id, ctx):
            if document_id == "edited":
                seen_by_cleanups.append(running)
            return await original_cleanup(document_id, ctx)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)
        monkeypatch.setattr(rag, "_run_post_cutover_cleanup", watched_cleanup)

        async def retry():
            await writing.wait()
            await rag.ingest(text="Acme Corp was audited.", document_id="edited")

        await asyncio.gather(
            rag.ingest(text="Dave audits companies.", document_id="fresh"), retry()
        )

        assert seen_by_cleanups and max(seen_by_cleanups) == 0, seen_by_cleanups
        assert await _document_chunk_texts(rag, "edited") == ["Acme Corp was audited."]
        assert await _entity_count(rag, "Dave") == 1

    async def test_delete_waits_for_a_separate_running_ingest(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch
    ):
        # Deleting "old" orphans Dave, whom the running ingest of "fresh" has
        # written but not yet linked: the delete's cleanup must wait for it.
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Dave", "Person", "auditor")],
            [("Dave", "Person", "auditor")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        await rag.ingest(text="Acme Corp was audited by Dave.", document_id="old")

        running = 0
        writing = asyncio.Event()
        seen_by_cleanups: list[int] = []
        original_run = IngestionPipeline.run
        original_cleanup = rag._run_post_cutover_cleanup

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            nonlocal running
            running += 1
            writing.set()
            try:
                await asyncio.sleep(0.3)
                return await original_run(self_pipeline, source, ctx, **kwargs)
            finally:
                running -= 1

        async def watched_cleanup(document_id, ctx):
            if document_id == "old":
                seen_by_cleanups.append(running)
            return await original_cleanup(document_id, ctx)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)
        monkeypatch.setattr(rag, "_run_post_cutover_cleanup", watched_cleanup)

        async def delete():
            await writing.wait()
            await rag.delete_document("old")

        await asyncio.gather(
            rag.ingest(text="Dave audits companies.", document_id="fresh"), delete()
        )

        assert seen_by_cleanups and max(seen_by_cleanups) == 0, seen_by_cleanups
        assert await _entity_count(rag, "Dave") == 1

    async def test_ingest_that_waited_for_an_update_redecides(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch
    ):
        # The ingest finds no document and waits while an update writes one.
        # Run as a first write after that, it would append beside the update.
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v2")],
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v1")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        v1 = "Acme Corp sells widgets."
        v2 = "Acme Corp sells gadgets."
        writing = asyncio.Event()
        original_run = IngestionPipeline.run

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            if kwargs.get("text") == v2:
                writing.set()
                await asyncio.sleep(0.3)
            return await original_run(self_pipeline, source, ctx, **kwargs)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)

        async def late_ingest():
            await writing.wait()
            return await rag.ingest(text=v1, document_id="doc")

        await asyncio.gather(
            rag.update(text=v2, document_id="doc", if_missing="ingest"), late_ingest()
        )

        assert await _document_chunk_texts(rag, "doc") == [v1]
        record = await rag._graph_store.get_document_record("doc")
        assert record.content_hash == content_hash(v1)

    async def test_ingest_that_waited_for_a_failed_update_recovers_it_first(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch
    ):
        # The ingest finds nothing to recover, then waits while an update
        # commits v2 and fails in its cutover. Skipped as unchanged beside the
        # committed pending, its v1 would be replaced by v2 at the next
        # recovery.
        from graphrag_sdk.core.exceptions import DatabaseError
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v2")],
            [("Acme Corp", "Organization", "v1")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        v1 = "Acme Corp sells widgets."
        v2 = "Acme Corp sells gadgets."
        await rag.ingest(text=v1, document_id="doc")
        writing = asyncio.Event()
        original_run = IngestionPipeline.run
        original_cutover = rag._graph_store.rollforward_cutover
        failed: list[str] = []

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            if kwargs.get("text") == v2:
                writing.set()
                await asyncio.sleep(0.3)
            return await original_run(self_pipeline, source, ctx, **kwargs)

        async def failing_cutover(**kwargs):
            if not failed:
                failed.append(kwargs["pending_id"])
                raise DatabaseError("connection lost")
            return await original_cutover(**kwargs)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)
        monkeypatch.setattr(rag._graph_store, "rollforward_cutover", failing_cutover)

        async def late_ingest():
            await writing.wait()
            return await rag.ingest(text=v1, document_id="doc")

        outcomes = await asyncio.gather(
            rag.update(text=v2, document_id="doc"), late_ingest(), return_exceptions=True
        )

        assert isinstance(outcomes[0], DatabaseError) and failed
        assert not isinstance(outcomes[1], BaseException), outcomes[1]
        assert await rag._graph_store.find_pending("doc") is None
        assert await _document_chunk_texts(rag, "doc") == [v1]

    async def test_auto_ingest_that_waited_for_an_update_keeps_its_plan(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch
    ):
        from graphrag_sdk.ingestion.ingestion_planner import HeuristicIngestionPlanner
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v2")],
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v1")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        v1 = "Acme Corp sells widgets."
        v2 = "Acme Corp sells gadgets."
        writing = asyncio.Event()
        original_run = IngestionPipeline.run

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            if kwargs.get("text") == v2:
                writing.set()
                await asyncio.sleep(0.3)
            return await original_run(self_pipeline, source, ctx, **kwargs)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)

        async def late_ingest():
            await writing.wait()
            return await rag.ingest(
                text=v1, document_id="doc", auto=True, planner=HeuristicIngestionPlanner()
            )

        _, result = await asyncio.gather(
            rag.update(text=v2, document_id="doc", if_missing="ingest"), late_ingest()
        )

        assert await _document_chunk_texts(rag, "doc") == [v1]
        assert result.metadata["plan"]["plan"] is not None

    @pytest.mark.parametrize("failure", ["outage", "step1_cut_off", "step2_cut_off"])
    async def test_changed_text_whose_extraction_fails_keeps_the_stored_version(
        self, real_falkordb_rag_factory, failure
    ):
        # Replacing deletes the old chunks and the facts only they supported,
        # so a chunk the model did not answer for must not replace anything.
        from graphrag_sdk.core.exceptions import ExtractionError
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import LLMExtractor
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import GraphExtraction

        llm = _WorksAtLLM()
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        extractor = GraphExtraction(llm=llm, entity_extractor=LLMExtractor(llm))
        v1 = "Alice Smith works at Acme Corp."
        v2 = "Alice Smith works at Acme Corp since 2020."

        async def facts():
            result = await rag._graph_store.query_raw(
                "MATCH (a)-[r:RELATES]->(b) RETURN a.name, r.rel_type, b.name"
            )
            return result.result_set

        await rag.ingest(text=v1, document_id="memo", extractor=extractor)
        assert await facts() == [["Alice Smith", "WORKS_AT", "Acme Corp"]]

        llm.failure = failure
        with pytest.raises(ExtractionError):
            await rag.ingest(text=v2, document_id="memo", extractor=extractor)

        assert await _document_chunk_texts(rag, "memo") == [v1]
        assert await facts() == [["Alice Smith", "WORKS_AT", "Acme Corp"]]
        record = await rag._graph_store.get_document_record("memo")
        assert record.content_hash == content_hash(v1)

        llm.failure = None
        result = await rag.ingest(text=v2, document_id="memo", extractor=extractor)

        assert result.replaced_existing is True
        assert await _document_chunk_texts(rag, "memo") == [v2]
        assert await facts() == [["Alice Smith", "WORKS_AT", "Acme Corp"]]
        record = await rag._graph_store.get_document_record("memo")
        assert record.content_hash == content_hash(v2)

    async def test_changed_text_deleted_while_waiting_is_written(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch
    ):
        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        v2 = "Acme Corp moved to Berlin."
        await rag.ingest(text="Acme Corp moved to Paris.", document_id="memo")
        original_update = rag._update

        async def deleted_first(*args, **kwargs):
            await rag.delete_document("memo")
            return await original_update(*args, **kwargs)

        monkeypatch.setattr(rag, "_update", deleted_first)

        await rag.ingest(text=v2, document_id="memo")

        assert await _document_chunk_texts(rag, "memo") == [v2]
        record = await rag._graph_store.get_document_record("memo")
        assert record.content_hash == content_hash(v2)

    async def test_structural_replacement_deleted_while_waiting_keeps_its_elements(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch
    ):
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )
        from graphrag_sdk.ingestion.ingestion_planner import IngestionPlan

        class Structural:
            async def plan(self, text, *, source=None, ctx=None):
                return IngestionPlan(chunker="structural")

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v2")],
            [("Acme Corp", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        await rag.ingest(text="Acme Corp moved to Paris.", document_id="memo")
        original_update = rag._update
        elements: list[object] = []
        original_chunk = StructuralChunking.chunk_document

        async def deleted_first(*args, **kwargs):
            await rag.delete_document("memo")
            return await original_update(*args, **kwargs)

        async def spy(self_chunker, document, ctx):
            elements.append(document.elements)
            return await original_chunk(self_chunker, document, ctx)

        monkeypatch.setattr(rag, "_update", deleted_first)
        monkeypatch.setattr(StructuralChunking, "chunk_document", spy)

        result = await rag.ingest(
            text="# Move\n\nAcme Corp moved to Berlin.\n\n# Later\n\n- one\n- two\n- three\n",
            document_id="memo",
            planner=Structural(),
        )

        assert result.metadata["plan"]["plan"]["chunker"] == "structural"
        assert elements and elements[0], "the structural chunker lost the parsed elements"

    async def test_changed_file_rebound_while_waiting_is_not_rebound_back(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch, tmp_path
    ):
        # The ingest passes the path guard while the id is bound to a.txt,
        # then waits while an update rebinds the id to b.txt.
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "a1")],
            [("Acme Corp", "Organization", "b")],
            [("Acme Corp", "Organization", "a2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        a.write_text("Acme Corp sells widgets.")
        b_text = "Acme Corp sells bolts."
        b.write_text(b_text)
        await rag.ingest(str(a), document_id="doc")
        a.write_text("Acme Corp sells gadgets.")
        writing = asyncio.Event()
        original_run = IngestionPipeline.run

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            loaded = kwargs.get("loaded_document")
            if loaded is not None and loaded.text == b_text:
                writing.set()
                await asyncio.sleep(0.3)
            return await original_run(self_pipeline, source, ctx, **kwargs)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)

        async def late_ingest():
            await writing.wait()
            await rag.ingest(str(a), document_id="doc")

        _, late = await asyncio.gather(
            rag.update(str(b), document_id="doc"), late_ingest(), return_exceptions=True
        )

        assert isinstance(late, ValueError) and "refusing to rebind" in str(late), late
        record = await rag._graph_store.get_document_record("doc")
        assert record.path == str(b)
        assert await _document_chunk_texts(rag, "doc") == [b_text]

    async def test_concurrent_first_ingests_of_one_id_do_not_mix(
        self, real_falkordb_rag_factory, scripted_llm, monkeypatch
    ):
        from graphrag_sdk.ingestion.pipeline import IngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "one")],
            [("Acme Corp", "Organization", "two")],
            [("Acme Corp", "Organization", "three")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        v1 = "Acme Corp sells widgets."
        v2 = "Acme Corp sells gadgets."
        original_run = IngestionPipeline.run

        async def slow_run(self_pipeline, source, ctx, **kwargs):
            await asyncio.sleep(0.3)
            return await original_run(self_pipeline, source, ctx, **kwargs)

        monkeypatch.setattr(IngestionPipeline, "run", slow_run)

        await asyncio.gather(
            rag.ingest(text=v1, document_id="doc"), rag.ingest(text=v2, document_id="doc")
        )

        chunks = await _document_chunk_texts(rag, "doc")
        assert chunks in ([v1], [v2]), chunks
        record = await rag._graph_store.get_document_record("doc")
        assert record.content_hash == content_hash(chunks[0])

    async def test_document_without_a_hash_is_replaced_not_appended(
        self, real_falkordb_rag_factory, scripted_llm
    ):
        # A replacement whose writes came up short is promoted without a hash,
        # with chunks keyed on the update's pending id. Re-ingesting the same
        # text must not write a second, canonically keyed chunk set beside it.
        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1")],
            [("Acme Corp", "Organization", "v2")],
            [("Acme Corp", "Organization", "v2 again")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        v2 = "Acme Corp moved to Berlin."
        await rag.ingest(text="Acme Corp moved to Paris.", document_id="memo")
        await rag.ingest(text=v2, document_id="memo")
        await rag._graph_store.query_raw(
            "MATCH (d:Document {id: 'memo'}) SET d.content_hash = NULL", {}
        )

        await rag.ingest(text=v2, document_id="memo")

        assert await _document_chunk_texts(rag, "memo") == [v2]
        record = await rag._graph_store.get_document_record("memo")
        assert record.content_hash == content_hash(v2)

    @pytest.mark.parametrize("empty", ["", "   \n"])
    async def test_empty_replacement_is_refused_and_keeps_the_document(
        self, real_falkordb_rag_factory, scripted_llm, empty
    ):
        llm = scripted_llm([("Acme Corp", "Organization", "v1")])
        rag = real_falkordb_rag_factory(llm=llm, resolver=None)
        v1 = "Acme Corp opened in Paris."
        await rag.ingest(text=v1, document_id="memo")

        with pytest.raises(ValueError, match="produced no chunks"):
            await rag.ingest(text=empty, document_id="memo")

        assert await _document_chunk_texts(rag, "memo") == [v1]
        record = await rag._graph_store.get_document_record("memo")
        assert record.content_hash == content_hash(v1)

        # An explicit update() to empty text is a deliberate replacement.
        result = await rag.update(text=empty, document_id="memo")
        assert result.chunks_indexed == 0
        assert await _document_chunk_texts(rag, "memo") == []


@pytest.mark.asyncio
@pytest.mark.integration
async def test_an_updated_fact_is_re_embedded_by_finalize(real_falkordb_rag_factory, embedder):
    """#431: update() changes a fact; the next finalize() embeds the new fact."""
    from graphrag_sdk.core.models import GraphData, GraphNode, GraphRelationship
    from graphrag_sdk.ingestion.extraction_strategies.base import ExtractionStrategy

    from .conftest import MockLLM

    class _OneFact(ExtractionStrategy):
        async def extract(self, chunks, ontology, ctx):
            data = GraphData()
            for chunk in chunks.chunks:
                fact = f"Alice: {chunk.text}"
                data.nodes += [
                    GraphNode(id="alice", label="Person", properties={"name": "Alice"}),
                    GraphNode(id="acme", label="Organization", properties={"name": "Acme"}),
                ]
                data.relationships.append(
                    GraphRelationship(
                        start_node_id="alice",
                        end_node_id="acme",
                        type="RELATES",
                        properties={
                            "rel_type": "WORKS_AT",
                            "fact": fact,
                            "source_chunk_ids": [chunk.uid],
                        },
                    )
                )
            return data

    rag = real_falkordb_rag_factory(llm=MockLLM(), resolver=None)
    await rag.ingest(text="junior engineer at Acme.", document_id="d", extractor=_OneFact())
    await rag.finalize()
    await rag.update(text="CEO of Acme.", document_id="d", extractor=_OneFact())

    result = await rag.finalize()

    rows = (
        await rag._graph_store.query_raw("MATCH ()-[r:RELATES]->() RETURN r.fact, r.embedding")
    ).result_set
    assert result.relationships_embedded == 1
    assert len(rows) == 1
    assert rows[0][0] == "Alice: CEO of Acme."
    assert rows[0][1] == pytest.approx(embedder.embed_query("Alice: CEO of Acme."))
