"""Integration tests — verify top-level imports and cross-module interactions."""

from __future__ import annotations

import os

import pytest

from graphrag_sdk.core.exceptions import DatabaseError
from graphrag_sdk.core.providers import Embedder

from .conftest import falkordb_test_server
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


def _names_rag(factory):
    """A GraphRAG whose extraction names whichever of Zedrick, Quillon and
    Marlowe a chunk mentions, with no relations: (rag, extractor, resolver)."""
    import json

    from graphrag_sdk.core.models import ExtractedEntity, LLMResponse
    from graphrag_sdk.ingestion.extraction_strategies import EntityExtractor, GraphExtraction
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    from .conftest import MockLLM

    names = ("Zedrick", "Quillon", "Marlowe")

    def named_in(text: str) -> list[str]:
        return [n for n in names if n in text]

    class _Names(EntityExtractor):
        async def extract_entities(self, text, entity_types, source_chunk_id):
            return [
                ExtractedEntity(
                    name=n, type="Person", description="d", source_chunk_ids=[source_chunk_id]
                )
                for n in named_in(text)
            ]

    class _Verify(MockLLM):
        async def ainvoke_messages(self, messages, *, max_retries=3, **kwargs):
            prompt = " ".join(str(getattr(m, "content", m)) for m in messages)
            sentence = next(
                s
                for s in ("Zedrick met Quillon.", "Quillon stayed home.", "Zedrick met Marlowe.")
                if s in prompt
            )
            entities = [
                {"name": n, "type": "Person", "description": "d"} for n in named_in(sentence)
            ]
            return LLMResponse(content=json.dumps({"entities": entities, "relationships": []}))

    llm = _Verify()
    resolver = ExactMatchResolution()
    rag = factory(llm=llm, resolver=resolver)
    return rag, GraphExtraction(llm, entity_extractor=_Names()), resolver


def _hold_after_writing(rag, name: str, release, held=None) -> None:
    """Hold the first write of the entity ``name``, before its ingest links it
    to its Document, until ``release`` is set or two seconds pass. ``held``,
    if given, is set when the hold begins."""
    import asyncio

    real_upsert = rag._graph_store.upsert_nodes
    first = [True]

    async def upsert_nodes(nodes):
        written = await real_upsert(nodes)
        # A table's record chunk carries the row's columns, ``name`` among them.
        if first[0] and any(
            n.label != "Chunk" and n.properties.get("name") == name for n in nodes
        ):
            first[0] = False
            if held is not None:
                held.set()
            try:
                await asyncio.wait_for(release.wait(), timeout=2)
            except asyncio.TimeoutError:
                # The expected path once such work is deferred: what sets
                # ``release`` waits until this ingest is written, so it cannot
                # finish while the ingest is held here. Release it after the
                # pause.
                pass
        return written

    rag._graph_store.upsert_nodes = upsert_nodes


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


def _person_tables_ontology(*, people: str | None):
    """Person, the table ``guests.csv``, and ``people.csv`` declared as a table
    of rows, as edges, or (``None``) not at all."""
    from graphrag_sdk import (
        Attribute,
        EndpointMapping,
        Entity,
        Ontology,
        RelationshipMapping,
        TableMapping,
    )

    tables = [TableMapping(source="guests.csv", label="Person", key="guest_id", name="name")]
    if people == "rows":
        tables.append(
            TableMapping(source="people.csv", label="Person", key="person_id", name="name")
        )
    edges = RelationshipMapping(
        source="people.csv",
        start=EndpointMapping("Person", "badge", "person_id"),
        end=EndpointMapping("Person", "badge", "name"),
        type="KNOWS",
        missing_endpoint="skip",  # no Person has a badge
    )
    return Ontology(
        entities=[Entity(label="Person", properties=[Attribute(name="badge", type="STRING")])],
        tables=tables,
        relationship_tables=[edges] if people == "edges" else [],
    )


def _propose_people_as_rows(rag) -> None:
    """Have ``rag`` propose ``people.csv`` as a table of rows, as if it had
    asked the model. Declaring the file as edges then replaces the proposal."""
    import dataclasses

    declared = _person_tables_ontology(people="rows").tables[1]
    rag._natural_mappings["people.csv"] = dataclasses.replace(declared, derived=True)


async def _with_a_people_table(factory, tmp_path, *, proposed: bool):
    """:func:`_names_rag` with ``people.csv`` ingested as rows: Zedrick and
    Quillon, on the nodes a document naming them writes to as well. Its mapping
    is declared, or one the SDK ``proposed``. Returns (rag, extraction
    strategies, the file's path)."""
    rag, extractor, resolver = _names_rag(factory)
    await rag.set_ontology(_person_tables_ontology(people=None if proposed else "rows"))
    if proposed:
        _propose_people_as_rows(rag)
    path = tmp_path / "people.csv"
    path.write_text("person_id,name\n1,Zedrick\n2,Quillon\n")
    await rag.ingest(str(path))
    assert await _people_mappings(rag) == (["proposed" if proposed else "declared"], [])
    assert await _entity_count(rag, "Zedrick") == await _entity_count(rag, "Quillon") == 1
    return rag, {"extractor": extractor, "resolver": resolver}, path


async def _people_mappings(rag) -> tuple[list[str], list[str]]:
    """The stored mappings of ``people.csv``: as rows, and as edges."""
    stored = await rag._ontology_store.load()
    rows = [m for m in stored.tables if m.source == "people.csv"]
    return (
        ["proposed" if m.derived else "declared" for m in rows],
        [m.source for m in stored.relationship_tables],
    )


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

    async def test_incomplete_reingest_of_changed_text_retires_the_old_hash(
        self, real_falkordb_rag_factory, resolver
    ):
        """An ingest of changed text under an id whose Document holds a hash,
        ending incomplete, leaves no hash. The upsert merges properties, so the
        old hash used to stay, and an update() back to the old text no-opped on
        it while the graph held the new text's partial extraction."""
        import json

        from .conftest import MockLLM

        def step2(name: str) -> str:
            entity = {"name": name, "type": "Person", "description": "here"}
            return json.dumps({"entities": [entity], "relationships": []})

        llm = MockLLM(
            responses=[step2("Carol"), '{"entities": [', step2("Carol")],
            strict=True,
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)

        await rag.ingest(text="Carol is here.", document_id="doc-A", resolver=resolver)
        first = await rag._graph_store.get_document_record("doc-A")
        assert first is not None and first.content_hash

        # Changed text; the step-2 reply is cut off, so the run is incomplete.
        partial = await rag.ingest(
            text="Carol moved to Lisbon.", document_id="doc-A", resolver=resolver
        )
        assert partial.metadata.get("incomplete_writes")
        record = await rag._graph_store.get_document_record("doc-A")
        assert record is not None and record.content_hash is None

        restored = await rag.update(text="Carol is here.", document_id="doc-A", resolver=resolver)
        assert not restored.no_op
        record = await rag._graph_store.get_document_record("doc-A")
        assert record is not None and record.content_hash == first.content_hash

    async def test_retrying_an_incomplete_ingest_replaces_what_it_left(
        self, real_falkordb_rag_factory, resolver
    ):
        """A failed step 2 keeps the chunk's step-1 entities, unverified. A
        retried ingest() of the same text whose step 2 drops one of them must
        not certify it with the hash: the hashless Document is replaced through
        update(), not written onto."""
        import json

        from graphrag_sdk.core.models import ExtractedEntity
        from graphrag_sdk.ingestion.extraction_strategies import (
            EntityExtractor,
            GraphExtraction,
        )

        from .conftest import MockLLM

        class _CarolAndDave(EntityExtractor):
            async def extract_entities(self, text, entity_types, source_chunk_id):
                return [
                    ExtractedEntity(
                        name=name,
                        type="Person",
                        description="here",
                        source_chunk_ids=[source_chunk_id],
                    )
                    for name in ("Carol", "Dave")
                ]

        carol_only = json.dumps(
            {
                "entities": [{"name": "Carol", "type": "Person", "description": "here"}],
                "relationships": [],
            }
        )
        llm = MockLLM(responses=['{"entities": [', carol_only], strict=True)
        extractor = GraphExtraction(llm, entity_extractor=_CarolAndDave())
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)
        text = "Carol is here."

        async def ingest():
            return await rag.ingest(
                text=text, document_id="doc-A", extractor=extractor, resolver=resolver
            )

        partial = await ingest()
        assert partial.metadata.get("incomplete_writes")
        assert await _entity_count(rag, "Dave") == 1, "step 1's unverified entity was written"

        retry = await ingest()
        assert await _entity_count(rag, "Dave") == 0, "the failed run's entity was kept"
        assert await _entity_count(rag, "Carol") == 1
        assert getattr(retry, "replaced_existing", False), "the retry wrote onto it"
        record = await rag._graph_store.get_document_record("doc-A")
        assert record is not None and record.content_hash
        assert (await ingest()).metadata.get("skipped_unchanged")

    async def test_batch_handoff_waits_for_siblings_before_orphan_cleanup(
        self, real_falkordb_rag_factory, tmp_path
    ):
        """ingest([a, b]) where a is hashless and its new text drops Zedrick,
        while b mentions Zedrick. a goes through update(), whose orphan cleanup
        deletes an entity no Document mentions. b links Zedrick to its Document
        only after writing him, so a cleanup in that gap deleted him for good."""
        import asyncio

        rag, extractor, resolver = _names_rag(real_falkordb_rag_factory)
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        a.write_text("Zedrick met Quillon.")
        await rag.ingest(str(a), extractor=extractor, resolver=resolver)
        await rag._graph_store.query_raw("MATCH (d:Document) REMOVE d.content_hash")
        a.write_text("Quillon stayed home.")
        b.write_text("Zedrick met Marlowe.")

        # Hold b between writing Zedrick and linking him until a's update()
        # has finished, the interleaving that lost him.
        updated = asyncio.Event()
        real_update = rag.update

        async def update(*args, **kwargs):
            try:
                return await real_update(*args, **kwargs)
            finally:
                updated.set()

        rag.update = update
        _hold_after_writing(rag, "Zedrick", updated)

        results = await rag.ingest([str(a), str(b)], extractor=extractor, resolver=resolver)

        assert not any(isinstance(r, Exception) for r in results), results
        assert getattr(results[0], "replaced_existing", False)
        assert await _entity_count(rag, "Zedrick") == 1, "a's cleanup deleted b's entity"

    async def test_a_replacement_waits_for_another_documents_ingest(
        self, real_falkordb_rag_factory
    ):
        """The batch case with two separate ingest() calls: a is hashless and
        its new text drops Zedrick, b mentions Zedrick. a's update() must not
        run its orphan cleanup while b has written Zedrick but not linked him."""
        import asyncio

        rag, extractor, resolver = _names_rag(real_falkordb_rag_factory)
        strategies = {"extractor": extractor, "resolver": resolver}
        await rag.ingest(text="Zedrick met Quillon.", document_id="a", **strategies)
        await rag._graph_store.query_raw("MATCH (d:Document) REMOVE d.content_hash")

        held, updated = asyncio.Event(), asyncio.Event()
        real_update = rag.update

        async def update(*args, **kwargs):
            try:
                return await real_update(*args, **kwargs)
            finally:
                updated.set()

        rag.update = update
        _hold_after_writing(rag, "Zedrick", updated, held)

        b = asyncio.create_task(
            rag.ingest(text="Zedrick met Marlowe.", document_id="b", **strategies)
        )
        await asyncio.wait_for(held.wait(), timeout=10)
        a = await rag.ingest(text="Quillon stayed home.", document_id="a", **strategies)
        await b

        assert getattr(a, "replaced_existing", False)
        assert await _entity_count(rag, "Zedrick") == 1, "a's cleanup deleted b's entity"

    async def test_a_second_ingest_of_a_document_waits_for_the_first(
        self, real_falkordb_rag_factory
    ):
        """Two ingest() calls of one document at once. Its content_hash is
        written last, so mid-write it looks like a document an earlier run
        left incomplete, which ingest() replaces through update(). The second
        call must wait for the first instead of replacing it as it writes."""
        import asyncio

        rag, extractor, resolver = _names_rag(real_falkordb_rag_factory)
        held, second_done = asyncio.Event(), asyncio.Event()
        _hold_after_writing(rag, "Zedrick", second_done, held)

        async def ingest():
            return await rag.ingest(
                text="Zedrick met Marlowe.",
                document_id="doc",
                extractor=extractor,
                resolver=resolver,
            )

        async def second():
            try:
                return await ingest()
            finally:
                second_done.set()

        first = asyncio.create_task(ingest())
        await asyncio.wait_for(held.wait(), timeout=10)
        results = await asyncio.gather(first, second())

        assert not results[0].metadata.get("incomplete_writes"), results[0].metadata
        assert not getattr(results[1], "replaced_existing", False), "it replaced the first"
        assert results[1].metadata.get("skipped_unchanged")
        record = await rag._graph_store.get_document_record("doc")
        assert record is not None and record.content_hash
        assert await _entity_count(rag, "Zedrick") == 1

    async def test_a_delete_waits_for_an_ingest_sharing_its_entity(
        self, real_falkordb_rag_factory
    ):
        """delete_document("a") while b is being ingested; both mention
        Zedrick. The delete's orphan cleanup must not run while b has written
        Zedrick but not yet linked him."""
        import asyncio

        rag, extractor, resolver = _names_rag(real_falkordb_rag_factory)
        strategies = {"extractor": extractor, "resolver": resolver}
        await rag.ingest(text="Zedrick met Quillon.", document_id="a", **strategies)
        held, deleted = asyncio.Event(), asyncio.Event()
        _hold_after_writing(rag, "Zedrick", deleted, held)

        b = asyncio.create_task(
            rag.ingest(text="Zedrick met Marlowe.", document_id="b", **strategies)
        )
        await asyncio.wait_for(held.wait(), timeout=10)
        try:
            await rag.delete_document("a")
        finally:
            deleted.set()
        await b

        assert await _entity_count(rag, "Zedrick") == 1, "the delete removed b's entity"
        assert await _entity_count(rag, "Quillon") == 0

    @pytest.mark.parametrize("removal", ["drop_table", "declared as edges"])
    async def test_removing_a_table_waits_for_an_ingest_sharing_its_entity(
        self, real_falkordb_rag_factory, tmp_path, removal
    ):
        """A table goes while b is being ingested; both hold Zedrick. Dropping
        it, or declaring as edges a file it was proposed for, deletes its
        Document, whose orphan cleanup must not run while b has written
        Zedrick but not yet linked him."""
        import asyncio

        proposed = removal != "drop_table"
        rag, strategies, _ = await _with_a_people_table(
            real_falkordb_rag_factory, tmp_path, proposed=proposed
        )
        held, removed = asyncio.Event(), asyncio.Event()
        _hold_after_writing(rag, "Zedrick", removed, held)

        b = asyncio.create_task(
            rag.ingest(text="Zedrick met Marlowe.", document_id="b", **strategies)
        )
        await asyncio.wait_for(held.wait(), timeout=10)
        try:
            if proposed:
                remove = rag.set_ontology(_person_tables_ontology(people="edges"))
            else:
                remove = rag.drop_table("people.csv")
            await asyncio.wait_for(remove, timeout=30)
        finally:
            removed.set()
        await b

        assert await _entity_count(rag, "Zedrick") == 1, "the removal deleted b's entity"
        assert await _entity_count(rag, "Quillon") == 0, "the table's own row stayed"
        assert await rag._graph_store.get_document_record("people.csv") is None
        assert await _people_mappings(rag) == ([], ["people.csv"] if proposed else [])

    async def test_set_ontology_beside_a_table_ingest_does_not_deadlock(
        self, real_falkordb_rag_factory, tmp_path
    ):
        """set_ontology() replaces a proposal while guests.csv is written, and
        another ingest arrives while it waits. The table's ingest registers its
        mapping, so it takes the ontology lock inside the writers' lock."""
        import asyncio

        rag, strategies, _ = await _with_a_people_table(
            real_falkordb_rag_factory, tmp_path, proposed=True
        )
        guests = tmp_path / "guests.csv"
        guests.write_text("guest_id,name\n1,Zedrick\n")
        held, removed = asyncio.Event(), asyncio.Event()
        _hold_after_writing(rag, "Zedrick", removed, held)

        async def declare():
            try:
                await rag.set_ontology(_person_tables_ontology(people="edges"))
            finally:
                removed.set()

        running = [asyncio.create_task(rag.ingest(str(guests)))]
        await asyncio.wait_for(held.wait(), timeout=10)
        running.append(asyncio.create_task(declare()))
        await asyncio.sleep(0.1)
        later = rag.ingest(text="Quillon stayed home.", document_id="late", **strategies)
        running.append(asyncio.create_task(later))
        await asyncio.wait_for(asyncio.gather(*running), timeout=30)

        assert await _entity_count(rag, "Zedrick") == 1, "the removal deleted the guest"
        assert await _entity_count(rag, "Quillon") == 1, "the later ingest's entity is gone"
        assert await _people_mappings(rag) == ([], ["people.csv"])

    async def test_first_use_by_two_ingests_that_replaces_a_proposal_does_not_deadlock(
        self, real_falkordb_rag_factory, tmp_path
    ):
        """A new GraphRAG declares people.csv as edges, and its first two calls
        are ingests. Setting the ontology up removes the proposal, which needs
        alone the lock that ingests share."""
        import asyncio

        first, _, _ = await _with_a_people_table(
            real_falkordb_rag_factory, tmp_path, proposed=True
        )
        rag, extractor, resolver = _names_rag(
            lambda **kw: real_falkordb_rag_factory(
                connection=first._conn, ontology=_person_tables_ontology(people="edges"), **kw
            )
        )
        await asyncio.wait_for(
            asyncio.gather(
                *(
                    rag.ingest(text=text, document_id=doc, extractor=extractor, resolver=resolver)
                    for doc, text in (("a", "Zedrick met Marlowe."), ("b", "Zedrick met Quillon."))
                )
            ),
            timeout=30,
        )
        assert await _people_mappings(rag) == ([], ["people.csv"])
        assert await rag._graph_store.get_document_record("people.csv") is None
        for name in ("Zedrick", "Quillon", "Marlowe"):
            assert await _entity_count(rag, name) == 1

    @pytest.mark.parametrize("stored", ["before first use", "after it"])
    async def test_a_table_ingest_that_replaces_a_proposal_does_not_deadlock(
        self, real_falkordb_rag_factory, tmp_path, stored
    ):
        """Ingesting people.csv as the edges it is declared to be removes the
        proposal stored for it: as the ontology is set up or, when another
        GraphRAG stored the proposal later than that, as the ingest registers
        its mapping, already sharing the writers' lock."""
        import asyncio

        first, _, path = await _with_a_people_table(
            real_falkordb_rag_factory, tmp_path, proposed=True
        )
        rag, _, _ = _names_rag(
            lambda **kw: real_falkordb_rag_factory(
                connection=first._conn, ontology=_person_tables_ontology(people="edges"), **kw
            )
        )
        if stored == "after it":
            await rag.get_ontology()
            await first.get_ontology()
            await first.drop_table("people.csv")
            _propose_people_as_rows(first)
            await first.ingest(str(path))
            assert (await _people_mappings(rag))[0] == ["proposed"]

        await asyncio.wait_for(rag.ingest(str(path)), timeout=30)

        assert await _people_mappings(rag) == ([], ["people.csv"])
        assert await rag._graph_store.get_document_record("people.csv") is None
        assert await _entity_count(rag, "Zedrick") == 0

    async def test_an_ingest_probes_for_recovery_once(self, real_falkordb_rag_factory):
        """The check made under the writers' lock is Phase 0's own probes, so
        an ingest with nothing to recover skips Phase 0 instead of repeating
        them, and reuses the Document record it read."""
        rag, extractor, resolver = _names_rag(real_falkordb_rag_factory)
        store = rag._graph_store
        calls: list[str] = []
        for name in ("has_pending_delete", "find_pending", "get_cleanup_state"):
            real = getattr(store, name)

            async def probe(*args, _real=real, _name=name, **kwargs):
                calls.append(_name)
                return await _real(*args, **kwargs)

            setattr(store, name, probe)
        real_record = store.get_document_record

        async def get_document_record(document_id, *args, **kwargs):
            if document_id == "doc":
                calls.append("get_document_record")
            return await real_record(document_id, *args, **kwargs)

        store.get_document_record = get_document_record

        await rag.ingest(
            text="Zedrick met Marlowe.", document_id="doc", extractor=extractor, resolver=resolver
        )

        for probe in ("has_pending_delete", "find_pending", "get_cleanup_state"):
            assert calls.count(probe) == 1, calls
        # This check's read, and the pipeline's own unchanged-content check.
        assert calls.count("get_document_record") == 2, calls

    async def test_an_update_of_a_document_waits_for_its_ingest(
        self, real_falkordb_rag_factory
    ):
        """update() of a document while it is still being ingested, so it
        has no content_hash yet. The update must wait and then replace the
        finished ingest, not cut over beneath it."""
        import asyncio

        from graphrag_sdk.ingestion.pipeline import content_hash

        rag, extractor, resolver = _names_rag(real_falkordb_rag_factory)
        strategies = {"extractor": extractor, "resolver": resolver}
        held, updated = asyncio.Event(), asyncio.Event()
        _hold_after_writing(rag, "Zedrick", updated, held)

        ingest = asyncio.create_task(
            rag.ingest(text="Zedrick met Marlowe.", document_id="doc", **strategies)
        )
        await asyncio.wait_for(held.wait(), timeout=10)

        async def update():
            try:
                return await rag.update(
                    text="Quillon stayed home.", document_id="doc", **strategies
                )
            finally:
                updated.set()

        ingested, result = await asyncio.gather(ingest, update())

        assert not ingested.metadata.get("incomplete_writes"), ingested.metadata
        assert result.replaced_existing
        record = await rag._graph_store.get_document_record("doc")
        assert record is not None and record.content_hash == content_hash("Quillon stayed home.")
        assert await _entity_count(rag, "Zedrick") == 0, "the ingest's text outlived the update"
        assert await _entity_count(rag, "Quillon") == 1

    async def test_batch_recovery_waits_for_siblings_before_orphan_cleanup(
        self, real_falkordb_rag_factory, tmp_path
    ):
        """ingest([a, b]) where an update() of a crashed past its commit point,
        leaving Phase 0 to roll it forward and clean up Zedrick and Quillon,
        while b mentions Zedrick. That cleanup deletes an entity no Document
        mentions, so it must not run while b has written Zedrick but not yet
        linked him either."""
        import asyncio

        rag, extractor, resolver = _names_rag(real_falkordb_rag_factory)
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        a.write_text("Zedrick met Quillon.")
        await rag.ingest(str(a), extractor=extractor, resolver=resolver)
        a_id = rag._resolve_document_id(str(a), None, None)
        record = await rag._graph_store.get_document_record(a_id)
        assert record is not None and record.path

        # What an update() of a leaves when it crashes after its commit
        # marker: a COMMITTED pending whose cleanup state names a's entities.
        conn = rag._graph_store._conn
        candidates = [
            row[0]
            for row in (
                await conn.query(
                    "MATCH (e:__Entity__)-[:MENTIONED_IN]->(:Chunk)<-[:PART_OF]-"
                    "(:Document {id: $id}) RETURN DISTINCT e.id",
                    {"id": a_id},
                )
            ).result_set
        ]
        old_chunks = [
            row[0]
            for row in (
                await conn.query(
                    "MATCH (:Document {id: $id})-[:PART_OF]->(c:Chunk) RETURN c.id",
                    {"id": a_id},
                )
            ).result_set
        ]
        assert len(candidates) == 2, "test setup: a mentions Zedrick and Quillon"
        pending_id = f"{a_id}__pending__crash001"
        await conn.query(
            "CREATE (p:Document {id: $pid, path: $path, content_hash: 'h'})"
            "-[:PART_OF]->(:Chunk {id: 'crash-chunk-1', text: 'new'})",
            {"pid": pending_id, "path": record.path},
        )
        await rag._graph_store.set_pending_cleanup_state(pending_id, candidates, old_chunks)
        assert await rag._graph_store.mark_pending_committed(pending_id) == 1
        a.write_text("Quillon stayed home.")
        b.write_text("Zedrick met Marlowe.")

        # Hold b between writing Zedrick and linking him until a's Phase 0
        # has finished.
        recovered = asyncio.Event()
        real_phase0 = rag._phase0_recover_prior_operations

        async def phase0(resolved_id, ctx):
            try:
                return await real_phase0(resolved_id, ctx)
            finally:
                if resolved_id == a_id:
                    recovered.set()

        rag._phase0_recover_prior_operations = phase0
        _hold_after_writing(rag, "Zedrick", recovered)

        results = await rag.ingest([str(a), str(b)], extractor=extractor, resolver=resolver)

        assert not any(isinstance(r, Exception) for r in results), results
        assert await rag._graph_store.find_pending(a_id) is None, "a's crash was not recovered"
        assert await _entity_count(rag, "Zedrick") == 1, "a's cleanup deleted b's entity"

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
        with pytest.raises(DatabaseError, match="mark_pending_committed"):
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
