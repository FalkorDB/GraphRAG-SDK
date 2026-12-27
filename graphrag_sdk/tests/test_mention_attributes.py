"""Per-chunk provenance for prose-extracted entity attributes.

Prose attributes extracted against an ontology are recorded on each chunk's
``MENTIONED_IN`` edge so ``delete_document()`` and ``update()`` remove values
that only the removed chunks stated, or restore a value stated by a remaining
chunk.

The real-FalkorDB tests are skipped unless ``RUN_INTEGRATION=1``.
"""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from graphrag_sdk.core.connection import ConnectionConfig, FalkorDBConnection
from graphrag_sdk.core.context import Context
from graphrag_sdk.core.mention_attributes import (
    ATTRS_VERSION_KEY,
    MENTION_ATTRS_KEY,
    attribute_values_match,
    decode_mention_attributes,
    encode_mention_attributes,
    fold_encoded_attributes,
    merge_attribute_maps,
)
from graphrag_sdk.core.models import (
    Attribute,
    Entity,
    EntityMention,
    ExtractedEntity,
    GraphData,
    GraphNode,
    LLMResponse,
    Ontology,
    TextChunk,
    TextChunks,
)
from graphrag_sdk.core.providers.base import LLMBatchItem
from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking
from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import GraphExtraction
from graphrag_sdk.ingestion.lexical_graph import LexicalGraphWriter, merge_mentions
from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution
from graphrag_sdk.storage.dedup_judges import LLMJudge
from graphrag_sdk.storage.deduplicator import EntityDeduplicator
from graphrag_sdk.storage.graph_store import GraphStore

from .conftest import MockLLM, falkordb_test_server
from .dedup_sim import NameOracleLLM

# ── unit ────────────────────────────────────────────────────────────────────


class TestMentionAttributeHelpers:
    def test_encode_decode_preserves_types_and_delimiters(self):
        attrs = {
            "badge_number": [43149],
            "active": [True],
            "score": [3.5],
            "note": ['CEO | "Acme" = #1'],
            "tags": [["a", "b"]],
        }
        encoded = encode_mention_attributes(attrs)
        assert isinstance(encoded, list)
        assert all(isinstance(item, str) for item in encoded)
        assert decode_mention_attributes(encoded) == attrs

    def test_bool_and_int_stay_distinct(self):
        attrs = {"flag": [True, 1, False, 0]}
        encoded = encode_mention_attributes(attrs)
        decoded = decode_mention_attributes(encoded)
        assert len(decoded["flag"]) == 4
        assert attribute_values_match(True, 1) is False
        assert attribute_values_match(False, 0) is False
        assert attribute_values_match(True, True) is True

    def test_float_tolerance_matches_falkordb_rounding(self):
        assert attribute_values_match(0.1 + 0.2, 0.3) is True
        assert attribute_values_match([0.1 + 0.2, "x"], [0.3, "x"]) is True
        assert attribute_values_match(0.3, 0.31) is False
        assert attribute_values_match(1e-15, 0.0) is False

    def test_skips_reserved_keys_none_empty_list_and_non_finite(self):
        attrs = {
            "name": ["Alice"],
            "type": ["Person"],
            "description": ["desc"],
            "source_chunk_ids": [["c1"]],
            "empty_list": [[]],
            "missing": [None],
            "bad_float": [float("nan"), float("inf")],
            "zero": [0],
            "blank": [""],
            "no": [False],
        }
        decoded = decode_mention_attributes(encode_mention_attributes(attrs))
        assert decoded == {"zero": [0], "blank": [""], "no": [False]}

    def test_decode_ignores_non_list_and_malformed_entries(self):
        assert decode_mention_attributes("not-a-list") == {}
        assert decode_mention_attributes(["{bad", '["only_one"]', "[1,2]", '["ok",42]']) == {
            "ok": [42]
        }

    def test_merge_and_fold_deduplicate_in_order(self):
        merged = merge_attribute_maps(
            {"badge_number": [111, 222]},
            {"badge_number": [222, 333], "active": [True]},
        )
        assert merged == {"badge_number": [111, 222, 333], "active": [True]}
        assert fold_encoded_attributes(
            ['["a",1]', '["b",2]'],
            ['["b",2]', '["c",3]'],
        ) == ['["a",1]', '["b",2]', '["c",3]']

    def test_merge_mentions_keeps_all_attributes(self):
        merged = merge_mentions(
            [
                EntityMention(
                    entity_id="p1",
                    chunk_id="c1",
                    spans=[0, 5],
                    attributes={"badge_number": [111], "flag": [True]},
                ),
                EntityMention(
                    entity_id="p1",
                    chunk_id="c1",
                    spans=[10, 15],
                    attributes={"badge_number": [222], "flag": [1]},
                ),
            ]
        )
        assert len(merged) == 1
        assert merged[0].attributes == {"badge_number": [111, 222], "flag": [True, 1]}

    def test_fold_properties_unions_mention_attributes(self):
        merged, _ = GraphStore._fold_properties(
            {MENTION_ATTRS_KEY: ['["badge_number",111]']},
            {MENTION_ATTRS_KEY: ['["badge_number",111]', '["badge_number",222]']},
            union_provenance=False,
            union_attributes=True,
        )
        assert merged[MENTION_ATTRS_KEY] == ['["badge_number",111]', '["badge_number",222]']


class TestExtractionAttributeMentions:
    async def test_graph_extraction_records_attributes_per_chunk(self):
        ontology = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[
                        Attribute(name="badge_number", type="INTEGER"),
                        Attribute(name="tags", type="LIST"),
                    ],
                )
            ]
        )
        step2_replies = {
            "chunk one": json.dumps(
                {
                    "entities": [
                        {
                            "name": "Ilse Vantongeren",
                            "type": "Person",
                            "description": "Staff note.",
                            "attributes": {"badge_number": None, "tags": None},
                        }
                    ],
                    "relationships": [],
                }
            ),
            "chunk two": json.dumps(
                {
                    "entities": [
                        {
                            "name": "Ilse Vantongeren",
                            "type": "Person",
                            "description": "Badge office.",
                            "attributes": {"badge_number": 43149, "tags": ["sec", "badge"]},
                        }
                    ],
                    "relationships": [],
                }
            ),
        }

        class _StubNER:
            async def extract_entities(self, text, entity_types, chunk_uid):
                return []

        class _StubLLM:
            async def ainvoke(self, prompt, **kw):
                for needle, body in step2_replies.items():
                    if needle in prompt:
                        return LLMResponse(content=body)
                return LLMResponse(content='{"entities": [], "relationships": []}')

            async def abatch_invoke(self, prompts, **kw):
                return [
                    LLMBatchItem(
                        index=idx,
                        response=await self.ainvoke(p, **kw),
                    )
                    for idx, p in enumerate(prompts)
                ]

        extractor = GraphExtraction(llm=_StubLLM(), entity_extractor=_StubNER())
        chunks = TextChunks(
            chunks=[
                TextChunk(text="chunk one: Ilse Vantongeren is organised.", index=0, uid="c1"),
                TextChunk(
                    text="chunk two: Ilse Vantongeren badge number is 43149.", index=1, uid="c2"
                ),
            ]
        )
        data = await extractor.extract(chunks, ontology, Context())
        by_chunk = {m.chunk_id: m.attributes for m in data.mentions}
        assert by_chunk["c1"] == {}
        assert by_chunk["c2"] == {"badge_number": [43149], "tags": [["sec", "badge"]]}

    def test_aggregate_entities_merges_chunk_attributes_within_same_chunk(self):
        e1 = ExtractedEntity(
            name="Ilse",
            type="Person",
            description="a",
            source_chunk_ids=["c1"],
            attributes={"badge_number": 111},
        )
        e1.chunk_attributes = {"c1": {"badge_number": [111]}}  # type: ignore[attr-defined]
        e2 = ExtractedEntity(
            name="Ilse",
            type="Person",
            description="b",
            source_chunk_ids=["c1"],
            attributes={"badge_number": 222},
        )
        e2.chunk_attributes = {"c1": {"badge_number": [222]}}  # type: ignore[attr-defined]
        merged = GraphExtraction._aggregate_entities([e1, e2])
        assert len(merged) == 1
        assert merged[0].chunk_attributes == {"c1": {"badge_number": [111, 222]}}  # type: ignore[attr-defined]


# ── Integration: real FalkorDB (RUN_INTEGRATION=1) ──────────────────────────

RUN_INTEGRATION = os.environ.get("RUN_INTEGRATION", "").lower() in ("1", "true", "yes")


@pytest.fixture
async def store():
    if not RUN_INTEGRATION:
        pytest.skip("Set RUN_INTEGRATION=1 to run real-FalkorDB integration tests")
    connection = FalkorDBConnection(
        ConnectionConfig(
            **falkordb_test_server(),
            graph_name=f"test_mention_attrs_{uuid4().hex[:8]}",
            retry_delay=0.01,
        )
    )
    yield GraphStore(connection)
    try:
        await connection.delete_graph()
    finally:
        await connection.close()


def _person_ontology(*attrs: Attribute) -> Ontology:
    return Ontology(
        entities=[
            Entity(
                label="Person",
                properties=list(attrs) or [Attribute(name="badge_number", type="INTEGER")],
            )
        ]
    )


class _AttrLLM(MockLLM):
    """LLM returning scripted entities (with optional attributes) for matching chunk text."""

    def __init__(self, replies: dict[str, list[dict]]) -> None:
        super().__init__()
        self.replies = replies

    def invoke(self, prompt: str, **kwargs):
        for needle, ents in self.replies.items():
            if needle in prompt:
                return LLMResponse(content=json.dumps({"entities": ents, "relationships": []}))
        return LLMResponse(content=json.dumps({"entities": [], "relationships": []}))


def _attr_llm(replies: dict[str, list[dict]]):
    return _AttrLLM(replies)


async def _ilse_props(rag) -> dict:
    res = await rag._graph_store.query_raw(
        "MATCH (p:Person {name: 'Ilse Vantongeren'}) RETURN properties(p) LIMIT 1"
    )
    assert res.result_set, "Ilse node missing"
    return res.result_set[0][0]


@pytest.mark.skipif(not RUN_INTEGRATION, reason="RUN_INTEGRATION not set")
class TestProseAttributeCleanupIntegration:
    async def test_delete_removes_attribute_only_deleted_document_stated(
        self, real_falkordb_rag_factory
    ):
        llm = _attr_llm(
            {
                "Staff note": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Patient and organised.",
                        "attributes": {},
                    }
                ],
                "Badge office": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Issued badge.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(
            text="Staff note. Ilse Vantongeren is patient and well organised.",
            document_id="d1",
        )
        await rag.ingest(
            text="Badge office. The badge number of Ilse Vantongeren is 43149.",
            document_id="d2",
        )
        assert (await _ilse_props(rag))["badge_number"] == 43149

        await rag.delete_document("d2")
        assert "badge_number" not in (await _ilse_props(rag))

    async def test_delete_removes_attribute_regardless_of_ingest_order(
        self, real_falkordb_rag_factory
    ):
        llm = _attr_llm(
            {
                "Badge office": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Issued badge.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
                "Staff note": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Patient and organised.",
                        "attributes": {},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(
            text="Badge office. The badge number of Ilse Vantongeren is 43149.",
            document_id="d2",
        )
        await rag.ingest(
            text="Staff note. Ilse Vantongeren is patient and well organised.",
            document_id="d1",
        )
        await rag.delete_document("d2")
        assert "badge_number" not in (await _ilse_props(rag))

    async def test_update_dropping_attribute_removes_old_value(self, real_falkordb_rag_factory):
        llm = _attr_llm(
            {
                "Staff note": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Patient.",
                        "attributes": {},
                    }
                ],
                "43149": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Has badge.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
                "redacted": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Badge redacted.",
                        "attributes": {},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(text="Staff note. Ilse Vantongeren.", document_id="d1")
        await rag.ingest(text="Badge office. Ilse Vantongeren badge is 43149.", document_id="d2")
        await rag.update(text="Badge office. Ilse Vantongeren badge redacted.", document_id="d2")
        assert "badge_number" not in (await _ilse_props(rag))

    async def test_update_changing_attribute_keeps_new_value(self, real_falkordb_rag_factory):
        llm = _attr_llm(
            {
                "43149": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Old badge.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
                "55555": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "New badge.",
                        "attributes": {"badge_number": 55555},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(text="Ilse Vantongeren badge 43149.", document_id="d2")
        await rag.update(text="Ilse Vantongeren badge 55555.", document_id="d2")
        assert (await _ilse_props(rag))["badge_number"] == 55555

    async def test_delete_restores_remaining_documents_value(self, real_falkordb_rag_factory):
        llm = _attr_llm(
            {
                "11111": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Old office record.",
                        "attributes": {"badge_number": 11111},
                    }
                ],
                "43149": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "New office record.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(text="Ilse Vantongeren badge 11111.", document_id="d1")
        await rag.ingest(text="Ilse Vantongeren badge 43149.", document_id="d2")
        assert (await _ilse_props(rag))["badge_number"] == 43149

        await rag.delete_document("d2")
        assert (await _ilse_props(rag))["badge_number"] == 11111

    async def test_delete_keeps_value_when_remaining_doc_agrees(self, real_falkordb_rag_factory):
        llm = _attr_llm(
            {
                "first": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "First.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
                "second": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Second.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(text="first: Ilse Vantongeren badge 43149.", document_id="d1")
        await rag.ingest(text="second: Ilse Vantongeren badge 43149.", document_id="d2")
        await rag.delete_document("d2")
        assert (await _ilse_props(rag))["badge_number"] == 43149

    async def test_cached_chunk_update_restores_unchanged_chunks_value(
        self, real_falkordb_rag_factory
    ):
        llm = _attr_llm(
            {
                "old_badge": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Initial.",
                        "attributes": {"badge_number": 11111},
                    }
                ],
                "new_badge": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Updated.",
                        "attributes": {"badge_number": 22222},
                    }
                ],
                "no_badge": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Cleared.",
                        "attributes": {},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        chunker = FixedSizeChunking(chunk_size=64, chunk_overlap=0)
        part1 = "Ilse Vantongeren old_badge note.".ljust(64, " ")
        await rag.ingest(
            text=part1 + "Ilse Vantongeren new_badge note.",
            document_id="doc",
            chunker=chunker,
        )
        assert (await _ilse_props(rag))["badge_number"] == 22222

        result = await rag.update(
            text=part1 + "Ilse Vantongeren no_badge note.",
            document_id="doc",
            chunker=chunker,
            cache_unchanged_chunks=True,
        )
        assert result.metadata["cache_stats"] == {"cached_chunks": 1, "extracted_chunks": 1}
        assert (await _ilse_props(rag))["badge_number"] == 11111

    async def test_typed_attributes_float_bool_and_list_are_cleaned(
        self, real_falkordb_rag_factory
    ):
        ontology = _person_ontology(
            Attribute(name="score", type="FLOAT"),
            Attribute(name="verified", type="BOOLEAN"),
            Attribute(name="weights", type="LIST"),
        )
        llm = _attr_llm(
            {
                "plain": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Plain.",
                        "attributes": {},
                    }
                ],
                "typed": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Typed.",
                        "attributes": {
                            "score": 0.1 + 0.2,
                            "verified": True,
                            "weights": [0.1 + 0.2, 2.0],
                        },
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=ontology,
        )
        await rag.ingest(text="plain Ilse Vantongeren.", document_id="d1")
        await rag.ingest(text="typed Ilse Vantongeren.", document_id="d2")
        props = await _ilse_props(rag)
        assert props["verified"] is True
        assert "score" in props and "weights" in props

        await rag.delete_document("d2")
        props_after = await _ilse_props(rag)
        assert "score" not in props_after
        assert "verified" not in props_after
        assert "weights" not in props_after

    async def test_legacy_unrecorded_edge_blocks_attribute_removal_and_cache_copy(
        self, real_falkordb_rag_factory
    ):
        llm = _attr_llm(
            {
                "legacy": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Legacy.",
                        "attributes": {},
                    }
                ],
                "modern": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Modern.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(text="legacy Ilse Vantongeren.", document_id="d1")
        # Simulate an edge written before attrs_version existed.
        await rag._graph_store.query_raw(
            f"MATCH (:Person {{name: 'Ilse Vantongeren'}})-[m:MENTIONED_IN]->() "
            f"SET m.{ATTRS_VERSION_KEY} = null, m.{MENTION_ATTRS_KEY} = null"
        )
        await rag.ingest(text="modern Ilse Vantongeren 43149.", document_id="d2")
        await rag.delete_document("d2")
        assert (await _ilse_props(rag))["badge_number"] == 43149

    async def test_table_row_edge_does_not_block_prose_attribute_cleanup(self, store):
        await store.upsert_nodes(
            [
                GraphNode(
                    id="ilse",
                    label="Person",
                    properties={"name": "Ilse", "badge_number": 43149, "staff__badge": 999},
                )
            ]
        )
        await store.query_raw(
            "CREATE (:Chunk {id: 'c_table', record_key: '1'}), "
            "(:Chunk {id: 'c_prose'}), (:Document {id: 'doc'})"
        )
        writer = LexicalGraphWriter()
        writer.graph_store = store
        await writer._write_mentions(
            GraphData(
                mentions=[
                    EntityMention(
                        chunk_id="c_prose",
                        entity_id="ilse",
                        attributes={"badge_number": [43149]},
                    )
                ]
            ),
            MagicMock(),
        )
        # Table row edge has no attrs_version, only record_key on its chunk.
        await store.query_raw(
            "MATCH (e:Person {id: 'ilse'}), (c:Chunk {id: 'c_table'}) "
            "CREATE (e)-[:MENTIONED_IN]->(c)"
        )
        await store.capture_cleanup_attrs("doc", ["c_prose"])
        await store.query_raw("MATCH (c:Chunk {id: 'c_prose'}) DETACH DELETE c")
        assert (
            await store.rebuild_entity_attributes(["ilse"], await store.get_cleanup_attrs("doc"))
            == 1
        )
        res = await store.query_raw("MATCH (e:Person {id: 'ilse'}) RETURN properties(e)")
        props = res.result_set[0][0]
        assert "badge_number" not in props
        assert props["staff__badge"] == 999

    async def test_resumed_delete_still_cleans_up_prose_attributes(self, real_falkordb_rag_factory):
        llm = _attr_llm(
            {
                "Staff note": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Note.",
                        "attributes": {},
                    }
                ],
                "Badge office": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Badge.",
                        "attributes": {"badge_number": 43149},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(text="Staff note. Ilse Vantongeren.", document_id="d1")
        await rag.ingest(text="Badge office. Ilse Vantongeren 43149.", document_id="d2")
        store = rag._graph_store
        candidates = await store.get_document_entity_candidates("d2")
        chunks = await store.get_document_chunk_ids("d2")
        assert await store.mark_document_pending_delete("d2", candidates, chunks) == 1
        await store.delete_document_chunks("d2")
        await rag._resume_pending_delete("d2", Context())
        assert "badge_number" not in (await _ilse_props(rag))

    async def test_merge_unions_mention_attributes_and_preserves_attrs_version(self, store):
        class _FixedEmbedder:
            async def aembed_documents(self, texts):
                return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

            async def aembed_query(self, text):
                return [1.0, 0.0, 0.0, 0.0]

        await store.query_raw(
            "CREATE (s:Person:__Entity__ {id: 'ilse', name: 'Ilse', badge_number: 111}), "
            "(d:Person:__Entity__ {id: 'ilse-v', name: 'Ilse V.', badge_number: 222}), "
            "(c1:Chunk {id: 'c1'}), (c2:Chunk {id: 'c2'}), (c3:Chunk {id: 'c3'}), "
            "(s)-[:MENTIONED_IN {attributes: ['[\"badge_number\",111]'], attrs_version: 1}]->(c1), "
            "(d)-[:MENTIONED_IN {attributes: ['[\"badge_number\",222]'], attrs_version: 1}]->(c1), "
            "(s)-[:MENTIONED_IN {attributes: ['[\"badge_number\",111]'], attrs_version: 1}]->(c2), "
            "(d)-[:MENTIONED_IN {attributes: ['[\"badge_number\",222]']}]->(c2), "
            "(d)-[:MENTIONED_IN {attributes: ['[\"badge_number\",333]'], attrs_version: 1}]->(c3)"
        )
        dedup = EntityDeduplicator(store, _FixedEmbedder())
        await dedup.deduplicate(judge=LLMJudge(NameOracleLLM([{"Ilse", "Ilse V."}])))
        edges = (
            await store.query_raw(
                "MATCH (e:__Entity__)-[m:MENTIONED_IN]->(c:Chunk) "
                f"RETURN c.id, m.{MENTION_ATTRS_KEY}, m.{ATTRS_VERSION_KEY} "
                "ORDER BY c.id"
            )
        ).result_set
        normalized = [(cid, set(attrs), ver) for cid, attrs, ver in edges]
        assert normalized == [
            ("c1", {'["badge_number",111]', '["badge_number",222]'}, 1),
            ("c2", {'["badge_number",111]', '["badge_number",222]'}, None),
            ("c3", {'["badge_number",333]'}, 1),
        ]

    async def test_cached_update_reextracts_chunk_missing_attrs_version(
        self, real_falkordb_rag_factory
    ):
        class _CountingAttrLLM(_AttrLLM):
            def __init__(self, replies):
                super().__init__(replies)
                self.asked: list[str] = []

            def invoke(self, prompt: str, **kwargs):
                for needle in self.replies:
                    if needle in prompt:
                        self.asked.append(needle)
                        break
                return super().invoke(prompt, **kwargs)

        llm = _CountingAttrLLM(
            {
                "part_one": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Part one.",
                        "attributes": {"badge_number": 11111},
                    }
                ],
                "part_two": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Part two.",
                        "attributes": {},
                    }
                ],
                "part_three": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Part three.",
                        "attributes": {},
                    }
                ],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        chunker = FixedSizeChunking(chunk_size=64, chunk_overlap=0)
        part1 = "Ilse Vantongeren part_one note.".ljust(64, " ")
        await rag.ingest(
            text=part1 + "Ilse Vantongeren part_two note.",
            document_id="doc",
            chunker=chunker,
        )
        # Drop attrs_version on the chunk edge while keeping said_version = 1.
        await rag._graph_store.query_raw(
            f"MATCH (:Person {{name: 'Ilse Vantongeren'}})-[m:MENTIONED_IN]->() "
            f"SET m.{ATTRS_VERSION_KEY} = null, m.{MENTION_ATTRS_KEY} = null"
        )
        result = await rag.update(
            text=part1 + "Ilse Vantongeren part_three note.",
            document_id="doc",
            chunker=chunker,
            cache_unchanged_chunks=True,
        )
        assert result.metadata["cache_stats"] == {"cached_chunks": 0, "extracted_chunks": 2}
        assert llm.asked.count("part_one") == 2

    async def test_backfill_entity_records_and_cleans_prose_attributes(
        self, real_falkordb_rag_factory
    ):
        class _BackfillLLM(_AttrLLM):
            def invoke(self, prompt: str, **kwargs):
                if "backfill" in prompt.lower() or "Declare" in prompt or "badge_number" in prompt:
                    if "Badge office" in prompt:
                        return LLMResponse(
                            content=json.dumps(
                                {
                                    "entities": [
                                        {
                                            "name": "Ilse Vantongeren",
                                            "description": "Issued badge.",
                                            "attributes": {"badge_number": 43149},
                                        }
                                    ]
                                }
                            )
                        )
                return super().invoke(prompt, **kwargs)

        llm = _BackfillLLM(
            {
                "Staff note": [
                    {
                        "name": "Ilse Vantongeren",
                        "type": "Person",
                        "description": "Staff.",
                        "attributes": {},
                    }
                ],
                "Badge office": [],
            }
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(),
            ontology=_person_ontology(),
        )
        await rag.ingest(text="Staff note. Ilse Vantongeren.", document_id="d1")
        await rag.ingest(text="Badge office. Ilse Vantongeren 43149.", document_id="d2")
        res = await rag.backfill_entity("Person")
        assert res.values_filled >= 1
        assert (await _ilse_props(rag))["badge_number"] == 43149
        await rag.delete_document("d2")
        assert "badge_number" not in (await _ilse_props(rag))
