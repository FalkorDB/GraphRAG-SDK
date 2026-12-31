"""A subclass of ``GraphStore`` is still called for the writes it overrides.

Ingest and ``backfill_entity()`` write entities with their ``MENTIONED_IN``
edges through ``upsert_nodes_with_mentions()`` and
``upsert_reference_nodes_with_mentions()``, which every subclass inherits.
"""

from __future__ import annotations

import json

import pytest

from graphrag_sdk import Entity, Ontology
from graphrag_sdk.core.models import EntityMention, GraphData, GraphNode, GraphRelationship
from graphrag_sdk.ingestion.extraction_strategies.base import ExtractionStrategy
from graphrag_sdk.storage.graph_store import GraphStore, ReferenceNode

from .conftest import MockLLM
from .test_two_clients import _Nothing, _two_exports

# Each override marks what it is handed, so the graph shows what it saw.


def _marked(item):
    return item.model_copy(update={"properties": {**item.properties, "seen": True}})


class _Nodes(GraphStore):
    async def upsert_nodes(self, nodes):
        return await super().upsert_nodes([_marked(n) for n in nodes])


class _References(GraphStore):
    async def upsert_reference_nodes(self, references):
        marked = [r._replace(properties={**(r.properties or {}), "seen": True}) for r in references]
        return await super().upsert_reference_nodes(marked)


class _Relationships(GraphStore):
    async def upsert_relationships(self, relationships, **kwargs):
        marked = [_marked(r) if r.type == "MENTIONED_IN" else r for r in relationships]
        return await super().upsert_relationships(marked, **kwargs)


class _Child(_Nodes):
    pass


class _NodesAndCombined(GraphStore):
    async def upsert_nodes(self, nodes):
        return await super().upsert_nodes(nodes)

    async def upsert_nodes_with_mentions(self, nodes, mentions):
        return await super().upsert_nodes_with_mentions(nodes, mentions)


class _CombinedBelow(_Nodes):
    async def upsert_nodes_with_mentions(self, nodes, mentions):
        return await super().upsert_nodes_with_mentions(nodes, mentions)


class _Combined(GraphStore):
    async def upsert_nodes_with_mentions(self, nodes, mentions):
        return await super().upsert_nodes_with_mentions(nodes, mentions)


class _NodesBelowCombined(_Combined):
    async def upsert_nodes(self, nodes):
        return await super().upsert_nodes(nodes)


class _Mixin:
    async def upsert_nodes(self, nodes):
        return await super().upsert_nodes(nodes)


class _MixinFirst(_Mixin, GraphStore):
    pass


class _MixinLast(GraphStore, _Mixin):
    """``GraphStore.upsert_nodes`` comes first, so the mixin's never runs."""


class _OtherMethod(GraphStore):
    async def query_raw(self, cypher, params=None):
        return await super().query_raw(cypher, params)


@pytest.mark.parametrize(
    ("store_class", "entities_together", "references_together"),
    [
        (GraphStore, True, True),
        (_OtherMethod, True, True),
        (_Nodes, False, True),
        (_References, True, False),
        (_Relationships, False, False),
        (_Child, False, True),
        (_NodesAndCombined, True, True),
        (_CombinedBelow, True, True),
        (_Combined, True, True),
        (_NodesBelowCombined, False, True),
        (_MixinFirst, False, True),
        (_MixinLast, True, True),
    ],
)
async def test_which_write_a_store_gets(
    mock_connection, store_class, entities_together, references_together
):
    store = store_class(mock_connection)
    mention = GraphRelationship(start_node_id="a", end_node_id="c0", type="MENTIONED_IN")
    for write, entity, together in (
        (
            store.upsert_nodes_with_mentions,
            GraphNode(id="a", label="Person", properties={}),
            entities_together,
        ),
        (
            store.upsert_reference_nodes_with_mentions,
            ReferenceNode("a", "Person", "A"),
            references_together,
        ),
    ):
        mock_connection.query.reset_mock()
        # The mock reports no edge created, so both ways leave the mention.
        assert await write([entity], [mention]) == [mention]
        linked = any(
            "links" in item
            for call in mock_connection.query.call_args_list
            if len(call.args) > 1
            for item in call.args[1].get("batch", ())
        )
        assert linked is together


# -- The same calls on a real graph, with and without a subclass --------------

SAID = [f"Says {i:02d}." for i in range(28)]


class _Audit(ExtractionStrategy):
    """Dave, described 28 ways by one chunk, and the firm he audits."""

    async def extract(self, chunks, ontology, ctx):
        uid = chunks.chunks[0].uid
        said = {"dave": SAID, "acme": ["A firm."]}
        return GraphData(
            nodes=[
                GraphNode(id=i, label="Person", properties={"name": i, "description": d[0]})
                for i, d in said.items()
            ],
            relationships=[
                GraphRelationship(
                    start_node_id="dave",
                    end_node_id="acme",
                    type="RELATES",
                    properties={"rel_type": "AUDITS", "source_chunk_ids": [uid]},
                )
            ],
            mentions=[
                EntityMention(chunk_id=uid, entity_id=i, descriptions=d) for i, d in said.items()
            ],
            chunks_attempted=1,
        )


async def _rows(rag, cypher):
    return (await rag._graph_store.query_raw(cypher)).result_set


async def _written(factory, tmp_path, call, store_class):
    """Run one call with ``store_class`` as the graph store."""
    options = {}
    if call == "table":
        options["ontology"] = _two_exports(tmp_path)
    elif call == "backfill":
        # One entity with a description and one without: backfill writes the
        # descriptions a second time, through upsert_nodes().
        found = [{"name": "Dave", "description": "An auditor."}, {"name": "Eve"}]
        options["ontology"] = Ontology(entities=[Entity(label="Person")])
        options["llm"] = MockLLM(responses=[json.dumps({"entities": found})])
    rag = factory(resolver=None, **{"llm": MockLLM(), **options})
    if call == "backfill":
        await rag.ingest(text="Dave and Eve.", document_id="doc", extractor=_Nothing())
    # Only the class changes: every part of the SDK holds this one object.
    rag._graph_store.__class__ = store_class
    if call == "documents":
        result = await rag.ingest(text="Dave audits Acme.", document_id="doc", extractor=_Audit())
        assert not result.metadata.get("incomplete_writes")
    elif call == "table":
        result = await rag.ingest(str(tmp_path / "new.csv"))
        assert not result.incomplete_writes
    else:
        assert (await rag.backfill_entity("Person")).failed_chunks == []
    return rag


async def _graph(rag):
    """Entities, mentions and facts, without the overrides' marks."""
    entities = await _rows(
        rag, "MATCH (e:__Entity__) RETURN e.id, labels(e), e.name, e.description ORDER BY e.id"
    )
    mentions = await _rows(
        rag,
        "MATCH (e:__Entity__)-[m:MENTIONED_IN]->(c:Chunk) "
        "RETURN e.id, c.text, m.description, m.description_piece_count, m.spans ORDER BY e.id",
    )
    facts = await _rows(
        rag,
        "MATCH (a:__Entity__)-[r:RELATES]->(b:__Entity__) "
        "RETURN a.id, b.id, r.rel_type, r.fact ORDER BY a.id, b.id",
    )
    # The order of a node's labels follows which index was made first.
    return [[i, sorted(labels), *rest] for i, labels, *rest in entities], mentions, facts


ENTITIES = "MATCH (e:__Entity__) RETURN count(e), count(e.seen)"
ROWS = "MATCH (e:Person) RETURN count(e), count(e.seen)"
REFERENCED = "MATCH (e:Organization) RETURN count(e), count(e.seen)"
MENTIONS = "MATCH ()-[m:MENTIONED_IN]->() RETURN count(m), count(m.seen)"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("call", "store_class", "seen"),
    [
        ("documents", _Nodes, ENTITIES),
        ("documents", _Relationships, MENTIONS),
        ("table", _Nodes, ROWS),
        ("table", _References, REFERENCED),
        ("table", _Relationships, MENTIONS),
        ("backfill", _Nodes, ENTITIES),
        ("backfill", _Relationships, MENTIONS),
    ],
)
async def test_an_override_sees_every_write_and_the_graph_is_the_same(
    real_falkordb_rag_factory, tmp_path, call, store_class, seen
):
    built_in = await _written(real_falkordb_rag_factory, tmp_path, call, GraphStore)
    custom = await _written(real_falkordb_rag_factory, tmp_path, call, store_class)

    [[total, marked]] = await _rows(custom, seen)
    assert total == marked > 0
    graph = await _graph(custom)
    assert graph == await _graph(built_in)
    assert graph[0] and graph[1]
    if call == "documents":
        # The limit of 20 holds by either way.
        assert await _rows(
            custom,
            "MATCH (:__Entity__ {id: 'dave'})-[m:MENTIONED_IN]->() "
            "RETURN m.description_piece_count",
        ) == [[20]]
