"""Real-FalkorDB tests for storage/graph_store.py.

Skipped unless ``RUN_INTEGRATION=1``. Pins behaviour that differs between the
C engine (FalkorDB 4.x) and the Rust engine (6.0.x).
"""

from __future__ import annotations

import os
import random
from uuid import uuid4

import pytest

from graphrag_sdk.core.connection import ConnectionConfig, FalkorDBConnection
from graphrag_sdk.core.models import GraphNode, GraphRelationship
from graphrag_sdk.storage.graph_store import GraphStore

from .conftest import falkordb_test_server


@pytest.fixture
async def store():
    if os.getenv("RUN_INTEGRATION") != "1":
        pytest.skip("Set RUN_INTEGRATION=1 to run real-FalkorDB integration tests")
    connection = FalkorDBConnection(
        ConnectionConfig(
            **falkordb_test_server(),
            graph_name=f"test_gs_{uuid4().hex[:8]}",
            retry_delay=0.01,
        )
    )
    yield GraphStore(connection)
    try:
        await connection.delete_graph()
    finally:
        await connection.close()


class TestResultsDoNotDependOnEngineRowOrder:
    """FalkorDB 4.x and 6.0.x list unordered rows differently (newest-first vs
    oldest-first), so anything cut by a LIMIT or a cap must be ordered."""

    async def test_connected_entities_beyond_the_limit_are_the_lowest_ids(self, store):
        ids = [f"m{i:02d}" for i in range(60)]
        # Neither creation order nor its reverse is id order.
        shuffled = ids[:]
        random.Random(7).shuffle(shuffled)
        await store.upsert_nodes(
            [GraphNode(id="big", label="Chunk", properties={"text": "t"})]
            + [GraphNode(id=i, label="Thing", properties={"name": i}) for i in shuffled]
        )
        await store.upsert_relationships(
            [
                GraphRelationship(start_node_id=i, end_node_id="big", type="MENTIONED_IN")
                for i in shuffled
            ]
        )

        rows = await store.get_connected_entities("big", max_hops=1)

        assert [r["id"] for r in rows] == ids[:50]

    async def test_a_capped_backfill_chunk_keeps_the_first_pairs_by_id(self, store):
        people = ["p3", "p1", "p4", "p2"]
        companies = ["cz", "ca"]
        await store.upsert_nodes(
            [GraphNode(id="c", label="Chunk", properties={"text": "t"})]
            + [GraphNode(id=p, label="Person", properties={"name": p}) for p in people]
            + [GraphNode(id=c, label="Company", properties={"name": c}) for c in companies]
        )
        await store.upsert_relationships(
            [
                GraphRelationship(start_node_id=e, end_node_id="c", type="MENTIONED_IN")
                for e in people + companies
            ]
        )

        rows = await store.list_chunks_for_relation_pattern_backfill(
            "Person", "Company", op_id="op", pairs_per_chunk=3
        )

        assert [(p["src_id"], p["tgt_id"]) for p in rows[0]["pairs"]] == [
            ("p1", "ca"),
            ("p1", "cz"),
            ("p2", "ca"),
        ]

    async def test_sample_nodes_are_the_lowest_ids(self, store):
        from graphrag_sdk.utils.graph_viz import GraphVisualizer

        # Neither creation order nor its reverse is id order.
        await store.upsert_nodes(
            [
                GraphNode(id=f"n{i}", label="Thing", properties={"name": f"n{i}"})
                for i in (3, 0, 5, 1, 4, 2)
            ]
        )
        viz = GraphVisualizer(store._conn)

        sample = await viz.sample_nodes(label="Thing", limit=3)
        unlabelled = await viz.sample_nodes(limit=3)

        assert [row["node"].properties["id"] for row in sample] == ["n0", "n1", "n2"]
        assert [row["node"].properties["id"] for row in unlabelled] == ["n0", "n1", "n2"]


class TestOneKeyTwiceInOneCall:
    async def test_an_entity_written_twice_keeps_the_last_values_and_no_chunk_list(self, store):
        # Which chunks mention an entity is on its MENTIONED_IN edges, not here.
        await store.upsert_nodes(
            [
                GraphNode(
                    id="x", label="Person", properties={"name": "A", "source_chunk_ids": ["c1"]}
                ),
                GraphNode(
                    id="x", label="Person", properties={"name": "B", "source_chunk_ids": ["c2"]}
                ),
            ]
        )

        rows = (
            await store.query_raw("MATCH (n:Person {id: 'x'}) RETURN n.name, n.source_chunk_ids")
        ).result_set
        assert rows == [["B", None]]

    async def test_a_fact_written_twice_keeps_both_chunks(self, store):
        await store.upsert_nodes(
            [GraphNode(id=i, label="Person", properties={"name": i}) for i in ("a", "b")]
        )
        await store.upsert_relationships(
            [
                GraphRelationship(
                    start_node_id="a",
                    end_node_id="b",
                    type="RELATES",
                    properties={"rel_type": "KNOWS", "source_chunk_ids": [c], "w": w},
                )
                for c, w in (("c1", 1), ("c2", 2))
            ]
        )

        rows = (
            await store.query_raw(
                "MATCH (:Person {id: 'a'})-[r:RELATES]->(:Person {id: 'b'}) "
                "RETURN r.rel_type, r.w, r.source_chunk_ids"
            )
        ).result_set
        assert rows == [["KNOWS", 2, ["c1", "c2"]]]

    async def test_numerically_equal_rel_types_are_one_fact(self, store):
        """MERGE treats rel_type 5 and 5.0 as one key; both writes' chunks stay."""
        await store.upsert_nodes(
            [GraphNode(id=i, label="Person", properties={"name": i}) for i in ("a", "b")]
        )
        await store.upsert_relationships(
            [
                GraphRelationship(
                    start_node_id="a",
                    end_node_id="b",
                    type="RELATES",
                    properties={"rel_type": rel_type, "source_chunk_ids": [chunk]},
                )
                for rel_type, chunk in ((5, "c1"), (5.0, "c2"), (True, "c3"))
            ]
        )

        rows = (
            await store.query_raw(
                "MATCH (:Person {id: 'a'})-[r:RELATES]->(:Person {id: 'b'}) "
                "RETURN r.source_chunk_ids ORDER BY size(r.source_chunk_ids) DESC"
            )
        ).result_set
        assert rows == [[["c1", "c2"]], [["c3"]]]


def _works_at(chunk: str, fact: str, description: str) -> GraphRelationship:
    return GraphRelationship(
        start_node_id="alice",
        end_node_id="acme",
        type="RELATES",
        properties={
            "rel_type": "WORKS_AT",
            "fact": fact,
            "description": description,
            "src_name": "Alice",
            "tgt_name": "Acme",
            "source_chunk_ids": [chunk],
        },
    )


class TestRemovingAChunkTakesItsTextOffASharedRelationship:
    """A RELATES edge two documents support keeps the text of whichever wrote
    last; removing that document's chunks puts back what the other said."""

    @pytest.fixture
    async def people(self, store):
        await store.upsert_nodes(
            [
                GraphNode(id="alice", label="Person", properties={"name": "Alice"}),
                GraphNode(id="acme", label="Organization", properties={"name": "Acme"}),
            ]
        )
        return store

    async def _edge(self, store):
        result = await store._conn.query(
            "MATCH ()-[r:RELATES]->() RETURN r.fact, r.description, r.source_chunk_ids, "
            "r.embedding IS NULL"
        )
        return result.result_set

    async def test_the_remaining_writers_text_comes_back(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-engineer", ["c1"], True]]

    async def test_the_per_item_fallback_records_the_same(self, people, monkeypatch):
        real = people._conn.query

        async def batch_fails(query, params=None, **kw):
            if query.startswith("UNWIND $batch") and "RELATES" in query:
                raise RuntimeError("batch refused")
            return await real(query, params, **kw)

        monkeypatch.setattr(people._conn, "query", batch_fails)
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])
        monkeypatch.setattr(people._conn, "query", real)

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-engineer", ["c1"], True]]

    async def test_writes_folded_in_one_call_each_keep_their_text(self, people):
        await people.upsert_relationships(
            [_works_at("c1", "engineer", "d-engineer"), _works_at("c2", "CEO", "d-CEO")]
        )

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-engineer", ["c1"], True]]

    async def test_a_description_only_the_removed_writer_said_goes(self, people):
        await people.upsert_relationships([_works_at("c1", "CEO", "d-one")])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-two")])
        await people._conn.query("MATCH ()-[r:RELATES]->() SET r.embedding = vecf32([0.5, 0.5])")

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["CEO", "d-one", ["c1"], False]]

    async def test_a_restored_description_keeps_its_piece_count(self, people):
        joined = _works_at("c1", "engineer", "A | B")
        joined.properties["description_piece_count"] = 2
        await people.upsert_relationships([joined])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])

        await people.delete_stale_relationships(["alice"], ["c2"])

        result = await people._conn.query(
            "MATCH ()-[r:RELATES]->() RETURN r.description, r.description_piece_count"
        )
        assert result.result_set == [["A | B", 2]]

    async def test_a_table_link_does_not_vouch_for_another_documents_description(
        self, people
    ):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        link = _works_at("c2", "(Alice, WORKS_AT, Acme)", "unused")
        del link.properties["description"]
        await people.upsert_relationships([link])

        await people.delete_stale_relationships(["alice"], ["c1"])

        assert await self._edge(people) == [["(Alice, WORKS_AT, Acme)", "", ["c2"], True]]

    async def test_a_description_only_writer_takes_its_text_with_it(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        partial = _works_at("c2", "unused", "d-other")
        del partial.properties["fact"]
        await people.upsert_relationships([partial])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-engineer", ["c1"], True]]

    async def test_a_description_only_writer_does_not_keep_the_removed_writers_fact(
        self, people
    ):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        partial = _works_at("c2", "unused", "d-other")
        del partial.properties["fact"]
        await people.upsert_relationships([partial])
        await people._conn.query("MATCH ()-[r:RELATES]->() SET r.embedding = vecf32([0.5, 0.5])")

        await people.delete_stale_relationships(["alice"], ["c1"])

        assert await self._edge(people) == [
            ["(Alice, WORKS_AT, Acme): d-other", "d-other", ["c2"], True]
        ]

    async def test_a_replayed_description_only_write_keeps_the_fact_it_recorded(
        self, people
    ):
        await people.upsert_relationships([_works_at("c0", "engineer", "d-engineer")])
        partial = _works_at("c1", "unused", "d-partial")
        del partial.properties["fact"]
        call = [partial, _works_at("c2", "CEO", "d-CEO")]
        await people.upsert_relationships(call)
        await people.upsert_relationships(call)

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-partial", ["c0", "c1"], True]]

    async def test_a_folded_description_only_write_keeps_its_chunks_fact(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        partial = _works_at("c1", "unused", "d-partial")
        del partial.properties["fact"]
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO"), partial])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-partial", ["c1"], True]]

    async def test_a_table_link_keeps_a_description_a_document_still_says(self, people):
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        link = _works_at("c3", "(Alice, WORKS_AT, Acme)", "unused")
        del link.properties["description"]
        await people.upsert_relationships([link])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [
            ["(Alice, WORKS_AT, Acme)", "d-engineer", ["c1", "c3"], True]
        ]

    async def test_an_empty_description_the_removed_writer_said_goes(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "")])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-engineer", ["c1"], True]]

    async def test_rewriting_a_chunk_replaces_its_entry(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])
        await people.upsert_relationships([_works_at("c1", "manager", "d-manager")])

        await people.delete_stale_relationships(["alice"], ["c1"])

        assert await self._edge(people) == [["CEO", "d-CEO", ["c2"], True]]

    async def test_text_a_remaining_writer_still_says_keeps_its_embedding(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])
        await people._conn.query("MATCH ()-[r:RELATES]->() SET r.embedding = vecf32([0.5, 0.5])")

        await people.delete_stale_relationships(["alice"], ["c1"])

        assert await self._edge(people) == [["CEO", "d-CEO", ["c2"], False]]

    async def test_an_edge_left_to_a_table_gets_the_bare_fact(self, people):
        await people.upsert_relationships([_works_at("c1", "CEO", "d-CEO")])
        await people._conn.query("MATCH ()-[r:RELATES]->() SET r.structured_sources = ['table-a']")

        await people.delete_stale_relationships(["alice"], ["c1"])

        assert await self._edge(people) == [["(Alice, WORKS_AT, Acme)", "", [], True]]

    async def test_an_edge_written_before_the_record_is_left_as_it_was(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])
        await people._conn.query(
            "MATCH ()-[r:RELATES]->() "
            "SET r.said_chunk_ids = null, r.said_facts = null, r.said_descriptions = null, "
            "r.said_description_piece_counts = null"
        )

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["CEO", "d-CEO", ["c1"], True]]
