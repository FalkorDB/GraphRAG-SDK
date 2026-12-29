"""Real-FalkorDB tests for storage/graph_store.py.

Skipped unless ``RUN_INTEGRATION=1``. Pins behaviour that differs between the
C engine (FalkorDB 4.x) and the Rust engine (6.0.x).
"""

from __future__ import annotations

import os
import random
import time
from uuid import uuid4

import pytest

from graphrag_sdk.core.connection import ConnectionConfig, FalkorDBConnection
from graphrag_sdk.core.models import (
    ExtractedRelation,
    GraphData,
    GraphNode,
    GraphRelationship,
)
from graphrag_sdk.ingestion.extraction_strategies.cached_chunk_extraction import (
    CachedChunkExtraction,
)
from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import GraphExtraction
from graphrag_sdk.ingestion.resolution_strategies.base import remap_relationships
from graphrag_sdk.storage.graph_store import GraphStore, ReferenceNode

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

    @pytest.mark.parametrize("fallback", [False, True])
    async def test_an_unchanged_fact_is_counted(self, store, monkeypatch, fallback):
        await store.upsert_nodes(
            [GraphNode(id=i, label="Person", properties={"name": i}) for i in ("a", "b")]
        )
        real_query = store._conn.query
        batches = []

        async def query(cypher, params=None, **kwargs):
            if cypher.startswith("UNWIND $batch") and "RELATES" in cypher:
                if fallback:
                    raise RuntimeError("transient")
                batches.append(await real_query(cypher, params, **kwargs))
                return batches[-1]
            return await real_query(cypher, params, **kwargs)

        monkeypatch.setattr(store._conn, "query", query)
        rels = [
            GraphRelationship(
                start_node_id="a", end_node_id=end, type="RELATES", properties={"fact": "a knows b"}
            )
            for end in ("b", "absent")
        ]
        assert await store.upsert_relationships(rels) == 1
        assert await store.upsert_relationships(rels) == 1
        assert len(batches) == (0 if fallback else 2)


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

    async def test_a_table_link_does_not_vouch_for_another_documents_description(self, people):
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

    async def test_a_description_only_writer_does_not_keep_the_removed_writers_fact(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        partial = _works_at("c2", "unused", "d-other")
        del partial.properties["fact"]
        await people.upsert_relationships([partial])
        await people._conn.query("MATCH ()-[r:RELATES]->() SET r.embedding = vecf32([0.5, 0.5])")

        await people.delete_stale_relationships(["alice"], ["c1"])

        assert await self._edge(people) == [
            ["(Alice, WORKS_AT, Acme): d-other", "d-other", ["c2"], True]
        ]

    async def test_a_replayed_description_only_write_keeps_the_fact_it_recorded(self, people):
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

    async def test_a_fact_a_remaining_writer_said_outlives_its_description(self, people):
        fact = "(Alice, WORKS_AT, Acme): engineer"
        await people.upsert_relationships([_works_at("c1", fact, "engineer")])
        bare = _works_at("c2", fact, "unused")
        del bare.properties["description"]
        await people.upsert_relationships([bare])
        await people._conn.query("MATCH ()-[r:RELATES]->() SET r.embedding = vecf32([0.5, 0.5])")

        await people.delete_stale_relationships(["alice"], ["c1"])

        assert await self._edge(people) == [[fact, "", ["c2"], False]]

    async def test_a_fact_built_from_a_removed_description_goes(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        for chunk, text in (("c2", "d-one"), ("c3", "d-two")):
            partial = _works_at(chunk, "unused", text)
            del partial.properties["fact"]
            await people.upsert_relationships([partial])
            if chunk == "c2":
                await people.delete_stale_relationships(["alice"], ["c1"])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [
            ["(Alice, WORKS_AT, Acme): d-two", "d-two", ["c3"], True]
        ]

    async def test_a_fact_built_from_a_removed_piped_description_goes(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        for chunk, text in (("c2", "A | B"), ("c3", "d-two")):
            partial = _works_at(chunk, "unused", text)
            del partial.properties["fact"]
            await people.upsert_relationships([partial])
            if chunk == "c2":
                await people.delete_stale_relationships(["alice"], ["c1"])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [
            ["(Alice, WORKS_AT, Acme): d-two", "d-two", ["c3"], True]
        ]

    async def test_a_chunk_keeps_every_entry_it_recorded(self, people):
        await people.upsert_relationships([_works_at("c9", "CEO", "d-CEO")])
        await people._conn.query(
            "MATCH ()-[r:RELATES]->() SET r.said_chunk_ids = ['c1', 'c1', 'c9'], "
            "r.said_facts = ['f1', 'f2', 'CEO'], r.said_descriptions = ['d1', 'd2', 'd-CEO'], "
            "r.said_description_piece_counts = [0, 0, 0], r.source_chunk_ids = ['c1', 'c9']"
        )

        (row,) = await people.get_relationships_for_chunks(["c1"])

        assert row.said == [["f1", "d1", 0], ["f2", "d2", 0]]

    @pytest.mark.parametrize("same_call", [False, True])
    async def test_a_partial_write_keeps_each_of_its_chunks_entries(self, people, same_call):
        # A dedup merge left c1 two descriptions; a fact-only write from c1
        # keeps both, so deleting c1 takes both off the edge.
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])
        joined = _works_at("c1", "engineer", "d1 | d2")
        joined.properties["description_piece_count"] = 2
        rewrite = _works_at("c1", "manager", "unused")
        del rewrite.properties["description"]
        if same_call:
            joined.properties["said_entry"] = [
                ["c1", "engineer", "d1", 0],
                ["c1", "engineer", "d2", 0],
            ]
            await people.upsert_relationships([joined, rewrite])
        else:
            await people.upsert_relationships([joined])
            await people._conn.query(
                "MATCH ()-[r:RELATES]->() SET r.said_chunk_ids = ['c2', 'c1', 'c1'], "
                "r.said_facts = ['CEO', 'engineer', 'engineer'], "
                "r.said_descriptions = ['d-CEO', 'd1', 'd2'], "
                "r.said_description_piece_counts = [0, 0, 0]"
            )
            await people.upsert_relationships([rewrite])

        await people.delete_stale_relationships(["alice"], ["c1"])

        assert await self._edge(people) == [["CEO", "d-CEO", ["c2"], True]]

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

    async def _forget_the_record(self, store):
        """Leave the edge as a version without the record wrote it."""
        await store._conn.query(
            "MATCH ()-[r:RELATES]->() "
            "SET r.said_chunk_ids = null, r.said_facts = null, r.said_descriptions = null, "
            "r.said_description_piece_counts = null"
        )

    @pytest.mark.parametrize("later", ["engineer", "CEO"])
    async def test_an_earlier_versions_text_comes_back_to_its_one_chunk(self, people, later):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await self._forget_the_record(people)
        await people.upsert_relationships([_works_at("c2", later, f"d-{later}")])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-engineer", ["c1"], True]]

    async def test_an_earlier_versions_text_is_not_guessed_between_chunks(self, people):
        # Either of c1 and c2 may have said "CEO", and c2 goes first.
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])
        await self._forget_the_record(people)
        await people.upsert_relationships([_works_at("c3", "advisor", "d-advisor")])

        await people.delete_stale_relationships(["alice"], ["c2"])
        await people.delete_stale_relationships(["alice"], ["c3"])

        assert await self._edge(people) == [["(Alice, WORKS_AT, Acme)", "", ["c1"], True]]

    async def test_a_chunk_left_by_a_delete_does_not_own_an_earlier_versions_text(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "d-CEO")])
        await self._forget_the_record(people)

        await people.delete_stale_relationships(["alice"], ["c2"])
        await people.upsert_relationships([_works_at("c3", "advisor", "d-advisor")])
        await people.delete_stale_relationships(["alice"], ["c3"])

        assert await self._edge(people) == [["(Alice, WORKS_AT, Acme)", "", ["c1"], True]]

    async def test_cleanup_of_many_shared_relationships_is_not_quadratic(self, people):
        # Matching each edge again by its endpoints scanned: about 20 s for
        # these, and past the query timeout for 1,000. Now well under 2 s.
        n = 400
        await people.upsert_nodes(
            [
                GraphNode(id=f"{side}{i}", label="Person", properties={"name": f"{side}{i}"})
                for side in "pq"
                for i in range(n)
            ]
        )
        for chunk in ("c1", "c2"):
            await people.upsert_relationships(
                [
                    GraphRelationship(
                        start_node_id=f"p{i}",
                        end_node_id=f"q{i}",
                        type="RELATES",
                        properties={
                            "rel_type": "KNOWS",
                            "fact": f"said by {chunk}",
                            "description": f"said by {chunk}",
                            "source_chunk_ids": [chunk],
                        },
                    )
                    for i in range(n)
                ]
            )

        started = time.monotonic()
        await people.delete_stale_relationships([f"p{i}" for i in range(n)], ["c2"])

        assert time.monotonic() - started < 8
        result = await people._conn.query("MATCH ()-[r:RELATES]->() RETURN r.fact, count(r)")
        assert result.result_set == [["said by c1", n]]

    async def test_a_write_onto_a_heavily_shared_edge_is_not_cubic(self, people):
        # Reading the row's lists through its map copied them at every step
        # of a nested scan: about 12 s for these. Now well under 1 s.
        n = 300

        def writes(doc):
            return [_works_at(f"{doc}-{i}", f"{doc} {i}", f"d-{doc} {i}") for i in range(n)]

        await people.upsert_relationships(writes("one"))
        started = time.monotonic()
        await people.upsert_relationships(writes("two"))

        assert time.monotonic() - started < 5
        await people.delete_stale_relationships(["alice"], [f"two-{i}" for i in range(n)])
        ((fact, _, chunks, _),) = await self._edge(people)
        assert fact.startswith("one ") and len(chunks) == n

    async def test_chunks_aggregated_by_extraction_each_keep_their_text(self, people):
        said = [("c1", "engineer"), ("c2", "appointed CEO")]
        relations = GraphExtraction._aggregate_relations(
            [
                ExtractedRelation(
                    source="Alice",
                    target="Acme",
                    type="WORKS_AT",
                    description=text,
                    source_chunk_ids=[chunk],
                )
                for chunk, text in said
            ]
        )
        (rel,) = GraphExtraction._relations_to_relationships(relations)
        rel.start_node_id, rel.end_node_id = "alice", "acme"
        await people.upsert_relationships([rel])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [
            ["(Alice, WORKS_AT, Acme): engineer", "engineer", ["c1"], True]
        ]

    async def test_folded_text_is_recorded_as_it_is_stored(self, people):
        await people.upsert_relationships(
            remap_relationships(
                [_works_at("c2", "C\fEO", "d-C\fEO"), _works_at("c1", "engineer", "d-engineer")],
                {},
            )
        )

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-engineer", ["c1"], True]]

    async def test_a_fact_the_removed_writer_emptied_comes_back(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "", "d-engineer")])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-engineer", ["c1"], True]]

    async def test_a_write_without_a_fact_does_not_vouch_for_an_emptied_one(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "", "d-engineer")])
        partial = _works_at("c3", "unused", "d-other")
        del partial.properties["fact"]
        await people.upsert_relationships([partial])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["engineer", "d-other", ["c1", "c3"], True]]

    async def test_a_write_without_a_description_does_not_vouch_for_an_emptied_one(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        await people.upsert_relationships([_works_at("c2", "CEO", "")])
        bare = _works_at("c3", "CEO", "unused")
        del bare.properties["description"]
        await people.upsert_relationships([bare])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["CEO", "d-engineer", ["c1", "c3"], True]]

    async def test_a_folded_partial_write_keeps_its_chunks_new_fact(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        fresh = _works_at("c1", "CEO", "unused")
        del fresh.properties["description"]
        partial = _works_at("c1", "unused", "d-CEO")
        del partial.properties["fact"]
        (merged,) = CachedChunkExtraction._merge(
            [GraphData(relationships=[fresh]), GraphData(relationships=[partial])]
        ).relationships
        await people.upsert_relationships([merged])
        await people.upsert_relationships([_works_at("c2", "manager", "d-manager")])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["CEO", "d-CEO", ["c1"], True]]

    async def test_a_fact_built_under_an_alias_goes_with_its_description(self, people):
        await people.upsert_relationships([_works_at("c1", "engineer", "d-engineer")])
        for chunk, text, name in (("c2", "d-one", "Alice"), ("c3", "d-two", "Ali")):
            partial = _works_at(chunk, "unused", text)
            del partial.properties["fact"]
            partial.properties["src_name"] = name
            await people.upsert_relationships([partial])
            if chunk == "c2":
                await people.delete_stale_relationships(["alice"], ["c1"])

        await people.delete_stale_relationships(["alice"], ["c2"])

        assert await self._edge(people) == [["(Ali, WORKS_AT, Acme): d-two", "d-two", ["c3"], True]]


class TestChangedFactDropsItsEmbedding:
    """#431: an upsert that changes a RELATES edge's fact drops the edge's
    embedding, so the next ``embed_relationships`` embeds the current fact."""

    @staticmethod
    async def _edge(store, rel_type="WORKS_AT"):
        rows = (
            await store.query_raw(
                "MATCH (:Person {id: 'alice'})-[r:RELATES {rel_type: $t}]->"
                "(:Company {id: 'acme'}) RETURN r.fact, r.embedding",
                {"t": rel_type},
            )
        ).result_set
        assert len(rows) == 1
        return rows[0]

    @staticmethod
    def _rel(fact=None, chunk="c1", **extra):
        props = {"rel_type": "WORKS_AT", "source_chunk_ids": [chunk], **extra}
        if fact is not None:
            props["fact"] = fact
        return GraphRelationship(
            start_node_id="alice", end_node_id="acme", type="RELATES", properties=props
        )

    @pytest.fixture
    async def embedded(self, store):
        from graphrag_sdk.storage.vector_store import VectorStore

        from .conftest import MockEmbedder

        embedder = MockEmbedder(dimension=8)
        vectors = VectorStore(store._conn, embedder=embedder, embedding_dimension=8)
        await store.upsert_nodes(
            [
                GraphNode(id="alice", label="Person", properties={"name": "Alice"}),
                GraphNode(id="acme", label="Company", properties={"name": "Acme"}),
            ]
        )
        await store.upsert_relationships([self._rel("Alice is a junior engineer at Acme")])
        assert await vectors.embed_relationships() == 1
        return vectors, embedder

    async def test_a_changed_fact_is_re_embedded(self, store, embedded):
        vectors, embedder = embedded
        await store.upsert_relationships([self._rel("Alice is the CEO of Acme")])

        fact, embedding = await self._edge(store)
        assert fact == "Alice is the CEO of Acme"
        assert embedding is None
        assert await vectors.embed_relationships() == 1
        _, embedding = await self._edge(store)
        assert embedding == pytest.approx(embedder.embed_query("Alice is the CEO of Acme"))

    async def test_a_changed_fact_is_re_embedded_on_the_per_item_fallback(
        self, store, embedded, monkeypatch
    ):
        real_query = store._conn.query

        async def failing_batch(cypher, params=None, **kwargs):
            if cypher.startswith("UNWIND $batch") and "RELATES" in cypher:
                raise RuntimeError("transient")
            return await real_query(cypher, params, **kwargs)

        monkeypatch.setattr(store._conn, "query", failing_batch)
        await store.upsert_relationships([self._rel("Alice is the CEO of Acme")])

        assert await self._edge(store) == ["Alice is the CEO of Acme", None]

    async def test_the_same_fact_keeps_its_embedding(self, store, embedded):
        _, before = await self._edge(store)
        await store.upsert_relationships([self._rel("Alice is a junior engineer at Acme", "c2")])

        fact, after = await self._edge(store)
        assert fact == "Alice is a junior engineer at Acme"
        assert after == before

    async def test_a_write_without_a_fact_keeps_the_embedding(self, store, embedded):
        _, before = await self._edge(store)
        await store.upsert_relationships([self._rel(chunk="c2", weight=2)])

        assert await self._edge(store) == ["Alice is a junior engineer at Acme", before]

    async def test_a_table_write_that_keeps_the_documents_fact_keeps_the_embedding(
        self, store, embedded
    ):
        _, before = await self._edge(store)
        await store.upsert_relationships(
            [self._rel("Person WORKS_AT Company", chunk="c1", snap__=5)],
            snapshot_property="snap__",
        )

        assert await self._edge(store) == ["Alice is a junior engineer at Acme", before]

    async def test_a_batch_drops_only_the_changed_facts_embedding(self, store, embedded):
        vectors, _ = embedded
        founded = self._rel("Alice founded Acme", rel_type="FOUNDED")
        await store.upsert_relationships([founded])
        assert await vectors.embed_relationships() == 1
        _, kept = await self._edge(store, "FOUNDED")

        await store.upsert_relationships([self._rel("Alice is the CEO of Acme"), founded])

        assert await self._edge(store) == ["Alice is the CEO of Acme", None]
        assert await self._edge(store, "FOUNDED") == ["Alice founded Acme", kept]

    async def test_empty_facts_do_not_fill_the_embedding_page(self, store, embedded):
        vectors, _ = embedded
        # The fact to embed is written between two empty ones, so a one-edge
        # page starts with an empty fact if the engine lists edges oldest- or
        # newest-first.
        await store.upsert_relationships([self._rel("", rel_type="A")])
        await store.upsert_relationships([self._rel("Alice leads Acme", rel_type="LEADS")])
        await store.upsert_relationships([self._rel("", rel_type="B")])

        assert await vectors.embed_relationships(batch_size=1) == 1
        assert (await self._edge(store, "LEADS"))[1] is not None

    async def test_a_fact_changed_while_embedding_gets_the_new_facts_vector(self, store, embedded):
        vectors, embedder = embedded
        await store.upsert_relationships([self._rel("Alice is the CTO of Acme")])
        real_embed = embedder.aembed_documents

        async def racing_embed(texts, **kwargs):
            out = await real_embed(texts, **kwargs)
            await store.upsert_relationships([self._rel("Alice is the CEO of Acme")])
            return out

        embedder.aembed_documents = racing_embed

        assert await vectors.embed_relationships() == 1
        fact, embedding = await self._edge(store)
        assert fact == "Alice is the CEO of Acme"
        assert embedding == pytest.approx(embedder.embed_query("Alice is the CEO of Acme"))

    async def test_a_retried_vector_write_still_counts(self, store, embedded):
        vectors, _ = embedded
        await store.upsert_relationships([self._rel("Alice is the CEO of Acme")])
        conn = vectors._conn
        real_query = conn.query

        async def query_writes_twice(cypher, params=None, **kwargs):
            if "SET r.embedding = vecf32" in cypher:
                # The first write commits but its response is lost.
                await real_query(cypher, params, **kwargs)
            return await real_query(cypher, params, **kwargs)

        conn.query = query_writes_twice
        try:
            assert await vectors.embed_relationships() == 1
        finally:
            conn.query = real_query


class TestRelationshipCount:
    @pytest.mark.parametrize("rel_type", ["RELATES", "MENTIONED_IN", "KNOWS"])
    async def test_a_missing_endpoint_is_not_counted(self, store, rel_type, caplog):
        end_label = "Chunk" if rel_type == "MENTIONED_IN" else "Person"
        await store.upsert_nodes(
            [
                GraphNode(id="a", label="Person", properties={"name": "a"}),
                GraphNode(id="b", label=end_label, properties={"name": "b"}),
            ]
        )

        def rel(start, end):
            return GraphRelationship(start_node_id=start, end_node_id=end, type=rel_type)

        assert await store.upsert_relationships([rel("a", "absent")]) == 0
        # A repeat counts, as it does when both are written.
        rels = [rel("a", "b"), rel("a", "b"), rel("a", "absent"), rel("absent", "b")]
        assert await store.upsert_relationships(rels) == 2
        result = await store.query_raw("MATCH ()-[r]->() RETURN count(r)")
        assert result.result_set[0][0] == 1
        # The batch query counted these, not the per-item fallback.
        assert "Batch upsert failed" not in caplog.text

    @pytest.mark.parametrize("rel_type", ["RELATES", "MENTIONED_IN", "KNOWS"])
    async def test_two_nodes_with_one_id_do_not_hide_a_missing_endpoint(self, store, rel_type):
        end_label = "Chunk" if rel_type == "MENTIONED_IN" else "Person"
        await store.upsert_nodes(
            [
                GraphNode(id="apple", label="Person", properties={"name": "Apple"}),
                GraphNode(id="apple", label="Organization", properties={"name": "Apple"}),
                GraphNode(id="b", label=end_label, properties={"name": "b"}),
            ]
        )
        rels = [
            GraphRelationship(start_node_id=start, end_node_id="b", type=rel_type)
            for start in ("apple", "absent")
        ]
        assert await store.upsert_relationships(rels) == 1
        result = await store.query_raw("MATCH ()-[r]->() RETURN count(r)")
        assert result.result_set[0][0] == 2


def _mention(entity, chunk, **props):
    return GraphRelationship(
        start_node_id=entity, end_node_id=chunk, type="MENTIONED_IN", properties=props
    )


async def _chunks(graph, n):
    ids = [f"c{i}" for i in range(n)]
    await graph.upsert_nodes([GraphNode(id=c, label="Chunk", properties={}) for c in ids])
    return ids


@pytest.mark.parametrize("batch_fails", [False, True], ids=["batch", "one by one"])
async def test_entities_written_with_their_mentions(store, monkeypatch, batch_fails):
    """Each entity gets its edges in the same query, one without mentions is
    written too, and the mentions not written are returned."""

    def person(i, label="Person"):
        return GraphNode(id=i, label=label, properties={"name": i})

    mention = _mention
    await _chunks(store, 2)
    if batch_fails:
        query = store._conn.query

        async def failing(cypher, *args, **kwargs):
            if cypher.startswith("UNWIND $batch AS item MERGE (n:"):
                raise RuntimeError("injected: batch failed")
            return await query(cypher, *args, **kwargs)

        monkeypatch.setattr(store._conn, "query", failing)
    elsewhere, missing = mention("not-in-this-call", "c0"), mention("a", "missing")
    shared_id = mention("two", "c1")
    again = mention("a", "c0", description="z")
    left = await store.upsert_nodes_with_mentions(
        [person("a"), person("b"), person("two"), person("two", "Organization")],
        [
            mention("a", "c0", description="x"),
            mention("a", "c0", description="y"),
            missing,
            shared_id,
            elsewhere,
        ],
    )
    assert left == [missing, shared_id, elsewhere]
    assert await store.upsert_nodes_with_mentions([person("a")], [again]) == [again]
    assert await store.upsert_relationships([again]) == 1
    result = await store.query_raw(
        "MATCH (e:__Entity__) OPTIONAL MATCH (e)-[m:MENTIONED_IN]->(c:Chunk) "
        "RETURN e.id, c.id, m.description ORDER BY e.id"
    )
    assert result.result_set == [
        ["a", "c0", "x | y | z"],
        ["b", None, None],
        ["two", "c1", None],
        ["two", "c1", None],
    ]


@pytest.mark.parametrize("call", ["both", "only the new one", "reference"])
async def test_a_mention_reaches_the_edge_of_each_entity_with_its_id(store, call):
    """The new entity's edge is written with it; the edge the other one with
    that id has already must still get what the mention says, once."""
    await _chunks(store, 1)
    person, organization = (
        GraphNode(id="two", label=label, properties={"name": "Two"})
        for label in ("Person", "Organization")
    )
    first = _mention("two", "c0", description="old", spans=[0, 3])
    again = _mention("two", "c0", description="new", spans=[5, 8])
    assert await store.upsert_nodes_with_mentions([person], [first]) == []

    for _ in range(2):
        if call == "reference":
            left = await store.upsert_reference_nodes_with_mentions(
                [ReferenceNode("two", "Organization", "Two")], [again]
            )
        else:
            nodes = [person, organization] if call == "both" else [organization]
            left = await store.upsert_nodes_with_mentions(nodes, [again])
        assert left == [again]
        assert await store.upsert_relationships(left) == 1

        result = await store.query_raw(
            "MATCH (e:__Entity__)-[m:MENTIONED_IN]->() "
            "RETURN 'Person' IN labels(e), m.description, m.spans ORDER BY m.description"
        )
        assert result.result_set == [[False, "new", [5, 8]], [True, "old | new", [0, 3, 5, 8]]]


@pytest.mark.parametrize("kind", ["entities", "references"])
async def test_an_entity_write_is_batched_by_its_mentions(store, monkeypatch, kind):
    """Few entities can bring many mentions, so those count towards a batch;
    one entity's stay together, however many."""
    chunks = await _chunks(store, 35)
    monkeypatch.setattr(store, "_BATCH_SIZE", 10)
    per_entity = {"hub": 35, **{f"e{i}": 4 for i in range(5)}, "none": 0}
    mentions = [_mention(e, c) for e, n in per_entity.items() for c in chunks[:n]]
    query = store._conn.query
    sent: list[dict[str, int]] = []

    async def watched(cypher, params=None, **kwargs):
        if "SET n:__Entity__" in cypher:
            sent.append({item["id"]: len(item["links"]) for item in params["batch"]})
        return await query(cypher, params, **kwargs)

    monkeypatch.setattr(store._conn, "query", watched)
    if kind == "entities":
        nodes = [GraphNode(id=e, label="Person", properties={}) for e in per_entity]
        left = await store.upsert_nodes_with_mentions(nodes, mentions)
    else:
        references = [ReferenceNode(e, "Person", e) for e in per_entity]
        left = await store.upsert_reference_nodes_with_mentions(references, mentions)

    assert left == []
    assert sent == [{"hub": 35}, {"e0": 4, "e1": 4}, {"e2": 4, "e3": 4}, {"e4": 4, "none": 0}]
    result = await store.query_raw(
        "MATCH (e:__Entity__) OPTIONAL MATCH (e)-[m:MENTIONED_IN]->() RETURN e.id, count(m)"
    )
    assert dict(result.result_set) == per_entity


@pytest.mark.parametrize("said", [1, 19, 20, 21, 28])
async def test_a_new_mention_edge_stores_the_same_by_either_write(store, said):
    """Written with its entity, with its reference or after them, a new
    MENTIONED_IN edge stores the same, at most 20 descriptions."""

    def mentions(entity):
        return [
            _mention(entity, "c0", description=f"d{i:02d}", spans=[i, i + 1]) for i in range(said)
        ]

    def person(i):
        return GraphNode(id=i, label="Person", properties={})

    await _chunks(store, 1)
    assert await store.upsert_nodes_with_mentions([person("entity")], mentions("entity")) == []
    reference = ReferenceNode("reference", "Person", "R")
    left = await store.upsert_reference_nodes_with_mentions([reference], mentions("reference"))
    assert left == []
    await store.upsert_nodes([person("later")])
    assert await store.upsert_relationships(mentions("later")) == said

    result = await store.query_raw(
        "MATCH (e:__Entity__)-[m:MENTIONED_IN]->() "
        "RETURN m.description, m.description_piece_count, m.spans, m.said_version ORDER BY e.id"
    )
    entity, later, reference_edge = result.result_set
    assert entity == later == reference_edge
    assert entity[0].split(" | ") == [f"d{i:02d}" for i in range(min(said, 20))]
