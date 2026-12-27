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
