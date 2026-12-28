"""Two separate clients on one graph: one deletes or updates while the other ingests.

``IngestWriteLock`` orders the calls of one ``GraphRAG`` object. A client in
another process has its own, so its orphan cleanup can run between any two
queries of a running ingest or backfill. These tests put it there: the second
client's call runs whole right after a chosen query of the first. No sleeps, no
timing.
"""

from __future__ import annotations

import json

import pytest

from graphrag_sdk import Column, Entity, Link, Ontology, TableMapping
from graphrag_sdk.core.models import EntityMention, GraphData, GraphNode, GraphRelationship
from graphrag_sdk.ingestion.extraction_strategies.base import ExtractionStrategy
from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import compute_entity_id

from .conftest import MockLLM

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

ENTITY_WRITE = "SET n:__Entity__"
FACT_WRITE = "MERGE (a)-[r:`RELATES`"
REFERENCE_WRITE = "n.is_stub = coalesce(n.is_stub, true)"
CHUNK_DELETE = "DETACH DELETE c RETURN count(c)"
SAME = "An auditor."


class _DaveAnd(ExtractionStrategy):
    """Dave, described as always the same, and the one entity he audits."""

    def __init__(self, other: str) -> None:
        self.other = other

    async def extract(self, chunks, ontology, ctx):
        uid = chunks.chunks[0].uid
        said = {"dave": SAME, self.other.lower(): f"{self.other} is audited."}
        return GraphData(
            nodes=[
                GraphNode(id=i, label="Person", properties={"name": i.title(), "description": d})
                for i, d in said.items()
            ],
            relationships=[
                GraphRelationship(
                    start_node_id="dave",
                    end_node_id=self.other.lower(),
                    type="RELATES",
                    properties={
                        "rel_type": "AUDITS",
                        "fact": f"Dave audits {self.other}",
                        "source_chunk_ids": [uid],
                    },
                )
            ],
            mentions=[
                EntityMention(chunk_id=uid, entity_id=i, descriptions=[d]) for i, d in said.items()
            ],
            chunks_attempted=1,
        )


async def _ingest(rag, document_id: str, other: str):
    return await rag.ingest(
        text=f"Dave audits {other}.", document_id=document_id, extractor=_DaveAnd(other)
    )


def _run_after(monkeypatch, rag, marker: str, act) -> list[str]:
    """Run ``act`` once, right after ``rag``'s first query holding ``marker``
    returns. The list returned holds that query, so a test can tell it ran."""
    query = rag._conn.query
    ran: list[str] = []

    async def watched(cypher, *args, **kwargs):
        result = await query(cypher, *args, **kwargs)
        if marker in cypher and not ran:
            ran.append(cypher)
            await act()
        return result

    monkeypatch.setattr(rag._conn, "query", watched)
    return ran


def _two_clients(factory, *, llm=None, **kwargs):
    first = factory(llm=llm or MockLLM(), resolver=None, **kwargs)
    second = factory(llm=MockLLM(), resolver=None, connection=first._conn.config, **kwargs)
    assert second._conn is not first._conn
    assert second._conn.config.graph_name == first._conn.config.graph_name
    return first, second


async def _rows(rag, cypher: str) -> list[list]:
    return (await rag._graph_store.query_raw(cypher)).result_set


async def _assert_dave_audits(rag, other: str, document_id: str) -> None:
    """Dave, his mention in the document and the fact it states."""
    assert await _rows(rag, "MATCH (e:__Entity__ {id: 'dave'}) RETURN e.description") == [[SAME]]
    assert await _rows(
        rag,
        f"MATCH (:Document {{id: '{document_id}'}})-[:PART_OF]->(c:Chunk) "
        "MATCH (e:__Entity__)-[m:MENTIONED_IN]->(c) RETURN e.id, m.description ORDER BY e.id",
    ) == sorted([["dave", SAME], [other.lower(), f"{other} is audited."]])
    assert await _rows(
        rag,
        f"MATCH (:__Entity__ {{id: 'dave'}})-[r:RELATES]->(:__Entity__ {{id: '{other.lower()}'}}) "
        "RETURN r.fact",
    ) == [[f"Dave audits {other}"]]


@pytest.mark.parametrize("after", [ENTITY_WRITE, FACT_WRITE], ids=["entities", "facts"])
@pytest.mark.parametrize("call", ["delete", "update"])
async def test_another_clients_cleanup_spares_an_entity_being_ingested(
    real_falkordb_rag_factory, monkeypatch, call, after
):
    # Without "old" nothing mentions Dave but the ingest of "new".
    ingesting, cleaning = _two_clients(real_falkordb_rag_factory)
    await _ingest(ingesting, "old", "Acme")

    async def clean():
        if call == "delete":
            await cleaning.delete_document("old")
        else:
            await cleaning.update(text="Nothing.", document_id="old", extractor=_Nothing())

    ran = _run_after(monkeypatch, ingesting, after, clean)
    result = await _ingest(ingesting, "new", "Globex")

    assert ran
    await _assert_dave_audits(ingesting, "Globex", "new")
    assert not result.metadata.get("incomplete_writes")
    assert await _rows(ingesting, "MATCH (e:__Entity__ {id: 'acme'}) RETURN e.id") == []


async def test_a_fact_is_not_lost_when_a_third_document_brings_the_entity_back(
    real_falkordb_rag_factory, monkeypatch
):
    # The entity the ingest links is then not the one it wrote, but its link
    # count is full: the loss was reported nowhere, and the document's
    # content_hash made a repeated ingest skip it.
    ingesting, other = _two_clients(real_falkordb_rag_factory)
    await _ingest(ingesting, "old", "Acme")

    async def delete_and_ingest():
        await other.delete_document("old")
        await _ingest(other, "third", "Initech")

    ran = _run_after(monkeypatch, ingesting, FACT_WRITE, delete_and_ingest)
    await _ingest(ingesting, "new", "Globex")

    assert ran
    await _assert_dave_audits(ingesting, "Globex", "new")
    await _assert_dave_audits(ingesting, "Initech", "third")


async def test_a_description_another_client_just_repeated_stays(
    real_falkordb_rag_factory, monkeypatch
):
    # The cleanup has read that no other document says it; then one does, in
    # the same words, which leaves the entity's description as it was read.
    ingesting, cleaning = _two_clients(real_falkordb_rag_factory)
    await _ingest(ingesting, "old", "Acme")
    keep = _DaveAnd("Initech")
    data = keep.extract

    async def says_something_else(chunks, ontology, ctx):
        found = await data(chunks, ontology, ctx)
        found.nodes[0].properties["description"] = "Lives in Berlin."
        found.mentions[0].descriptions[:] = ["Lives in Berlin."]
        return found

    monkeypatch.setattr(keep, "extract", says_something_else)
    await ingesting.ingest(text="Dave audits Initech.", document_id="keep", extractor=keep)

    async def ingest():
        await _ingest(ingesting, "new", "Globex")

    ran = _run_after(monkeypatch, cleaning, "NOT d IN $besides RETURN d ORDER BY first", ingest)
    await cleaning.delete_document("old")

    assert ran
    ((description,),) = await _rows(
        ingesting, "MATCH (e:__Entity__ {id: 'dave'}) RETURN e.description"
    )
    assert set(description.split(" | ")) == {SAME, "Lives in Berlin."}


def _two_exports(tmp_path) -> Ontology:
    """old.csv and new.csv, one row each: the same person at the same employer."""

    def table(source):
        return TableMapping(
            source=source,
            label="Person",
            key="pid",
            name="name",
            properties={"age": Column("age", "INTEGER")},
            links=[Link("WORKS_AT", to="Organization", by="org")],
        )

    for name, age in (("old.csv", 34), ("new.csv", 35)):
        (tmp_path / name).write_text(
            f"pid,name,age,org\nP1,Dave Shared,{age},O1\n", encoding="utf-8"
        )
    return Ontology(
        entities=[Entity(label="Person"), Entity(label="Organization")],
        tables=[table("old.csv"), table("new.csv")],
    )


@pytest.mark.parametrize("after", [ENTITY_WRITE, REFERENCE_WRITE], ids=["rows", "references"])
async def test_a_table_row_and_its_reference_survive_another_clients_delete(
    real_falkordb_rag_factory, monkeypatch, tmp_path, after
):
    ingesting, cleaning = _two_clients(real_falkordb_rag_factory, ontology=_two_exports(tmp_path))
    await ingesting.ingest(str(tmp_path / "old.csv"))
    ((old,),) = await _rows(ingesting, "MATCH (d:Document) RETURN d.id")

    async def delete():
        await cleaning.delete_document(old)

    ran = _run_after(monkeypatch, ingesting, after, delete)
    await ingesting.ingest(str(tmp_path / "new.csv"))

    assert ran
    assert await _rows(
        ingesting,
        "MATCH (p:Person)-[:MENTIONED_IN]->(c:Chunk)<-[:MENTIONED_IN]-(o:Organization) "
        "MATCH (p)-[:RELATES]->(o) RETURN count(DISTINCT p), count(DISTINCT o), count(DISTINCT c)",
    ) == [[1, 1, 1]]


def _dave_backfill(factory):
    """Two clients, the first about to find Dave in the text of "keep"."""
    said = {"entities": [{"name": "Dave", "description": SAME, "attributes": {}}]}
    return _two_clients(
        factory,
        llm=MockLLM(responses=[json.dumps(said)]),
        ontology=Ontology(entities=[Entity(label="Person")]),
    )


async def test_a_backfilled_entity_survives_another_clients_delete(
    real_falkordb_rag_factory, monkeypatch
):
    # Dave is known from "old" only; the backfill finds him in "keep" too.
    backfilling, cleaning = _dave_backfill(real_falkordb_rag_factory)
    dave = compute_entity_id("Dave", "Person")
    await backfilling.ingest(text="Dave.", document_id="old", extractor=_Only(dave))
    await backfilling.ingest(text="Dave again.", document_id="keep", extractor=_Nothing())
    ((chunk,),) = await _rows(
        backfilling, "MATCH (:Document {id: 'keep'})-[:PART_OF]->(c) RETURN c.id"
    )

    async def delete():
        await cleaning.delete_document("old")

    ran = _run_after(monkeypatch, backfilling, ENTITY_WRITE, delete)
    result = await backfilling.backfill_entity("Person", scope=[chunk])

    assert ran
    assert await _rows(
        backfilling,
        "MATCH (e:__Entity__)-[m:MENTIONED_IN]->(c:Chunk) "
        "RETURN e.id, e.description, c.id, m.description",
    ) == [[dave, SAME, chunk, SAME]]
    assert result.failed_chunks == []


@pytest.mark.parametrize("call", ["ingest", "update", "table", "backfill"])
async def test_no_entity_is_ever_there_without_a_mention_and_facts_come_last(
    real_falkordb_rag_factory, monkeypatch, tmp_path, call
):
    """What the other tests rest on, for every call that writes entities: an
    entity is linked from the first moment, and a fact is written only then."""
    if call == "table":
        writing, looking = _two_clients(real_falkordb_rag_factory, ontology=_two_exports(tmp_path))
    elif call == "backfill":
        writing, looking = _dave_backfill(real_falkordb_rag_factory)
    else:
        writing, looking = _two_clients(real_falkordb_rag_factory)
    if call == "backfill":
        await writing.ingest(text="Before.", document_id="doc", extractor=_Nothing())
    elif call == "update":
        await _ingest(writing, "doc", "Globex")

    query = writing._conn.query
    writes: list[str] = []
    unlinked: list[tuple[str, list]] = []
    cleaning_up = False

    async def watched(cypher, *args, **kwargs):
        nonlocal cleaning_up
        result = await query(cypher, *args, **kwargs)
        if ENTITY_WRITE in cypher:
            writes.append("entity")
        elif FACT_WRITE in cypher:
            writes.append("fact")
        # An update's own cleanup deletes the old chunks before the entities
        # only they mention. Only this check stops there, not the record above.
        cleaning_up = cleaning_up or (call == "update" and CHUNK_DELETE in cypher)
        if not cleaning_up:
            alone = "MATCH (e:__Entity__) WHERE NOT (e)-[:MENTIONED_IN]->(:Chunk) RETURN e.id"
            unlinked.extend((cypher, row) for row in await _rows(looking, alone))
        return result

    monkeypatch.setattr(writing._conn, "query", watched)
    if call == "table":
        await writing.ingest(str(tmp_path / "new.csv"))
    elif call == "backfill":
        await writing.backfill_entity("Person")
    elif call == "update":
        await writing.update(
            text="Dave audits Acme.", document_id="doc", extractor=_DaveAnd("Acme")
        )
    else:
        await _ingest(writing, "doc", "Acme")

    assert unlinked == []
    assert "entity" in writes
    if call == "backfill":
        assert "fact" not in writes
    else:
        assert "entity" not in writes[writes.index("fact") :]


class _Only(ExtractionStrategy):
    """One entity, mentioned in every chunk."""

    def __init__(self, entity_id: str) -> None:
        self.entity_id = entity_id

    async def extract(self, chunks, ontology, ctx):
        return GraphData(
            nodes=[GraphNode(id=self.entity_id, label="Person", properties={"name": "Dave"})],
            mentions=[
                EntityMention(chunk_id=c.uid, entity_id=self.entity_id) for c in chunks.chunks
            ],
            chunks_attempted=len(chunks.chunks),
        )


class _Nothing(ExtractionStrategy):
    async def extract(self, chunks, ontology, ctx):
        return GraphData(chunks_attempted=1)
