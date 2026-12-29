"""Structured ingestion against a real FalkorDB, end to end.

The unit tests pin what the pipeline *intends* to write. These pin what actually
lands, and specifically the part no unit test can reach: a table and a document
describing the same company must end up on one node, with the table's typed
columns still there afterwards.

Two things about the surface these tests drive:

- A mapping is part of the ontology. It is declared once, at construction —
  ``GraphRAG(ontology=Ontology(tables=[...]))`` — and ``ingest`` finds it by the
  **basename** of the file it is handed. Declaring it later is not equivalent: a
  mapping's labels have to be registered before anything is extracted.
- Every property a mapping writes is stored as ``<signature>__<property>``,
  where the signature comes from the source's file name. So the assertions below
  read ``p.employees__age`` where they once read ``p.age`` — same column, same
  claim. ``name`` and the other keys the SDK owns stay unsigned, which is what
  lets a keyed row and a prose mention meet on one node.

Skipped unless ``RUN_INTEGRATION=1``.
"""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace

import pytest

from graphrag_sdk import Column, Entity, Link, Ontology, TableMapping
from graphrag_sdk.core.models import DocumentInfo
from graphrag_sdk.ingestion import structured_pipeline
from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import (
    DEFAULT_ENTITY_TYPES,
    compute_entity_id,
)
from graphrag_sdk.ingestion.loaders.record_loader import RecordBatch, RecordLoaderStrategy
from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution
from graphrag_sdk.ingestion.structured_pipeline import key_entity_id

ORGS = TableMapping(
    source="orgs.csv",
    label="Organization",
    key="org_id",
    name="org_name",
    properties={
        "hq_country": "hq_country",
        "employee_count": Column("employee_count", "INTEGER"),
    },
)

EMPLOYEES = TableMapping(
    source="employees.csv",
    label="Person",
    key="employee_id",
    name="full_name",
    properties={"age": Column("age", "INTEGER"), "title": Column("job_title")},
    links=[Link("WORKS_AT", to="Organization", by="org_id")],
)


def _ontology(*tables: TableMapping) -> Ontology:
    """The ontology these tests declare up front.

    The mappings have to be here rather than passed per call: ``ingest`` looks
    one up by the source's basename, and the labels it declares must exist before
    a document is extracted. The entity list is the SDK's own default set — what
    an ontology-less run used to seed on first connection — kept so the extractor
    still recognises the labels the scripted documents use.
    """
    return Ontology(
        entities=[Entity(label=label) for label in DEFAULT_ENTITY_TYPES],
        tables=list(tables),
    )


@pytest.fixture
def orgs_csv(tmp_path):
    path = tmp_path / "orgs.csv"
    path.write_text(
        "org_id,org_name,hq_country,employee_count\n"
        "ORG-42,Acme Corp,US,1200\n"
        "ORG-7,Globex,GB,340\n",
        encoding="utf-8",
    )
    return str(path)


@pytest.fixture
def employees_csv(tmp_path):
    path = tmp_path / "employees.csv"
    path.write_text(
        "employee_id,full_name,age,job_title,org_id\n"
        "E-1,Alice Smith,34,Engineer,ORG-42\n"
        "E-2,Bob Jones,45,CFO,ORG-42\n"
        "E-3,Carol White,29,Engineer,ORG-7\n",
        encoding="utf-8",
    )
    return str(path)


async def _rows(rag, cypher, params=None):
    result = await rag._graph_store.query_raw(cypher, params)
    return result.result_set or []


@pytest.fixture
def resolver(embedder):
    return ExactMatchResolution(resolve_property="name")


class TestStructuredIngestIntoARealGraph:
    async def test_a_table_becomes_typed_nodes_and_edges(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv
    ):
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        result = await rag.ingest(employees_csv)

        assert result.records == 3
        assert result.edges == 3

        # Typed, so it can be aggregated. A string "34" cannot be averaged.
        rows = await _rows(
            rag,
            "MATCH (p:Person)-[r:RELATES]->(o:Organization) "
            "WHERE r.rel_type = 'WORKS_AT' AND o.name = 'Acme Corp' "
            "RETURN avg(p.employees__age) AS mean_age, count(p) AS people",
        )
        assert rows == [[39.5, 2]]

    async def test_every_record_is_traceable_to_its_row(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)

        rows = await _rows(
            rag,
            "MATCH (p:Person {name:'Alice Smith'})-[:MENTIONED_IN]->(c:Chunk)"
            "<-[:PART_OF]-(d:Document) RETURN d.id, c.kind, c.record_key",
        )
        # The Document id is the table's name, not the path it was read from.
        assert rows == [["employees.csv", "record", "E-1"]]

    async def test_the_row_is_recoverable_from_its_chunk(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        """The typed projection lives on the entity; the chunk keeps the cells
        verbatim, so the original row survives in the graph."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)

        rows = await _rows(
            rag,
            "MATCH (c:Chunk {record_key:'E-1'}) RETURN c.full_name, c.job_title, c.text",
        )
        assert rows[0][0] == "Alice Smith"
        assert rows[0][1] == "Engineer"
        assert "Alice Smith" in rows[0][2]

    async def test_records_are_not_chained_into_a_false_sequence(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        rows = await _rows(rag, "MATCH ()-[r:NEXT_CHUNK]->() RETURN count(r)")
        assert rows == [[0]]

    async def test_a_foreign_key_cannot_overwrite_a_real_name(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv
    ):
        """orgs.csv names ORG-42 "Acme Corp". employees.csv only points at it.
        The pointer must not rename it to "ORG-42"."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)
        rows = await _rows(
            rag,
            "MATCH (o:Organization {orgs__org_id:'ORG-42'}) RETURN o.name, o.orgs__employee_count",
        )
        assert rows == [["Acme Corp", 1200]]
        # Counted too: keyed on orgs' signature alone, a duplicate stub written
        # by the pointer would sit there unseen by the query above.
        one = await _rows(
            rag,
            "MATCH (o:Organization) "
            "WHERE o.employees__org_id = 'ORG-42' OR o.orgs__org_id = 'ORG-42' "
            "RETURN count(o)",
        )
        assert one == [[1]]

    async def test_a_foreign_key_seen_first_is_named_when_its_own_source_arrives(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv
    ):
        """Reverse order. The stub exists first, keyed but not yet named.

        The stub's key is signed by the source that pointed at it —
        ``employees__org_id`` — and orgs.csv adds its own ``orgs__org_id`` when it
        arrives. One node throughout: the id comes from the key's value.
        """
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(employees_csv)
        stub = await _rows(
            rag, "MATCH (o:Organization {employees__org_id:'ORG-42'}) RETURN o.name, o.is_stub"
        )
        assert stub == [["ORG-42", True]]

        await rag.ingest(orgs_csv)
        # Keyed on BOTH signatures at once, deliberately. Each source writes only
        # its own signed key, so if orgs.csv had created a second node instead of
        # filling in the stub, no node would carry both and this matches nothing.
        # Probing either signature alone passes on a graph that quietly holds two
        # organizations -- one named 'ORG-42' and orphaned, one named 'Acme Corp'
        # -- which is the regression this test exists for.
        named = await _rows(
            rag,
            "MATCH (o:Organization {employees__org_id:'ORG-42', orgs__org_id:'ORG-42'}) "
            "RETURN o.name, o.is_stub, o.orgs__employee_count",
        )
        assert named == [["Acme Corp", False, 1200]]
        one = await _rows(
            rag,
            "MATCH (o:Organization) "
            "WHERE o.employees__org_id = 'ORG-42' OR o.orgs__org_id = 'ORG-42' "
            "RETURN count(o)",
        )
        assert one == [[1]], "the pointer and the source must land on one node"

    async def test_re_ingesting_the_same_table_does_not_duplicate(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        await rag.ingest(employees_csv)
        rows = await _rows(rag, "MATCH (p:Person) RETURN count(p)")
        assert rows == [[3]]

    async def test_the_mapping_declares_typed_columns_in_the_ontology(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        """Without this, generated Cypher cannot see that age is a number."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        ontology = await rag.get_ontology()
        person = next(e for e in ontology.entities if e.label == "Person")
        types = {p.name: p.type for p in person.properties}
        assert types["employees__age"] == "INTEGER"
        assert types["employees__employee_id"] == "STRING"
        assert "name" not in types, (
            "declaring `name` lets the extractor answer it with a null and blank "
            "out the display name of everything extracted from prose"
        )

    async def test_a_second_table_extends_an_existing_label(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv
    ):
        """employees.csv declares Organization by key only; orgs.csv then adds
        employee_count to the same label. The ontology store refuses to *modify*
        an existing label, so this has to go through ontology evolution."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(employees_csv)
        await rag.ingest(orgs_csv)
        ontology = await rag.get_ontology()
        org = next(e for e in ontology.entities if e.label == "Organization")
        types = {p.name: p.type for p in org.properties}
        assert types["employees__org_id"] == "STRING"
        assert types["orgs__employee_count"] == "INTEGER"
        assert types["orgs__org_id"] == "STRING"

    async def test_a_mapping_that_does_not_fit_writes_nothing(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv
    ):
        from graphrag_sdk.ingestion.mapping import MappingError

        # Declared for orgs.csv but describing employees.csv's columns. The
        # lookup is by basename, so this is the mapping the ingest below finds,
        # and it cannot fit the file it is applied to.
        misdeclared = TableMapping(
            source="orgs.csv",
            label="Person",
            key="employee_id",
            name="full_name",
            properties={"age": Column("age", "INTEGER")},
            links=[Link("WORKS_AT", to="Organization", by="org_id")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(misdeclared))
        with pytest.raises(MappingError):
            await rag.ingest(orgs_csv)
        rows = await _rows(rag, "MATCH (n) RETURN count(n)")
        assert rows == [[0]], "a rejected mapping must not leave a half-written graph"


class TestTheTwoHalvesBecomeOneGraph:
    async def test_a_row_and_a_sentence_about_one_company_resolve_to_one_node(
        self, real_falkordb_rag_factory, scripted_llm, resolver, orgs_csv, employees_csv
    ):
        """The point of the whole feature. The CSV knows Acme Corp has 1200
        employees; the note knows it missed its revenue target. One node has to
        hold both, or neither question can be answered from the other's facts.
        """
        llm = scripted_llm(
            [
                ("Acme Corp", "Organization", "Reported a revenue miss"),
                ("Alice Smith", "Person", "An engineer at Acme Corp"),
            ]
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )

        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)
        await rag.ingest(
            text="Acme Corp reported a Q3 revenue miss. Alice Smith, an engineer "
            "at Acme Corp, presented the remediation plan.",
            document_id="board_note.txt",
            resolver=resolver,
        )
        await rag.finalize()

        rows = await _rows(rag, "MATCH (o:Organization {name:'Acme Corp'}) RETURN count(o)")
        assert rows == [[1]], "the table's Acme and the note's Acme must be one node"

        # And the typed column survived the merge, which is the part that breaks
        # when a duplicate is deleted before its properties are carried over.
        rows = await _rows(
            rag,
            "MATCH (o:Organization {name:'Acme Corp'}) "
            "RETURN o.orgs__employee_count, o.orgs__hq_country, o.orgs__org_id",
        )
        assert rows == [[1200, "US", "ORG-42"]]

    async def test_the_merged_node_is_reachable_from_both_sources(
        self, real_falkordb_rag_factory, scripted_llm, resolver, orgs_csv, employees_csv
    ):
        llm = scripted_llm(
            [
                ("Acme Corp", "Organization", "Reported a revenue miss"),
            ]
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)
        await rag.ingest(
            text="Acme Corp reported a Q3 revenue miss.",
            document_id="board_note.txt",
            resolver=resolver,
        )
        await rag.finalize()

        rows = await _rows(
            rag,
            "MATCH (o:Organization {name:'Acme Corp'})-[:MENTIONED_IN]->(:Chunk)"
            "<-[:PART_OF]-(d:Document) RETURN DISTINCT d.id ORDER BY d.id",
        )
        sources = [r[0] for r in rows]
        assert "orgs.csv" in sources
        assert "board_note.txt" in sources

    async def test_the_cross_source_question_is_answerable_in_one_query(
        self, real_falkordb_rag_factory, scripted_llm, resolver, orgs_csv, employees_csv
    ):
        """Neither half can answer this alone: "who works at the company that
        reported the revenue miss, and how old are they"."""
        llm = scripted_llm(
            [
                ("Acme Corp", "Organization", "Reported a revenue miss"),
            ]
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)
        await rag.ingest(
            text="Acme Corp reported a Q3 revenue miss.",
            document_id="board_note.txt",
            resolver=resolver,
        )
        await rag.finalize()

        rows = await _rows(
            rag,
            "MATCH (c:Chunk)<-[:MENTIONED_IN]-(o:Organization)<-[r:RELATES]-(p:Person) "
            "WHERE c.text CONTAINS 'revenue miss' AND r.rel_type = 'WORKS_AT' "
            "RETURN p.name, p.employees__age ORDER BY p.name",
        )
        assert rows == [["Alice Smith", 34], ["Bob Jones", 45]]

    async def test_re_ingesting_a_table_after_a_merge_does_not_duplicate(
        self, real_falkordb_rag_factory, scripted_llm, resolver, employees_csv, tmp_path
    ):
        """Regression, and the reason the survivor rule prefers a keyed id.

        finalize() folds the note's "Alice Smith" and the CSV's E-1 together. If
        the prose node survives, the keyed id no longer exists, so re-ingesting a
        corrected export recreates it: two E-1 people, one titled "Engineer" and
        one "engineer", each holding half the facts.

        The corrected export keeps the file *name* — the mapping is found by
        basename and its signature comes from the same name, so a re-export filed
        under a new name would be a different table writing different properties.
        """
        llm = scripted_llm(
            [("Alice Smith", "Person", "An engineer at Acme Corp")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))

        await rag.ingest(employees_csv)
        await rag.ingest(
            text="Alice Smith presented the remediation plan.",
            document_id="board_note.txt",
            resolver=resolver,
        )
        await rag.finalize()

        assert await _rows(rag, "MATCH (p:Person {name:'Alice Smith'}) RETURN count(p)") == [[1]]

        corrected = tmp_path / "corrected" / "employees.csv"
        corrected.parent.mkdir()
        corrected.write_text(
            "employee_id,full_name,age,job_title,org_id\n"
            "E-1,Alice Smith,34,Principal Engineer,ORG-42\n",
            encoding="utf-8",
        )
        await rag.ingest(str(corrected), document_id="employees.csv")

        rows = await _rows(
            rag,
            "MATCH (p:Person {employees__employee_id:'E-1'}) RETURN p.employees__title, count(p)",
        )
        assert rows == [["Principal Engineer", 1]], (
            "the corrected export must update the same node, not create a second one"
        )

    async def test_the_surviving_node_keeps_what_the_document_added(
        self, real_falkordb_rag_factory, scripted_llm, resolver, employees_csv
    ):
        """Preferring the keyed id must not cost the prose node's description."""
        llm = scripted_llm(
            [("Alice Smith", "Person", "Led the remediation plan for the board")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        await rag.ingest(
            text="Alice Smith presented the remediation plan.",
            document_id="board_note.txt",
            resolver=resolver,
        )
        await rag.finalize()

        rows = await _rows(
            rag,
            "MATCH (p:Person {employees__employee_id:'E-1'}) "
            "RETURN p.description, p.employees__age",
        )
        assert rows[0][0], "the description the document supplied must survive the merge"
        assert rows[0][1] == 34, "and the table's typed column must survive it too"


class TestASharedNodeKeepsWhatEachSourceGave:
    """One node, two writers. What the second one adds must not cost the first.

    The three faults these pin were found by a loss audit of a mixed corpus: a
    pointer that never keyed a node a document had created, a provenance list
    that remembered only the last document, and a dropped table that left its
    identity behind. Each is a store-level rule, so each is pinned against the
    real store.
    """

    # The link denormalises the target's name, so the pointer's id is the
    # name's — the same id a document's mention of "Acme Corp" derives.
    EMPLOYEES_NAMING_THEIR_ORG = TableMapping(
        source="employees.csv",
        label="Person",
        key="employee_id",
        name="full_name",
        properties={"age": Column("age", "INTEGER")},
        links=[Link("WORKS_AT", to="Organization", by="org_id", name="org_name")],
    )

    @pytest.fixture
    def employees_naming_their_org_csv(self, tmp_path):
        path = tmp_path / "employees.csv"
        path.write_text(
            "employee_id,full_name,age,org_id,org_name\n"
            "E-1,Alice Smith,34,ORG-42,Acme Corp\n"
            "E-2,Bob Jones,45,ORG-42,Acme Corp\n",
            encoding="utf-8",
        )
        return str(path)

    async def test_a_pointer_keys_the_entity_a_document_mentioned_first(
        self, real_falkordb_rag_factory, scripted_llm, resolver, employees_naming_their_org_csv
    ):
        """The note creates Acme Corp; employees.csv then points at it as ORG-42.

        Written ON CREATE only, the pointer found the node and left it exactly as
        the note had it: no ``entity_key``, no signed key, so nothing joinable and
        the next table keyed on ORG-42 would raise a placeholder beside it. The
        node must come out keyed, flagged as not yet owned, and otherwise as the
        note wrote it.
        """
        llm = scripted_llm([("Acme Corp", "Organization", "Reported a revenue miss")])
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.EMPLOYEES_NAMING_THEIR_ORG)
        )
        await rag.ingest(
            text="Acme Corp reported a Q3 revenue miss.",
            document_id="board_note.txt",
            resolver=resolver,
        )
        await rag.ingest(employees_naming_their_org_csv)

        rows = await _rows(
            rag,
            "MATCH (o:Organization) RETURN o.name, o.description, o.entity_key, o.is_stub, "
            "o.employees__org_id ORDER BY o.name",
        )
        assert rows == [["Acme Corp", "Reported a revenue miss", "ORG-42", True, "ORG-42"]], (
            "one node: the note's name and description, the pointer's key on top"
        )
        # Keyed means the row's edge landed on the same node the note created.
        via = await _rows(
            rag,
            "MATCH (p:Person)-[r:RELATES {rel_type:'WORKS_AT'}]->"
            "(o:Organization {entity_key:'ORG-42'}) RETURN p.name ORDER BY p.name",
        )
        assert [r[0] for r in via] == ["Alice Smith", "Bob Jones"]
        await rag.close()

    @pytest.mark.parametrize("orgs_first", [True, False], ids=["orgs_first", "employees_first"])
    async def test_a_key_only_link_signs_a_target_that_is_another_tables_row(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv, orgs_first
    ):
        """``EMPLOYEES`` points at organizations by key alone. When ``orgs.csv`` is
        already in, the pointer finds the row by ``entity_key`` and its edges are
        moved there — and the reference itself was then discarded, so the row
        never carried ``employees__org_id``. Whether a table still points at a
        node is read off that column by re-sync and drop, so it has to land in
        either order, and the owner's identity has to stay the owner's.
        """
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        for path in (orgs_csv, employees_csv) if orgs_first else (employees_csv, orgs_csv):
            await rag.ingest(path)

        rows = await _rows(
            rag,
            "MATCH (o:Organization) RETURN o.name, o.orgs__org_id, o.employees__org_id, "
            "o.entity_key, o.is_stub ORDER BY o.name",
        )
        assert rows == [
            ["Acme Corp", "ORG-42", "ORG-42", "ORG-42", False],
            ["Globex", "ORG-7", "ORG-7", "ORG-7", False],
        ]
        await rag.close()

    async def test_the_second_document_adds_its_chunks_instead_of_replacing_the_first(
        self, real_falkordb_rag_factory, scripted_llm, resolver, employees_csv
    ):
        """Two notes mention the row's Alice: she has a MENTIONED_IN edge to
        each note's chunk, and no chunk list on the node. Deleting one note
        takes only that note's edge away."""
        llm = scripted_llm(
            [("Alice Smith", "Person", "Presented the plan")],
            [("Alice Smith", "Person", "Was promoted")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        await rag.ingest(
            text="Alice Smith presented the plan.", document_id="note1.txt", resolver=resolver
        )
        await rag.ingest(
            text="Alice Smith was promoted.", document_id="note2.txt", resolver=resolver
        )

        async def provenance():
            rows = await _rows(
                rag,
                "MATCH (p:Person {name:'Alice Smith'}) "
                "OPTIONAL MATCH (p)-[:MENTIONED_IN]->(c:Chunk)<-[:PART_OF]-(d:Document) "
                "WHERE NOT d.id ENDS WITH '.csv' "
                "RETURN p.employees__age, p.source_chunk_ids, collect(c.id), collect(d.id)",
            )
            assert len(rows) == 1, "the row and both notes are one node"
            age, listed, mentioned, docs = rows[0]
            return age, sorted(listed or []), sorted(mentioned), sorted(docs)

        age, listed, mentioned, docs = await provenance()
        assert age == 34
        assert docs == ["note1.txt", "note2.txt"]
        # Which chunks mention her is on her MENTIONED_IN edges, not a list on the node.
        assert listed == []
        assert len(mentioned) == 2

        await rag.delete_document("note2.txt")

        age, listed, mentioned, docs = await provenance()
        assert age == 34
        assert docs == ["note1.txt"]
        assert listed == []
        assert len(mentioned) == 1, "note2's mention went with its chunk, note1's did not"
        await rag.close()


class TestAReSyncTakesBackWhatTheNewExportNoLongerSays:
    """A re-sync must leave a node saying what the *current* export says.

    A row that left the export, or a foreign key that moved, used to leave its
    signed columns and its ``entity_key``/``is_stub`` on any node a document
    kept alive, so the graph went on reading that node as the table's row. A
    cell blanked between two exports kept its old value the same way, because a
    write only adds. The node a row and a mention share cannot be deleted with
    the row, so the re-sync has to reach the same end by retraction.
    """

    HEADER = "employee_id,full_name,age,job_title,org_id\n"
    ALICE = "E-1,Alice Smith,34,Engineer,ORG-42\n"
    BOB = "E-2,Bob Jones,45,CFO,ORG-42\n"
    BOB_NO_TITLE = "E-2,Bob Jones,45,,ORG-42\n"

    def _write(self, path, rows: list[str]) -> str:
        path.write_text(self.HEADER + "".join(rows), encoding="utf-8")
        return str(path)

    async def _alice(self, rag):
        rows = await _rows(
            rag,
            "MATCH (p:Person {name:'Alice Smith'}) RETURN p.employees__employee_id, "
            "p.employees__age, p.employees__title, p.entity_key, p.is_stub, p.description",
        )
        assert len(rows) == 1, f"one Alice: {rows}"
        return rows[0]

    async def test_a_row_that_left_takes_its_columns_and_identity_with_it(
        self, real_falkordb_rag_factory, scripted_llm, resolver, tmp_path
    ):
        llm = scripted_llm([("Alice Smith", "Person", "Presented the plan")])
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        source = tmp_path / "employees.csv"
        await rag.ingest(self._write(source, [self.ALICE, self.BOB]))
        await rag.ingest(
            text="Alice Smith presented the plan.", document_id="note1.txt", resolver=resolver
        )
        assert await self._alice(rag) == ["E-1", 34, "Engineer", "E-1", False, "Presented the plan"]

        await rag.update(self._write(source, [self.BOB]))

        assert await self._alice(rag) == [None, None, None, None, None, "Presented the plan"], (
            "the note keeps Alice; employees.csv no longer says anything about her"
        )
        assert (
            await _rows(
                rag, "MATCH (p:Person {name:'Alice Smith'})-[r:RELATES]->() RETURN r.rel_type"
            )
            == []
        ), "the row's WORKS_AT went with the row"
        await rag.close()

    async def test_a_foreign_key_that_moved_is_taken_off_the_old_target(
        self, real_falkordb_rag_factory, scripted_llm, resolver, tmp_path
    ):
        """Only Bob pointed at Acme Corp; when his row points at Globex instead, the
        Acme node a note keeps alive must stop carrying ``employees__org_id``."""
        llm = scripted_llm([("Acme Corp", "Organization", "Reported a revenue miss")])
        naming = TestASharedNodeKeepsWhatEachSourceGave.EMPLOYEES_NAMING_THEIR_ORG
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(naming))
        source = tmp_path / "employees.csv"
        await rag.ingest(
            text="Acme Corp reported a Q3 revenue miss.",
            document_id="board_note.txt",
            resolver=resolver,
        )

        def export(org_id: str, org_name: str) -> str:
            source.write_text(
                "employee_id,full_name,age,org_id,org_name\n"
                f"E-2,Bob Jones,45,{org_id},{org_name}\n",
                encoding="utf-8",
            )
            return str(source)

        await rag.ingest(export("ORG-42", "Acme Corp"))

        async def acme():
            rows = await _rows(
                rag,
                "MATCH (o:Organization {name:'Acme Corp'}) "
                "RETURN o.employees__org_id, o.entity_key, o.is_stub, o.description",
            )
            assert len(rows) == 1
            return rows[0]

        assert await acme() == ["ORG-42", "ORG-42", True, "Reported a revenue miss"]

        await rag.update(export("ORG-7", "Globex"))

        assert await acme() == [None, None, None, "Reported a revenue miss"], (
            "no row points at Acme any more, so it is the note's entity again"
        )
        globex = await _rows(
            rag,
            "MATCH (o:Organization {entity_key:'ORG-7'})<-[:RELATES {rel_type:'WORKS_AT'}]-(p) "
            "RETURN o.employees__org_id, o.is_stub, p.name",
        )
        assert globex == [["ORG-7", True, "Bob Jones"]]
        await rag.close()

    async def test_a_cell_blanked_between_exports_is_gone_from_the_node(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        source = tmp_path / "employees.csv"
        await rag.ingest(self._write(source, [self.BOB]))
        bob = "MATCH (p:Person {entity_key:'E-2'}) RETURN p.employees__title, p.employees__age"
        assert await _rows(rag, bob) == [["CFO", 45]]

        await rag.update(self._write(source, [self.BOB_NO_TITLE]))

        assert await _rows(rag, bob) == [[None, 45]], "an empty cell is no column, not the old one"
        await rag.close()

    async def test_a_row_still_in_the_export_keeps_everything(
        self, real_falkordb_rag_factory, scripted_llm, resolver, tmp_path
    ):
        """The retraction is scoped to what left: Bob leaving must not touch Alice."""
        llm = scripted_llm([("Alice Smith", "Person", "Presented the plan")])
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        source = tmp_path / "employees.csv"
        await rag.ingest(self._write(source, [self.ALICE, self.BOB]))
        await rag.ingest(
            text="Alice Smith presented the plan.", document_id="note1.txt", resolver=resolver
        )

        await rag.update(self._write(source, [self.ALICE]))

        assert await self._alice(rag) == ["E-1", 34, "Engineer", "E-1", False, "Presented the plan"]
        await rag.close()


class TestAReSyncFollowsTheExportAllTheWayDown:
    """The cases where the graph could not follow the table to its new state."""

    REPORTS = TableMapping(
        source="staff.csv",
        label="Person",
        key="employee_id",
        name="full_name",
        properties={"age": Column("age", "INTEGER")},
        links=[Link("REPORTS_TO", to="Person", by="manager_id")],
    )

    @staticmethod
    def _write(path, rows: list[str]) -> str:
        path.write_text("employee_id,full_name,age,manager_id\n" + "".join(rows), encoding="utf-8")
        return str(path)

    MAYA = "E-1,Maya Ellison,51,\n"
    NOOR = "E-2,Noor Haddad,34,E-1\n"

    async def test_a_departed_row_the_table_still_points_at_becomes_a_placeholder(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Maya's row leaves the export; Noor still reports to E-1.

        Her node is still mentioned by this document — through Noor's reference —
        so the retraction over unmentioned nodes kept it, age and all, reading as
        a current row. The export now knows her only as a manager id.
        """
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.REPORTS)
        )
        source = tmp_path / "staff.csv"
        await rag.ingest(self._write(source, [self.MAYA, self.NOOR]))

        await rag.ingest(self._write(source, [self.NOOR]))

        rows = await _rows(
            rag,
            "MATCH (p:Person {name:'Maya Ellison'}) RETURN p.staff__employee_id, p.staff__age, "
            "p.staff__manager_id, p.entity_key, p.is_stub",
        )
        assert rows == [[None, None, "E-1", "E-1", True]], (
            "a placeholder the table points at: the link's key and identity stay, the"
            " row's columns and key go"
        )
        assert await _rows(
            rag, "MATCH (:Person {name:'Noor Haddad'})-[r:RELATES]->(m) RETURN r.rel_type, m.name"
        ) == [["REPORTS_TO", "Maya Ellison"]]
        await rag.close()

    async def test_an_export_with_no_rows_left_is_a_state_the_graph_can_reach(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """A table emptied upstream used to fail its cutover with a database error."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.REPORTS)
        )
        source = tmp_path / "staff.csv"
        await rag.ingest(self._write(source, [self.MAYA, self.NOOR]))

        result = await rag.ingest(self._write(source, []))

        assert result.records == 0 and result.entities_deleted == 2
        assert await _rows(rag, "MATCH (p:Person) RETURN count(p)") == [[0]]
        assert await _rows(rag, "MATCH (d:Document {id:'staff.csv'}) RETURN count(d)") == [[1]]
        await rag.close()

    async def test_a_fresh_instance_deleting_a_table_takes_its_columns_back(
        self, real_falkordb_rag_factory, llm, resolver, scripted_llm, tmp_path
    ):
        """``delete_document`` in a new process knew nothing about the table until the
        ontology was read, so the columns stayed on every node a note kept alive."""
        rag = real_falkordb_rag_factory(
            llm=scripted_llm([("Maya Ellison", "Person", "Runs the group")]),
            resolver=resolver,
            ontology=_ontology(self.REPORTS),
        )
        await rag.ingest(self._write(tmp_path / "staff.csv", [self.MAYA]))
        await rag.ingest(text="Maya Ellison runs the group.", document_id="note.txt")

        # Same graph, no ontology handed in: everything it knows is what it reads.
        fresh = real_falkordb_rag_factory(llm=llm, resolver=resolver, connection=rag._conn.config)
        await fresh.delete_document("staff.csv")

        rows = await _rows(
            rag,
            "MATCH (p:Person {name:'Maya Ellison'}) RETURN p.staff__age, p.entity_key, p.is_stub",
        )
        assert rows == [[None, None, None]]
        await rag.close()

    async def test_a_table_loaded_under_its_own_id_is_still_cleaned_up_as_a_table(
        self, real_falkordb_rag_factory, resolver, scripted_llm, tmp_path
    ):
        """``ingest("staff.csv", document_id="staff-export")`` -- the cleanup found
        the table by matching the document id to the table's filename, so a table
        under any other id was cleaned up as prose: its columns and identity stayed
        on every node a note kept alive. The Document says which table it is now.
        """
        rag = real_falkordb_rag_factory(
            llm=scripted_llm([("Maya Ellison", "Person", "Runs the group")]),
            resolver=resolver,
            ontology=_ontology(self.REPORTS),
        )
        source = self._write(tmp_path / "staff.csv", [self.MAYA])
        await rag.ingest(source, document_id="staff-export")
        await rag.ingest(text="Maya Ellison runs the group.", document_id="note.txt")
        maya = (
            "MATCH (p:Person {name:'Maya Ellison'}) "
            "RETURN p.staff__age, p.entity_key, p.is_stub, p.description"
        )
        assert await _rows(rag, maya) == [[51, "E-1", False, "Runs the group"]]

        await rag.delete_document("staff-export")

        assert await _rows(rag, maya) == [[None, None, None, "Runs the group"]]
        await rag.close()

    async def test_drop_table_finds_a_table_loaded_under_its_own_id(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Same gap from the other side: ``drop_table`` looked for the Document
        under the table's filename and the path it was given, so a table loaded
        under a caller's id kept its Document and every row."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.REPORTS)
        )
        source = self._write(tmp_path / "staff.csv", [self.MAYA, self.NOOR])
        await rag.ingest(source, document_id="staff-export")
        assert await _rows(rag, "MATCH (p:Person) RETURN count(p)") == [[2]]

        ontology = await rag.drop_table("staff.csv")

        assert ontology.tables == []
        assert await _rows(rag, "MATCH (p:Person) RETURN count(p)") == [[0]]
        assert await _rows(rag, "MATCH (d:Document) RETURN count(d)") == [[0]]
        await rag.close()

    async def test_a_link_the_declaration_dropped_leaves_the_nodes_and_the_schema(
        self, real_falkordb_rag_factory, resolver, scripted_llm, tmp_path
    ):
        """Noor's manager is not a row of the table; a note knows her.

        Dropping the link has to take back everything the link alone put on that
        node -- its signed key and the identity that came with it -- while the
        note's facts and the column the table still declares stay.
        """
        declared = dict(
            source="staff.csv",
            label="Person",
            key="employee_id",
            name="full_name",
            properties={"age": Column("age", "INTEGER")},
        )
        named_link = TableMapping(
            **declared,
            links=[Link("REPORTS_TO", to="Person", by="manager_id", name="manager_name")],
        )
        without_link = TableMapping(**declared)
        rag = real_falkordb_rag_factory(
            llm=scripted_llm([("Maya Ellison", "Person", "Runs the group")]),
            resolver=resolver,
            ontology=_ontology(named_link),
        )
        source = tmp_path / "staff.csv"
        source.write_text(
            "employee_id,full_name,age,manager_id,manager_name\n"
            "E-2,Noor Haddad,34,E-9,Maya Ellison\n",
            encoding="utf-8",
        )
        await rag.ingest(text="Maya Ellison runs the group.", document_id="note.txt")
        await rag.ingest(str(source))
        maya = (
            "MATCH (p:Person {name:'Maya Ellison'}) "
            "RETURN p.staff__manager_id, p.entity_key, p.is_stub, p.description"
        )
        assert await _rows(rag, maya) == [["E-9", "E-9", True, "Runs the group"]]

        await rag.set_ontology(_ontology(without_link))
        await rag.ingest(str(source))

        assert await _rows(rag, maya) == [[None, None, None, "Runs the group"]]
        assert await _rows(rag, "MATCH (p:Person {name:'Noor Haddad'}) RETURN p.staff__age") == [
            [34]
        ]
        person = next(e for e in (await rag.get_ontology()).entities if e.label == "Person")
        assert "staff__manager_id" not in {prop.name for prop in person.properties}
        await rag.close()


class TestReSyncingAStructuredSource:
    """A table is a snapshot, so the graph has to follow it downwards too.

    Rows that change and rows that appear were always handled. A row *deleted*
    from the source was not: nothing rewrote it, so it stayed in the graph
    forever with an orphaned record chunk still attached to its document. These
    pin the behaviour from both entry points, because the one users reach for
    first is plain ``ingest``.
    """

    @staticmethod
    def _write(path, rows: list[str]) -> str:
        path.write_text(
            "org_id,org_name,hq_country,employee_count\n" + "".join(rows),
            encoding="utf-8",
        )
        return str(path)

    ACME = "ORG-42,Acme Corp,US,1200\n"
    GLOBEX = "ORG-7,Globex,GB,340\n"

    async def test_update_removes_a_row_that_left_the_source(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(self._write(source, [self.ACME, self.GLOBEX]))

        result = await rag.update(self._write(source, [self.ACME]))

        assert result.entities_deleted == 1
        assert await _rows(rag, "MATCH (o:Organization) RETURN o.orgs__org_id") == [["ORG-42"]]
        assert await _rows(rag, "MATCH (:Document)-[:PART_OF]->(c:Chunk) RETURN count(c)") == [
            [1]
        ], "the departed row's chunk must go with it"

    async def test_re_ingest_removes_a_row_that_left_the_source(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Ingesting a source already in the graph means "this is its current
        state", so it re-syncs rather than writing over the top."""
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(self._write(source, [self.ACME, self.GLOBEX]))

        result = await rag.ingest(self._write(source, [self.ACME]))

        assert result.replaced_existing is True
        assert result.entities_deleted == 1
        assert await _rows(rag, "MATCH (o:Organization) RETURN o.orgs__org_id") == [["ORG-42"]]

    async def test_re_ingest_does_not_double_a_source_chunks(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Record chunk ids derive from the effective document id, which the
        update path deliberately makes a pending one. Writing over the top
        afterwards would key the same row to a second chunk."""
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        path = self._write(source, [self.ACME, self.GLOBEX])
        await rag.ingest(path)
        await rag.update(path)
        await rag.ingest(path)

        assert await _rows(rag, "MATCH (:Document)-[:PART_OF]->(c:Chunk) RETURN count(c)") == [[2]]

    async def test_an_unchanged_source_is_a_no_op(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        path = self._write(source, [self.ACME, self.GLOBEX])
        await rag.ingest(path)

        result = await rag.update(path)
        assert result.no_op is True

    async def test_a_typed_value_with_the_same_text_is_a_change(
        self, real_falkordb_rag_factory, llm, resolver
    ):
        """Issue #433: a loader yielding typed values handed over the list
        ``["red", "blue"]`` and then the string ``"['red', 'blue']"``. Both
        stringify alike, so the hash said "unchanged" and update() no-opped,
        though the LIST column casts the string to different elements."""
        items = TableMapping(
            source="items.csv",
            label="Item",
            key="item_id",
            name="item_name",
            properties={"tags": Column("tags", "LIST")},
            standalone=True,
        )
        rows: list[dict] = [{"item_id": "I-1", "item_name": "Alpha", "tags": ["red", "blue"]}]

        class TypedLoader(RecordLoaderStrategy):
            async def load_records(self, source, ctx):
                snapshot = [dict(row) for row in rows]
                return RecordBatch(
                    open_records=lambda: iter(snapshot),
                    columns=["item_id", "item_name", "tags"],
                    document_info=DocumentInfo(uid=source, path=source),
                )

        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(items))
        await rag.ingest("items.csv", record_loader=TypedLoader())
        assert (await rag.update("items.csv", record_loader=TypedLoader())).no_op is True

        rows[0]["tags"] = "['red', 'blue']"
        result = await rag.update("items.csv", record_loader=TypedLoader())

        assert result.no_op is False
        expected = Column("tags", "LIST").cast("['red', 'blue']")
        assert await _rows(rag, "MATCH (i:Item) RETURN i.items__tags") == [[expected]]
        assert (await rag.update("items.csv", record_loader=TypedLoader())).no_op is True

    async def test_a_changed_mapping_is_not_an_unchanged_source(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Identical rows under a different declaration produce a different
        graph, so the content hash covers the mapping. Without that, adding a
        column to a mapping would be silently ignored."""
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        path = self._write(source, [self.ACME, self.GLOBEX])
        await rag.ingest(path)

        # Same source, so the same signature: this is a re-declaration of one
        # table, not a second table describing the same rows.
        wider = TableMapping(
            source="orgs.csv",
            label="Organization",
            key="org_id",
            name="org_name",
            properties={
                "hq_country": "hq_country",
                "employee_count": Column("employee_count", "INTEGER"),
                "staff": Column("employee_count", "INTEGER"),
            },
        )
        # The mapping lives in the ontology, so changing it means changing the
        # ontology and re-ingesting -- there is nowhere else to hand a new one in.
        await rag.set_ontology(_ontology(wider))
        result = await rag.ingest(path)

        assert result.no_op is False
        assert await _rows(
            rag, "MATCH (o:Organization {orgs__org_id:'ORG-42'}) RETURN o.orgs__staff"
        ) == [[1200]]

    async def test_an_entity_another_source_still_mentions_survives(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path, employees_csv
    ):
        """Scoped cleanup: Globex leaves orgs.csv but employees.csv still points
        at it through Carol, so it must not be deleted."""
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(self._write(source, [self.ACME, self.GLOBEX]))
        await rag.ingest(employees_csv)

        await rag.update(self._write(source, [self.ACME]))

        rows = await _rows(
            rag,
            "MATCH (o:Organization {entity_key:'ORG-7'}) "
            "RETURN o.name, o.orgs__org_id, o.orgs__hq_country, o.employees__org_id, o.is_stub",
        )
        assert rows == [["Globex", None, None, "ORG-7", True]], (
            "still referenced by employees.csv, so it stays — as that table's placeholder, "
            "without the columns orgs.csv no longer has a row for"
        )

    async def test_a_mapping_that_stops_fitting_leaves_the_graph_alone(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        from graphrag_sdk.ingestion.mapping import MappingError

        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        path = self._write(source, [self.ACME, self.GLOBEX])
        await rag.ingest(path)

        source.write_text("something,else\n1,2\n", encoding="utf-8")
        with pytest.raises(MappingError):
            await rag.update(path)

        assert await _rows(rag, "MATCH (o:Organization) RETURN count(o)") == [[2]]
        pendings = await _rows(
            rag, "MATCH (d:Document) WHERE d.id CONTAINS 'pending' RETURN count(d)"
        )
        assert pendings == [[0]], "a rejected mapping must not leave a pending Document behind"

    async def test_update_rejects_arguments_that_cannot_apply(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        source = self._write(tmp_path / "orgs.csv", [self.ACME])
        with pytest.raises(ValueError, match="does not apply"):
            await rag.update(source, chunker=object())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="cache_unchanged_chunks"):
            await rag.update(source, cache_unchanged_chunks=True)
        # strict_mapping is about columns, so it is meaningless for prose -- and
        # the suffix is what decides which path a source takes.
        with pytest.raises(ValueError, match="only apply to a structured source"):
            await rag.update(str(tmp_path / "note.txt"), strict_mapping=True)

    async def test_ingest_rejects_arguments_that_cannot_apply(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        source = self._write(tmp_path / "orgs.csv", [self.ACME])
        with pytest.raises(ValueError, match="does not apply to a structured source"):
            await rag.ingest(source, resolver=resolver)
        with pytest.raises(ValueError, match="both 'source' and 'text'"):
            await rag.ingest(source, text="rows")
        with pytest.raises(ValueError, match="non-empty"):
            await rag.ingest(source, document_id="  ")
        assert await _rows(rag, "MATCH (o:Organization) RETURN count(o)") == [[0]]

    async def test_update_can_create_a_source_it_has_never_seen(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        source = self._write(tmp_path / "orgs.csv", [self.ACME])
        result = await rag.update(source, if_missing="ingest")
        assert result.replaced_existing is False
        assert await _rows(rag, "MATCH (o:Organization) RETURN o.orgs__org_id") == [["ORG-42"]]


class TestTheTableOwnsItsColumns:
    """Who wins when a document and a table disagree about a declared column.

    A mapping declares its columns so generated Cypher can see their types, but
    that also puts them in front of the extractor, which answers them from prose.
    Measured before this: Alice's title arrived as ``"engineer"`` from a memo and
    overwrote the ``"Engineer"`` the HR export spelled. The export owns that
    column — it is stored under the export's signature, and an extracted
    property is unsigned by construction — so the memo does not get to write it.
    """

    async def test_prose_cannot_overwrite_a_column_the_table_declared(
        self, real_falkordb_rag_factory, scripted_llm, resolver, employees_csv
    ):
        llm = scripted_llm(
            [("Alice Smith", "Person", "An engineer at Acme Corp")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        await rag.ingest(
            text="Alice Smith is an engineer who presented the plan.",
            document_id="board_note.txt",
            resolver=resolver,
        )
        await rag.finalize()

        rows = await _rows(
            rag,
            "MATCH (p:Person {employees__employee_id:'E-1'}) "
            "RETURN p.employees__title, p.employees__age",
        )
        assert rows == [["Engineer", 34]], "the export spelled it, so the export keeps it"

    async def test_a_document_still_contributes_what_it_legitimately_knows(
        self, real_falkordb_rag_factory, scripted_llm, resolver, employees_csv
    ):
        """Only the owned column's value is discarded. The entity, its name and
        its description are exactly as extracted."""
        llm = scripted_llm(
            [("Alice Smith", "Person", "Led the remediation plan for the board")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        await rag.ingest(
            text="Alice Smith led the remediation plan.",
            document_id="board_note.txt",
            resolver=resolver,
        )
        await rag.finalize()

        rows = await _rows(
            rag,
            "MATCH (p:Person {employees__employee_id:'E-1'}) RETURN p.description, p.name",
        )
        assert "remediation" in (rows[0][0] or "")
        assert rows[0][1] == "Alice Smith"

    async def test_ownership_is_scoped_to_the_declared_columns(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        """The guard is per property, not per label. ``name`` in particular is
        never owned: it is not declarable as a mapped property at all, so a
        document remains free to name an entity."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        ontology = await rag.get_ontology()
        person = next(e for e in ontology.entities if e.label == "Person")
        owned = {p.name for p in person.properties if p.structured}
        assert owned == {"employees__employee_id", "employees__age", "employees__title"}
        assert "name" not in owned

    async def test_ownership_is_recorded_in_the_persisted_ontology(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.ingest(employees_csv)
        reloaded = await rag.get_ontology()
        person = next(e for e in reloaded.entities if e.label == "Person")
        assert all(p.structured for p in person.properties), (
            "ownership has to survive a reload, or the guard only works in the "
            "process that happened to run the ingest"
        )

    async def test_ownership_of_a_link_column_is_recorded_too(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """A column a Link signs onto the edge is owned the same way. Loaded
        without the flag, the extractor would offer ``employees__since`` to the
        model as something to extract from prose, onto a table's edge."""
        mapping = TableMapping(
            source="employees.csv",
            label="Person",
            key="employee_id",
            name="full_name",
            links=[Link("WORKS_AT", to="Organization", by="org_id", properties={"since": "since"})],
        )
        path = tmp_path / "employees.csv"
        path.write_text(
            "employee_id,full_name,org_id,since\nE-1,Alice Smith,ORG-42,2019\n", encoding="utf-8"
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(mapping))
        await rag.ingest(str(path))
        reloaded = await rag.get_ontology()
        works_at = next(r for r in reloaded.relations if r.label == "WORKS_AT")
        since = next(p for p in works_at.properties if p.name == "employees__since")
        assert since.structured, "a signed link column has to come back owned"


class TestAggregationThroughThePublicApi:
    """The payoff, reached the documented way.

    Declaring that ``age`` is an INTEGER exists so a question can be answered by
    querying rather than by finding a passage that states the answer. That needs
    the text-to-Cypher path, and it needs it holding the ontology the mapping
    declared, which is registered during the first ingest — after the client, and
    its strategies, were built.
    """

    async def test_declared_columns_reach_the_retrieval_strategy(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, enable_cypher=True, ontology=_ontology(EMPLOYEES)
        )
        await rag.ingest(employees_csv)

        strategy_ontology = rag._retrieval_strategy._ontology
        person = next(e for e in strategy_ontology.entities if e.label == "Person")
        assert {p.name for p in person.properties} >= {
            "employees__age",
            "employees__title",
            "employees__employee_id",
        }, (
            "the mapping was registered during an ingest that ran after the "
            "strategy was constructed; a stale copy cannot aggregate over them"
        )

    async def test_the_public_query_reads_the_graph(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv
    ):
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)

        rows = await rag.query(
            "MATCH (p:Person)-[r:RELATES]->(o:Organization) "
            "WHERE r.rel_type = 'WORKS_AT' AND o.name = $company "
            "RETURN avg(p.employees__age) AS mean_age, count(p) AS people",
            {"company": "Acme Corp"},
        )
        assert rows == [[39.5, 2]]

    async def test_query_returns_an_empty_list_when_nothing_matches(
        self, real_falkordb_rag_factory, llm, resolver
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology())
        assert await rag.query("MATCH (p:Person {name:'Nobody'}) RETURN p.name") == []


class TestADocumentRemembersHowItWasWritten:
    """An update may not change its mind about what a document is.

    Measured before this: ``update(path)`` on a document written from a CSV
    re-read it as prose, replaced its record chunks with one text chunk, and took
    every entity with them. Two organizations before the call, none after, and
    nothing raised. The same call arrives from ``apply_changes(modified=[...])``,
    which is how a scheduled sync would have quietly emptied a table.
    """

    async def test_a_table_is_re_synced_as_a_table_not_read_as_prose(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv
    ):
        """``update`` on a table used to be refused, because there was nowhere to
        hand it the mapping and reading a CSV as prose destroys it.

        The mapping is in the ontology now, so the suffix is enough: the re-sync
        goes down the record path and the rows keep their types. The refusal it
        replaces was a limitation, not a guarantee.
        """
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(orgs_csv)

        result = await rag.update(orgs_csv)

        assert result.no_op is True, "unchanged content is a hash comparison, not a rewrite"
        assert await _rows(rag, "MATCH (o:Organization) RETURN count(o)") == [[2]]
        # Still typed, i.e. it did not come back through the text path.
        assert await _rows(
            rag, "MATCH (o:Organization {orgs__org_id:'ORG-42'}) RETURN o.orgs__employee_count"
        ) == [[1200]]

    async def test_apply_changes_re_syncs_a_table_instead_of_failing_on_it(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv
    ):
        """``apply_changes`` could never supply a mapping, so a CSV in its
        ``modified`` list came back as a ValueError and was skipped. Nothing has
        to supply one now, so a mixed batch of documents and tables just works.
        """
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(orgs_csv)

        result = await rag.apply_changes(modified=[orgs_csv])

        assert result.modified[0].error_type is None, result.modified[0].error
        assert await _rows(rag, "MATCH (o:Organization) RETURN count(o)") == [[2]]

    async def test_apply_changes_adds_a_table_alongside_prose(
        self, real_falkordb_rag_factory, scripted_llm, resolver, orgs_csv, tmp_path
    ):
        """A table in ``added`` went to ``ingest(list)``, which refuses a table
        in a batch -- so every entry in the list, prose included, came back as
        that ValueError, and a CI sync that added one CSV ingested nothing.

        Each table is written on its own now, with its entry in the slot the
        input gave it, and the prose still goes through the batch path.
        """
        llm = scripted_llm([("Acme Corp", "Organization", "A company")])
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        note = tmp_path / "note.txt"
        note.write_text("Acme Corp exists.")

        result = await rag.apply_changes(added=[str(note), orgs_csv])

        prose, table = result.added
        assert prose.error is None and table.error is None, (prose.error, table.error)
        assert prose.result.document_info.uid == str(note)
        assert table.result.document_info.uid == "orgs.csv"
        assert table.result.metadata["records"] == 2
        assert table.result.metadata["entities"] == 2
        assert await _rows(rag, "MATCH (o:Organization) RETURN count(o)") == [[2]]
        assert await _rows(
            rag, "MATCH (o:Organization {orgs__org_id:'ORG-42'}) RETURN o.orgs__employee_count"
        ) == [[1200]]

    async def test_a_table_cannot_take_over_a_document_written_from_text(
        self, real_falkordb_rag_factory, scripted_llm, resolver, orgs_csv
    ):
        """The document remembers how it was written, and a re-sync may not
        change that: the chunks and entities behind it were produced a different
        way, so writing records over them would leave the old ones orphaned.

        There is no mapping argument to refuse any more -- the source's suffix is
        what routes it -- so what is refused is the document_id.
        """
        llm = scripted_llm([("Acme Corp", "Organization", "A company")])
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(text="Acme Corp exists.", document_id="note.txt", resolver=resolver)

        with pytest.raises(ValueError, match="written from text"):
            await rag.update(orgs_csv, document_id="note.txt")

    async def test_the_kind_is_persisted_on_the_document(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv
    ):
        """The guard reads this back, so it has to survive a reconnect rather than
        living only in the process that ran the ingest."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(orgs_csv)
        record = await rag._graph_store.get_document_record("orgs.csv")
        assert record is not None and record.kind == "structured"


class TestWritesAreIndexedForScale:
    async def test_every_written_label_gets_an_id_index(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv
    ):
        """Every write is ``MERGE (n:Label {id: ...})``, and a MERGE can only use
        an index on the label in its own pattern. Indexing ``__Entity__.id`` does
        not help, because that label is added by a later SET. Without a per-label
        index, writing n nodes costs O(n^2): 25k rows took 95s, and 14s with.
        """
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)

        rows = await rag.query(
            "CALL db.indexes() YIELD label, properties, types RETURN label, properties, types"
        )
        indexed = {row[0] for row in rows if "id" in (row[1] or []) and "RANGE" in str(row[2])}
        assert {"Person", "Organization", "Chunk", "Document"} <= indexed


class TestIngestOrderMustNotDecideTheGraph:
    """Declaring mappings up front, and why it exists.

    The extractor can only label an entity with a label the ontology already
    has. Read a document before a mapping is declared and "Carbon Farming" is
    filed under a built-in guess like ``Concept``; the table then declares it a
    ``MitigationPractice``, and resolution — which matches on name *and* label so
    "Apple" the company never joins "Apple" the fruit — correctly refuses to
    merge them. Same files, only the order changed: prose first merged 0,
    tables first merged 5. Nothing was raised either way.

    Which is why a mapping is now part of the ontology and is passed at
    construction: the declaration lands before the first document is read, so
    arrival order cannot decide the graph.
    """

    NOTE = (
        "Carbon Farming is the umbrella set of agricultural practices for "
        "sequestration. Alternate Wetting and Drying (AWD) is a rice water "
        "management practice that reduces methane."
    )

    @pytest.fixture
    def practices_csv(self, tmp_path):
        path = tmp_path / "practices.csv"
        path.write_text(
            "practice_id,practice_name,crop_system\n"
            "PR-CF,Carbon Farming,multi-crop\n"
            "PR-AWD,Alternate Wetting and Drying (AWD),rice\n",
            encoding="utf-8",
        )
        return str(path)

    @staticmethod
    def _mapping():
        return TableMapping(
            source="practices.csv",
            label="MitigationPractice",
            key="practice_id",
            name="practice_name",
            properties={"crop_system": "crop_system"},
            standalone=True,
        )

    async def test_declaring_a_mapping_writes_no_data(
        self, real_falkordb_rag_factory, llm, resolver
    ):
        """Declaring is a schema act. The label has to exist before any source is
        read, and nothing about the data may exist yet."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self._mapping())
        )
        ontology = await rag.get_ontology()

        assert await _rows(rag, "MATCH (n) RETURN count(n)") == [[0]]
        assert any(e.label == "MitigationPractice" for e in ontology.entities)

    async def test_declaring_is_idempotent(self, real_falkordb_rag_factory, llm, resolver):
        ontology = _ontology(self._mapping())
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=ontology)
        await rag.get_ontology()
        await rag.set_ontology(ontology)
        reloaded = await rag.get_ontology()
        practice = next(e for e in reloaded.entities if e.label == "MitigationPractice")
        assert {p.name for p in practice.properties} == {
            "practices__practice_id",
            "practices__crop_system",
        }

    async def test_declared_mappings_are_registered_before_the_first_ingest(
        self, real_falkordb_rag_factory, scripted_llm, resolver, practices_csv
    ):
        """The whole point: prose arrives first and still lands on the declared
        label, so the halves join.

        They join with **nothing to merge**. Identity is the name for both halves,
        so the prose mention and the CSV row compute the same id and are one node
        from the first write; finalize() finds no duplicate because there never
        was one. The bridge below -- one entity reachable from both documents --
        is the proof.
        """
        llm = scripted_llm(
            [
                ("Carbon Farming", "MitigationPractice", "Umbrella set of practices"),
            ],
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self._mapping())
        )
        await rag.ingest(text=self.NOTE, document_id="note.txt", resolver=resolver)
        await rag.ingest(practices_csv)
        result = await rag.finalize()

        assert result.entities_deduplicated == 0, "the halves should never have been two nodes"
        bridged = await _rows(
            rag,
            "MATCH (e:__Entity__)-[:MENTIONED_IN]->(:Chunk)<-[:PART_OF]-(d:Document) "
            "WITH e, count(DISTINCT d) AS n WHERE n > 1 RETURN count(e)",
        )
        assert bridged == [[1]]

    async def test_a_guessed_label_is_adopted_into_the_declared_one(
        self, real_falkordb_rag_factory, scripted_llm, resolver, practices_csv
    ):
        """The fix, without the caller doing anything.

        The extractor guessed ``Concept`` from a built-in list; the mapping
        *declares* ``MitigationPractice``. Same thing, described by two sources,
        one of which knows its type. The declared label survives and absorbs the
        other, so a table and a document join regardless of arrival order.
        """
        llm = scripted_llm(
            [("Carbon Farming", "Concept", "An agricultural approach")],
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self._mapping())
        )
        await rag.ingest(text=self.NOTE, document_id="note.txt", resolver=resolver)
        await rag.ingest(practices_csv)
        result = await rag.finalize()

        assert result.entities_deduplicated >= 1
        rows = await _rows(
            rag,
            "MATCH (e:__Entity__) WHERE e.name = 'Carbon Farming' "
            "RETURN count(e), head([l IN labels(e) WHERE l <> '__Entity__'])",
        )
        assert rows == [[1, "MitigationPractice"]], "one node, under the declared label"
        assert result.unmerged_name_collisions == {}

    async def test_the_documents_description_survives_the_adoption(
        self, real_falkordb_rag_factory, scripted_llm, resolver, practices_csv
    ):
        """Adopting must not cost what the document knew."""
        llm = scripted_llm(
            [("Carbon Farming", "Concept", "Umbrella practices for sequestration")],
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self._mapping())
        )
        await rag.ingest(text=self.NOTE, document_id="note.txt", resolver=resolver)
        await rag.ingest(practices_csv)
        await rag.finalize()

        rows = await _rows(
            rag,
            "MATCH (e:MitigationPractice {name:'Carbon Farming'}) "
            "RETURN e.description, e.practices__practice_id",
        )
        assert "sequestration" in (rows[0][0] or "")
        assert rows[0][1] == "PR-CF", "and the table's own key is still there"

    async def test_two_guessed_labels_are_still_kept_apart(
        self, real_falkordb_rag_factory, scripted_llm, resolver
    ):
        """The guard that matters stays. Neither label is declared by a mapping,
        so there is nothing authoritative to prefer, and "Apple" the company must
        not become "Apple" the fruit by the name rule. (The judge is asked here,
        but the scripted model has no answer left for it and the call fails, so
        this checks the rule alone.)"""
        llm = scripted_llm(
            [
                ("Apple", "Organization", "A technology company"),
                ("Apple", "Product", "A fruit"),
            ],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology())
        await rag.ingest(text="Apple builds computers.", document_id="a.txt", resolver=resolver)
        await rag.ingest(text="Apple grows on trees.", document_id="b.txt", resolver=resolver)
        result = await rag.finalize()

        assert await _rows(rag, "MATCH (e:__Entity__) WHERE e.name = 'Apple' RETURN count(e)") == [
            [2]
        ], "no mapping declared either label, so neither wins"
        # Reported under the spelling the user's data actually uses, not the
        # lower-cased grouping key — the point of the report is that they can go
        # find the name.
        assert "Apple" in result.unmerged_name_collisions

    async def test_nothing_is_reported_when_labels_agree(
        self, real_falkordb_rag_factory, llm, resolver, practices_csv
    ):
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self._mapping())
        )
        await rag.ingest(practices_csv)
        result = await rag.finalize()
        assert result.unmerged_name_collisions == {}


class TestAdoptionMovesEverythingItShould:
    """The adoption pass deletes a node, so what was on it must survive.

    Adoption is one of two places a merge crosses labels (the judge is the
    other), and it does so by deleting the guessed node. Anything the
    document contributed has to arrive on the survivor first.
    """

    PRACTICES = TableMapping(
        source="p.csv",
        label="Practice",
        key="pid",
        name="pname",
        properties={"crop": Column("crop")},
        standalone=True,
    )

    @pytest.fixture
    def practices_csv(self, tmp_path):
        path = tmp_path / "p.csv"
        path.write_text("pid,pname,crop\nPR-CF,Carbon Farming,multi\n", encoding="utf-8")
        return str(path)

    async def test_edges_in_both_directions_move_to_the_survivor(
        self, real_falkordb_rag_factory, llm, resolver, practices_csv
    ):
        """Adoption deletes the guessed node, so its edges must move first.

        The edges are written directly here rather than extracted: the scripted
        extraction fixture emits ``"relationships": []``, so a prose-driven test
        would pass while proving nothing.
        """
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PRACTICES)
        )
        await rag.ingest(practices_csv)

        # A guessed twin of the declared node, with an edge each way.
        await rag.query(
            "MERGE (g:Concept {id:'carbon_farming__concept'}) "
            "SET g.name = 'Carbon Farming', g.description = 'from prose' "
            "SET g:__Entity__ "
            "MERGE (o:Location {id:'kenya__location'}) SET o.name = 'Kenya' SET o:__Entity__ "
            "MERGE (g)-[:RELATES {rel_type:'PRACTISED_IN'}]->(o) "
            "MERGE (o)-[:RELATES {rel_type:'HOSTS'}]->(g)"
        )

        await rag.finalize()

        assert await _rows(
            rag, "MATCH (e:__Entity__ {id:'carbon_farming__concept'}) RETURN count(e)"
        ) == [[0]], "the guessed node is gone"
        outgoing = await _rows(
            rag,
            "MATCH (p:Practice {name:'Carbon Farming'})-[r:RELATES]->(o) RETURN r.rel_type, o.name",
        )
        incoming = await _rows(
            rag,
            "MATCH (p:Practice {name:'Carbon Farming'})<-[r:RELATES]-(o) RETURN r.rel_type, o.name",
        )
        assert outgoing == [["PRACTISED_IN", "Kenya"]], "direction must be preserved"
        assert incoming == [["HOSTS", "Kenya"]]

    async def test_the_documents_provenance_moves_too(
        self, real_falkordb_rag_factory, scripted_llm, resolver, practices_csv
    ):
        """If the MENTIONED_IN edges did not move, the surviving node would no
        longer remember the document it came from."""
        llm = scripted_llm([("Carbon Farming", "Concept", "An approach")])
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PRACTICES)
        )
        await rag.ingest(text="Carbon Farming matters.", document_id="note.txt", resolver=resolver)
        await rag.ingest(practices_csv)
        await rag.finalize()

        rows = await _rows(
            rag,
            "MATCH (p:Practice {name:'Carbon Farming'})-[:MENTIONED_IN]->(:Chunk)"
            "<-[:PART_OF]-(d:Document) RETURN DISTINCT d.id ORDER BY d.id",
        )
        sources = [r[0] for r in rows]
        assert "note.txt" in sources, "the document must still be reachable"
        assert len(sources) == 2, "and so must the table"

    async def test_running_finalize_twice_changes_nothing(
        self, real_falkordb_rag_factory, scripted_llm, resolver, practices_csv
    ):
        llm = scripted_llm([("Carbon Farming", "Concept", "An approach")])
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PRACTICES)
        )
        await rag.ingest(text="Carbon Farming matters.", document_id="note.txt", resolver=resolver)
        await rag.ingest(practices_csv)

        first = await rag.finalize()
        snapshot = await _rows(rag, "MATCH (e:__Entity__) RETURN e.id ORDER BY e.id")
        second = await rag.finalize()

        assert first.entities_deduplicated >= 1
        assert second.entities_deduplicated == 0, "nothing left to merge"
        assert await _rows(rag, "MATCH (e:__Entity__) RETURN e.id ORDER BY e.id") == snapshot


class TestAdoptionOnlyCorrectsAGuessTheExtractorCouldNotAvoid:
    """Cross-label adoption exists for one case and must not fire for another.

    The case it exists for: a mapping declares a label the extractor never had
    (``MitigationPractice``), so prose read earlier filed the same thing under a
    built-in guess (``Concept``). Same thing, one source knows the type.

    The case it must not touch: the mapping declares a **built-in** label. The
    extractor always has Organization on its list, so a name it filed under
    Product instead is not a guess — it is the fruit beside the company. Adopting
    it DETACH DELETEd the fruit and wrote its description onto the supplier, on
    the default finalize() path, once mappings made declared_labels non-empty.
    """

    async def test_a_homonym_under_a_built_in_label_is_kept_and_reported(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        suppliers = tmp_path / "suppliers.csv"
        suppliers.write_text("supplier_id,supplier_name,spend_usd\nS-14,Apple,1200000\n")
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=Ontology(
                entities=[Entity(label="Organization"), Entity(label="Product")],
                tables=[
                    TableMapping(
                        source="suppliers.csv",
                        label="Organization",
                        key="supplier_id",
                        name="supplier_name",
                        properties={"spend": Column("spend_usd", "INTEGER")},
                    )
                ],
            ),
        )
        await rag.query(
            "CREATE (:__Entity__:Product {id:'apple__product', name:'Apple', "
            "description:'a fruit grown in orchards'})"
        )
        await rag.ingest(str(suppliers))
        summary = await rag.finalize()

        rows = await _rows(
            rag, "MATCH (e:__Entity__ {name:'Apple'}) RETURN labels(e), e.description ORDER BY e.id"
        )
        assert len(rows) == 2, f"the fruit was merged into the company: {rows}"
        assert any("a fruit" in (desc or "") for _, desc in rows), "the fruit lost its description"
        assert "Apple" in summary.unmerged_name_collisions
        await rag.close()

    async def test_a_guess_under_a_missing_custom_label_is_still_adopted(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        practices = tmp_path / "practices.csv"
        practices.write_text("practice_id,practice\nMP-1,Carbon Farming\n")
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=Ontology(
                entities=[Entity(label="Concept")],
                tables=[
                    TableMapping(
                        source="practices.csv",
                        label="MitigationPractice",
                        key="practice_id",
                        name="practice",
                        standalone=True,
                    )
                ],
            ),
        )
        await rag.query(
            "CREATE (:__Entity__:Concept {id:'carbon_farming__concept', name:'Carbon Farming', "
            "description:'a soil practice'})"
        )
        await rag.ingest(str(practices))
        await rag.finalize()

        rows = await _rows(
            rag, "MATCH (e:__Entity__ {name:'Carbon Farming'}) RETURN labels(e), e.description"
        )
        assert len(rows) == 1, f"the ordering mistake was not corrected: {rows}"
        assert "MitigationPractice" in rows[0][0], "the declared label must survive"
        assert rows[0][1] == "a soil practice", "the prose description must be carried over"
        await rag.close()


class TestOneIdentitySchemeForBothHalves:
    """An entity's id is derived from its name whether it came from a row or a
    sentence, so the two halves land on one node with no merge step. The key is
    an attribute -- ``entity_key`` -- that links and re-sync resolve through.
    """

    async def test_a_prose_mention_and_a_row_are_one_node_before_finalize(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        """No merge, no alias: the same string is the id on both sides."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.query(
            "CREATE (:__Entity__:Person {id:'alice_smith__person', name:'Alice Smith', "
            "description:'led the platform team'})"
        )
        await rag.ingest(employees_csv)
        # deliberately NOT calling finalize()
        rows = await _rows(
            rag,
            "MATCH (p:Person {name:'Alice Smith'}) "
            "RETURN p.id, p.employees__age, p.description, p.entity_key",
        )
        assert rows == [["alice_smith__person", 34, "led the platform team", "E-1"]]
        await rag.close()

    async def test_a_pointer_arriving_after_its_target_attaches_to_it(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv
    ):
        """The owner first, the foreign key later: no placeholder may be raised
        beside the real node. The pointer looks the target up by key."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)
        rows = await _rows(
            rag,
            "MATCH (o:Organization {entity_key:'ORG-42'}) "
            "OPTIONAL MATCH (p:Person)-[x:RELATES]->(o) "
            "RETURN count(DISTINCT o), o.is_stub, count(p)",
        )
        assert rows == [[1, False, 2]], f"a stub was raised beside the real node: {rows}"
        await rag.close()

    async def test_a_renamed_row_keeps_its_node_and_its_prose(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """E-1 is still E-1 next quarter, spelled differently. Identity is the
        name, so the id changes -- but the node written last time carries the
        key, and it is moved to the new id rather than orphaned with the PDF's
        description still on it."""
        path = tmp_path / "employees.csv"
        path.write_text(
            "employee_id,full_name,age,job_title,org_id\nE-1,Alice Smith,34,Engineer,ORG-42\n"
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        await rag.query(
            "CREATE (:__Entity__:Person {id:'alice_smith__person', name:'Alice Smith', "
            "description:'led the platform team'})"
        )
        await rag.ingest(str(path))
        await rag.finalize()
        assert await _rows(rag, "MATCH (p:Person) RETURN p.embedding IS NOT NULL") == [[True]]
        path.write_text(
            "employee_id,full_name,age,job_title,org_id\nE-1,Alice Smith-Jones,35,Engineer,ORG-42\n"
        )
        await rag.ingest(str(path))

        rows = await _rows(
            rag,
            "MATCH (p:Person) "
            "RETURN p.id, p.name, p.employees__age, p.description, p.embedding IS NULL",
        )
        assert rows == [
            ["alice_smith-jones__person", "Alice Smith-Jones", 35, "led the platform team", True]
        ], "the node followed the name; the embedding of the old name did not"
        await rag.close()

    @pytest.mark.parametrize(("hr_key", "crm_key"), [("E1", "e1"), ("ALICE_SMITH", "alice_smith")])
    async def test_a_renamed_row_two_tables_share_keeps_its_node(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path, hr_key, crm_key
    ):
        """HR's ``E1`` and CRM's ``e1`` both name Alice Smith, so they share her
        node, which holds CRM's key once CRM writes last. HR renaming her still
        moves that node: only a node at the key-derived id two keys collapsed
        onto stays put -- even when both keys derive her name's id too."""
        crm = TableMapping(
            source="crm.csv",
            label="Person",
            key="customer_id",
            name="full_name",
            properties={"email": Column("email")},
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES, crm)
        )
        await rag.query(
            "CREATE (:__Entity__:Person {id:'alice_smith__person', name:'Alice Smith', "
            "description:'led the platform team'})"
        )
        hr = tmp_path / "employees.csv"
        hr.write_text(f"employee_id,full_name,age,job_title,org_id\n{hr_key},Alice Smith,34,Eng,\n")
        await rag.ingest(str(hr))
        path = tmp_path / "crm.csv"
        path.write_text(f"customer_id,full_name,email\n{crm_key},Alice Smith,a@x.io\n")
        await rag.ingest(str(path))
        hr.write_text(
            f"employee_id,full_name,age,job_title,org_id\n{hr_key},Alicia Smith,35,Eng,\n"
        )
        await rag.ingest(str(hr))

        rows = await _rows(
            rag, "MATCH (p:Person) RETURN p.id, p.employees__age, p.crm__email, p.description"
        )
        assert rows == [["alicia_smith__person", 35, "a@x.io", "led the platform team"]]
        await rag.close()


class TestTheFinalizeReminderCountsTables:
    """A table's rows are entities, and like a document's they are resolved
    against the rest of the graph — and embedded — only by ``finalize()``. So the
    read-path reminder that it was skipped has to count tables too (#364): a
    session that only ingested CSVs used to query an unfinalized graph in silence.

    Every public way of writing a table is driven here, because each reaches the
    graph down a different path: a first write, a re-sync through ``update()``'s
    cutover, the ``if_missing="ingest"`` fallback, and ``apply_changes``.
    """

    REMINDER = "without a deduplication pass"

    @staticmethod
    def _write(path, rows: list[str]) -> str:
        path.write_text(
            "org_id,org_name,hq_country,employee_count\n" + "".join(rows),
            encoding="utf-8",
        )
        return str(path)

    ACME = "ORG-42,Acme Corp,US,1200\n"
    GLOBEX = "ORG-7,Globex,GB,340\n"

    @staticmethod
    def _stub_search(rag):
        from unittest.mock import AsyncMock

        from graphrag_sdk.core.models import RetrieverResult

        rag._retrieval_strategy.search = AsyncMock(
            return_value=RetrieverResult(items=[], metadata={})
        )

    async def test_a_table_only_session_is_reminded_to_finalize(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv, caplog
    ):
        import logging

        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)
        assert rag._docs_since_dedup == 2

        self._stub_search(rag)
        with caplog.at_level(logging.WARNING):
            await rag.retrieve("who works at Acme?")
        assert f"2 document(s) ingested {self.REMINDER}" in caplog.text

    async def test_finalize_silences_it(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, caplog
    ):
        import logging

        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(orgs_csv)
        await rag.finalize()
        assert rag._docs_since_dedup == 0

        self._stub_search(rag)
        with caplog.at_level(logging.WARNING):
            await rag.retrieve("which organizations are there?")
        assert self.REMINDER not in caplog.text

    async def test_re_ingesting_a_changed_export_rearms_it(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(self._write(source, [self.ACME]))
        await rag.finalize()

        result = await rag.ingest(self._write(source, [self.ACME, self.GLOBEX]))

        assert result.replaced_existing is True and result.no_op is False
        assert rag._docs_since_dedup == 1

    async def test_updating_a_changed_export_rearms_it(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(self._write(source, [self.ACME]))
        await rag.finalize()

        result = await rag.update(self._write(source, [self.ACME, self.GLOBEX]))

        assert result.no_op is False
        assert rag._docs_since_dedup == 1

    async def test_a_forced_update_rearms_it(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(orgs_csv)
        await rag.finalize()

        result = await rag.update(orgs_csv, force=True)

        assert result.no_op is False
        assert rag._docs_since_dedup == 1

    async def test_an_unchanged_export_does_not_rearm_it(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv
    ):
        """Nothing was written, so there is nothing new for finalize() to do."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))
        await rag.ingest(orgs_csv)
        await rag.finalize()

        assert (await rag.ingest(orgs_csv)).no_op is True
        assert (await rag.update(orgs_csv)).no_op is True
        assert rag._docs_since_dedup == 0

    async def test_update_falling_through_to_ingest_counts_once(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))

        result = await rag.update(orgs_csv, if_missing="ingest")

        assert result.replaced_existing is False
        assert rag._docs_since_dedup == 1

    async def test_apply_changes_counts_added_and_modified_tables(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        source = tmp_path / "orgs.csv"
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(ORGS))

        added = await rag.apply_changes(added=[self._write(source, [self.ACME])])
        assert added.added[0].is_success
        assert rag._docs_since_dedup == 1

        await rag.finalize()
        modified = await rag.apply_changes(modified=[self._write(source, [self.ACME, self.GLOBEX])])
        assert modified.modified[0].is_success
        assert rag._docs_since_dedup == 1

    async def test_a_relationship_table_does_not_arm_it(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """A relationship-only table creates no entity — both endpoints must
        already exist — and finalize() deliberately leaves the edges only it
        owns unembedded. There is nothing pending for finalize(), so a reminder
        would be noise."""
        from graphrag_sdk import EndpointMapping, RelationshipMapping

        consumed = RelationshipMapping(
            source="consumed_batch.csv",
            start=EndpointMapping("Unit", "unit__unit_id", "source"),
            end=EndpointMapping("Batch", "batch__batch_id", "target"),
            type="CONSUMED_BATCH",
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=Ontology(
                entities=[Entity(label="Unit"), Entity(label="Batch")],
                tables=[
                    TableMapping(source="unit.csv", label="Unit", key="unit_id", name="unit_id"),
                    TableMapping(
                        source="batch.csv", label="Batch", key="batch_id", name="batch_id"
                    ),
                ],
                relationship_tables=[consumed],
            ),
        )
        for filename, content in (
            ("unit.csv", "unit_id\nU-1\n"),
            ("batch.csv", "batch_id\nB-1\n"),
            ("consumed_batch.csv", "source,target\nU-1,B-1\n"),
        ):
            path = tmp_path / filename
            path.write_text(content, encoding="utf-8")
            if filename == "consumed_batch.csv":
                await rag.finalize()
            result = await rag.ingest(str(path))

        assert result.relationships_written == 1
        assert rag._docs_since_dedup == 0


class TestFirstTableWriteAndAReplacement:
    async def test_replacement_waits_for_a_first_table_write(
        self, real_falkordb_rag_factory, scripted_llm, orgs_csv, monkeypatch
    ):
        # The replacement drops Acme Corp from its document while the table is
        # writing Acme Corp's row; its orphan cleanup must wait for that write.
        from graphrag_sdk.ingestion.structured_pipeline import StructuredIngestionPipeline

        llm = scripted_llm(
            [("Acme Corp", "Organization", "v1")],
            [("Globex", "Organization", "v2")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=None, ontology=_ontology(ORGS))
        await rag.ingest(text="Acme Corp was audited.", document_id="edited")

        running = 0
        writing = asyncio.Event()
        seen_by_updates: list[int] = []
        original_run = StructuredIngestionPipeline.run
        original_update = rag._update

        async def slow_run(self_pipeline, *args, **kwargs):
            nonlocal running
            running += 1
            writing.set()
            try:
                await asyncio.sleep(0.3)
                return await original_run(self_pipeline, *args, **kwargs)
            finally:
                running -= 1

        async def watched_update(*args, **kwargs):
            seen_by_updates.append(running)
            return await original_update(*args, **kwargs)

        monkeypatch.setattr(StructuredIngestionPipeline, "run", slow_run)
        monkeypatch.setattr(rag, "_update", watched_update)

        async def replace():
            await writing.wait()
            await rag.ingest(text="Globex was audited.", document_id="edited")

        await asyncio.gather(rag.ingest(orgs_csv), replace())

        assert seen_by_updates == [0], "the replacement must wait for the table write"
        rows = await _rows(rag, "MATCH (o:Organization {name: 'Acme Corp'}) RETURN count(o)")
        assert rows == [[1]]

    @pytest.mark.parametrize("second_id", [None, "orgs.csv"], ids=["default id", "id spelled out"])
    async def test_concurrent_first_ingests_of_one_table_do_not_mix(
        self, real_falkordb_rag_factory, scripted_llm, tmp_path, monkeypatch, second_id
    ):
        # Two exports of a table not stored yet arrive together. The second must
        # re-sync over the first, not write its rows beside the first one's.
        # Naming the table as the document_id is the same Document.
        from graphrag_sdk.core.write_lock import DocumentLocks
        from graphrag_sdk.ingestion.structured_pipeline import StructuredIngestionPipeline

        exports = {
            "jan": "org_id,name\n1,Acme Corp\n2,Globex\n",
            "feb": "org_id,name\n2,Globex\n3,Initech\n",
        }
        orgs = TableMapping(source="orgs.csv", label="Organization", key="org_id", name="name")
        rag = real_falkordb_rag_factory(llm=scripted_llm(), resolver=None, ontology=_ontology(orgs))
        paths = []
        for month, content in exports.items():
            path = tmp_path / month / "orgs.csv"
            path.parent.mkdir()
            path.write_text(content, encoding="utf-8")
            paths.append(str(path))
        # The first write waits until the other ingest is at the lock or, without
        # one, about to write too. No delay to tune: they meet on any machine.
        arrived, both = set(), asyncio.Event()
        original_run, original_hold = StructuredIngestionPipeline.run, DocumentLocks.hold

        def arrive():
            arrived.add(asyncio.current_task())
            if len(arrived) == 2:
                both.set()

        def hold(self_locks, *args):
            arrive()
            return original_hold(self_locks, *args)

        async def run_once_both_arrived(self_pipeline, *args, **kwargs):
            arrive()
            await asyncio.wait_for(both.wait(), timeout=60)
            return await original_run(self_pipeline, *args, **kwargs)

        monkeypatch.setattr(DocumentLocks, "hold", hold)
        monkeypatch.setattr(StructuredIngestionPipeline, "run", run_once_both_arrived)

        await asyncio.gather(rag.ingest(paths[0]), rag.ingest(paths[1], document_id=second_id))

        rows = await _rows(rag, "MATCH (o:Organization) RETURN o.name ORDER BY o.name")
        assert rows in ([["Acme Corp"], ["Globex"]], [["Globex"], ["Initech"]]), rows
        record = await rag._graph_store.get_document_record("orgs.csv")
        assert record.path == paths[0 if ["Acme Corp"] in rows else 1]

    async def test_first_ingests_of_different_tables_run_side_by_side(
        self, real_falkordb_rag_factory, scripted_llm, tmp_path, monkeypatch
    ):
        from graphrag_sdk.ingestion.structured_pipeline import StructuredIngestionPipeline

        names = ("orgs.csv", "firms.csv")
        tables = [
            TableMapping(source=name, label="Organization", key="org_id", name="name")
            for name in names
        ]
        rag = real_falkordb_rag_factory(
            llm=scripted_llm(), resolver=None, ontology=_ontology(*tables)
        )
        for name in names:
            (tmp_path / name).write_text(f"org_id,name\n1,{name}\n", encoding="utf-8")
        running, both = 0, asyncio.Event()
        original_run = StructuredIngestionPipeline.run

        async def run_beside_the_other(self_pipeline, *args, **kwargs):
            nonlocal running
            running += 1
            if running == 2:
                both.set()
            await asyncio.wait_for(both.wait(), timeout=60)
            return await original_run(self_pipeline, *args, **kwargs)

        monkeypatch.setattr(StructuredIngestionPipeline, "run", run_beside_the_other)

        await asyncio.gather(*(rag.ingest(str(tmp_path / name)) for name in names))

        assert both.is_set()

    async def test_table_ingest_that_waited_for_an_update_resyncs(
        self, real_falkordb_rag_factory, scripted_llm, orgs_csv, monkeypatch
    ):
        # The ingest finds no document and waits while an update writes the
        # table; it must then re-sync rather than write the table a second time.
        from graphrag_sdk.ingestion.structured_pipeline import StructuredIngestionPipeline

        rag = real_falkordb_rag_factory(llm=scripted_llm(), resolver=None, ontology=_ontology(ORGS))
        writing = asyncio.Event()
        runs = 0
        original_run = StructuredIngestionPipeline.run

        async def slow_run(self_pipeline, *args, **kwargs):
            nonlocal runs
            runs += 1
            writing.set()
            await asyncio.sleep(0.3)
            return await original_run(self_pipeline, *args, **kwargs)

        monkeypatch.setattr(StructuredIngestionPipeline, "run", slow_run)

        async def late_ingest():
            await writing.wait()
            return await rag.ingest(orgs_csv)

        await asyncio.gather(rag.update(orgs_csv, if_missing="ingest"), late_ingest())

        assert runs == 1, "the waiting ingest must not write the table again"
        rows = await _rows(rag, "MATCH (o:Organization {name: 'Acme Corp'}) RETURN count(o)")
        assert rows == [[1]]

    async def test_table_ingest_that_waited_for_a_failed_update_recovers_it_first(
        self, real_falkordb_rag_factory, scripted_llm, orgs_csv, tmp_path, monkeypatch
    ):
        # The ingest finds nothing to recover and no document: an update has
        # committed v2 and deleted the live Document, then fails to promote.
        # Written as a first write beside the committed pending, the ingest's
        # rows would be replaced by v2 at the next recovery.
        from graphrag_sdk.core.exceptions import DatabaseError
        from graphrag_sdk.ingestion.structured_pipeline import StructuredIngestionPipeline

        rag = real_falkordb_rag_factory(llm=scripted_llm(), resolver=None, ontology=_ontology(ORGS))
        await rag.ingest(orgs_csv)
        doc_id = rag._table_document_id(ORGS)
        v2_dir = tmp_path / "v2"
        v2_dir.mkdir()
        v2 = v2_dir / "orgs.csv"
        v2.write_text(
            "org_id,org_name,hq_country,employee_count\nORG-42,Acme Corp,FR,1200\n",
            encoding="utf-8",
        )
        checked = asyncio.Event()
        deleted = asyncio.Event()
        store = rag._graph_store
        original_run = StructuredIngestionPipeline.run
        original_recover = rag._recover_before_ingest
        original_cutover = store.rollforward_cutover
        failed: list[str] = []

        async def held_run(self_pipeline, *args, **kwargs):
            if "__pending__" in (kwargs.get("document_id") or ""):
                await checked.wait()
            return await original_run(self_pipeline, *args, **kwargs)

        async def recover_then_wait(*args, **kwargs):
            await original_recover(*args, **kwargs)
            if not checked.is_set():
                checked.set()
                await deleted.wait()

        async def failing_cutover(**kwargs):
            if not failed:
                failed.append(kwargs["pending_id"])
                await store.delete_document_chunks_and_node(kwargs["real_id"])
                deleted.set()
                raise DatabaseError("connection lost")
            return await original_cutover(**kwargs)

        monkeypatch.setattr(StructuredIngestionPipeline, "run", held_run)
        monkeypatch.setattr(rag, "_recover_before_ingest", recover_then_wait)
        monkeypatch.setattr(store, "rollforward_cutover", failing_cutover)

        outcomes = await asyncio.gather(
            rag.update(str(v2), document_id=doc_id), rag.ingest(orgs_csv), return_exceptions=True
        )

        assert isinstance(outcomes[0], DatabaseError) and failed
        assert not isinstance(outcomes[1], BaseException), outcomes[1]
        assert await store.find_pending(doc_id) is None
        rows = await _rows(rag, "MATCH (o:Organization) RETURN o.name ORDER BY o.name")
        assert rows == [["Acme Corp"], ["Globex"]]


class TestDistinctKeysStayDistinctInTheGraph:
    """Issue #420, against a real graph: keys that only differ once normalised
    as a name (case, a space for an underscore) are separate entities."""

    PARTS = TableMapping(
        source="parts.csv",
        label="Part",
        key="part_no",
        properties={"price": Column("price", "INTEGER")},
        standalone=True,
    )
    ORDERS = TableMapping(
        source="orders.csv",
        label="Order",
        key="order_id",
        links=[Link("CONTAINS", to="Part", by="part_no")],
    )
    KEYS = {"ab-1": 10, "AB-1": 20, "x y": 30, "x_y": 40}

    def _parts(self, tmp_path):
        path = tmp_path / "parts.csv"
        rows = "".join(f"{key},{price}\n" for key, price in self.KEYS.items())
        path.write_text("part_no,price\n" + rows, encoding="utf-8")
        return str(path)

    async def test_each_key_is_its_own_node_with_its_own_price(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(self.PARTS))
        parts = self._parts(tmp_path)
        await rag.ingest(parts)
        rows = await _rows(rag, "MATCH (p:Part) RETURN p.entity_key, p.parts__price, p.id")
        assert {key: price for key, price, _ in rows} == self.KEYS
        assert len({node_id for _, _, node_id in rows}) == 4

        # A forced re-sync of the same export lands on the same four nodes.
        await rag.update(parts, force=True)
        again = await _rows(rag, "MATCH (p:Part) RETURN p.entity_key, p.parts__price, p.id")
        assert sorted(again) == sorted(rows)

    async def test_links_reach_the_part_with_the_exact_key(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PARTS, self.ORDERS)
        )
        orders = tmp_path / "orders.csv"
        orders.write_text("order_id,part_no\no1,ab-1\no2,AB-1\no3,x y\n", encoding="utf-8")
        # Orders first: the links are parked on placeholders, which the parts
        # table must then claim one for one.
        await rag.ingest(str(orders))
        await rag.ingest(self._parts(tmp_path))
        rows = await _rows(
            rag,
            "MATCH (o:Order)-[r:RELATES {rel_type:'CONTAINS'}]->(p:Part) "
            "RETURN o.entity_key, p.entity_key, p.parts__price, p.is_stub",
        )
        assert sorted(rows) == [
            ["o1", "ab-1", 10, False],
            ["o2", "AB-1", 20, False],
            ["o3", "x y", 30, False],
        ]
        assert await _rows(rag, "MATCH (p:Part) RETURN count(p)") == [[4]]

    async def _legacy_ab1(self, rag, tmp_path):
        """A graph the pre-#420 writer left: key ``AB-1`` stored under the id
        the canonical key ``ab-1`` now derives."""
        parts = tmp_path / "parts.csv"
        parts.write_text("part_no,price\nAB-1,20\n", encoding="utf-8")
        await rag.ingest(str(parts))
        await _rows(rag, "MATCH (p:Part {entity_key: 'AB-1'}) SET p.id = 'ab-1__part'")
        return parts

    async def test_a_new_foreign_key_does_not_land_on_a_legacy_node_of_another_key(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PARTS, self.ORDERS)
        )
        parts = await self._legacy_ab1(rag, tmp_path)
        orders = tmp_path / "orders.csv"
        orders.write_text("order_id,part_no\no1,ab-1\n", encoding="utf-8")
        await rag.ingest(str(orders))
        contains = (
            "MATCH (o:Order)-[:RELATES {rel_type:'CONTAINS'}]->(p:Part) "
            "RETURN o.entity_key, p.entity_key, p.parts__price"
        )
        assert await _rows(rag, contains) == [["o1", "ab-1", None]]

        # The part ab-1 arriving later claims the link; AB-1 keeps its price.
        parts.write_text("part_no,price\nAB-1,20\nab-1,10\n", encoding="utf-8")
        await rag.update(str(parts))
        assert await _rows(rag, contains) == [["o1", "ab-1", 10]]
        rows = await _rows(rag, "MATCH (p:Part) RETURN p.entity_key, p.parts__price, p.id")
        # AB-1 moves to its exact id, so ab-1 keeps the plain one it derives.
        assert sorted(rows) == [
            ["AB-1", 20, key_entity_id("AB-1", "Part")],
            ["ab-1", 10, "ab-1__part"],
        ]

    async def test_another_tables_row_does_not_land_on_a_legacy_node_of_another_key(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        catalog = TableMapping(
            source="catalog.csv",
            label="Part",
            key="part_no",
            properties={"colour": Column("colour")},
            standalone=True,
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PARTS, catalog)
        )
        parts = await self._legacy_ab1(rag, tmp_path)
        path = tmp_path / "catalog.csv"
        path.write_text("part_no,colour\nab-1,red\n", encoding="utf-8")
        await rag.ingest(str(path))
        query = "MATCH (p:Part) RETURN p.entity_key, p.parts__price, p.catalog__colour"
        assert sorted(await _rows(rag, query), key=str) == [
            ["AB-1", 20, None],
            ["ab-1", None, "red"],
        ]

        # The parts table then lists ab-1 too; its row joins the catalog's
        # rather than taking the plain id the legacy node leaves behind.
        parts.write_text("part_no,price\nAB-1,20\nab-1,10\n", encoding="utf-8")
        await rag.update(str(parts))
        assert sorted(await _rows(rag, query), key=str) == [
            ["AB-1", 20, None],
            ["ab-1", 10, "red"],
        ]

        # And so does a third table, once nothing holds the plain id any more.
        inventory = TableMapping(
            source="inventory.csv",
            label="Part",
            key="part_no",
            properties={"stock": Column("stock", "INTEGER")},
            standalone=True,
        )
        await rag.set_ontology(_ontology(self.PARTS, catalog, inventory))
        path = tmp_path / "inventory.csv"
        path.write_text("part_no,stock\nab-1,3\n", encoding="utf-8")
        await rag.ingest(str(path))
        rows = await _rows(
            rag,
            "MATCH (p:Part {entity_key: 'ab-1'}) "
            "RETURN p.id, p.parts__price, p.catalog__colour, p.inventory__stock",
        )
        assert rows == [[key_entity_id("ab-1", "Part", distinct=True), 10, "red", 3]]

    @pytest.mark.parametrize("first", ["parts", "catalog"])
    async def test_a_node_two_tables_collapsed_splits_on_re_sync(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path, monkeypatch, first
    ):
        """Before #420, ``catalog.csv``'s ``ab-1`` and ``parts.csv``'s ``AB-1``
        wrote one node. Forced re-syncs, in either order, leave two nodes that
        stay put rather than moving the merged one between the two ids."""
        catalog = TableMapping(
            source="catalog.csv",
            label="Part",
            key="part_no",
            properties={"colour": Column("colour")},
            standalone=True,
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PARTS, catalog)
        )
        paths = {"parts": tmp_path / "parts.csv", "catalog": tmp_path / "catalog.csv"}
        paths["parts"].write_text("part_no,price\nAB-1,20\n", encoding="utf-8")
        paths["catalog"].write_text("part_no,colour\nab-1,red\n", encoding="utf-8")
        await rag.ingest(str(paths["catalog"]))
        with monkeypatch.context() as legacy:
            legacy.setattr(
                structured_pipeline,
                "key_entity_id",
                lambda key, label, distinct=False: compute_entity_id(key, label),
            )
            await rag.ingest(str(paths["parts"]))
        query = "MATCH (p:Part) RETURN p.id, p.entity_key, p.parts__price, p.catalog__colour"
        assert await _rows(rag, query) == [["ab-1__part", "AB-1", 20, "red"]]

        second = "catalog" if first == "parts" else "parts"
        expected = [
            ["ab-1__part", "ab-1", None, "red"],
            [key_entity_id("AB-1", "Part"), "AB-1", 20, None],
        ]
        for _ in range(2):
            for table in (first, second):
                await rag.update(str(paths[table]), force=True)
            assert sorted(await _rows(rag, query)) == expected

    async def test_a_key_does_not_land_on_another_keys_named_row(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Key ``e2`` named ``E1`` sits at the id key ``e1`` derives; a key-only
        row ``e1`` from another table, and a link to it, must not join it."""
        people = TableMapping(source="people.csv", label="Person", key="person_id", name="name")
        staff = TableMapping(
            source="staff.csv",
            label="Person",
            key="person_id",
            properties={"desk": Column("desk")},
            links=[Link("REPORTS_TO", to="Person", by="manager_id")],
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(people, staff)
        )
        path = tmp_path / "people.csv"
        path.write_text("person_id,name\ne2,E1\n", encoding="utf-8")
        await rag.ingest(str(path))
        path = tmp_path / "staff.csv"
        path.write_text("person_id,desk,manager_id\ne1,D1,\ne3,D3,e1\n", encoding="utf-8")
        await rag.ingest(str(path))
        rows = await _rows(
            rag, "MATCH (p:Person) RETURN p.entity_key, p.staff__desk ORDER BY p.entity_key"
        )
        assert rows == [["e1", "D1"], ["e2", None], ["e3", "D3"]]
        links = await _rows(
            rag,
            "MATCH (a:Person)-[:RELATES {rel_type:'REPORTS_TO'}]->(b:Person) "
            "RETURN a.entity_key, b.entity_key",
        )
        assert links == [["e3", "e1"]]

    async def test_a_key_under_a_shared_name_joins_its_existing_node(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Two rows naming ``AB-1`` fall back to their keys; nothing takes the
        name's id, so key ``ab-1`` keeps its plain id and joins the catalog's."""
        catalog = TableMapping(
            source="catalog.csv",
            label="Part",
            key="part_no",
            properties={"colour": Column("colour")},
            standalone=True,
        )
        named = TableMapping(
            source="named.csv",
            label="Part",
            key="part_no",
            name="title",
            properties={"size": Column("size")},
            standalone=True,
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(catalog, named)
        )
        path = tmp_path / "catalog.csv"
        path.write_text("part_no,colour\nab-1,red\n", encoding="utf-8")
        await rag.ingest(str(path))
        path = tmp_path / "named.csv"
        path.write_text("part_no,title,size\nab-1,AB-1,S\nk2,AB-1,M\n", encoding="utf-8")
        await rag.ingest(str(path))
        rows = await _rows(
            rag,
            "MATCH (p:Part) RETURN p.id, p.entity_key, p.catalog__colour, p.named__size "
            "ORDER BY p.id",
        )
        assert rows == [["ab-1__part", "ab-1", "red", "S"], ["k2__part", "k2", None, "M"]]

    async def test_a_contested_placeholder_at_an_exact_id_is_not_claimed(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """A link to ``ab-1`` that two tables' rows answer to stays parked on a
        placeholder; a later key-only row ``ab-1`` must not take it."""
        tables = [
            TableMapping(source=f"{name}.csv", label="Part", key="part_no", name="title")
            for name in ("widgets", "gadgets")
        ]
        inventory = TableMapping(
            source="inventory.csv",
            label="Part",
            key="part_no",
            properties={"stock": Column("stock", "INTEGER")},
            standalone=True,
        )
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=_ontology(self.PARTS, self.ORDERS, inventory, *tables),
        )
        parts = await self._legacy_ab1(rag, tmp_path)
        for name, title in (("widgets", "Widget"), ("gadgets", "Gadget")):
            path = tmp_path / f"{name}.csv"
            path.write_text(f"part_no,title\nab-1,{title}\n", encoding="utf-8")
            await rag.ingest(str(path))
        orders = tmp_path / "orders.csv"
        orders.write_text("order_id,part_no\no1,ab-1\n", encoding="utf-8")
        await rag.ingest(str(orders))
        await rag.update(str(parts), force=True)  # AB-1 leaves the plain id
        path = tmp_path / "inventory.csv"
        path.write_text("part_no,stock\nab-1,3\n", encoding="utf-8")
        await rag.ingest(str(path))
        links = await _rows(
            rag,
            "MATCH (o:Order)-[:RELATES {rel_type:'CONTAINS'}]->(p:Part) "
            "RETURN p.is_stub, p.inventory__stock",
        )
        assert links == [[True, None]]
        rows = await _rows(
            rag, "MATCH (p:Part {entity_key: 'ab-1'}) WHERE p.inventory__stock = 3 RETURN p.id"
        )
        assert rows == [["ab-1__part"]]

    async def test_a_legacy_placeholder_of_another_key_is_not_reused(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        catalog = TableMapping(
            source="catalog.csv",
            label="Part",
            key="part_no",
            properties={"colour": Column("colour")},
            standalone=True,
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.ORDERS, catalog)
        )
        orders = tmp_path / "orders.csv"
        orders.write_text("order_id,part_no\no2,AB-1\n", encoding="utf-8")
        await rag.ingest(str(orders))
        await _rows(rag, "MATCH (p:Part {entity_key: 'AB-1'}) SET p.id = 'ab-1__part'")
        path = tmp_path / "catalog.csv"
        path.write_text("part_no,colour\nab-1,red\n", encoding="utf-8")
        await rag.ingest(str(path))
        rows = await _rows(rag, "MATCH (p:Part) RETURN p.entity_key, p.catalog__colour")
        assert sorted(rows, key=str) == [["AB-1", None], ["ab-1", "red"]]
        links = await _rows(
            rag,
            "MATCH (o:Order)-[:RELATES {rel_type:'CONTAINS'}]->(p:Part) "
            "RETURN o.entity_key, p.entity_key",
        )
        assert links == [["o2", "AB-1"]]

    async def test_a_link_resolved_to_a_legacy_node_stays_on_it(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Row ``ab-1`` steps off the id legacy ``AB-1`` holds; its link to
        ``AB-1``, found by exact key on that very id, must not follow it."""
        people = TableMapping(source="people.csv", label="Person", key="person_id", standalone=True)
        staff = TableMapping(
            source="staff.csv",
            label="Person",
            key="person_id",
            links=[Link("REPORTS_TO", to="Person", by="manager_id")],
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(people, staff)
        )
        path = tmp_path / "people.csv"
        path.write_text("person_id\nAB-1\n", encoding="utf-8")
        await rag.ingest(str(path))
        await _rows(rag, "MATCH (p:Person {entity_key: 'AB-1'}) SET p.id = 'ab-1__person'")
        path = tmp_path / "staff.csv"
        path.write_text("person_id,manager_id\nab-1,AB-1\n", encoding="utf-8")
        await rag.ingest(str(path))
        rows = await _rows(
            rag,
            "MATCH (a:Person)-[:RELATES {rel_type:'REPORTS_TO'}]->(b:Person) "
            "RETURN a.entity_key, b.entity_key, b.id",
        )
        assert rows == [["ab-1", "AB-1", "ab-1__person"]]

    async def test_a_name_still_joins_a_legacy_node_of_that_name(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Only a key standing in for a name keeps apart from another key's
        node; a row that names ``AB-1`` is about the entity called that."""
        named = TableMapping(
            source="named.csv",
            label="Part",
            key="part_no",
            name="title",
            properties={"colour": Column("colour")},
            standalone=True,
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PARTS, named)
        )
        await self._legacy_ab1(rag, tmp_path)
        path = tmp_path / "named.csv"
        path.write_text("part_no,title,colour\nab-1,AB-1,red\n", encoding="utf-8")
        await rag.ingest(str(path))
        rows = await _rows(rag, "MATCH (p:Part) RETURN p.id, p.parts__price, p.named__colour")
        assert rows == [["ab-1__part", 20, "red"]]

    EMPLOYEES = TableMapping(
        source="employees.csv",
        label="Person",
        key="employee_id",
        links=[Link("WORKS_AT", to="Organization", by="employer")],
    )

    async def _ingest_employers(self, rag, tmp_path, *employers: str) -> list[list]:
        await _rows(
            rag,
            "CREATE (:__Entity__:Organization "
            "{id: 'acme_corp__organization', name: 'Acme Corp', description: 'a memo'})",
        )
        path = tmp_path / "employees.csv"
        rows = "".join(f"e{n},{employer}\n" for n, employer in enumerate(employers))
        path.write_text("employee_id,employer\n" + rows, encoding="utf-8")
        await rag.ingest(str(path))
        return await _rows(
            rag,
            "MATCH (p:Person)-[:RELATES {rel_type:'WORKS_AT'}]->(o:Organization) "
            "RETURN p.entity_key, o.id, o.description ORDER BY p.entity_key",
        )

    async def test_a_foreign_key_still_joins_an_entity_a_document_named(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """``employer`` holds a name; the organisation a memo mentioned under
        it is what the link points at, as before #420."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.EMPLOYEES)
        )
        rows = await self._ingest_employers(rag, tmp_path, "Acme Corp")
        assert rows == [["e0", "acme_corp__organization", "a memo"]]
        assert await _rows(rag, "MATCH (o:Organization) RETURN count(o)") == [[1]]

        # A re-sync finds it by the key it now carries and stays on it.
        await rag.update(str(tmp_path / "employees.csv"), force=True)
        assert await _rows(
            rag,
            "MATCH (p:Person)-[:RELATES {rel_type:'WORKS_AT'}]->(o:Organization) "
            "RETURN p.entity_key, o.id, o.description",
        ) == [["e0", "acme_corp__organization", "a memo"]]
        assert await _rows(rag, "MATCH (o:Organization) RETURN count(o)") == [[1]]

    async def test_two_foreign_keys_of_one_spelling_leave_the_documents_entity(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """``Acme Corp`` and ``ACME CORP`` are two keys; the memo's node cannot
        be both, so neither link picks it."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.EMPLOYEES)
        )
        rows = await self._ingest_employers(rag, tmp_path, "Acme Corp", "ACME CORP")
        assert rows == [
            ["e0", key_entity_id("Acme Corp", "Organization"), None],
            ["e1", key_entity_id("ACME CORP", "Organization"), None],
        ]
        assert await _rows(rag, "MATCH (o:Organization) RETURN count(o)") == [[3]]

    async def test_another_table_keying_a_legacy_node_exactly_joins_it(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Legacy ``AB-1`` at ``ab-1__part`` is the same key another table now
        writes: that row joins the node, and stays on it once the owning table
        re-syncs and moves it to the exact id."""
        catalog = TableMapping(
            source="catalog.csv",
            label="Part",
            key="part_no",
            properties={"colour": Column("colour")},
            standalone=True,
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PARTS, catalog)
        )
        parts = await self._legacy_ab1(rag, tmp_path)
        path = tmp_path / "catalog.csv"
        path.write_text("part_no,colour\nAB-1,red\n", encoding="utf-8")
        await rag.ingest(str(path))
        query = "MATCH (p:Part) RETURN p.id, p.entity_key, p.parts__price, p.catalog__colour"
        assert await _rows(rag, query) == [["ab-1__part", "AB-1", 20, "red"]]

        exact = [[key_entity_id("AB-1", "Part"), "AB-1", 20, "red"]]
        await rag.update(str(parts), force=True)
        assert await _rows(rag, query) == exact
        await rag.update(str(path), force=True)
        assert await _rows(rag, query) == exact

    async def test_a_key_does_not_take_a_legacy_node_a_third_spelling_holds(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path, monkeypatch
    ):
        """Legacy ``ab-1__part`` holds parts' ``AB-1`` with ``entity_key``
        ``Ab-1`` from the catalog. The node stays put on re-sync, so parts'
        ``ab-1`` must not land on it."""
        catalog = TableMapping(
            source="catalog.csv",
            label="Part",
            key="part_no",
            properties={"colour": Column("colour")},
            standalone=True,
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(self.PARTS, catalog)
        )
        parts = await self._legacy_ab1(rag, tmp_path)
        path = tmp_path / "catalog.csv"
        path.write_text("part_no,colour\nAb-1,red\n", encoding="utf-8")
        with monkeypatch.context() as legacy:
            legacy.setattr(
                structured_pipeline,
                "key_entity_id",
                lambda key, label, distinct=False: compute_entity_id(key, label),
            )
            await rag.ingest(str(path))
        parts.write_text("part_no,price\nAB-1,20\nab-1,10\n", encoding="utf-8")
        await rag.update(str(parts))
        rows = await _rows(
            rag, "MATCH (p:Part) RETURN p.entity_key, p.parts__price, p.catalog__colour"
        )
        assert sorted(rows, key=str) == [
            ["AB-1", 20, None],
            ["Ab-1", None, "red"],
            ["ab-1", 10, None],
        ]

    async def test_a_row_key_a_resolved_reference_names_keeps_its_node(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """The directory holds ``e1`` at ``e1__person`` and ``e2`` as Bob. A
        staff row ``e1`` whose manager is ``e2`` written as ``E1`` lands on the
        directory's ``e1``: the manager link resolves to Bob, not that id."""
        directory = TableMapping(
            source="directory.csv", label="Person", key="person_id", name="name"
        )
        staff = TableMapping(
            source="staff.csv",
            label="Person",
            key="person_id",
            name="name",
            properties={"desk": Column("desk")},
            links=[Link("REPORTS_TO", to="Person", by="manager_id", name="manager_name")],
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(directory, staff)
        )
        path = tmp_path / "directory.csv"
        path.write_text("person_id,name\ne1,\ne2,Bob\n", encoding="utf-8")
        await rag.ingest(str(path))
        path = tmp_path / "staff.csv"
        path.write_text(
            "person_id,name,desk,manager_id,manager_name\ne1,,D1,e2,E1\n", encoding="utf-8"
        )
        await rag.ingest(str(path))
        rows = await _rows(
            rag, "MATCH (p:Person) RETURN p.id, p.entity_key, p.staff__desk ORDER BY p.entity_key"
        )
        assert rows == [["e1__person", "e1", "D1"], ["bob__person", "e2", None]]
        links = await _rows(
            rag,
            "MATCH (a:Person)-[:RELATES {rel_type:'REPORTS_TO'}]->(b:Person) RETURN a.id, b.id",
        )
        assert links == [["e1__person", "bob__person"]]

    async def test_a_row_key_a_same_batch_reference_names_keeps_its_node(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """The catalog holds ``e1`` at ``e1__person``. A staff row ``e1`` whose
        manager ``e2`` is written as ``E1``, with ``e2`` a staff row named Bob,
        lands on the catalog's ``e1``: the manager reference ends on Bob's row,
        so the name ``E1`` takes no id."""
        directory, staff = self._directory_and_staff()
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(directory, staff)
        )
        path = tmp_path / "directory.csv"
        path.write_text("person_id,name\ne1,\n", encoding="utf-8")
        await rag.ingest(str(path))
        path = tmp_path / "staff.csv"
        path.write_text(
            "person_id,name,desk,manager_id,manager_name\ne1,,D1,e2,E1\ne2,Bob,D2,,\n",
            encoding="utf-8",
        )
        await rag.ingest(str(path))
        rows = await _rows(
            rag, "MATCH (p:Person) RETURN p.id, p.entity_key, p.staff__desk ORDER BY p.entity_key"
        )
        assert rows == [["e1__person", "e1", "D1"], ["bob__person", "e2", "D2"]]
        links = await _rows(
            rag,
            "MATCH (a:Person)-[:RELATES {rel_type:'REPORTS_TO'}]->(b:Person) RETURN a.id, b.id",
        )
        assert links == [["e1__person", "bob__person"]]
        mentioned = await _rows(
            rag,
            "MATCH (p:Person)-[:MENTIONED_IN]->(c:Chunk {kind:'record'}) WHERE c.desk IS NOT NULL "
            "RETURN p.id, c.record_key ORDER BY c.record_key, p.id",
        )
        assert mentioned == [["bob__person", "e1"], ["e1__person", "e1"], ["bob__person", "e2"]]

    async def test_a_row_key_only_the_surviving_reference_name_reserves(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """The directory holds ``e1`` at ``e1__person``. Staff name the manager
        ``e2`` both Bob and ``E1``; the reference ends on Bob, so ``E1`` keeps
        no staff row off the directory's ``e1``."""
        directory, staff = self._directory_and_staff()
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(directory, staff)
        )
        path = tmp_path / "directory.csv"
        path.write_text("person_id,name\ne1,\n", encoding="utf-8")
        await rag.ingest(str(path))
        path = tmp_path / "staff.csv"
        path.write_text(
            "person_id,name,desk,manager_id,manager_name\ne1,,D1,e2,Bob\ne3,,D3,e2,E1\n",
            encoding="utf-8",
        )
        await rag.ingest(str(path))
        rows = await _rows(
            rag, "MATCH (p:Person) RETURN p.id, p.entity_key, p.staff__desk ORDER BY p.entity_key"
        )
        assert rows == [
            ["e1__person", "e1", "D1"],
            ["bob__person", "e2", None],
            ["e3__person", "e3", "D3"],
        ]
        links = await _rows(
            rag,
            "MATCH (a:Person)-[:RELATES {rel_type:'REPORTS_TO'}]->(b:Person) "
            "RETURN a.id, b.id ORDER BY a.id",
        )
        assert links == [["e1__person", "bob__person"], ["e3__person", "bob__person"]]

    async def test_a_reference_follows_the_shared_node_it_resolved_to(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Legacy ``ab-1__person`` holds staff's ``AB-1``, and the directory's
        ``e1`` named ``AB-1`` shares it. Staff's re-sync moves the node to
        ``AB-1``'s own id, and ``e3``'s manager ``e1`` follows it there."""
        directory = TableMapping(
            source="directory.csv", label="Person", key="person_id", name="name"
        )
        staff = TableMapping(
            source="staff.csv",
            label="Person",
            key="person_id",
            links=[Link("REPORTS_TO", to="Person", by="manager_id")],
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(directory, staff)
        )
        path = tmp_path / "staff.csv"
        path.write_text("person_id,manager_id\nAB-1,\n", encoding="utf-8")
        await rag.ingest(str(path))
        await _rows(rag, "MATCH (p:Person {entity_key: 'AB-1'}) SET p.id = 'ab-1__person'")
        directory_csv = tmp_path / "directory.csv"
        directory_csv.write_text("person_id,name\ne1,AB-1\n", encoding="utf-8")
        await rag.ingest(str(directory_csv))
        path.write_text("person_id,manager_id\nAB-1,\ne3,e1\n", encoding="utf-8")
        await rag.update(str(path))
        rows = await _rows(
            rag,
            "MATCH (p:Person) RETURN p.id, p.entity_key, p.staff__person_id, p.is_stub "
            "ORDER BY p.id",
        )
        assert rows == [
            [key_entity_id("AB-1", "Person"), "AB-1", "AB-1", False],
            ["e3__person", "e3", "e3", False],
        ]
        links = await _rows(
            rag,
            "MATCH (a:Person)-[:RELATES {rel_type:'REPORTS_TO'}]->(b:Person) RETURN a.id, b.id",
        )
        assert links == [["e3__person", key_entity_id("AB-1", "Person")]]

    async def test_a_link_between_rows_sharing_a_node_survives_its_split(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """As above, but ``ab-1`` reports to ``e1``. Both ends start on the shared
        ``ab-1__person``; the re-sync moves ``e1``'s node to ``AB-1``'s own id,
        and the link must not have been dropped as a self loop before it."""
        directory = TableMapping(
            source="directory.csv", label="Person", key="person_id", name="name"
        )
        staff = TableMapping(
            source="staff.csv",
            label="Person",
            key="person_id",
            links=[Link("REPORTS_TO", to="Person", by="manager_id")],
        )
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(directory, staff)
        )
        path = tmp_path / "staff.csv"
        path.write_text("person_id,manager_id\nAB-1,\n", encoding="utf-8")
        await rag.ingest(str(path))
        await _rows(rag, "MATCH (p:Person {entity_key: 'AB-1'}) SET p.id = 'ab-1__person'")
        directory_csv = tmp_path / "directory.csv"
        directory_csv.write_text("person_id,name\ne1,AB-1\n", encoding="utf-8")
        await rag.ingest(str(directory_csv))
        path.write_text("person_id,manager_id\nAB-1,\nab-1,e1\n", encoding="utf-8")
        await rag.update(str(path))
        links = await _rows(
            rag,
            "MATCH (a:Person)-[:RELATES {rel_type:'REPORTS_TO'}]->(b:Person) "
            "RETURN a.entity_key, b.id",
        )
        assert links == [["ab-1", key_entity_id("AB-1", "Person")]]

    async def test_a_key_only_row_a_reference_reaches_carries_its_claim(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """``e1`` reports to ``e2``, a row of the same key-only table. ``e2``
        carries ``staff__manager_id``, the property the ontology exposes."""
        staff = TableMapping(
            source="staff.csv",
            label="Person",
            key="person_id",
            links=[Link("REPORTS_TO", to="Person", by="manager_id")],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(staff))
        path = tmp_path / "staff.csv"
        path.write_text("person_id,manager_id\ne1,e2\ne2,\n", encoding="utf-8")
        await rag.ingest(str(path))
        rows = await _rows(
            rag,
            "MATCH (p:Person {staff__manager_id: 'e2'}) RETURN p.id, p.is_stub",
        )
        assert rows == [["e2__person", False]]

    async def test_a_row_key_an_ambiguous_name_derives_keeps_its_node(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """The directory holds ``e1`` at ``e1__person`` and ``e3`` as Bob. Staff
        name both ``e3`` (the manager) and ``e2`` ``E1``, so no row takes that
        name's id, and the staff row ``e1`` lands on the directory's ``e1``."""
        directory, staff = self._directory_and_staff()
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(directory, staff)
        )
        path = tmp_path / "directory.csv"
        path.write_text("person_id,name\ne1,\ne3,Bob\n", encoding="utf-8")
        await rag.ingest(str(path))
        path = tmp_path / "staff.csv"
        path.write_text(
            "person_id,name,desk,manager_id,manager_name\ne1,,D1,e3,E1\ne2,E1,D2,,\n",
            encoding="utf-8",
        )
        await rag.ingest(str(path))
        rows = await _rows(
            rag, "MATCH (p:Person) RETURN p.id, p.entity_key, p.staff__desk ORDER BY p.entity_key"
        )
        assert rows == [
            ["e1__person", "e1", "D1"],
            ["e2__person", "e2", "D2"],
            ["bob__person", "e3", None],
        ]

    @staticmethod
    def _directory_and_staff():
        directory = TableMapping(
            source="directory.csv", label="Person", key="person_id", name="name"
        )
        staff = TableMapping(
            source="staff.csv",
            label="Person",
            key="person_id",
            name="name",
            properties={"desk": Column("desk")},
            links=[Link("REPORTS_TO", to="Person", by="manager_id", name="manager_name")],
        )
        return directory, staff


class TestAnEdgeFactFollowsItsRow:
    """A table edge's ``fact`` names its row's entities, and its vector must say
    the same thing as the text after a re-sync rewrites it."""

    HEADER = "employee_id,full_name,age,job_title,org_id\n"

    def _write(self, path, name: str) -> str:
        path.write_text(f"{self.HEADER}E-1,{name},34,Engineer,ORG-42\n", encoding="utf-8")
        return str(path)

    async def _edge(self, rag):
        return await _rows(
            rag,
            "MATCH (:Person)-[r:RELATES {rel_type:'WORKS_AT'}]->() "
            "RETURN r.fact, r.embedding IS NULL",
        )

    async def test_a_renamed_row_drops_the_vector_of_its_old_fact(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """finalize() only embeds an edge with no embedding, so a vector kept
        across a rewritten fact would never be replaced."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        source = tmp_path / "employees.csv"
        await rag.ingest(self._write(source, "Alice Smith"))
        await rag.finalize()
        assert await self._edge(rag) == [["(Alice Smith, WORKS_AT, ORG-42)", False]]

        await rag.update(self._write(source, "Alice Jones"))

        assert await self._edge(rag) == [["(Alice Jones, WORKS_AT, ORG-42)", True]]
        await rag.close()

    async def test_an_unchanged_table_from_before_row_facts_is_rewritten(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path, monkeypatch
    ):
        """A graph written when facts were the mapping aliases holds the hash of
        the same rows; matching it would keep the alias facts forever."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=_ontology(EMPLOYEES))
        source = tmp_path / "employees.csv"
        path = self._write(source, "Alice Smith")

        # Ingested as an SDK that wrote alias facts did: its hash had no fact format.
        def alias_era_digest(mapping, columns):
            digest = hashlib.sha256(mapping.fingerprint.encode("utf-8"))
            digest.update(structured_pipeline._RECORD_HASH_VERSION)
            encoded = b"".join(structured_pipeline._encode_cell(column) for column in columns)
            digest.update(structured_pipeline._frame(b"C", encoded))
            return digest

        with monkeypatch.context() as patch:
            patch.setattr(structured_pipeline, "_new_record_digest", alias_era_digest)
            await rag.ingest(path)
        await rag.finalize()
        await _rows(
            rag,
            "MATCH ()-[r:RELATES {rel_type:'WORKS_AT'}]->() "
            "SET r.fact = '(Person, WORKS_AT, Organization)'",
        )

        result = await rag.update(path)

        assert result.no_op is False
        assert await self._edge(rag) == [["(Alice Smith, WORKS_AT, ORG-42)", True]]
        await rag.close()

    async def test_a_reference_fact_names_the_node_another_table_wrote(
        self, real_falkordb_rag_factory, llm, resolver, orgs_csv, employees_csv
    ):
        """employees.csv carries only ORG-42; orgs.csv already named it."""
        rag = real_falkordb_rag_factory(
            llm=llm, resolver=resolver, ontology=_ontology(ORGS, EMPLOYEES)
        )
        await rag.ingest(orgs_csv)
        await rag.ingest(employees_csv)

        facts = await _rows(
            rag, "MATCH ()-[r:RELATES {rel_type:'WORKS_AT'}]->() RETURN r.fact ORDER BY r.fact"
        )
        assert facts == [
            ["(Alice Smith, WORKS_AT, Acme Corp)"],
            ["(Bob Jones, WORKS_AT, Acme Corp)"],
            ["(Carol White, WORKS_AT, Globex)"],
        ]
        await rag.close()


# ── Renaming or dropping a mapped attribute (issue #434) ──────────


_STAFF = TableMapping(
    source="employees.csv",
    label="Person",
    key="employee_id",
    name="full_name",
    properties={"age": Column("age", "INTEGER")},
    standalone=True,
)


def _write_staff(path, age: int) -> str:
    path.write_text(f"employee_id,full_name,age\nE-1,Alice,{age}\n", encoding="utf-8")
    return str(path)


async def _alice(rag) -> dict:
    result = await rag._conn.query("MATCH (p:Person {name: 'Alice'}) RETURN properties(p)")
    return result.result_set[0][0]


async def _person_attributes(rag) -> set[str]:
    ontology = await rag.get_ontology()
    person = next(e for e in ontology.entities if e.label == "Person")
    return {p.name for p in person.properties}


@pytest.mark.parametrize("new_name", ["years", "employees__years"])
async def test_a_renamed_table_attribute_stays_renamed_on_reopen(
    real_falkordb_rag_factory, llm, tmp_path, new_name
):
    csv = tmp_path / "employees.csv"
    first = real_falkordb_rag_factory(
        llm=llm, resolver=ExactMatchResolution(), ontology=Ontology(tables=[_STAFF])
    )
    await first.ingest(_write_staff(csv, 30))
    await first.rename_attribute("Person", "employees__age", new_name)

    reopened = real_falkordb_rag_factory(
        llm=llm, resolver=ExactMatchResolution(), connection=first._conn.config
    )
    await reopened.ingest(_write_staff(csv, 31))

    alice = await _alice(reopened)
    assert alice[new_name] == 31
    assert "employees__age" not in alice
    attributes = await _person_attributes(reopened)
    assert new_name in attributes
    assert "employees__age" not in attributes


async def test_a_dropped_table_attribute_stays_dropped_on_reopen(
    real_falkordb_rag_factory, llm, tmp_path
):
    csv = tmp_path / "employees.csv"
    first = real_falkordb_rag_factory(
        llm=llm, resolver=ExactMatchResolution(), ontology=Ontology(tables=[_STAFF])
    )
    await first.ingest(_write_staff(csv, 30))
    await first.drop_attribute("Person", "employees__age")

    reopened = real_falkordb_rag_factory(
        llm=llm, resolver=ExactMatchResolution(), connection=first._conn.config
    )
    await reopened.ingest(_write_staff(csv, 31))

    assert "employees__age" not in await _alice(reopened)
    assert "employees__age" not in await _person_attributes(reopened)


@pytest.mark.parametrize("new_name", ["years", "employees__years"])
async def test_a_rename_survives_reopening_with_the_original_declaration(
    real_falkordb_rag_factory, llm, tmp_path, caplog, new_name
):
    csv = tmp_path / "employees.csv"
    first = real_falkordb_rag_factory(
        llm=llm, resolver=ExactMatchResolution(), ontology=Ontology(tables=[_STAFF])
    )
    await first.ingest(_write_staff(csv, 30))
    await first.rename_attribute("Person", "employees__age", new_name)

    reopened = real_falkordb_rag_factory(
        llm=llm,
        resolver=ExactMatchResolution(),
        ontology=Ontology(tables=[_STAFF]),
        connection=first._conn.config,
    )
    attributes = await _person_attributes(reopened)

    assert (await _alice(reopened))[new_name] == 30
    assert "no longer declares" not in caplog.text
    assert new_name in attributes
    assert "employees__age" not in attributes

    await reopened.ingest(_write_staff(csv, 31))

    alice = await _alice(reopened)
    assert alice[new_name] == 31
    assert "employees__age" not in alice


async def test_drop_table_leaves_a_renamed_property_on_other_nodes(
    real_falkordb_rag_factory, llm, tmp_path
):
    rag = real_falkordb_rag_factory(
        llm=llm, resolver=ExactMatchResolution(), ontology=Ontology(tables=[_STAFF])
    )
    await rag.ingest(_write_staff(tmp_path / "employees.csv", 30))
    await rag.rename_attribute("Person", "employees__age", "age")
    await rag._conn.query("CREATE (:Person:__Entity__ {id: 'bob', name: 'Bob', age: 50})")

    await rag.drop_table("employees.csv")

    result = await rag._conn.query("MATCH (p:Person) RETURN p.name, p.age")
    ages = dict(result.result_set)
    assert ages["Bob"] == 50
    assert ages.get("Alice") is None
    assert "age" in await _person_attributes(rag)


async def test_removing_a_renamed_column_from_the_declaration_leaves_other_nodes(
    real_falkordb_rag_factory, llm, tmp_path
):
    first = real_falkordb_rag_factory(
        llm=llm, resolver=ExactMatchResolution(), ontology=Ontology(tables=[_STAFF])
    )
    await first.ingest(_write_staff(tmp_path / "employees.csv", 30))
    await first.rename_attribute("Person", "employees__age", "age")
    await first._conn.query("CREATE (:Person:__Entity__ {id: 'bob', name: 'Bob', age: 50})")

    reopened = real_falkordb_rag_factory(
        llm=llm,
        resolver=ExactMatchResolution(),
        ontology=Ontology(tables=[replace(_STAFF, properties={}, stored_as={})]),
        connection=first._conn.config,
    )
    await reopened.get_ontology()

    result = await reopened._conn.query("MATCH (p:Person) RETURN p.name, p.age")
    ages = dict(result.result_set)
    assert ages == {"Alice": None, "Bob": 50}
