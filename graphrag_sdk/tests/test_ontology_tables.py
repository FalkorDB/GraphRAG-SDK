"""``Ontology.tables`` — the mapping is part of the schema, so it must survive.

A field added to ``Ontology`` is dropped by anything that rebuilds the model by
listing its fields. That already happened in this codebase once: ``GraphData``
rebuilt field-by-field lost ``mentions``, and every extracted entity lost its
provenance with it. These tests walk a mapping through every path that returns an
``Ontology`` so the same class of bug cannot come back quietly.

The store tests require ``RUN_INTEGRATION=1``.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from graphrag_sdk import Attribute, Column, Entity, GraphRAG, Link, Ontology
from graphrag_sdk.core.connection import ConnectionConfig
from graphrag_sdk.core.tables import MappingError, TableMapping, safe_property_name, signature_for
from graphrag_sdk.discovery.pipeline import _ensure_sdk_managed_attributes
from graphrag_sdk.ingestion.mapping import record_mapping_for

HR = TableMapping(
    source="hr.csv",
    label="Person",
    key="employee_id",
    name="full_name",
    properties={"age": Column("age", "INTEGER"), "title": Column("job_title")},
    links=[Link("WORKS_AT", to="Organization", by="org_id", name="org_name")],
)


def _ontology() -> Ontology:
    return Ontology(
        entities=[Entity(label="Person"), Entity(label="Organization")],
        tables=[HR],
    )


class TestTheMappingSurvivesEveryRebuild:
    def test_merge(self):
        assert _ontology().merge(Ontology()).tables == [HR]

    def test_merge_from_the_other_side(self):
        assert Ontology().merge(_ontology()).tables == [HR]

    def test_merge_does_not_duplicate_one_source(self):
        merged = _ontology().merge(_ontology())
        assert [mapping.source for mapping in merged.tables] == ["hr.csv"]

    def test_sdk_managed_attributes(self):
        """Takes an ontology and returns a modified one — the dangerous shape."""
        assert _ensure_sdk_managed_attributes(_ontology()).tables == [HR]

    def test_json_round_trip(self):
        back = Ontology.model_validate_json(_ontology().model_dump_json())
        assert len(back.tables) == 1
        # the declaration form, not the normalised one: record_mapping_for()
        # flattens `links` away into nodes and edges, so a mapping held in the
        # normalised form could never round-trip them.
        assert [link.type for link in back.tables[0].links] == ["WORKS_AT"]
        assert back.tables[0].typed_properties["age"].type == "INTEGER"

    def test_model_copy(self):
        assert _ontology().model_copy().tables == [HR]


class TestEveryFieldIsPersisted:
    """A field added to ``TableMapping`` and not to the store round-trips as its
    default, silently. That is how ``derived`` shipped broken for one commit: the
    field existed, ``finalize()`` read it, and the store never wrote it.
    """

    def test_the_store_writes_and_reads_every_declared_field(self):
        import dataclasses

        from graphrag_sdk.storage import ontology_store

        with open(ontology_store.__file__) as source:
            text = source.read()
        # Their own nodes, or (stored_as) a property of one, not t.<field>.
        skip = {"properties", "links", "stored_as"}
        missing = [
            field.name
            for field in dataclasses.fields(TableMapping)
            if field.name not in skip and f"t.{field.name}" not in text
        ]
        assert not missing, (
            f"TableMapping field(s) {missing} are never written to or read from the "
            f"ontology graph, so they will round-trip as their default"
        )


class TestSignatureCollisionsAreRefused:
    """Every property a source writes is ``<signature>__<property>``.

    Two sources reducing to one signature share a property namespace and would
    overwrite each other. ``signature_for`` is not injective, so the collision is
    caught where every mapping is visible at once.
    """

    def test_two_names_reducing_alike(self):
        with pytest.raises(ValueError, match="one property signature"):
            Ontology(
                entities=[Entity(label="Person")],
                tables=[
                    TableMapping(source="hr.csv", label="Person", key="k"),
                    TableMapping(source="HR.CSV", label="Person", key="k"),
                ],
            )

    def test_one_source_declared_twice(self):
        with pytest.raises(ValueError, match="declared twice"):
            Ontology(
                entities=[Entity(label="Person")],
                tables=[
                    TableMapping(source="hr.csv", label="Person", key="a"),
                    TableMapping(source="hr.csv", label="Person", key="b"),
                ],
            )

    def test_distinct_signatures_are_fine(self):
        ontology = Ontology(
            entities=[Entity(label="Person")],
            tables=[
                TableMapping(source="hr.csv", label="Person", key="k"),
                TableMapping(source="finance.csv", label="Person", key="k"),
            ],
        )
        assert [mapping.signature for mapping in ontology.tables] == ["hr", "finance"]

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            ("hr.csv", "hr"),
            ("/data/2026-08/hr.csv", "hr"),
            ("./hr.csv", "hr"),
            ("hr-final(1).csv", "hr_final_1"),
            ("2024_hr.csv", "s_2024_hr"),
            # '__' is the separator between signature and property in a stored
            # name; a signature holding one would make hr__old__grade read as
            # hr's column, and dropping hr would take hr__old's columns too.
            ("hr__old.csv", "hr_old"),
            ("hr - old.csv", "hr_old"),
        ],
    )
    def test_the_signature_ignores_the_directory_and_one_extension(self, source, expected):
        assert signature_for(source) == expected

    def test_a_property_holding_the_separator_is_refused(self):
        with pytest.raises(MappingError, match="double underscore"):
            TableMapping(
                source="hr.csv", label="Person", key="k", properties={"dept__salary": "salary"}
            )

    def test_a_link_property_holding_the_separator_is_refused(self):
        with pytest.raises(MappingError, match="double underscore"):
            TableMapping(
                source="hr.csv",
                label="Person",
                key="k",
                links=[Link("WORKS_AT", to="Org", by="org", properties={"since__year": "y"})],
            )

    @pytest.mark.parametrize(
        ("column", "expected"),
        [("employee__id", "col_employee_id"), ("Dept  Code", "col_dept_code"), ("grade", "grade")],
    )
    def test_a_column_header_never_yields_the_separator(self, column, expected):
        assert safe_property_name(column) == expected


class TestANewLabelMustConnect:
    def test_a_label_a_sibling_link_points_at_is_connected(self):
        """The table owning ``Organization`` is reached through every
        ``WORKS_AT`` that keys it; that is how a placeholder gets filled."""
        ontology = Ontology(
            tables=[
                TableMapping(
                    source="hr.csv",
                    label="Person",
                    key="employee_id",
                    name="full_name",
                    links=[Link("WORKS_AT", to="Organization", by="org_id")],
                ),
                TableMapping(source="orgs.csv", label="Organization", name="org_name"),
            ]
        )
        assert {m.label for m in ontology.tables} == {"Person", "Organization"}

    def test_a_label_nothing_reaches_is_refused(self):
        with pytest.raises(ValueError, match="does not say how it connects"):
            Ontology(tables=[TableMapping(source="orgs.csv", label="Organization", name="n")])


class TestStandalone:
    def test_standalone_with_links_is_refused(self):
        from graphrag_sdk.ingestion.mapping import MappingError

        with pytest.raises(MappingError, match="standalone"):
            TableMapping(
                source="x.csv",
                label="Thing",
                key="k",
                standalone=True,
                links=[Link("R", to="Other", by="b")],
            )


class TestTheStoreRoundTrip:
    """Requires RUN_INTEGRATION=1."""

    @pytest.fixture
    async def store(self, real_falkordb_rag_factory, llm):
        from graphrag_sdk import ExactMatchResolution

        rag = real_falkordb_rag_factory(
            llm=llm, resolver=ExactMatchResolution(resolve_property="name")
        )
        yield rag._ontology_store
        await rag.close()

    async def test_a_mapping_round_trips_through_the_graph(self, store):
        await store.register(_ontology())
        back = await store.load()

        assert [mapping.source for mapping in back.tables] == ["hr.csv"]
        stored = back.tables[0]
        assert stored.label == "Person"
        assert stored.key == "employee_id"
        assert stored.name == "full_name"
        assert stored.typed_properties["age"].type == "INTEGER"
        assert stored.typed_properties["title"].name == "job_title"
        assert [(link.type, link.to, link.by, link.name) for link in stored.links] == [
            ("WORKS_AT", "Organization", "org_id", "org_name")
        ]

    async def test_a_links_declared_columns_survive_the_round_trip(self, store):
        """The store wrote a link's type/to/by/name and nothing else.

        So ``Link(properties=...)`` came back empty on the next session: every
        new row silently stopped carrying the edge column, while the reloaded
        ontology still advertised it to text-to-Cypher.
        """
        mapping = TableMapping(
            source="hr.csv",
            label="Person",
            key="employee_id",
            name="full_name",
            links=[
                Link(
                    "WORKS_AT",
                    to="Organization",
                    by="org_id",
                    properties={"since": Column("start_date", "DATE")},
                )
            ],
        )
        await store.register(
            Ontology(
                entities=[Entity(label="Person"), Entity(label="Organization")], tables=[mapping]
            )
        )
        back = (await store.load()).tables[0]

        assert back.links[0].typed_properties["since"].name == "start_date"
        assert back.links[0].typed_properties["since"].type == "DATE"
        # The declaration is what round-trips, so the drift check must agree too.
        assert back.fingerprint_of_declaration == mapping.fingerprint_of_declaration

    async def test_a_link_column_dropped_from_a_redeclaration_does_not_linger(self, store):
        with_col = TableMapping(
            source="hr.csv",
            label="Person",
            key="employee_id",
            links=[
                Link(
                    "WORKS_AT",
                    to="Organization",
                    by="org_id",
                    properties={"since": Column("start_date", "DATE")},
                )
            ],
        )
        without = TableMapping(
            source="hr.csv",
            label="Person",
            key="employee_id",
            links=[Link("WORKS_AT", to="Organization", by="org_id")],
        )
        onto = lambda m: Ontology(  # noqa: E731
            entities=[Entity(label="Person"), Entity(label="Organization")], tables=[m]
        )
        await store.register(onto(with_col))
        await store.register(onto(without))
        assert (await store.load()).tables[0].links[0].properties == {}

    async def test_a_signature_already_claimed_by_a_stored_source_is_refused(self, store):
        """Two monthly exports, both named hr.csv, registered in separate calls.

        The pydantic validator only sees one Ontology at a time, so these never
        met and the second was written. Every later ``load()`` then built an
        Ontology holding both and raised — a graph no new GraphRAG could open.
        Refused before the first write instead, so the graph stays readable.
        """
        from graphrag_sdk.storage.ontology_store import OntologyContradictionError

        def monthly(month):
            return TableMapping(
                source=f"/exports/2026-{month}/hr.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                properties={"age": Column("age", "INTEGER")},
            )

        await store.register(Ontology(entities=[Entity(label="Person")], tables=[monthly("01")]))
        with pytest.raises(OntologyContradictionError, match="2026-02"):
            await store.register(
                Ontology(entities=[Entity(label="Person")], tables=[monthly("02")])
            )

        # The graph must still open — that is the part that made this worse than
        # the overwrite it was guarding against.
        assert [m.source for m in (await store.load()).tables] == ["/exports/2026-01/hr.csv"]

    async def test_a_tables_only_ontology_is_not_treated_as_empty(self, store):
        """register() used to return early when entities and relations were
        empty, discarding every mapping it had just been handed."""
        result = await store.register(Ontology(tables=[HR]))
        assert [mapping.source for mapping in result.tables] == ["hr.csv"]

    async def test_re_declaring_replaces_the_children(self, store):
        """A mapping is authoritative about its own shape.

        A re-declaration that drops a column must drop it from the store too, or
        the stored mapping and the user's code drift and the diff that reports a
        change can never come out clean.
        """
        await store.register(_ontology())
        await store.register(
            Ontology(
                entities=[Entity(label="Person")],
                tables=[
                    TableMapping(
                        source="hr.csv",
                        label="Person",
                        key="employee_id",
                        name="full_name",
                        properties={"age": Column("age", "INTEGER")},
                    )
                ],
            )
        )
        stored = next(m for m in (await store.load()).tables if m.source == "hr.csv")
        assert sorted(stored.typed_properties) == ["age"]
        assert stored.links == []

    async def test_other_mappings_are_untouched_by_a_re_declaration(self, store):
        finance = TableMapping(
            source="finance.csv",
            label="Person",
            key="employee_id",
            properties={"grade": Column("grade")},
        )
        await store.register(
            Ontology(
                entities=[Entity(label="Person"), Entity(label="Organization")],
                tables=[HR, finance],
            )
        )
        await store.register(Ontology(tables=[HR]))
        sources = sorted(m.source for m in (await store.load()).tables)
        assert sources == ["finance.csv", "hr.csv"]

    async def test_two_links_by_one_column_to_two_labels_both_survive(self, store):
        """``to`` is part of a link's identity in the store.

        Merged on type and column alone, the second link's ``SET l.to`` overwrote
        the first's, and the reload held one link where two were declared —
        reported as ``mapping_changed`` on every finalize, forever.
        """
        mapping = TableMapping(
            source="deals.csv",
            label="Deal",
            key="deal_id",
            links=[
                Link("INVOLVES", to="Organization", by="party_id"),
                Link("INVOLVES", to="Person", by="party_id"),
            ],
        )
        await store.register(
            Ontology(
                entities=[Entity(label="Organization"), Entity(label="Person")], tables=[mapping]
            )
        )
        (back,) = (await store.load()).tables
        assert sorted((link.to, link.by) for link in back.links) == [
            ("Organization", "party_id"),
            ("Person", "party_id"),
        ]
        assert back.fingerprint_of_declaration == mapping.fingerprint_of_declaration

    async def test_a_duplicated_mapping_node_is_read_once_and_collapsed_on_register(
        self, store, caplog
    ):
        """Two first-touchers racing MERGE left two ``:TableMapping`` nodes.

        Every later load then read each child twice, built a mapping with a
        duplicated link, and raised — from ``get_ontology``, ``ingest``,
        ``finalize`` and ``drop_table`` alike, in every process, until
        ``delete_all()``. The load now reads such a graph once per source and the
        next registration removes the extra node.
        """
        import logging

        await store.register(_ontology())
        # What the race leaves behind: a second node for the source with the
        # same children hung off it.
        await store._query(
            "MATCH (t:TableMapping {source: 'hr.csv'})-[:MAPS_LINK]->(l) "
            "CREATE (t2:TableMapping {source: 'hr.csv', label: t.label, key: t.key, "
            "name: t.name, standalone: false, derived: false}) "
            "CREATE (t2)-[:MAPS_LINK]->(l2:MappedLink {type: l.type, to: l.to, by: l.by})"
        )
        count = await store._query("MATCH (t:TableMapping) RETURN count(t)")
        assert count.result_set[0][0] == 2

        with caplog.at_level(logging.WARNING):
            loaded = await store.load()
        assert [m.source for m in loaded.tables] == ["hr.csv"]
        assert loaded.tables[0].fingerprint_of_declaration == HR.fingerprint_of_declaration
        assert any("more than one mapping for 'hr.csv'" in m for m in caplog.messages)

        await store.register(Ontology(tables=[HR]))
        count = await store._query("MATCH (t:TableMapping) RETURN count(t)")
        assert count.result_set[0][0] == 1
        orphans = await store._query(
            "MATCH (c:MappedLink) WHERE NOT (:TableMapping)-[:MAPS_LINK]->(c) RETURN count(c)"
        )
        assert orphans.result_set[0][0] == 0

    async def test_a_link_to_a_label_two_tables_key_differently_is_refused(self, store):
        """See ``_check_one_key_per_label``: two id spaces in one ``entity_key`` slot.

        The two tables are fine on their own — that shape is the multi-source
        case this feature exists for — and the refusal names whichever
        declaration completes it: the link, or the second key.
        """
        from graphrag_sdk.storage.ontology_store import OntologyContradictionError

        person = Entity(label="Person")
        crm = TableMapping(source="crm.csv", label="Person", key="contact_id", name="name")
        await store.register(_ontology())
        await store.register(Ontology(entities=[person], tables=[crm]))

        tickets = TableMapping(
            source="tickets.csv",
            label="Ticket",
            key="ticket_id",
            links=[Link("ASSIGNED_TO", to="Person", by="assignee_id")],
        )
        with pytest.raises(
            OntologyContradictionError,
            match="'Person' is keyed by 'contact_id' \\(crm.csv\\) and 'employee_id' \\(hr.csv\\), "
            "and 'tickets.csv' links to it by 'assignee_id'",
        ):
            await store.register(Ontology(entities=[Entity(label="Ticket")], tables=[tickets]))

        # The other order: the link is in place, then a second key arrives.
        await store.register(Ontology(tables=[HR]))  # replacing crm.csv's claim on Person
        await store.drop_table_mapping("crm.csv")
        await store.register(Ontology(entities=[Entity(label="Ticket")], tables=[tickets]))
        with pytest.raises(OntologyContradictionError, match="'tickets.csv' links to it"):
            await store.register(Ontology(entities=[person], tables=[crm]))

        # Same key column: one id space, the supported shape.
        finance = TableMapping(source="finance.csv", label="Person", key="employee_id")
        await store.register(Ontology(entities=[person], tables=[finance]))
        sources = sorted(m.source for m in (await store.load()).tables)
        assert sources == ["finance.csv", "hr.csv", "tickets.csv"]

    async def test_renaming_a_label_renames_it_in_the_stored_mappings(self, store):
        """Rows and link targets both follow the label.

        Left behind, the stored ontology read ``entities=[Human]`` and
        ``tables=[hr.csv -> Person]`` — a shape the validator refuses on every
        later load, so one rename locked the graph until ``delete_all()``.
        """
        await store.register(_ontology())
        await store.rename_entity_label("Person", "Human")
        await store.rename_entity_label("Organization", "Company")
        (back,) = (await store.load()).tables
        assert back.label == "Human"
        assert [link.to for link in back.links] == ["Company"]


class TestATableQueryFailureCannotTakeTheOntologyDown:
    """The table queries have their own try/except for a stated reason.

    The five entity/relation queries share one handler that returns a bare
    ``Ontology()`` and logs at DEBUG, so a table query placed up there would
    silently discard every entity and relation. The separate handler logs at
    WARNING and keeps them — but only if every row list it hands on is bound.
    ``MAPS_LINK_COLUMN`` was assigned on the success path only, so a failure raised
    ``UnboundLocalError`` out of ``load()`` and took down exactly what the second
    handler exists to protect.

    Requires RUN_INTEGRATION=1.
    """

    @pytest.fixture
    async def store(self, real_falkordb_rag_factory, llm):
        from graphrag_sdk import ExactMatchResolution

        rag = real_falkordb_rag_factory(
            llm=llm, resolver=ExactMatchResolution(resolve_property="name")
        )
        yield rag._ontology_store
        await rag.close()

    async def test_the_entities_survive_and_the_failure_is_reported(self, store, caplog):
        import logging

        await store.register(_ontology())
        real_query = store._query

        async def failing(cypher, *args, **kwargs):
            if "MappedLinkColumn" in cypher:
                raise RuntimeError("simulated table-query failure")
            return await real_query(cypher, *args, **kwargs)

        store._query = failing  # type: ignore[method-assign]
        try:
            with caplog.at_level(logging.WARNING):
                loaded = await store.load()
        finally:
            store._query = real_query  # type: ignore[method-assign]

        assert [e.label for e in loaded.entities], "entities were discarded by a table failure"
        assert loaded.tables == [], "a failed table load must yield no tables, not raise"
        assert any("Table mappings could not be loaded" in m for m in caplog.messages)


class TestTheKeyDefaultsToTheName:
    """Most tables have one column that is both identifier and display name.

    Requiring ``key=`` as well was pure friction for them. Left out, the key is
    the name column, and the node id is then exactly what prose extraction would
    compute for that name — so a row and a document mention share an id outright
    and nothing has to be merged.

    Requires RUN_INTEGRATION=1 for the graph test.
    """

    def test_key_falls_back_to_name(self):
        m = TableMapping(source="orgs.csv", label="Organization", name="org_name")
        assert m.key == "org_name"
        assert m.key_column == "org_name"

    def test_neither_is_refused_with_the_fix_named(self):
        from graphrag_sdk.ingestion.mapping import MappingError

        with pytest.raises(MappingError, match="name= column .* or an explicit key="):
            TableMapping(source="orgs.csv", label="Organization")

    def test_an_explicit_key_still_wins(self):
        m = TableMapping(source="hr.csv", label="Person", key="employee_id", name="full_name")
        assert m.key == "employee_id"

    async def test_a_row_lands_on_the_id_prose_would_compute(
        self, real_falkordb_rag_factory, llm, tmp_path
    ):
        """No alias, no merge step needed: the ids are identical from the start."""
        from graphrag_sdk import ExactMatchResolution
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import (
            compute_entity_id,
        )

        path = tmp_path / "orgs.csv"
        path.write_text("org_name,country\nNorthwind Energy,Norway\n", encoding="utf-8")
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=ExactMatchResolution(resolve_property="name"),
            ontology=Ontology(
                entities=[Entity(label="Organization")],
                tables=[
                    TableMapping(
                        source="orgs.csv",
                        label="Organization",
                        name="org_name",
                        properties={"country": Column("country")},
                    )
                ],
            ),
        )
        await rag.ingest(str(path))
        rows = await rag.query("MATCH (o:Organization) RETURN o.id, o.name, o.orgs__country")
        assert rows == [
            [compute_entity_id("Northwind Energy", "Organization"), "Northwind Energy", "Norway"]
        ]
        await rag.close()


class TestRenameAndDropReachTheMapping:
    """``rename_attribute`` / ``drop_attribute`` rewrite the stored mapping, or a
    later instance registers it again and brings the old attribute back.
    """

    @pytest.fixture
    def rag(self, mock_connection, llm, embedder):
        mock_connection.config = ConnectionConfig(graph_name="unit-test")
        rag = GraphRAG(connection=mock_connection, llm=llm, embedder=embedder)
        rag._global_ontology = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[
                        Attribute(name="hr__employee_id", type="STRING"),
                        Attribute(name="hr__age", type="INTEGER"),
                    ],
                )
            ],
            tables=[
                TableMapping(
                    source="hr.csv",
                    label="Person",
                    key="employee_id",
                    name="full_name",
                    properties={"age": Column("age", "INTEGER")},
                    standalone=True,
                )
            ],
        )
        rag._ontology_initialized = True
        rag._graph_store.rename_node_property = AsyncMock(return_value=1)
        rag._graph_store.drop_entity_attribute = AsyncMock(return_value=1)
        rag._ontology_store.rename_property_label = AsyncMock()
        rag._ontology_store.drop_entity_property = AsyncMock()
        rag._ontology_store.replace_table_mapping = AsyncMock()
        rag._ontology_store.load = AsyncMock(return_value=rag._global_ontology)
        return rag

    async def test_rename_stores_the_new_name_on_the_column(self, rag):
        await rag.rename_attribute("Person", "hr__age", "years")

        (stored,) = rag._ontology_store.replace_table_mapping.await_args.args
        assert stored.signed_name("age") == "years"
        written = record_mapping_for(stored).nodes[0]
        assert written.signed("age") == "years"

    async def test_drop_removes_the_column_from_the_mapping(self, rag):
        await rag.drop_attribute("Person", "hr__age")

        (stored,) = rag._ontology_store.replace_table_mapping.await_args.args
        assert stored.properties == {}

    @pytest.mark.parametrize("call", ["drop_attribute", "rename_attribute"])
    async def test_the_key_column_is_refused(self, rag, call):
        extra = ("badge",) if call == "rename_attribute" else ()
        with pytest.raises(ValueError, match=r"'hr\.csv' stores its row key"):
            await getattr(rag, call)("Person", "hr__employee_id", *extra)

        rag._graph_store.rename_node_property.assert_not_awaited()
        rag._graph_store.drop_entity_attribute.assert_not_awaited()

    @pytest.mark.parametrize("new_name", ["entity_key", "age in years"])
    async def test_a_name_a_table_cannot_write_is_refused(self, rag, new_name):
        with pytest.raises(ValueError, match="cannot be written by a table"):
            await rag.rename_attribute("Person", "hr__age", new_name)

        rag._graph_store.rename_node_property.assert_not_awaited()


class TestStoredAsTargets:
    """``stored_as`` writes an exact name, so it must not land on another one."""

    @pytest.mark.parametrize(
        "stored_as",
        [
            {"age": "same", "title": "same"},
            {"age": "employees__title"},
            {"age": "employees__employee_id"},
            {"age": "hr__age"},
            {"age": "descriptions"},
        ],
        ids=["duplicate", "another-property", "key", "other-table", "reserved"],
    )
    def test_a_target_that_would_overwrite_is_refused(self, stored_as):
        with pytest.raises(ValueError, match="stores"):
            TableMapping(
                source="employees.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                properties={"age": "age", "title": "job_title"},
                stored_as=stored_as,
            )
