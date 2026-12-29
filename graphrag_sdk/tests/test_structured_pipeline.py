"""Writing a structured source into the graph.

The whole point of this path is that it is deterministic: the same table always
produces the same graph, because identity comes from a declared key and every
type is declared rather than inferred. These tests pin that down, and pin the
shape that lets a row and a sentence end up on the same node.
"""

from __future__ import annotations

import copy
import sys
from collections import OrderedDict, namedtuple
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import pytest

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import DocumentInfo, GraphRelationship
from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import compute_entity_id
from graphrag_sdk.ingestion.loaders.record_loader import CsvRecordLoader, RecordBatch
from graphrag_sdk.ingestion.mapping import (
    Column,
    Link,
    MappingError,
    TableMapping,
    record_mapping_for,
)
from graphrag_sdk.ingestion.structured_pipeline import (
    StructuredIngestionPipeline,
    _fact_name,
    _set_edge_facts,
    key_entity_id,
    record_cells,
    record_chunk_uid,
    records_content_hash,
    render_record,
)


class RecordingGraphStore:
    """Captures what the pipeline would write, without a database."""

    def __init__(self) -> None:
        self.nodes: list[Any] = []
        self.references: list[tuple[str, str, str]] = []
        self.relationships: list[Any] = []
        self.queries: list[tuple[str, dict]] = []

    async def upsert_nodes(self, nodes):
        self.nodes.extend(nodes)
        return len(nodes)

    async def upsert_reference_nodes(self, references):
        self.references.extend(references)
        return len(references)

    async def upsert_nodes_with_mentions(self, nodes, mentions):
        await self.upsert_nodes(nodes)
        return mentions

    async def upsert_reference_nodes_with_mentions(self, references, mentions):
        await self.upsert_reference_nodes(references)
        return mentions

    async def upsert_relationships(self, relationships):
        self.relationships.extend(relationships)
        return len(relationships)

    async def query_raw(self, cypher, params=None):
        self.queries.append((cypher, params or {}))
        return AsyncMock(result_set=[])

    # Identity reconciliation reads the graph; with nothing stored there is
    # nothing to resolve or rename, which is what a fresh write sees.
    async def resolve_by_entity_key(self, label, keys):
        return {}

    async def reconcile_keyed_identity(self, label, signed_key, rows):
        return {}

    async def keys_held_at(self, label, ids, signed_key=None):
        return {}

    def __getattr__(self, name):
        # The lexical writer touches more of the store than this test needs.
        return AsyncMock(return_value=0)

    def entity_nodes(self):
        """Only the mapped entities. The lexical writer puts the Document and
        one Chunk per record through the same upsert."""
        return [n for n in self.nodes if n.label not in ("Document", "Chunk")]

    def node(self, node_id):
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise AssertionError(f"{node_id} was never written; wrote {[n.id for n in self.nodes]}")

    def rel_types(self):
        return sorted(r.properties.get("rel_type", r.type) for r in self.relationships)


EMPLOYEES_TABLE = TableMapping(
    source="employees.csv",
    label="Person",
    key="employee_id",
    name="full_name",
    properties={"age": Column("age", "INTEGER"), "title": Column("job_title")},
    links=[Link("WORKS_AT", to="Organization", by="org_id")],
)
# The write path wants the declaration flattened into nodes and edges, and that
# translation is where the source's signature is stamped on: every property this
# table writes lands as ``employees__<property>``.
EMPLOYEES = record_mapping_for(EMPLOYEES_TABLE)


@pytest.fixture
def employees_csv(tmp_path):
    path = tmp_path / "employees.csv"
    path.write_text(
        "employee_id,full_name,age,job_title,org_id\n"
        "E-1,Alice Smith,34,Engineer,ORG-42\n"
        "E-2,Bob Jones,45,CFO,ORG-42\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def pipeline():
    store = RecordingGraphStore()
    return StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store), store


class TestHelpers:
    def test_chunk_uid_is_deterministic(self):
        assert record_chunk_uid("employees.csv", "E-1") == record_chunk_uid("employees.csv", "E-1")

    def test_chunk_uid_is_scoped_to_the_document(self):
        """Two sources may legitimately share a key. Scoping keeps their records
        apart, and keying on the effective uid is what stops a pending update
        from merging onto the live document's chunks."""
        assert record_chunk_uid("a.csv", "E-1") != record_chunk_uid("b.csv", "E-1")

    def test_render_record_reads_as_language(self):
        """text is what chunk embedding and full-text search read, and embedders
        are trained on language, not key-value soup."""
        text = render_record({"full_name": "Alice Smith", "job_title": "Engineer"})
        assert text == "full name Alice Smith, job title Engineer."

    def test_render_record_omits_empty_cells(self):
        assert render_record({"a": "1", "b": "", "c": None}) == "a 1."

    def test_record_cells_keeps_the_row_verbatim(self):
        assert record_cells({"age": "34", "b": ""}) == {"age": "34"}

    def test_record_cells_renames_a_column_that_would_shadow_the_chunk(self):
        """A column called "text" would overwrite the chunk's own text."""
        cells = record_cells({"text": "hello", "age": "34"})
        assert cells == {"col_text": "hello", "age": "34"}

    def test_record_cells_keeps_two_headers_that_sanitise_alike(self):
        """``HQ Country`` and ``HQ-Country`` both store as ``col_hq_country``.

        The typed properties on the entity were already kept apart; the chunk's
        raw cells were not, and the second header overwrote the first on every
        row -- ``US`` gone, ``UK`` kept, nothing said. Names are allocated over
        every header, so a blank cell does not shift the next header's name.
        """
        cells = record_cells({"id": "1", "HQ Country": "US", "HQ-Country": "UK"})
        assert cells == {"col_id": "1", "col_hq_country": "US", "col_hq_country_2": "UK"}
        blank_first = record_cells({"id": "2", "HQ Country": "", "HQ-Country": "NO"})
        assert blank_first == {"col_id": "2", "col_hq_country_2": "NO"}


class TestStructuredIngest:
    async def test_each_record_becomes_one_chunk(self, pipeline, employees_csv, ctx: Context):
        pipe, _ = pipeline
        result = await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        assert (result.records, result.chunks) == (2, 2)

    async def test_declared_columns_become_typed_properties(
        self, pipeline, employees_csv, ctx: Context
    ):
        """The reason to declare a mapping at all: age is a number that can be
        averaged, not the string "34"."""
        pipe, store = pipeline
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        alice = store.node(compute_entity_id("Alice Smith", "Person"))
        assert alice.properties["employees__age"] == 34
        assert isinstance(alice.properties["employees__age"], int)
        assert alice.properties["employees__title"] == "Engineer"
        assert alice.properties["name"] == "Alice Smith"
        assert alice.properties["employees__employee_id"] == "E-1"

    async def test_an_empty_cell_takes_the_column_off_the_row(
        self, pipeline, tmp_path, ctx: Context
    ):
        """A blank cell is carried as ``None`` — which the store's write skips — and
        then removed by column, so a value from the previous export cannot stay."""
        path = tmp_path / "employees.csv"
        path.write_text(
            "employee_id,full_name,age,job_title,org_id\n"
            "E-1,Alice Smith,34,,ORG-42\n"
            "E-2,Bob Jones,,CFO,ORG-42\n",
            encoding="utf-8",
        )
        pipe, store = pipeline
        removed = AsyncMock(return_value=1)
        store.drop_node_property = removed
        await pipe.run(str(path), EMPLOYEES, ctx)

        alice = store.node(compute_entity_id("Alice Smith", "Person"))
        assert alice.properties["employees__title"] is None
        assert alice.properties["employees__age"] == 34
        calls = {(c.args[0], c.args[1], tuple(c.kwargs["ids"])) for c in removed.call_args_list}
        assert calls == {
            ("Person", "employees__title", (compute_entity_id("Alice Smith", "Person"),)),
            ("Person", "employees__age", (compute_entity_id("Bob Jones", "Person"),)),
        }

    async def test_an_empty_list_cell_takes_the_column_off_the_row(self, ctx: Context):
        """``_clean_properties`` omits empty lists, so ``_retract_blank_cells``
        must drop them too; otherwise updating a LIST column to ``[]`` leaves
        the previous value on the node."""
        mapping = record_mapping_for(
            TableMapping(
                source="items",
                label="Item",
                key="item_id",
                name="item_name",
                properties={"tags": Column("tags", "LIST")},
            )
        )
        rows = [
            {"item_id": "I-1", "item_name": "Alpha", "tags": []},
            {"item_id": "I-2", "item_name": "Beta", "tags": ["red"]},
        ]

        class ListLoader(CsvRecordLoader):
            async def load_records(self, source, ctx):
                return RecordBatch(
                    open_records=lambda: iter(rows),
                    columns=list(rows[0]),
                    document_info=DocumentInfo(uid="items", path=source),
                )

        store = RecordingGraphStore()
        removed = AsyncMock(return_value=1)
        store.drop_node_property = removed
        pipe = StructuredIngestionPipeline(loader=ListLoader(), graph_store=store)
        await pipe.run("items", mapping, ctx)

        calls = {(c.args[0], c.args[1], tuple(c.kwargs["ids"])) for c in removed.call_args_list}
        assert calls == {
            ("Item", "items__tags", (compute_entity_id("Alpha", "Item"),)),
        }

    async def test_identity_comes_from_the_name(self, pipeline, employees_csv, ctx: Context):
        """One identity scheme for both halves. A row's id is derived from its
        name exactly as a prose mention's is, so "Alice Smith" in a PDF and
        ``E-1, Alice Smith`` in a CSV are the same node with no merge step.
        The key is carried beside it as ``entity_key``, for links and re-sync.
        """
        pipe, store = pipeline
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        assert {n.id for n in store.entity_nodes()} == {
            compute_entity_id("Alice Smith", "Person"),
            compute_entity_id("Bob Jones", "Person"),
        }
        alice = store.node(compute_entity_id("Alice Smith", "Person"))
        assert alice.properties["entity_key"] == "E-1"

    async def test_a_named_node_needs_no_alias_to_meet_its_prose_mention(
        self, pipeline, employees_csv, ctx: Context
    ):
        """There used to be an ``alias_ids`` bridge: the node was keyed E-1, prose
        about "Alice Smith" resolved to a different id, so the row published the
        id an extractor would compute. With one identity scheme the two ids are
        the same string, and the bridge has nothing to bridge.
        """
        pipe, store = pipeline
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        alice = store.node(compute_entity_id("Alice Smith", "Person"))
        assert alice.id == compute_entity_id("Alice Smith", "Person")
        assert "alias_ids" not in alice.properties

    async def test_a_foreign_key_is_written_as_a_reference_not_an_entity(
        self, pipeline, employees_csv, ctx: Context
    ):
        """The org column says the organization exists, not what it looks like.
        Writing it as a full entity would let a key overwrite a real name."""
        pipe, store = pipeline
        result = await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        assert result.references == 2
        assert {r.id for r in store.references} == {key_entity_id("ORG-42", "Organization")}
        # Keyed, so a later source and a generated query can both join on it.
        assert store.references[0].properties["employees__org_id"] == "ORG-42"
        assert all(n.label != "Organization" for n in store.entity_nodes())

    async def test_a_reference_with_a_name_column_labels_the_stub(self, tmp_path, ctx: Context):
        """A denormalised name makes the stub "Acme Corp" instead of "ORG-42"."""
        path = tmp_path / "e.csv"
        path.write_text("employee_id,full_name,org_id,org_name\nE-1,Alice,ORG-42,Acme Corp\n")
        mapping = record_mapping_for(
            TableMapping(
                source="e.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("WORKS_AT", to="Organization", by="org_id", name="org_name")],
            )
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(path), mapping, ctx)
        assert store.references[0].name == "Acme Corp"

    async def test_declared_edges_carry_their_semantic_type(
        self, pipeline, employees_csv, ctx: Context
    ):
        """Every data edge is RELATES; the meaning lives in rel_type."""
        pipe, store = pipeline
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        works_at = [r for r in store.relationships if r.properties.get("rel_type") == "WORKS_AT"]
        assert len(works_at) == 2
        assert all(r.type == "RELATES" for r in works_at)

    async def test_each_row_edge_has_its_own_fact(self, tmp_path, ctx: Context):
        """finalize() embeds ``fact``; alias-built text gave every edge of a link
        one vector, so a question about one row could not rank its edge first."""
        path = tmp_path / "e.csv"
        path.write_text(
            "employee_id,full_name,org_id,org_name\n"
            "E-1,Alice Smith,ORG-42,Acme Corp\n"
            "E-2,Bob Jones,ORG-42,Acme Corp\n"
            "E-3,Carol White,ORG-7,Globex\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="e.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("WORKS_AT", to="Organization", by="org_id", name="org_name")],
            )
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(path), mapping, ctx)
        facts = [
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "WORKS_AT"
        ]
        assert sorted(facts) == [
            "(Alice Smith, WORKS_AT, Acme Corp)",
            "(Bob Jones, WORKS_AT, Acme Corp)",
            "(Carol White, WORKS_AT, Globex)",
        ]

    async def test_same_named_entities_get_distinct_facts(self, tmp_path, ctx: Context):
        """Two rows sharing a name keep distinct ids; their facts must differ too."""
        path = tmp_path / "e.csv"
        path.write_text(
            "employee_id,full_name,org_id,org_name\n"
            "E-1,John Smith,ORG-42,Acme Corp\n"
            "E-2,John Smith,ORG-42,Acme Corp\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="e.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("WORKS_AT", to="Organization", by="org_id", name="org_name")],
            )
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(path), mapping, ctx)
        facts = sorted(
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "WORKS_AT"
        )
        assert facts == [
            "(John Smith (E-1), WORKS_AT, Acme Corp)",
            "(John Smith (E-2), WORKS_AT, Acme Corp)",
        ]

    async def test_a_fact_falls_back_to_the_key_when_a_name_is_missing(
        self, pipeline, employees_csv, ctx: Context
    ):
        """The org has no name column, so its key stands in rather than the alias."""
        pipe, store = pipeline
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        facts = sorted(
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "WORKS_AT"
        )
        assert facts == [
            "(Alice Smith, WORKS_AT, ORG-42)",
            "(Bob Jones, WORKS_AT, ORG-42)",
        ]

    async def test_endpoints_sharing_a_name_are_told_apart_by_label(self, tmp_path, ctx: Context):
        """``(Paris, WORKS_AT, Paris)`` reads as a self loop; the labels say it is not."""
        path = tmp_path / "e.csv"
        path.write_text(
            "employee_id,full_name,org_id,org_name\nE-1,Paris,ORG-1,Paris\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="e.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("WORKS_AT", to="Organization", by="org_id", name="org_name")],
            )
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(path), mapping, ctx)
        facts = [
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "WORKS_AT"
        ]
        assert facts == ["(Paris (Person), WORKS_AT, Paris (Organization))"]

    async def test_a_name_shared_across_a_rows_edges_is_told_apart_by_label(
        self, tmp_path, ctx: Context
    ):
        """Two edges to an Organization and a Location both called Paris are
        distinct edges; one fact for both would give them one vector."""
        path = tmp_path / "e.csv"
        path.write_text(
            "employee_id,full_name,org_id,org_name,loc_id,loc_name\n"
            "E-1,Alice,ORG-1,Paris,LOC-1,Paris\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="e.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[
                    Link("ASSOCIATED_WITH", to="Organization", by="org_id", name="org_name"),
                    Link("ASSOCIATED_WITH", to="Location", by="loc_id", name="loc_name"),
                ],
            )
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(path), mapping, ctx)
        facts = sorted(
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "ASSOCIATED_WITH"
        )
        assert facts == [
            "(Alice, ASSOCIATED_WITH, Paris (Location))",
            "(Alice, ASSOCIATED_WITH, Paris (Organization))",
        ]

    async def test_a_name_shared_across_rows_is_told_apart_by_label(self, tmp_path, ctx: Context):
        """The Organization and the Location called Paris arrive on two rows of
        one entity; the batch, not the row, decides that the name is shared."""
        path = tmp_path / "e.csv"
        path.write_text(
            "employee_id,full_name,org_id,org_name,loc_id,loc_name\n"
            "E-1,Alice,ORG-1,Paris,,\n"
            "E-1,Alice,,,LOC-1,Paris\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="e.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[
                    Link("ASSOCIATED_WITH", to="Organization", by="org_id", name="org_name"),
                    Link("ASSOCIATED_WITH", to="Location", by="loc_id", name="loc_name"),
                ],
            )
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(path), mapping, ctx)
        facts = sorted(
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "ASSOCIATED_WITH"
        )
        assert facts == [
            "(Alice, ASSOCIATED_WITH, Paris (Location))",
            "(Alice, ASSOCIATED_WITH, Paris (Organization))",
        ]

    async def test_a_name_that_reads_as_a_qualified_one_is_qualified_too(
        self, tmp_path, ctx: Context
    ):
        """E-1's ambiguous name is written ``John Smith (E-1)``; E-9 is literally
        called that, and its edge must not share E-1's fact."""
        path = tmp_path / "e.csv"
        path.write_text(
            "employee_id,full_name,org_id,org_name\n"
            "E-1,John Smith,ORG-42,Acme Corp\n"
            "E-2,John Smith,ORG-42,Acme Corp\n"
            "E-9,John Smith (E-1),ORG-42,Acme Corp\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="e.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("WORKS_AT", to="Organization", by="org_id", name="org_name")],
            )
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(path), mapping, ctx)
        facts = sorted(
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "WORKS_AT"
        )
        assert facts == [
            "(John Smith (E-1) (E-9), WORKS_AT, Acme Corp)",
            "(John Smith (E-1), WORKS_AT, Acme Corp)",
            "(John Smith (E-2), WORKS_AT, Acme Corp)",
        ]

    @pytest.mark.parametrize(
        "ends",
        [
            # Organization "Paris (Location)" reads as the Location called Paris.
            [
                ("Paris", "Organization", "ORG-1"),
                ("Paris", "Location", "LOC-1"),
                ("Paris (Location)", "Organization", "ORG-2"),
            ],
            # A Location literally called what the Organization Paris becomes.
            [
                ("Paris", "Organization", "ORG-1"),
                ("Paris", "Location", "LOC-1"),
                ("Paris (Organization)", "Location", "LOC-2"),
            ],
            # E-9's key-qualified name is E-5's literal one.
            [
                ("John Smith", "Person", "E-1"),
                ("John Smith", "Person", "E-2"),
                ("John Smith (E-1)", "Person", "E-9"),
                ("John Smith (E-1) (E-9)", "Person", "E-5"),
            ],
        ],
    )
    def test_no_two_endpoints_read_the_same_once_qualified(self, ends):
        """Qualifying one name can land it on another; the final texts decide."""
        shared = [(name, label) for name, label, _ in ends]
        names = {}
        for name, label, key in ends:
            # An ambiguous name keeps its entities under their keys, as a row does.
            unique = shared.count((name, label)) == 1
            node_id = compute_entity_id(name if unique else key, label)
            names[node_id] = (_fact_name(node_id, label, name, key), label, key)
        edges = [
            GraphRelationship(
                start_node_id="alice",
                end_node_id=node_id,
                type="RELATES",
                properties={"rel_type": "ASSOCIATED_WITH"},
            )
            for node_id in names
        ]
        _set_edge_facts(edges, {**names, "alice": ("Alice", "Person", "E-0")})
        facts = [edge.properties["fact"] for edge in edges]
        assert len(set(facts)) == len(facts), facts

    def test_only_endpoints_still_clashing_fall_back_to_their_ids(self):
        """A chain that outlasts qualifying swaps only its own texts for ids;
        an endpoint whose name never clashed keeps it."""
        names = {
            "a": ("X", "Person", ""),
            "b": ("X", "Person", ""),
            "c": ("X (a)", "Person", ""),
            "d": ("X (a) (a)", "Person", ""),
            "e": ("X (a) (a) (a)", "Person", ""),
            # Reads as the id "a" falls back to.
            "z": ("a", "Person", ""),
            "alice": ("Alice", "Person", ""),
        }
        edges = [
            GraphRelationship(
                start_node_id="alice",
                end_node_id=node_id,
                type="RELATES",
                properties={"rel_type": "KNOWS"},
            )
            for node_id in names
            if node_id != "alice"
        ]
        _set_edge_facts(edges, names)
        facts = [edge.properties["fact"] for edge in edges]
        assert len(set(facts)) == len(facts), facts
        assert all(fact.startswith("(Alice, KNOWS, ") for fact in facts), facts
        assert "(Alice, KNOWS, a)" in facts and "(Alice, KNOWS, z)" in facts

    async def test_a_reference_fact_names_a_graph_node_kept_under_its_key(
        self, employees_csv, ctx: Context
    ):
        """Acme is ambiguous where it was written, so its node stayed under the
        id ORG-42 gives -- the id this reference derives too. Same id, but the
        node is still named."""
        org = compute_entity_id("ORG-42", "Organization")

        class GraphWithKeyedAcme(RecordingGraphStore):
            async def resolve_by_entity_key(self, label, keys):
                return {"ORG-42": [org]} if label == "Organization" else {}

            async def entity_names(self, label, ids):
                return {org: ("Acme", "ORG-42")} if org in ids else {}

        store = GraphWithKeyedAcme()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        facts = sorted(
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "WORKS_AT"
        )
        assert facts == [
            "(Alice Smith, WORKS_AT, Acme (ORG-42))",
            "(Bob Jones, WORKS_AT, Acme (ORG-42))",
        ]

    async def test_a_reference_fallback_is_what_its_row_called_the_node(
        self, tmp_path, ctx: Context
    ):
        """ORG-1 and ORG-2 sit unnamed under their keys. A row calls ORG-2 Acme,
        another calls ORG-1 "ORG-2" -- the id that name derives is ORG-2's node,
        whose fallback the first reference has just set. ORG-1 must still fall
        back to what its own row said."""
        org = {key: compute_entity_id(key, "Organization") for key in ("ORG-1", "ORG-2")}

        class GraphWithUnnamedOrgs(RecordingGraphStore):
            async def resolve_by_entity_key(self, label, keys):
                if label != "Organization":
                    return {}
                return {key: [org[key]] for key in keys if key in org}

            async def entity_names(self, label, ids):
                return {}

        path = tmp_path / "staff.csv"
        path.write_text(
            "employee_id,full_name,org_id,org_name\n"
            "E-1,Alice Smith,ORG-2,Acme\nE-2,Bob Jones,ORG-1,ORG-2\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="staff.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("WORKS_AT", to="Organization", by="org_id", name="org_name")],
            )
        )
        store = GraphWithUnnamedOrgs()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(path), mapping, ctx)
        facts = sorted(
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "WORKS_AT"
        )
        assert facts == [
            "(Alice Smith, WORKS_AT, Acme)",
            "(Bob Jones, WORKS_AT, ORG-2)",
        ]

    async def test_a_self_reference_fact_names_the_row_it_resolves_to(
        self, pipeline, tmp_path, ctx: Context
    ):
        """``manager_id`` carries only a key, but the row it points at is named."""
        path = tmp_path / "staff.csv"
        path.write_text(
            "employee_id,full_name,manager_id\nE-1,Alice Smith,\nE-2,Bob Jones,E-1\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="staff.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("REPORTS_TO", to="Person", by="manager_id")],
            )
        )
        pipe, store = pipeline
        await pipe.run(str(path), mapping, ctx)
        facts = [
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "REPORTS_TO"
        ]
        assert facts == ["(Bob Jones, REPORTS_TO, Alice Smith)"]

    async def test_a_reference_fact_names_the_node_already_in_the_graph(
        self, employees_csv, ctx: Context
    ):
        """ORG-42 was written by an earlier table as Acme Corp; the edge lands
        there, so its fact names it rather than the bare key."""
        acme = compute_entity_id("Acme Corp", "Organization")

        class GraphWithAcme(RecordingGraphStore):
            async def resolve_by_entity_key(self, label, keys):
                return {"ORG-42": [acme]} if label == "Organization" else {}

            async def entity_names(self, label, ids):
                return {acme: ("Acme Corp", "ORG-42")} if acme in ids else {}

        store = GraphWithAcme()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        facts = sorted(
            r.properties["fact"]
            for r in store.relationships
            if r.properties.get("rel_type") == "WORKS_AT"
        )
        assert facts == [
            "(Alice Smith, WORKS_AT, Acme Corp)",
            "(Bob Jones, WORKS_AT, Acme Corp)",
        ]

    async def test_every_entity_is_linked_to_its_record(
        self, pipeline, employees_csv, ctx: Context
    ):
        """MENTIONED_IN is what makes a row traceable back to its source."""
        pipe, store = pipeline
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        mentions = [r for r in store.relationships if r.type == "MENTIONED_IN"]
        # Two records, each with a person and an organization.
        assert len(mentions) == 4

    async def test_records_are_not_chained_as_a_sequence(
        self, pipeline, employees_csv, ctx: Context
    ):
        """Rows have no reading order. NEXT_CHUNK means "the next sequential
        chunk" to text-to-Cypher, so chaining rows asserts a sequence that does
        not exist."""
        pipe, store = pipeline
        await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        assert not [r for r in store.relationships if r.type == "NEXT_CHUNK"]

    async def test_the_same_source_twice_produces_the_same_ids(self, employees_csv, ctx: Context):
        """Deterministic, so re-ingesting updates in place instead of doubling."""
        ids = []
        for _ in range(2):
            store = RecordingGraphStore()
            pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
            await pipe.run(str(employees_csv), EMPLOYEES, ctx)
            ids.append(sorted(n.id for n in store.entity_nodes()))
        assert ids[0] == ids[1]

    async def test_a_row_missing_its_key_is_skipped_not_guessed(self, tmp_path, ctx: Context):
        """Without a key a record has no stable identity, so it could never be
        updated or deleted. Inventing one would be worse than skipping."""
        path = tmp_path / "gap.csv"
        path.write_text(
            "employee_id,full_name,age,job_title,org_id\n,Nameless,20,X,ORG-1\n"
            "E-9,Real Person,30,Y,ORG-1\n"
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        result = await pipe.run(str(path), EMPLOYEES, ctx)
        assert result.records == 1
        assert [n.properties["name"] for n in store.entity_nodes()] == ["Real Person"]

    async def test_a_bad_cell_fails_the_ingest_rather_than_writing_a_wrong_type(
        self, tmp_path, ctx: Context
    ):
        path = tmp_path / "bad.csv"
        path.write_text(
            "employee_id,full_name,age,job_title,org_id\nE-1,Alice,thirty-four,Engineer,ORG-42\n"
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        with pytest.raises(MappingError, match="'age'"):
            await pipe.run(str(path), EMPLOYEES, ctx)

    async def test_an_integer_past_int64_fails_before_anything_is_written(
        self, tmp_path, ctx: Context
    ):
        """#428: FalkorDB stores signed 64-bit integers. A bigger one used to pass
        the cast and fail at the write, after the document and chunks landed."""
        path = tmp_path / "big.csv"
        path.write_text(
            "employee_id,full_name,age,job_title,org_id\n"
            "E-1,Alice,99999999999999999999,Engineer,ORG-42\n"
            "E-2,Bob,5,CFO,ORG-42\n"
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        with pytest.raises(MappingError, match="'age' declares INTEGER .*64-bit"):
            await pipe.run(str(path), EMPLOYEES, ctx)
        assert store.nodes == []
        assert store.relationships == []

    async def test_a_mapping_that_does_not_fit_writes_nothing(self, tmp_path, ctx: Context):
        path = tmp_path / "other.csv"
        path.write_text("a,b\n1,2\n")
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        with pytest.raises(MappingError, match="does not fit"):
            await pipe.run(str(path), EMPLOYEES, ctx)
        assert store.entity_nodes() == []
        assert store.relationships == []

    async def test_strict_mode_reports_an_unmapped_column(self, tmp_path, ctx: Context):
        path = tmp_path / "extra.csv"
        path.write_text("org_id,org_name,salary\nORG-1,Acme,100\n")
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        mapping = record_mapping_for(
            TableMapping(source="extra.csv", label="Organization", key="org_id", name="org_name")
        )
        with pytest.raises(MappingError, match="salary"):
            await pipe.run(str(path), mapping, ctx, strict=True)
        await pipe.run(str(path), mapping, ctx)  # permissive by default

    async def test_an_empty_source_writes_nothing(self, tmp_path, ctx: Context):
        path = tmp_path / "headers_only.csv"
        path.write_text("org_id,org_name\n")
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        mapping = record_mapping_for(
            TableMapping(
                source="headers_only.csv", label="Organization", key="org_id", name="org_name"
            )
        )
        result = await pipe.run(str(path), mapping, ctx)
        assert result.records == 0
        assert store.entity_nodes() == []

    async def test_document_id_override_reaches_the_chunk_ids(
        self, pipeline, employees_csv, ctx: Context
    ):
        pipe, _ = pipeline
        result = await pipe.run(str(employees_csv), EMPLOYEES, ctx, document_id="hr-export")
        assert result.document_id == "hr-export"

    async def test_two_aliases_resolving_to_one_entity_write_no_self_loop(
        self, tmp_path, ctx: Context
    ):
        path = tmp_path / "same.csv"
        path.write_text("a_id,b_id\nX-1,X-1\n")
        mapping = record_mapping_for(
            TableMapping(
                source="same.csv",
                label="Thing",
                key="a_id",
                links=[Link("LINKS", to="Thing", by="b_id")],
            )
        )
        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=CsvRecordLoader(), graph_store=store)
        result = await pipe.run(str(path), mapping, ctx)
        assert result.edges == 0
        assert "LINKS" not in store.rel_types()


class TestRowsSharingAKey:
    """A chunk identifies a row; only the entity identifies by key.

    Measured before this: two rows keyed ``K1`` produced one chunk holding the
    first row's cells while the ingest reported two records. A source whose key
    column turns out not to be unique lost rows with nothing raised or logged.
    """

    MAPPING = record_mapping_for(
        TableMapping(
            source="dup.csv",
            label="Org",
            key="k",
            name="n",
            properties={"v": Column("v", "INTEGER")},
        )
    )

    @pytest.fixture
    def duplicate_csv(self, tmp_path):
        path = tmp_path / "dup.csv"
        path.write_text("k,n,v\nK1,First,1\nK1,Second,2\nK2,Other,3\n", encoding="utf-8")
        return str(path)

    async def test_every_row_keeps_its_own_chunk(self, pipeline, duplicate_csv, ctx: Context):
        pipe, store = pipeline
        result = await pipe.run(duplicate_csv, self.MAPPING, ctx)
        assert result.records == 3
        chunks = [n for n in store.nodes if n.label == "Chunk"]
        assert len(chunks) == 3, "no row may be dropped because another shares its key"
        assert len({c.id for c in chunks}) == 3, "and their ids must differ"

    async def test_a_key_containing_the_separator_keeps_its_own_chunk(
        self, pipeline, tmp_path, ctx: Context
    ):
        """#423: the second ``A`` row and an ``A::1`` row got the same chunk id."""
        path = tmp_path / "sep.csv"
        path.write_text("k,n,v\nA,First,1\nA,Second,2\nA::1,Third,3\n", encoding="utf-8")
        pipe, store = pipeline
        result = await pipe.run(str(path), self.MAPPING, ctx)
        assert result.records == 3
        chunks = [n for n in store.nodes if n.label == "Chunk"]
        assert len(chunks) == 3
        assert len({c.id for c in chunks}) == 3

    async def test_rows_sharing_a_key_but_not_a_name_are_separate_entities(
        self, pipeline, duplicate_csv, ctx: Context
    ):
        """``K1, First`` and ``K1, Second`` disagree about what K1 is. Identity is
        the name, so they are two entities both carrying ``entity_key = K1`` —
        and the repeated-key warning (next test) is what says the data is
        contradictory. Collapsing them on the key silently kept one name and
        lost the other; this keeps both and says so.
        """
        pipe, store = pipeline
        await pipe.run(duplicate_csv, self.MAPPING, ctx)
        assert {n.id for n in store.entity_nodes()} == {
            compute_entity_id("First", "Org"),
            compute_entity_id("Second", "Org"),
            compute_entity_id("Other", "Org"),
        }
        assert {n.properties["entity_key"] for n in store.entity_nodes()} == {"K1", "K2"}

    async def test_a_repeated_key_is_reported(self, pipeline, duplicate_csv, ctx, caplog):
        """Silently collapsing rows onto one entity is the kind of thing that is
        only noticed months later, so it is said out loud."""
        pipe, _ = pipeline
        with caplog.at_level("WARNING"):
            await pipe.run(duplicate_csv, self.MAPPING, ctx)
        assert any("not unique" in record.getMessage() for record in caplog.records)

    async def test_a_unique_key_reports_nothing(self, pipeline, employees_csv, ctx, caplog):
        pipe, _ = pipeline
        with caplog.at_level("WARNING"):
            await pipe.run(str(employees_csv), EMPLOYEES, ctx)
        assert not [r for r in caplog.records if "not unique" in r.getMessage()]

    async def test_the_first_row_of_a_key_keeps_its_chunk_id(self):
        """The occurrence suffix must not move ids that already exist in a graph,
        so occurrence zero reproduces the original digest."""
        from graphrag_sdk.ingestion.structured_pipeline import record_chunk_uid

        assert record_chunk_uid("d", "K1") == record_chunk_uid("d", "K1", 0)
        assert record_chunk_uid("d", "K1", 1) != record_chunk_uid("d", "K1", 0)

    def test_an_occurrence_id_never_equals_another_keys_id(self):
        """#423: ``A`` seen twice and a key ``A::1`` used to hash the same text."""
        from graphrag_sdk.ingestion.structured_pipeline import record_chunk_uid

        assert record_chunk_uid("doc", "A", 1) != record_chunk_uid("doc", "A::1", 0)
        assert record_chunk_uid("doc", "A::11", 0) != record_chunk_uid("doc", "A", 11)
        assert record_chunk_uid("doc", "A", 1) != record_chunk_uid("doc", "A", 2)

    def test_an_occurrence_id_never_equals_another_documents_first_id(self):
        """A document id that starts with ``["`` could spell out the JSON text
        of another document's repeated row, so the two chunks shared one id."""
        from graphrag_sdk.ingestion.structured_pipeline import record_chunk_uid

        assert record_chunk_uid('["x', '", "k", 1]', 0) != record_chunk_uid("x::", "k", 1)
        assert record_chunk_uid('["x"', ' "k", 1]', 0) != record_chunk_uid("x", "k", 1)


class TestOneNodePerKeyWithinABatch:
    """A reference's id comes from the name a row supplies, else from the key.

    Two columns of one file referencing the same entity — one bare, one with a
    name — derived two ids for one key, and the lookup against the graph could
    not catch it because nothing had been written yet. Measured on a citations
    table: two ``Paper`` placeholders both carrying ``entity_key = 2603.20674``,
    one named by its title and one named by its id.
    """

    CITATIONS = record_mapping_for(
        TableMapping(
            source="citations.csv",
            label="Citation",
            key="citation_id",
            links=[
                Link("CITING", to="Paper", by="citing"),
                Link("CITES", to="Paper", by="cited", name="cited_title"),
            ],
        )
    )

    @pytest.fixture
    def citations_csv(self, tmp_path):
        path = tmp_path / "citations.csv"
        # Row 2 cites the paper row 1 was citing from, and supplies its title.
        path.write_text(
            "citation_id,citing,cited,cited_title\n"
            "C-1,1801.02681,1712.01815,Mastering chess\n"
            "C-2,2603.20674,1801.02681,Diversification and exports\n",
            encoding="utf-8",
        )
        return str(path)

    async def test_a_key_referenced_bare_and_by_name_is_one_placeholder(
        self, pipeline, citations_csv, ctx: Context
    ):
        pipe, store = pipeline
        await pipe.run(citations_csv, self.CITATIONS, ctx)
        papers = [r for r in store.references if r.label == "Paper"]
        by_key: dict[str, list[str]] = {}
        for ref in papers:
            by_key.setdefault(ref.properties["entity_key"], []).append(ref.id)
        assert all(len(ids) == 1 for ids in by_key.values()), by_key
        # The named reference is the survivor: a placeholder called by its title
        # is findable, one called "1801.02681" is not.
        assert by_key["1801.02681"] == [compute_entity_id("Diversification and exports", "Paper")]

    async def test_edges_follow_the_surviving_placeholder(
        self, pipeline, citations_csv, ctx: Context
    ):
        pipe, store = pipeline
        await pipe.run(citations_csv, self.CITATIONS, ctx)
        bare = compute_entity_id("1801.02681", "Paper")
        touched = {r.start_node_id for r in store.relationships} | {
            r.end_node_id for r in store.relationships
        }
        assert bare not in touched, "no edge may point at a placeholder that was never written"
        citing = [r for r in store.relationships if r.properties.get("rel_type") == "CITING"]
        assert compute_entity_id("Diversification and exports", "Paper") in {
            r.end_node_id for r in citing
        }

    async def test_a_self_reference_lands_on_the_row(self, pipeline, tmp_path, ctx: Context):
        """``manager_id`` points at rows of the same file. The row derives its id
        from its name, the reference from the key; without the collapse a
        placeholder "E-1" was raised beside Alice. The reference's claim still
        lands, on Alice."""
        path = tmp_path / "staff.csv"
        path.write_text(
            "employee_id,full_name,manager_id\nE-1,Alice Smith,\nE-2,Bob Jones,E-1\n",
            encoding="utf-8",
        )
        mapping = record_mapping_for(
            TableMapping(
                source="staff.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("REPORTS_TO", to="Person", by="manager_id")],
            )
        )
        pipe, store = pipeline
        await pipe.run(str(path), mapping, ctx)
        alice = compute_entity_id("Alice Smith", "Person")
        assert [(r.id, r.properties["staff__manager_id"]) for r in store.references] == [
            (alice, "E-1")
        ], "every referenced key is a row of this file"
        reports_to = [
            r for r in store.relationships if r.properties.get("rel_type") == "REPORTS_TO"
        ]
        assert [(r.start_node_id, r.end_node_id) for r in reports_to] == [
            (compute_entity_id("Bob Jones", "Person"), compute_entity_id("Alice Smith", "Person"))
        ]


class TestKeyWhitespace:
    async def test_a_key_with_surrounding_whitespace_is_stored_stripped(
        self, pipeline, tmp_path, ctx: Context
    ):
        """The id derivation strips, so ``ORG-42 `` already landed on the ORG-42
        node's id; the stored ``entity_key`` did not, so the owning source could
        never find the placeholder by key. Both now agree."""
        path = tmp_path / "employees.csv"
        path.write_text(
            "employee_id,full_name,age,job_title,org_id\nE-1 ,Alice Smith,34,Engineer, ORG-42 \n",
            encoding="utf-8",
        )
        pipe, store = pipeline
        await pipe.run(str(path), EMPLOYEES, ctx)
        alice = store.node(compute_entity_id("Alice Smith", "Person"))
        assert alice.properties["entity_key"] == "E-1"
        assert [r.properties["entity_key"] for r in store.references] == ["ORG-42"]


class TestATypedZeroIsAKey:
    async def test_a_loader_yielding_integer_keys_keeps_the_zero_row(self, ctx: Context):
        """A CSV hands over ``"0"``, which is truthy. A loader reading a database
        or JSON hands over ``0``, and ``record.get(key) or ""`` read that as no
        key at all: the row keyed 0 was skipped as keyless, every run."""
        rows = [
            {"employee_id": 0, "full_name": "Zed Null", "age": 30, "job_title": "x", "org_id": 0},
            {"employee_id": 1, "full_name": "One Uno", "age": 31, "job_title": "y", "org_id": 7},
        ]

        class TypedLoader(CsvRecordLoader):
            async def load_records(self, source, ctx):
                return RecordBatch(
                    open_records=lambda: iter(rows),
                    columns=list(rows[0]),
                    document_info=DocumentInfo(uid="typed", path=source),
                )

        store = RecordingGraphStore()
        pipe = StructuredIngestionPipeline(loader=TypedLoader(), graph_store=store)
        result = await pipe.run("typed", EMPLOYEES, ctx)

        assert result.records == 2 and result.rows_skipped == 0
        zed = store.node(compute_entity_id("Zed Null", "Person"))
        assert zed.properties["entity_key"] == "0"
        assert sorted(r.properties["entity_key"] for r in store.references) == ["0", "7"]


class TestDistinctKeysStayDistinct:
    """Issue #420: a key is an exact identifier, not a name to normalise.

    The id derivation for names lowercases and turns spaces into underscores,
    so ``AB-1`` and ``ab-1`` -- or ``x y`` and ``x_y`` -- derived one id when the
    key had to stand in for a name, and the second row overwrote the first.
    """

    PARTS = record_mapping_for(
        TableMapping(
            source="parts.csv",
            label="Part",
            key="part_no",
            properties={"price": Column("price", "INTEGER")},
        )
    )
    KEYS = {"ab-1": 10, "AB-1": 20, "x y": 30, "x_y": 40}

    @pytest.fixture
    def parts_csv(self, tmp_path):
        path = tmp_path / "parts.csv"
        rows = "".join(f"{key},{price}\n" for key, price in self.KEYS.items())
        path.write_text("part_no,price\n" + rows, encoding="utf-8")
        return path

    async def test_keys_differing_only_in_case_or_separator_are_four_entities(
        self, pipeline, parts_csv, ctx: Context
    ):
        pipe, store = pipeline
        result = await pipe.run(str(parts_csv), self.PARTS, ctx)
        parts = store.entity_nodes()
        assert result.entities == 4
        assert len({n.id for n in parts}) == 4, [n.id for n in parts]
        assert {n.properties["entity_key"]: n.properties["parts__price"] for n in parts} == (
            self.KEYS
        )

    async def test_a_canonical_key_keeps_the_id_it_always_had(
        self, pipeline, parts_csv, ctx: Context
    ):
        """A key the name normalisation leaves unchanged derives exactly the id
        it did before, so existing graphs keyed that way are undisturbed."""
        pipe, store = pipeline
        await pipe.run(str(parts_csv), self.PARTS, ctx)
        by_key = {n.properties["entity_key"]: n.id for n in store.entity_nodes()}
        assert by_key["ab-1"] == compute_entity_id("ab-1", "Part")
        assert by_key["x_y"] == compute_entity_id("x_y", "Part")

    async def test_a_name_column_that_is_the_key_does_not_collapse_them_either(
        self, pipeline, parts_csv, ctx: Context
    ):
        """``key`` defaults to ``name``: the names collide once normalised, so
        the rows fall back to their keys -- which must then keep them apart."""
        mapping = record_mapping_for(
            TableMapping(
                source="parts.csv",
                label="Part",
                name="part_no",
                properties={"price": Column("price", "INTEGER")},
            )
        )
        pipe, store = pipeline
        await pipe.run(str(parts_csv), mapping, ctx)
        parts = store.entity_nodes()
        assert len({n.id for n in parts}) == 4, [n.id for n in parts]
        assert {n.properties["name"]: n.properties["parts__price"] for n in parts} == self.KEYS

    async def test_foreign_keys_differing_only_in_case_point_at_different_entities(
        self, pipeline, tmp_path, ctx: Context
    ):
        orders = record_mapping_for(
            TableMapping(
                source="orders.csv",
                label="Order",
                key="order_id",
                links=[Link("CONTAINS", to="Part", by="part_no")],
            )
        )
        path = tmp_path / "orders.csv"
        path.write_text("order_id,part_no\no1,ab-1\no2,AB-1\n", encoding="utf-8")
        pipe, store = pipeline
        await pipe.run(str(path), orders, ctx)
        placeholders = {r.properties["entity_key"]: r.id for r in store.references}
        assert set(placeholders) == {"ab-1", "AB-1"}
        assert placeholders["ab-1"] != placeholders["AB-1"]
        contains = {
            r.start_node_id: r.end_node_id
            for r in store.relationships
            if r.properties.get("rel_type") == "CONTAINS"
        }
        assert sorted(contains.values()) == sorted(placeholders.values())

    async def test_a_row_and_a_foreign_key_with_one_exact_key_still_meet(
        self, pipeline, parts_csv, tmp_path, ctx: Context
    ):
        """The key-derived id is the same however the key arrives, so a
        placeholder and the row it stands for share it outright."""
        orders = record_mapping_for(
            TableMapping(
                source="orders.csv",
                label="Order",
                key="order_id",
                links=[Link("CONTAINS", to="Part", by="part_no")],
            )
        )
        path = tmp_path / "orders.csv"
        path.write_text("order_id,part_no\no1, AB-1 \n", encoding="utf-8")
        pipe, store = pipeline
        await pipe.run(str(parts_csv), self.PARTS, ctx)
        await pipe.run(str(path), orders, ctx)
        row = next(n for n in store.entity_nodes() if n.properties["entity_key"] == "AB-1")
        assert [r.id for r in store.references] == [row.id]

    async def test_a_key_standing_in_for_a_name_never_lands_on_a_named_row(
        self, pipeline, tmp_path, ctx: Context
    ):
        """Rows ``ab-1`` and ``K2`` share a name, so both fall back to their
        keys. ``ab-1`` must not then derive the id row ``K3`` gets from its name
        ``AB-1``; a blank name falls back the same way."""
        mapping = record_mapping_for(
            TableMapping(
                source="parts.csv",
                label="Part",
                key="part_no",
                name="title",
                properties={"price": Column("price", "INTEGER")},
            )
        )
        path = tmp_path / "parts.csv"
        path.write_text(
            "part_no,title,price\nab-1,Bolt,10\nK2,Bolt,20\nK3,AB-1,30\nx_y,,40\nK5,X Y,50\n",
            encoding="utf-8",
        )
        pipe, store = pipeline
        await pipe.run(str(path), mapping, ctx)
        parts = store.entity_nodes()
        assert len({n.id for n in parts}) == 5, [n.id for n in parts]
        assert {n.properties["entity_key"]: n.properties["parts__price"] for n in parts} == {
            "ab-1": 10,
            "K2": 20,
            "K3": 30,
            "x_y": 40,
            "K5": 50,
        }
        # An unambiguous name still derives the id prose would, so the row and a
        # sentence about it share one node.
        k3 = next(n for n in parts if n.properties["entity_key"] == "K3")
        assert k3.id == compute_entity_id("AB-1", "Part")

    async def test_a_bare_foreign_key_never_lands_on_a_row_another_key_names(
        self, pipeline, tmp_path, ctx: Context
    ):
        """``e2`` is named ``E1`` and reports to ``e1``, whose name is blank. The
        bare foreign key ``e1`` must reach row ``e1``, not the id the name ``E1``
        gives ``e2``: that dropped the edge as a self loop, and folding the
        reference into row ``e1`` then moved ``e2``'s mention there too."""
        mapping = record_mapping_for(
            TableMapping(
                source="employees.csv",
                label="Person",
                key="employee_id",
                name="full_name",
                links=[Link("REPORTS_TO", to="Person", by="manager_id")],
            )
        )
        path = tmp_path / "employees.csv"
        path.write_text("employee_id,full_name,manager_id\ne1,,\ne2,E1,e1\n", encoding="utf-8")
        pipe, store = pipeline
        await pipe.run(str(path), mapping, ctx)
        ids = {n.properties["entity_key"]: n.id for n in store.entity_nodes()}
        assert ids["e1"] != ids["e2"]
        reports = [
            (r.start_node_id, r.end_node_id)
            for r in store.relationships
            if r.properties.get("rel_type") == "REPORTS_TO"
        ]
        assert reports == [(ids["e2"], ids["e1"])]
        mentions = [r.start_node_id for r in store.relationships if r.type == "MENTIONED_IN"]
        assert mentions.count(ids["e2"]) == 1

    async def test_a_skipped_row_reserves_no_id(self, pipeline, tmp_path, ctx: Context):
        """A row with no key is dropped before mapping; the name it carries must
        not push an accepted key off the id it derives."""
        mapping = record_mapping_for(
            TableMapping(
                source="staff.csv",
                label="Person",
                key="employee_id",
                links=[Link("REPORTS_TO", to="Person", by="manager_id", name="manager_name")],
            )
        )
        path = tmp_path / "staff.csv"
        path.write_text("employee_id,manager_id,manager_name\ne1,,\n,e2,E1\n", encoding="utf-8")
        pipe, store = pipeline
        await pipe.run(str(path), mapping, ctx)
        assert [n.id for n in store.entity_nodes()] == [compute_entity_id("e1", "Person")]

    async def test_a_canonical_key_standing_in_for_a_blank_name_still_joins_other_tables(
        self, pipeline, tmp_path, ctx: Context
    ):
        """Nothing else in the batch claims ``ab-1``'s id, so it keeps the one a
        key-only table derives for the same key, and the two share a node."""
        mapping = record_mapping_for(
            TableMapping(source="titled.csv", label="Part", key="part_no", name="title")
        )
        path = tmp_path / "titled.csv"
        path.write_text("part_no,title\nab-1,\n", encoding="utf-8")
        pipe, store = pipeline
        await pipe.run(str(path), mapping, ctx)
        assert [n.id for n in store.entity_nodes()] == [compute_entity_id("ab-1", "Part")]


_Point = namedtuple("_Point", "x y")


class _Code(int):
    def __str__(self) -> str:
        return f"CODE-{int(self)}"


class _Tag:
    def __init__(self, text: str) -> None:
        self.text = text

    def __str__(self) -> str:
        return self.text


class _Formatted:
    def __init__(self, text: str) -> None:
        self.text = text

    def __str__(self) -> str:
        return "constant"

    def __format__(self, spec: str) -> str:
        return self.text


class _RoundedFloat(float):
    def __str__(self) -> str:
        return f"{float(self):.1f}"

    def __format__(self, spec: str) -> str:
        return str(self)


class _MaskedInt(int):
    def __str__(self) -> str:
        return "***"

    def __format__(self, spec: str) -> str:
        return "***"


class _MaskedText(str):
    def __str__(self) -> str:
        return "***"

    def __format__(self, spec: str) -> str:
        return "***"


class _SelfStr(str):
    def __str__(self) -> str:
        return self

    def __repr__(self) -> str:
        return self


def _hash_rows(rows: list[dict[str, Any]], mapping: Any, columns: list[str] | None = None) -> str:
    batch = RecordBatch(
        open_records=lambda: iter(rows),
        columns=columns if columns is not None else list(rows[0]),
        document_info=DocumentInfo(uid="items", path="items"),
    )
    return records_content_hash(batch, record_mapping_for(mapping))


class TestContentHashKeepsTypes:
    """The content hash is ``update()``'s no-op short circuit, so two sources
    that write different graphs must never hash alike. A loader yielding typed
    values (JSON, a database) can hand over values whose ``str()`` agrees while
    the mapping casts them differently."""

    ITEMS = TableMapping(
        source="items",
        label="Item",
        key="item_id",
        name="item_name",
        properties={"tags": Column("tags", "LIST"), "note": Column("note")},
    )

    def _row(self, **cells: Any) -> dict[str, Any]:
        return {"item_id": "I-1", "item_name": "Alpha", "tags": None, "note": None, **cells}

    @pytest.mark.parametrize(
        ("before", "after"),
        [
            # The issue's case: a list and its repr cast to different elements.
            ({"tags": ["red", "blue"]}, {"tags": "['red', 'blue']"}),
            # Integers and strings stored in a LIST stay distinct in the graph.
            ({"tags": [1, 2]}, {"tags": ["1", "2"]}),
            # None omits the property; the text "None" writes it.
            ({"note": None}, {"note": "None"}),
            # Chunks keep cells verbatim, so a typed value and its text differ.
            ({"note": True}, {"note": "True"}),
            ({"note": 1}, {"note": "1"}),
            ({"note": 1.5}, {"note": "1.5"}),
            # Each writes a different STRING property and chunk cell.
            ({"note": b"red"}, {"note": bytearray(b"red")}),
            ({"note": (1, 2)}, {"note": _Point(1, 2)}),
            ({"note": {"k": 1}}, {"note": OrderedDict(k=1)}),
            ({"note": 1}, {"note": _Code(1)}),
            # A container renders its elements with repr(), not str().
            (
                {"note": [datetime(2024, 1, 2, tzinfo=timezone.utc)]},
                {"note": [datetime(2024, 1, 2, tzinfo=timezone(timedelta(0), "CUSTOM"))]},
            ),
            ({"note": [datetime(2024, 1, 1)]}, {"note": [datetime(2024, 1, 1, fold=1)]}),
        ],
    )
    def test_values_with_the_same_text_but_different_types_differ(self, before, after):
        assert self._hash_pair(before, after)

    def test_a_delimiter_inside_a_cell_cannot_shift_a_value_into_the_next(self):
        """Cells were joined as ``column=value\x1f``; a value holding that
        separator could reproduce the next column's text."""
        columns = ["a", "b"]
        mapping = TableMapping(
            source="items",
            label="Item",
            key="a",
            name="a",
            properties={"b": Column("b")},
        )
        before = [{"a": "1\x1fb=2", "b": ""}]
        after = [{"a": "1", "b": "2\x1fb="}]
        assert _hash_rows(before, mapping, columns) != _hash_rows(after, mapping, columns)

    def test_nested_containers_are_distinguished_by_structure(self):
        assert self._hash_pair({"tags": [["a", "b"]]}, {"tags": [["a"], ["b"]]})
        assert self._hash_pair({"tags": ["a,b"]}, {"tags": ["a", "b"]})

    @pytest.mark.parametrize(
        "cells",
        [
            {"tags": ["red", "blue"], "note": "x"},
            {"tags": ("red", "blue"), "note": 1.5},
            {"tags": [], "note": {"k": [1, None]}},
            {"note": date(2024, 1, 2)},
            {"note": datetime(2024, 1, 2, 3, 4, tzinfo=timezone.utc)},
            {"note": Decimal("1.50")},
        ],
    )
    def test_equal_sources_still_hash_equal(self, cells):
        """The no-op short circuit relies on this: an unchanged typed source
        must hash the same on every read, or every update rewrites it."""
        first = _hash_rows([self._row(**cells)], self.ITEMS)
        again = _hash_rows([copy.deepcopy(self._row(**cells))], self.ITEMS)
        assert first == again

    def test_a_self_containing_value_hashes_without_recursing_forever(self):
        looped: list[Any] = ["a"]
        looped.append(looped)
        assert _hash_rows([self._row(note=looped)], self.ITEMS) == _hash_rows(
            [self._row(note=copy.deepcopy(looped))], self.ITEMS
        )

    def test_a_cycle_records_which_container_it_points_back_to(self):
        """``[{'back': [...]}]`` and ``[{'back': {...}}]`` are different text."""
        to_list: list[Any] = []
        to_list.append({"back": to_list})
        to_dict: dict[str, Any] = {}
        to_dict["back"] = to_dict
        assert self._hash_pair({"note": to_list}, {"note": [to_dict]})

    def test_equal_fresh_instances_with_a_default_repr_hash_the_same(self):
        """A top-level value's address-bearing ``object.__repr__`` is ignored."""
        # Both instances stay alive, so their default reprs carry different addresses.
        first, second = _Tag("a"), _Tag("a")
        assert repr(first) != repr(second)
        assert _hash_rows([self._row(note=first)], self.ITEMS) == _hash_rows(
            [self._row(note=second)], self.ITEMS
        )
        assert self._hash_pair({"note": _Tag("a")}, {"note": _Tag("b")})

    def test_a_value_formatted_differently_with_the_same_str_differs(self):
        """Records render cells with an f-string, so ``__format__`` reaches the text."""
        assert self._hash_pair({"note": _Formatted("red")}, {"note": _Formatted("blue")})

    @pytest.mark.parametrize(
        ("before", "after"),
        [
            # A FLOAT column stores float(raw), not the display text.
            (_RoundedFloat(1.01), _RoundedFloat(1.04)),
            # An INTEGER column stores int(raw).
            (_MaskedInt(1), _MaskedInt(2)),
            (_MaskedText("a"), _MaskedText("b")),
        ],
    )
    def test_a_subclass_with_the_same_text_but_a_different_value_differs(self, before, after):
        """A built-in subclass's display text can hide a change its cast keeps."""
        assert str(before) == str(after)
        assert self._hash_pair({"note": before}, {"note": after})

    def test_a_str_subclass_returning_itself_from_str_hashes(self):
        """A ``__str__`` that returns the subclass itself must not recurse."""
        value = _SelfStr("abc")
        assert _hash_rows([self._row(note=value)], self.ITEMS) == _hash_rows(
            [self._row(note=_SelfStr("abc"))], self.ITEMS
        )
        assert self._hash_pair({"note": "abc"}, {"note": value})

    def test_a_date_and_its_iso_text_differ(self):
        assert self._hash_pair({"note": date(2024, 1, 2)}, {"note": "2024-01-02"})

    def test_a_missing_cell_differs_from_an_explicit_none(self):
        """``record_cells`` allocates names over every key present, so a
        missing header and a present-but-None one store the next cell under
        different chunk property names."""
        columns = ["item_id", "item_name", "HQ Country", "HQ-Country"]
        missing = [{"item_id": "I-1", "item_name": "Alpha", "HQ-Country": "US"}]
        explicit = [{**missing[0], "HQ Country": None}]
        assert _hash_rows(missing, self.ITEMS, columns) != _hash_rows(explicit, self.ITEMS, columns)

    def test_a_deeply_nested_cell_hashes_without_hitting_the_recursion_limit(self):
        def nested(depth: int) -> list[Any]:
            value: list[Any] = ["leaf"]
            for _ in range(depth):
                value = [value]
            return value

        depth = sys.getrecursionlimit() * 2
        deep = _hash_rows([self._row(tags=nested(depth))], self.ITEMS)
        assert deep == _hash_rows([self._row(tags=nested(depth))], self.ITEMS)
        assert deep != _hash_rows([self._row(tags=nested(depth + 1))], self.ITEMS)

    def _hash_pair(self, before: dict[str, Any], after: dict[str, Any]) -> bool:
        return _hash_rows([self._row(**before)], self.ITEMS) != _hash_rows(
            [self._row(**after)], self.ITEMS
        )
