"""Reading a table: what is measured, and what is never guessed.

The design rule is that as little as possible is guessed. Everything a reading
of the data can settle — the key column, each column's type, which columns are
foreign keys — is settled by measurement, and everything a reading cannot settle
is left to the mapping the user declares. These tests pin the measured half,
which is the half that must be right every time.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from graphrag_sdk.api.main import GraphRAG
from graphrag_sdk.core.models import DocumentInfo, Entity, Ontology
from graphrag_sdk.ingestion.loaders.record_loader import RecordBatch
from graphrag_sdk.ingestion.mapping import Column, Link, TableMapping, record_mapping_for
from graphrag_sdk.ingestion.mapping_proposal import (
    MappingError,
    MappingProposal,
    ProposedLink,
    _mapping_from_proposal,
    count_entities_per_label,
    pick_key,
    profile_columns,
)
from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution


def batch_of(rows: list[dict[str, str]], columns: list[str] | None = None) -> RecordBatch:
    return RecordBatch(
        open_records=lambda: iter(rows),
        columns=columns or list(rows[0]),
        document_info=DocumentInfo(uid="people.csv", path="people.csv"),
    )


class TestTypesAreReadNotGuessed:
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            (["1", "2", "3"], "INTEGER"),
            (["1.5", "2", "-0.5"], "FLOAT"),
            (["true", "no", "1"], "BOOLEAN"),
            (["2019-04-01", "2020-12-31"], "DATE"),
            (["Alice Smith", "Bob"], "STRING"),
        ],
    )
    def test_the_narrowest_type_every_value_parses(self, values, expected):
        rows = [{"c": v} for v in values]
        assert profile_columns(batch_of(rows))[0].inferred_type == expected

    def test_one_bad_value_widens_the_type(self):
        """A declared type is enforced at ingest, so a wrong one fails the load.
        Better to widen than to guess narrow from the first few rows."""
        rows = [{"c": "1"}, {"c": "2"}, {"c": "not a number"}]
        assert profile_columns(batch_of(rows))[0].inferred_type == "STRING"

    @pytest.mark.parametrize(
        "values",
        [
            ["02134", "10001"],
            ["2024_01", "2024_02"],
            ["+44 20 7946 0958", "+49 30 1234567"],
            ["212 555 1234", "2125551235"],
            ["12\u00a034", "56\u00a078"],
            ["20240101_123456", "20240102_080000"],
            ["20240101 123456", "20240102 080000"],
            [" 20240101_123456 ", "\t20240102_080000\n"],
        ],
    )
    def test_a_code_that_parses_as_a_number_stays_text(self, values):
        """Read as INTEGER, "2024_01" is stored as 202401 and a phone number
        loses its spaces and its plus: the text the file held is gone. Read as
        DATE, "20240101_123456" loses everything after the day."""
        rows = [{"c": v} for v in values]
        assert profile_columns(batch_of(rows))[0].inferred_type == "STRING"

    def test_a_long_run_of_spaces_in_a_code_is_read_in_linear_time(self):
        """With quadratic backtracking this value would take minutes."""
        rows = [{"c": "1_" + " " * 200_000 + "X"}]
        assert profile_columns(batch_of(rows))[0].inferred_type == "STRING"

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            (["1 234 567", "-12 345", "999"], "INTEGER"),
            (["\u0661 \u0662\u0663\u0664"], "INTEGER"),  # 1 234 in Arabic-Indic digits
            (["1\u00a0234", " 42 "], "INTEGER"),
            (["1 234,5", "12 345.67", "0.5"], "FLOAT"),
            (["1 234e3", "12 345.6E-2"], "FLOAT"),
        ],
    )
    def test_spaces_that_group_thousands_are_still_a_number(self, values, expected):
        rows = [{"c": v} for v in values]
        assert profile_columns(batch_of(rows))[0].inferred_type == expected

    def test_a_date_with_a_time_is_still_a_date(self):
        rows = [{"c": "2024-01-01 10:00:00"}, {"c": "2024-01-02"}]
        assert profile_columns(batch_of(rows))[0].inferred_type == "DATE"

    def test_an_empty_column_is_a_string(self):
        rows = [{"c": ""}, {"c": ""}]
        assert profile_columns(batch_of(rows))[0].inferred_type == "STRING"

    @pytest.mark.parametrize(
        "values",
        [
            ["9223372036854775807", "9223372036854775808"],
            ["-9223372036854775809", "1"],
            ["12345678901234567890", "1.5"],
        ],
    )
    def test_a_whole_number_past_int64_stays_a_string(self, values):
        """#428: past int64 the INTEGER probe fails, and FLOAT would round the
        value, so ``...807`` and ``...808`` would load as one number."""
        rows = [{"c": v} for v in values]
        profile = profile_columns(batch_of(rows))[0]
        assert profile.inferred_type == "STRING"
        assert "FLOAT" not in profile.parses_as

    @pytest.mark.parametrize(
        "values",
        [
            ["9223372036854775808.0", "1.5"],
            ["1e19", "2.5"],
            ["-9223372036854775809.000", "1"],
            ["1.0", "9.223372036854775808E18"],
        ],
    )
    def test_a_decimal_spelling_of_a_whole_number_past_int64_stays_a_string(self, values):
        """``...808.0`` and ``1e19`` are whole numbers past int64 too; as FLOAT
        ``...808.0`` and ``...809.0`` would load as one value."""
        rows = [{"c": v} for v in values]
        profile = profile_columns(batch_of(rows))[0]
        assert profile.inferred_type == "STRING"
        assert "FLOAT" not in profile.parses_as

    @pytest.mark.parametrize(
        "values", [["1.0", "2.5"], ["1e3", "0.5"], ["9223372036854775807.5", "1.5"]]
    )
    def test_in_range_or_fractional_decimals_are_still_floats(self, values):
        rows = [{"c": v} for v in values]
        assert profile_columns(batch_of(rows))[0].inferred_type == "FLOAT"

    def test_text_cells_are_not_parsed_as_numbers(self):
        from graphrag_sdk.ingestion.mapping_proposal import _is_oversized_integer

        for text in ["not a number", "N/A", "12abc", "", "inf", "nan", "1e"]:
            assert _is_oversized_integer(text) is False

    def test_a_long_digit_run_before_text_is_rejected_quickly(self):
        """The prefilter is linear: 10,000 digits then a letter must not backtrack."""
        import time

        from graphrag_sdk.ingestion.mapping_proposal import _is_oversized_integer

        start = time.perf_counter()
        assert _is_oversized_integer("9" * 10_000 + "x") is False
        assert _is_oversized_integer("9" * 10_000 + " " * 10_000 + "x") is False
        assert time.perf_counter() - start < 0.5

    def test_the_int64_bounds_are_still_integers(self):
        rows = [{"c": "9223372036854775807"}, {"c": "-9223372036854775808"}]
        assert profile_columns(batch_of(rows))[0].inferred_type == "INTEGER"


class TestTheKeyIsMeasured:
    def test_a_unique_complete_column_is_the_key(self):
        rows = [{"id": "1", "name": "a"}, {"id": "2", "name": "a"}]
        assert pick_key(profile_columns(batch_of(rows))).name == "id"

    def test_a_column_with_a_gap_is_not_a_key(self):
        rows = [{"id": "1"}, {"id": ""}]
        assert pick_key(profile_columns(batch_of(rows))) is None

    def test_a_repeated_value_is_not_a_key(self):
        rows = [{"id": "1"}, {"id": "1"}]
        assert pick_key(profile_columns(batch_of(rows))) is None

    def test_the_leftmost_qualifying_column_wins(self):
        """Where several qualify, that is where an id column conventionally sits."""
        rows = [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}]
        assert pick_key(profile_columns(batch_of(rows))).name == "a"


class TestLabelsInUseAreCounted:
    """Being *in* the ontology is not evidence a label is the one in use.

    The built-in defaults seed a dozen labels into every graph, so a people table
    faced with both ``Employee`` (declared and filled by an earlier source) and
    ``Person`` (a default holding nothing) would otherwise be settled on the more
    obvious word — recreating exactly the split this measurement exists to
    prevent. Measured on a live graph before this: ``Person`` was chosen over an
    ``Employee`` that already held data.
    """

    async def test_counts_are_read_from_the_graph(self):
        result = MagicMock()
        result.result_set = [[7]]
        store = MagicMock()
        store.query_raw = AsyncMock(return_value=result)
        counts = await count_entities_per_label(
            Ontology(entities=[Entity(label="Employee"), Entity(label="Person")]), store
        )
        assert counts == {"Employee": 7, "Person": 7}

    async def test_no_graph_means_no_counts(self):
        counts = await count_entities_per_label(Ontology(entities=[Entity(label="Employee")]), None)
        assert counts == {}


class TestAColumnNamedLikeAParameterIsNotLost:
    def test_a_column_called_links_is_mapped_as_a_property(self):
        """A column called "links" used to collide with the ``links=`` keyword
        argument that carried properties, raising TypeError instead of mapping,
        so such a column was left unmapped. Properties are a dict of their own
        now, so a column may be named after any part of the declaration.
        """
        mapping = TableMapping(
            source="x.csv",
            label="Thing",
            key="k",
            properties={"links": Column("links")},
            standalone=True,
        )
        assert record_mapping_for(mapping).anchor.typed_properties["links"] == Column("links")


class TestAProposalRespectsTheOneKeyPerLinkTargetRule:
    """A label a Link points at has one key column.

    The store refuses a declaration completing the shape; a proposal is checked
    before it gets there so the model is told why and can answer with another
    label, or without the link.
    """

    ROWS = [
        {"invoice_id": "I-1", "amount": "10", "buyer": "E-1"},
        {"invoice_id": "I-2", "amount": "20", "buyer": "E-2"},
    ]
    HR = TableMapping(source="hr.csv", label="Person", key="employee_id", standalone=True)
    TICKETS = TableMapping(
        source="tickets.csv",
        label="Ticket",
        key="ticket_id",
        links=[Link("ASSIGNED_TO", to="Person", by="assignee_id")],
    )

    def _build(self, proposal: MappingProposal, others: list[TableMapping]):
        return _mapping_from_proposal(
            proposal,
            source="invoices.csv",
            profiles=profile_columns(batch_of(self.ROWS)),
            known_labels={"Person", "Ticket"},
            others=others,
            model_name="test",
        )

    def test_keying_a_linked_to_label_by_another_column_is_an_error_for_the_model(self):
        proposal = MappingProposal(label="Person", key="invoice_id")
        with pytest.raises(
            MappingError, match="already keyed by column 'employee_id' \\(hr.csv\\)"
        ):
            self._build(proposal, [self.HR, self.TICKETS])

    def test_linking_to_a_label_two_tables_key_differently_is_an_error_for_the_model(self):
        crm = TableMapping(source="crm.csv", label="Person", key="contact_id", standalone=True)
        proposal = MappingProposal(
            label="Invoice",
            key="invoice_id",
            links=[ProposedLink(column="buyer", type="BOUGHT_BY", to="Person")],
        )
        with pytest.raises(MappingError, match="Drop the link and keep the column as a property"):
            self._build(proposal, [self.HR, crm])

    def test_a_second_key_on_a_label_nothing_links_to_is_fine(self):
        mapping, _ = self._build(MappingProposal(label="Person", key="invoice_id"), [self.HR])
        assert (mapping.label, mapping.key) == ("Person", "invoice_id")

    def test_the_same_key_column_or_another_label_is_fine(self):
        hr = TableMapping(source="hr.csv", label="Person", key="invoice_id", standalone=True)
        mapping, _ = self._build(
            MappingProposal(label="Person", key="invoice_id"), [hr, self.TICKETS]
        )
        assert mapping.key == "invoice_id"
        mapping, _ = self._build(
            MappingProposal(label="Invoice", key="invoice_id"), [self.HR, self.TICKETS]
        )
        assert mapping.label == "Invoice"


class TestATableIsNotReadAsProse:
    """Left to the text path a CSV is silently the wrong thing: the whole file
    becomes one chunk with its commas intact and no column keeps its type.
    Measured on a two-row export: one entity written, ``age`` absent entirely,
    nothing raised.

    So the suffix decides the path, not the presence of a mapping. Every tabular
    suffix goes to the deterministic record path — with the declared mapping if
    the ontology holds one, with the measured reading of the file if it does not
    — and only an explicit loader opts out.
    """

    @pytest.fixture
    def employees_csv(self, tmp_path):
        path = tmp_path / "employees.csv"
        path.write_text("employee_id,full_name,age\nE-1,Alice Smith,34\n", encoding="utf-8")
        return str(path)

    @pytest.fixture
    def resolver(self):
        return ExactMatchResolution(resolve_property="name")

    @staticmethod
    async def _rows(rag, cypher):
        result = await rag._graph_store.query_raw(cypher)
        return result.result_set or []

    @pytest.mark.parametrize("suffix", [".csv", ".tsv", ".psv", ".tab", ".CSV"])
    def test_every_tabular_suffix_is_covered(self, suffix):
        assert GraphRAG._is_tabular(f"data{suffix}") is True

    def test_an_explicit_loader_is_the_escape(self):
        """A table of support tickets or survey answers is prose that happens to
        live in columns, and saying so explicitly must keep working."""
        from graphrag_sdk import TextLoader

        assert GraphRAG._is_tabular("tickets.csv", TextLoader()) is False

    def test_a_document_is_untouched(self):
        assert GraphRAG._is_tabular("note.txt") is False
        assert GraphRAG._is_tabular("paper.pdf") is False

    async def test_a_declared_mapping_is_found_by_basename_and_used(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        """The mapping lives in the ontology and is matched on the file's
        basename, so ``ingest`` takes no mapping argument and the two cannot
        disagree."""
        ontology = Ontology(
            entities=[Entity(label="Person")],
            tables=[
                TableMapping(
                    source="employees.csv",
                    label="Person",
                    key="employee_id",
                    name="full_name",
                    properties={"age": Column("age", "INTEGER")},
                )
            ],
        )
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver, ontology=ontology)
        result = await rag.ingest(employees_csv)
        assert result.records == 1, "the structured path ran, so this is not prose"
        assert await self._rows(rag, "MATCH (p:Person) RETURN p.name, p.employees__age") == [
            ["Alice Smith", 34]
        ]

    async def test_a_csv_without_a_mapping_still_keeps_its_types(
        self, real_falkordb_rag_factory, llm, resolver, employees_csv
    ):
        """Nobody declared a mapping, so the label comes from the file name and
        the rows land unjoined — but they land as records with measured types,
        not as one chunk of prose with ``age`` absent entirely."""
        rag = real_falkordb_rag_factory(llm=llm, resolver=resolver)
        result = await rag.ingest(employees_csv)
        assert result.records == 1
        assert await self._rows(rag, "MATCH (n:employees) RETURN n.employees__age") == [[34]]
