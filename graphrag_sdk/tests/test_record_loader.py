"""Reading a delimited source into records.

A loader parses and nothing else, so these tests are about the two things that
corrupt a structured ingest quietly: a stream that cannot be read twice, and a
header the mapping cannot address.
"""

from __future__ import annotations

import asyncio
import csv
import os
import threading

import pytest

from graphrag_sdk.core.context import Context
from graphrag_sdk.ingestion.loaders.record_loader import (
    CsvRecordLoader,
    RecordBatch,
    _fallback_delimiter,
)


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "employees.csv"
    path.write_text(
        "employee_id,full_name,age\nE-1,Alice Smith,34\nE-2,Bob Jones,45\n",
        encoding="utf-8",
    )
    return path


class TestCsvRecordLoader:
    async def test_reads_header_and_rows(self, csv_file, ctx: Context):
        batch = await CsvRecordLoader().load_records(str(csv_file), ctx)
        assert batch.columns == ["employee_id", "full_name", "age"]
        assert batch.record_count == 2
        assert [r["full_name"] for r in batch] == ["Alice Smith", "Bob Jones"]

    async def test_reading_runs_off_the_event_loop(self, csv_file, ctx: Context, monkeypatch):
        """The file is read in a thread, so another coroutine on the same loop
        runs while the loader reads, as with the text, Markdown and PDF loaders.
        """
        started = threading.Event()
        other_ran = threading.Event()
        seen_during_read = []
        original_sniff = CsvRecordLoader._sniff

        def slow_sniff(self, path):
            started.set()
            seen_during_read.append(other_ran.wait(timeout=2))
            return original_sniff(self, path)

        monkeypatch.setattr(CsvRecordLoader, "_sniff", slow_sniff)

        async def other():
            while not started.is_set():
                await asyncio.sleep(0.001)
            other_ran.set()

        task = asyncio.create_task(other())
        batch = await CsvRecordLoader().load_records(str(csv_file), ctx)
        await task
        assert seen_during_read == [True]
        assert batch.record_count == 2

    async def test_the_stream_is_re_iterable(self, csv_file, ctx: Context):
        """Load bearing. The write path walks the records twice, once for chunks
        and once for the mapping. A one-shot iterator is silently empty the
        second time, which ingests zero rows and raises nothing.
        """
        batch = await CsvRecordLoader().load_records(str(csv_file), ctx)
        first = list(batch)
        second = list(batch)
        assert first == second
        assert len(second) == 2

    async def test_document_uid_defaults_to_the_normalised_path(self, csv_file, ctx: Context):
        """``update()`` and ``delete_document()`` address a source by this id, and
        they derive it with ``os.path.normpath``. Defaulting to the bare file name
        would both diverge from that and collide two same-named files from
        different directories onto one Document."""
        batch = await CsvRecordLoader().load_records(str(csv_file), ctx)
        assert batch.document_info.uid == os.path.normpath(str(csv_file))

    async def test_same_name_in_two_directories_are_two_documents(self, tmp_path, ctx: Context):
        rows = "org_id\nORG-1\n"
        first, second = tmp_path / "a", tmp_path / "b"
        first.mkdir()
        second.mkdir()
        (first / "orgs.csv").write_text(rows, encoding="utf-8")
        (second / "orgs.csv").write_text(rows, encoding="utf-8")
        loader = CsvRecordLoader()
        one = await loader.load_records(str(first / "orgs.csv"), ctx)
        two = await loader.load_records(str(second / "orgs.csv"), ctx)
        assert one.document_info.uid != two.document_info.uid

    async def test_document_id_can_be_overridden(self, csv_file, ctx: Context):
        loader = CsvRecordLoader(document_id="hr-export")
        batch = await loader.load_records(str(csv_file), ctx)
        assert batch.document_info.uid == "hr-export"

    async def test_tab_delimiter_is_sniffed(self, tmp_path, ctx: Context):
        path = tmp_path / "orgs.tsv"
        path.write_text("org_id\torg_name\nORG-42\tAcme Corp\n", encoding="utf-8")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["org_id", "org_name"]
        assert list(batch)[0]["org_name"] == "Acme Corp"

    async def test_tab_delimiter_is_found_when_a_short_row_defeats_the_sniffer(
        self, tmp_path, ctx: Context
    ):
        """csv.Sniffer wants every sampled row to agree, so one short row makes it
        give up. The header still names every column with the real separator."""
        path = tmp_path / "short.tsv"
        path.write_text("id\tname\n1\tAlice\n2\n", encoding="utf-8")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["id", "name"]
        assert list(batch) == [{"id": "1", "name": "Alice"}, {"id": "2", "name": ""}]

    async def test_a_single_column_source_still_reads_as_one_column(self, tmp_path, ctx: Context):
        path = tmp_path / "one.csv"
        path.write_text("name\nAnn\nBob\n", encoding="utf-8")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["name"]
        assert list(batch) == [{"name": "Ann"}, {"name": "Bob"}]

    async def test_another_candidate_inside_a_tsv_header_cell_does_not_win(
        self, tmp_path, ctx: Context
    ):
        path = tmp_path / "parts.tsv"
        path.write_text("title\tpart;part;part\n1\tAlice\n2\n", encoding="utf-8")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["title", "part;part;part"]
        assert list(batch)[1] == {"title": "2", "part;part;part": ""}

    @pytest.mark.parametrize(
        "text,columns,records",
        [
            # Candidate characters inside comma-separated header cells, where
            # a short row defeats the sniffer: the rows only fit comma.
            (
                "sku,size (S|M|L)\n1,M\n2\n",
                ["sku", "size (S|M|L)"],
                [{"sku": "1", "size (S|M|L)": "M"}, {"sku": "2", "size (S|M|L)": ""}],
            ),
            (
                "name;x;y,age\nAnn,1\nBob\n",
                ["name;x;y", "age"],
                [{"name;x;y": "Ann", "age": "1"}, {"name;x;y": "Bob", "age": ""}],
            ),
            # A one-column file whose header holds a candidate delimiter.
            (
                "notes;2024\nfirst\nsecond\n",
                ["notes;2024"],
                [{"notes;2024": "first"}, {"notes;2024": "second"}],
            ),
            (
                "notes;2024\nToday;done\nTomorrow\n",
                ["notes;2024"],
                [{"notes;2024": "Today;done"}, {"notes;2024": "Tomorrow"}],
            ),
        ],
    )
    async def test_candidate_characters_in_header_cells_keep_comma(
        self, tmp_path, ctx: Context, text, columns, records
    ):
        path = tmp_path / "mixed.csv"
        path.write_text(text, encoding="utf-8")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == columns
        assert list(batch) == records

    async def test_tab_is_found_when_every_data_row_is_short(self, tmp_path, ctx: Context):
        path = tmp_path / "ids.tsv"
        path.write_text("id\tname\n1\n2\n", encoding="utf-8")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["id", "name"]
        assert list(batch) == [{"id": "1", "name": ""}, {"id": "2", "name": ""}]

    async def test_an_over_wide_tsv_row_is_reported_not_read_as_one_column(
        self, tmp_path, ctx: Context
    ):
        path = tmp_path / "wide.tsv"
        path.write_text("id\tname\n1\tAlice\n2\tBob\tExtra\n3\n", encoding="utf-8")
        with pytest.raises(ValueError, match=r"row 2 has 3 fields, the header 2"):
            await CsvRecordLoader().load_records(str(path), ctx)

    async def test_a_tsv_of_exactly_the_sample_size_is_read_as_tsv(self, tmp_path, ctx: Context):
        """The only full-width row is the last one, with no newline after it."""
        text = "id\tname\n2\n3\t"
        text += "x" * (1024 - len(text))
        path = tmp_path / "exact.tsv"
        path.write_text(text, encoding="utf-8", newline="")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["id", "name"]
        assert [row["id"] for row in batch] == ["2", "3"]

    async def test_a_row_cut_by_the_sample_does_not_decide_the_delimiter(
        self, tmp_path, ctx: Context
    ):
        """Within the first kilobyte the long comma row has only its tab, which
        would look like a full tab-separated row."""
        long_cell = "x\t" + "y" * 1100
        path = tmp_path / "long.csv"
        path.write_text(f"a\tb,c\n1\n{long_cell},2\n", encoding="utf-8", newline="")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["a\tb", "c"]
        assert list(batch) == [{"a\tb": "1", "c": ""}, {"a\tb": long_cell, "c": "2"}]

    async def test_a_row_ending_just_past_the_sample_still_counts(self, tmp_path, ctx: Context):
        """The 1024-character sample ends right before this row's line break."""
        text = "a\tb,c\n1\tv\n0\n2," + "x" * 1010 + "\n3\n"
        assert text[1024] == "\n"
        path = tmp_path / "boundary.csv"
        path.write_text(text, encoding="utf-8", newline="")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["a\tb", "c"]

    async def test_a_literal_quote_at_the_sample_end_keeps_a_csv_comma_separated(
        self, tmp_path, ctx: Context
    ):
        """A comma-separated file whose header and some cells hold a tab, and
        whose last row inside the 1024-character sample has a literal quote
        in an unquoted cell. csv.Sniffer gives up on the short rows."""
        head = "a\tb,c\n"
        rows = "x\ty,1\n" * 2 + "p\tq\n"
        last = '5,6" pipe\n'
        filler = "n" * (1024 - len(head) - len(rows) - len(last) - 1) + "\n"
        text = head + rows + filler + last
        assert len(text) == 1024
        path = tmp_path / "pipes.csv"
        path.write_text(text + "7,8\n", encoding="utf-8", newline="")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["a\tb", "c"]
        records = list(batch)
        assert records[0] == {"a\tb": "x\ty", "c": "1"}
        assert records[4] == {"a\tb": "5", "c": '6" pipe'}
        assert records[5] == {"a\tb": "7", "c": "8"}

    async def test_explicit_delimiter_wins_over_sniffing(self, tmp_path, ctx: Context):
        path = tmp_path / "semi.csv"
        path.write_text("a;b\n1;2\n", encoding="utf-8")
        batch = await CsvRecordLoader(delimiter=";").load_records(str(path), ctx)
        assert batch.columns == ["a", "b"]

    async def test_short_row_yields_an_empty_cell_not_the_string_none(self, tmp_path, ctx: Context):
        """csv gives None for a missing trailing cell. Written through, it would
        become the literal text "None" on the node."""
        path = tmp_path / "ragged.csv"
        path.write_text("a,b,c\n1,2\n", encoding="utf-8")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert list(batch)[0]["c"] == ""

    async def test_missing_file_is_reported_as_such(self, tmp_path, ctx: Context):
        with pytest.raises(FileNotFoundError):
            await CsvRecordLoader().load_records(str(tmp_path / "nope.csv"), ctx)

    async def test_a_headerless_source_is_rejected(self, tmp_path, ctx: Context):
        path = tmp_path / "empty.csv"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="no header row"):
            await CsvRecordLoader().load_records(str(path), ctx)

    async def test_an_unnamed_column_is_rejected(self, tmp_path, ctx: Context):
        """A mapping addresses columns by name, so a blank one is unaddressable."""
        path = tmp_path / "blank.csv"
        path.write_text("a,,c\n1,2,3\n", encoding="utf-8")
        with pytest.raises(ValueError, match="unnamed columns"):
            await CsvRecordLoader().load_records(str(path), ctx)

    async def test_encoding_is_honoured(self, tmp_path, ctx: Context):
        path = tmp_path / "latin.csv"
        path.write_bytes("name\nZoë\n".encode("latin-1"))
        batch = await CsvRecordLoader(encoding="latin-1").load_records(str(path), ctx)
        assert list(batch)[0]["name"] == "Zoë"

    async def test_excels_byte_order_mark_is_not_part_of_the_first_header(
        self, tmp_path, ctx: Context
    ):
        """A BOM left on ``employee_id`` fails ``key="employee_id"`` against a
        column the user can see is called exactly that."""
        path = tmp_path / "excel.csv"
        path.write_bytes("employee_id,full_name\nE-1,Alice\n".encode("utf-8-sig"))
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert batch.columns == ["employee_id", "full_name"]
        assert list(batch)[0] == {"employee_id": "E-1", "full_name": "Alice"}

    async def test_a_file_in_another_encoding_is_named_with_the_fix(self, tmp_path, ctx: Context):
        path = tmp_path / "latin.csv"
        path.write_bytes("name\nZoë\n".encode("latin-1"))
        with pytest.raises(ValueError, match=r"latin.csv is not utf-8-sig.*encoding="):
            await CsvRecordLoader().load_records(str(path), ctx)

    async def test_duplicate_column_names_are_rejected(self, tmp_path, ctx: Context):
        """``DictReader`` keeps the last same-named column, so the first would
        pass validation by name and never reach a record."""
        path = tmp_path / "dupes.csv"
        path.write_text("name,age,name\nAnn,30,Annie\n", encoding="utf-8")
        with pytest.raises(ValueError, match=r"duplicate column names \['name'\]"):
            await CsvRecordLoader().load_records(str(path), ctx)

    async def test_a_row_with_more_fields_than_the_header_is_rejected(self, tmp_path, ctx: Context):
        """An unquoted comma in a cell shifts every field after it under the
        wrong header and drops the last; ``DictReader`` discards the surplus
        silently, so the row read as clean."""
        path = tmp_path / "shifted.csv"
        path.write_text("name,city,age\nAnn,Paris,30\nBob,Springfield, IL,41\n", encoding="utf-8")
        with pytest.raises(ValueError, match=r"row 2 has 4 fields, the header 3.*quoted"):
            await CsvRecordLoader().load_records(str(path), ctx)

    async def test_a_short_row_is_a_missing_cell_not_an_error(self, tmp_path, ctx: Context):
        path = tmp_path / "short.csv"
        path.write_text("name,city,age\nAnn,Paris\n", encoding="utf-8")
        batch = await CsvRecordLoader().load_records(str(path), ctx)
        assert list(batch) == [{"name": "Ann", "city": "Paris", "age": ""}]

    @pytest.mark.parametrize("delimiter", [",", None])
    async def test_an_unclosed_quote_is_rejected_not_absorbing_later_rows(
        self, tmp_path, ctx: Context, delimiter
    ):
        """A lenient reader runs an unclosed quote to the end of the file, so
        every later row became part of one cell and the load reported success."""
        path = tmp_path / "unclosed.csv"
        path.write_text('id,name\n1,"Alice\n2,Bob\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"unclosed.csv.*line 2.*quot"):
            await CsvRecordLoader(delimiter=delimiter).load_records(str(path), ctx)

    async def test_an_unclosed_quote_on_the_last_line_is_rejected(self, tmp_path, ctx: Context):
        path = tmp_path / "tail.csv"
        path.write_text('id,name\n1,Ann\n2,"Bob', encoding="utf-8")
        with pytest.raises(ValueError, match=r"line 3"):
            await CsvRecordLoader(delimiter=",").load_records(str(path), ctx)

    async def test_an_unclosed_quote_in_the_header_is_rejected(self, tmp_path, ctx: Context):
        path = tmp_path / "header.csv"
        path.write_text('"id,name\n1,Ann\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"line 1"):
            await CsvRecordLoader(delimiter=",").load_records(str(path), ctx)

    async def test_text_after_a_closing_quote_is_rejected(self, tmp_path, ctx: Context):
        """A lenient reader glues the text on (``"Al"ice`` reads as ``Alice``),
        silently changing the cell."""
        path = tmp_path / "trailing.csv"
        path.write_text('id,name\n1,Ann\n2,"Al"ice\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"line 3"):
            await CsvRecordLoader(delimiter=",").load_records(str(path), ctx)

    async def test_an_oversized_cell_points_to_the_field_size_limit(self, tmp_path, ctx: Context):
        path = tmp_path / "long.csv"
        path.write_text('id,name\n1,"' + "x" * 40 + '"\n', encoding="utf-8")
        old_limit = csv.field_size_limit(20)
        try:
            with pytest.raises(ValueError, match=r"line 2.*field_size_limit"):
                await CsvRecordLoader(delimiter=",").load_records(str(path), ctx)
        finally:
            csv.field_size_limit(old_limit)

    async def test_an_unclosed_quote_in_a_large_file_is_named_before_the_limit(
        self, tmp_path, ctx: Context
    ):
        """Past ~128 KB the run-on cell hits csv.field_size_limit() before the
        end of the file, so the limit error must still point at the quote."""
        path = tmp_path / "big.csv"
        rows = "".join(f"{i},Bob{i}\n" for i in range(2, 20000))
        path.write_text('id,name\n1,"Alice\n' + rows, encoding="utf-8")
        assert path.stat().st_size > csv.field_size_limit()
        with pytest.raises(ValueError, match=r"line 2.*unclosed quote.*field_size_limit"):
            await CsvRecordLoader(delimiter=",").load_records(str(path), ctx)

    async def test_a_file_broken_after_the_scan_fails_with_the_line(self, tmp_path, ctx: Context):
        path = tmp_path / "edited.csv"
        path.write_text("id,name\n1,Ann\n", encoding="utf-8")
        batch = await CsvRecordLoader(delimiter=",").load_records(str(path), ctx)
        path.write_text('id,name\n1,Ann\n2,"Bob\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"line 3.*closing quote"):
            list(batch)

    async def test_well_formed_quoting_still_loads(self, tmp_path, ctx: Context):
        path = tmp_path / "quoted.csv"
        path.write_text(
            'id,name\n1,"multi\nline"\n2,"say ""hi"""\n3,5\'10"\n4,"a,b"\n',
            encoding="utf-8",
        )
        batch = await CsvRecordLoader(delimiter=",").load_records(str(path), ctx)
        assert batch.record_count == 4
        assert list(batch) == [
            {"id": "1", "name": "multi\nline"},
            {"id": "2", "name": 'say "hi"'},
            {"id": "3", "name": "5'10\""},
            {"id": "4", "name": "a,b"},
        ]


class TestFallbackDelimiter:
    """The choice made once csv.Sniffer has given up, checked directly: a
    loader test cannot tell whether the sniffer or the fallback decided."""

    @pytest.mark.parametrize(
        "sample,expected",
        [
            # Quote-aware: a candidate inside a quoted header cell is not a split.
            ('"a|b|c",d\n1,2\n3\n', ","),
            ('"a\tb",c\n1,2\n3\n', ","),
            ('"a,b"\tc\n1\t2\n3\n', "\t"),
            # A complete row ended by a lone CR still counts.
            ("id\tname\n1\n2\tAlice\r3\n", "\t"),
            # A header that splits on comma keeps comma, whatever the rows hold.
            ("a,b\tc\n1,2\n3\n", ","),
            ("a,b\tc\n1\t2\n3\n", ","),
            ("a\tb,c\n1\t2\n3\t4\t5\n6\n", ","),
            ("a,b\tc\n1,2\n3,4,5\n6\n", ","),
            # Only the header decides, so a literal quote later on cannot.
            ('a\tb,c\nx\ty,1\np\tq\n5,6" pipe\n', ","),
            ('id\tname\n1\t5" pipe\n2\n', "\t"),
            # Semicolon and pipe are not chosen here; comma stays as before.
            ("a;b\n1;2\n3\n", ","),
            ("a|b\n1|2\n3\n", ","),
            ("name\nAnn\n", ","),
        ],
    )
    def test_choice(self, sample, expected):
        assert _fallback_delimiter(sample) == expected


class TestRecordBatch:
    def test_iterating_calls_the_factory_each_time(self):
        calls = []

        def factory():
            calls.append(1)
            return iter([{"a": "1"}])

        from graphrag_sdk.core.models import DocumentInfo

        batch = RecordBatch(
            open_records=factory,
            columns=["a"],
            document_info=DocumentInfo(uid="d", path="d"),
        )
        list(batch)
        list(batch)
        assert len(calls) == 2
