# GraphRAG SDK — Ingestion: Record Loader Strategy
# Pattern: Strategy — every structured source adapter implements this interface.
#
# Sits beside LoaderStrategy rather than replacing it. A prose loader returns
# text; a record loader returns a re-openable stream of flat records.

from __future__ import annotations

import asyncio
import csv
import io
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import DocumentInfo


@dataclass
class RecordBatch:
    """A re-openable stream of records, plus what the source is.

    ``open_records`` is a *factory*, not an iterable, and that is load bearing.
    The write path walks the records twice, once to build a chunk per record and
    once to map records onto nodes and edges. A one-shot iterator is silently
    empty the second time, which produces a zero-row ingest with no error. A
    factory is re-iterable by construction.

    A loader that genuinely cannot reopen its source spools once and closes over
    the buffer, which puts the memory cost at the loader where it is visible
    instead of corrupting the write.

    Args:
        open_records: Called with no arguments, returns a fresh iterator of flat
            ``{column: value}`` records.
        columns: The source's column names, in source order.
        document_info: Identity of the source, so its records hang off one
            Document node.
        record_count: Set when the loader knows it cheaply, ``None`` when
            streaming.
    """

    open_records: Callable[[], Iterator[dict[str, Any]]]
    columns: list[str]
    document_info: DocumentInfo
    record_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self.open_records()


def cell_text(record: dict[str, Any], column: str | None) -> str:
    """A cell as stripped text; ``""`` when the column is absent or the cell is None.

    Not ``str(record.get(column) or "")``: a loader that yields typed values
    (a database row, a JSON document) hands over a key of ``0`` or ``0.0`` and
    ``or`` reads it as no key at all, so the row is skipped as keyless.
    """
    if column is None:
        return ""
    value = record.get(column)
    return "" if value is None else str(value).strip()


_DELIMITERS = ",;\t|"


def _ends_at_a_record(sample: str, rest: str) -> bool:
    """Whether ``sample`` stops at the end of a record: at the end of the file,
    or at a line break outside quotes, the break being the sample's last
    character or ``rest``'s first."""
    if not rest:
        return True
    if sample.count('"') % 2:
        # An open quoted field: a line break here is part of a cell.
        return False
    return sample.endswith(("\n", "\r")) or rest.startswith(("\n", "\r"))


def _parsed_rows(sample: str, delimiter: str, *, partial: bool) -> list[list[str]]:
    try:
        reader = csv.reader(io.StringIO(sample, newline=""), delimiter=delimiter)
        rows = [row for row in reader if row]
    except csv.Error:
        return []
    if partial and len(rows) > 1:
        # The read stopped inside the last record; its width means nothing.
        rows.pop()
    return rows


def _full_rows(rows: list[list[str]]) -> int:
    return sum(len(row) == len(rows[0]) for row in rows[1:])


def _has_wide_row(rows: list[list[str]]) -> bool:
    return any(len(row) > len(rows[0]) for row in rows[1:])


def _fallback_delimiter(sample: str, *, rest: str = "") -> str:
    """Pick tab or comma when ``csv.Sniffer`` gives up.

    The sniffer wants every sampled row to agree, so one short row defeats it.
    Tab is chosen when the header, parsed quote-aware, splits into several
    fields on it and not on comma. Short rows do not count against it (the
    loader reads them as missing cells), and a row wider than the header is
    left for the loader to report. If the header splits on both, a reading
    with a row wider than its header loses to one without; otherwise tab must
    fit more rows exactly. Every other file gets comma, as before: ``;`` and
    ``|`` turn up inside ordinary header text ("size (S|M|L)", "notes;2024"),
    so a header that splits on them is not evidence enough. ``rest`` is what
    the file holds after the sample, if anything; a last record the sample cuts
    short is not scored.
    """
    partial = not _ends_at_a_record(sample, rest)
    tab_rows = _parsed_rows(sample, "\t", partial=partial)
    if not tab_rows or len(tab_rows[0]) < 2:
        return ","
    comma_rows = _parsed_rows(sample, ",", partial=partial)
    if not comma_rows or len(comma_rows[0]) < 2:
        return "\t"
    tab_wide, comma_wide = _has_wide_row(tab_rows), _has_wide_row(comma_rows)
    if tab_wide != comma_wide:
        return "," if tab_wide else "\t"
    return "\t" if _full_rows(tab_rows) > _full_rows(comma_rows) else ","


class RecordLoaderStrategy(ABC):
    """Abstract base class for structured source loaders.

    A loader parses and nothing else. It writes no graph, applies no mapping and
    calls no model.

    Example::

        class MyRecordLoader(RecordLoaderStrategy):
            async def load_records(self, source: str, ctx: Context) -> RecordBatch:
                return RecordBatch(
                    open_records=lambda: iter(read_my_source(source)),
                    columns=["a", "b"],
                    document_info=DocumentInfo(uid=source, path=source),
                )
    """

    @abstractmethod
    async def load_records(self, source: str, ctx: Context) -> RecordBatch:
        """Read a structured source into a re-openable record stream.

        Args:
            source: Path, URL or identifier for the source.
            ctx: Execution context.

        Returns:
            A :class:`RecordBatch`.
        """
        ...


class CsvRecordLoader(RecordLoaderStrategy):
    """Loads a delimited text file as one record per row.

    Reopens the file on each iteration, so nothing is held in memory beyond the
    current row.

    Args:
        delimiter: Field separator. ``None`` sniffs it from the first kilobyte,
            which handles comma and tab without the caller choosing.
        encoding: File encoding. The default reads UTF-8 with or without the
            byte-order mark Excel writes, which would otherwise become part of
            the first header and make ``key="employee_id"`` fail against a file
            whose first column is visibly called ``employee_id``.
        document_id: Overrides the Document node id. Defaults to
            ``os.path.normpath(source)``, matching what the text path derives for
            a file so ``ingest``, ``update`` and ``delete_document`` all address a
            source the same way. Using the bare file name here would both diverge
            from that convention and collide two same-named files from different
            directories onto one Document.
    """

    def __init__(
        self,
        *,
        delimiter: str | None = None,
        encoding: str = "utf-8-sig",
        document_id: str | None = None,
    ) -> None:
        self._delimiter = delimiter
        self._encoding = encoding
        self._document_id = document_id

    def _sniff(self, path: Path) -> str:
        if self._delimiter:
            return self._delimiter
        with path.open("r", encoding=self._encoding, newline="") as handle:
            # One character past the sample says whether the file goes on.
            text = handle.read(1025)
        sample = text[:1024]
        if not sample:
            return ","
        try:
            return csv.Sniffer().sniff(sample, delimiters=_DELIMITERS).delimiter
        except csv.Error:
            return _fallback_delimiter(sample, rest=text[1024:])

    def _scan(self, source: str) -> tuple[str, list[str], int]:
        """Check the file and count its records; blocking, so run in a thread."""
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"structured source not found: {source}")
        # One pass over the file before anything is written, so a bad byte or a
        # malformed row is refused here with a line to point at, rather than
        # surfacing halfway through the pipeline's mapping pass as a bare decode
        # error. The pass streams; it costs a read, not memory.
        try:
            delimiter = self._sniff(path)
            with path.open("r", encoding=self._encoding, newline="") as handle:
                reader = csv.reader(handle, delimiter=delimiter)
                columns = next(reader, [])
                record_count = 0
                for row in reader:
                    if not row:
                        # A blank line; DictReader below skips it as well.
                        continue
                    record_count += 1
                    if len(row) > len(columns):
                        # An unquoted delimiter inside a cell: every field after
                        # it is under the wrong header and the last is dropped.
                        # DictReader discards the surplus silently.
                        raise ValueError(
                            f"{source} row {record_count} has {len(row)} fields, the "
                            f"header {len(columns)}; a cell holding {delimiter!r} must "
                            "be quoted"
                        )
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"{source} is not {self._encoding}: {exc.reason} at byte {exc.start}. "
                f"Pass CsvRecordLoader(encoding=...) with the file's encoding."
            ) from exc
        if not columns:
            raise ValueError(f"{source} has no header row, so no columns to map")
        blank = [i for i, c in enumerate(columns) if not (c or "").strip()]
        if blank:
            raise ValueError(
                f"{source} has unnamed columns at positions {blank}; every column "
                "a mapping might read needs a name"
            )
        # DictReader keeps only the last of two same-named columns, so the first
        # would be read and validated by name yet never reach a record.
        repeated = sorted({c for c in columns if columns.count(c) > 1})
        if repeated:
            raise ValueError(
                f"{source} has duplicate column names {repeated}; a mapping reads a "
                "column by name, so two columns cannot share one"
            )
        return delimiter, columns, record_count

    async def load_records(self, source: str, ctx: Context) -> RecordBatch:
        # The scan reads the whole file, so it runs in a thread like the text,
        # Markdown and PDF loaders, and other coroutines keep running meanwhile.
        delimiter, columns, record_count = await asyncio.to_thread(self._scan, source)
        path = Path(source)

        def open_records() -> Iterator[dict[str, Any]]:
            with path.open("r", encoding=self._encoding, newline="") as fresh:
                for row in csv.DictReader(fresh, delimiter=delimiter):
                    # csv gives None for short rows; normalise so a mapping sees
                    # a missing cell rather than the string "None".
                    yield {k: ("" if v is None else v) for k, v in row.items() if k}

        ctx.log(
            f"Loaded {record_count} records from {path.name} "
            f"({len(columns)} columns, delimiter {delimiter!r})"
        )
        return RecordBatch(
            open_records=open_records,
            columns=columns,
            document_info=DocumentInfo(
                uid=self._document_id or os.path.normpath(source),
                path=str(path),
                metadata={"kind": "structured", "delimiter": delimiter},
            ),
            record_count=record_count,
        )
