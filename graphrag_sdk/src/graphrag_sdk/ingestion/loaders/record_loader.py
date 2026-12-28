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


def _header_width(sample: str, delimiter: str) -> int:
    """How many fields the first record of ``sample`` has, read quote-aware."""
    try:
        reader = csv.reader(io.StringIO(sample, newline=""), delimiter=delimiter)
        return len(next(reader, []))
    except csv.Error:
        return 0


def _fallback_delimiter(sample: str) -> str:
    """Pick tab or comma when ``csv.Sniffer`` gives up.

    The sniffer wants every sampled row to agree, so one short row defeats it.
    Tab is chosen only when the header, read quote-aware, splits into several
    fields on tab and not on comma. Every other file gets comma, as before: a
    header that splits on comma is read as CSV, and ``;`` and ``|`` turn up
    inside ordinary header text ("size (S|M|L)", "notes;2024"), so a header
    that splits on them is not evidence enough. Only the header is looked at,
    so where the sample happens to end cannot change the choice.
    """
    if _header_width(sample, "\t") > 1 and _header_width(sample, ",") == 1:
        return "\t"
    return ","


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
            sample = handle.read(1024)
        if not sample:
            return ","
        try:
            return csv.Sniffer().sniff(sample, delimiters=_DELIMITERS).delimiter
        except csv.Error:
            return _fallback_delimiter(sample)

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
                # strict: a lenient reader runs an unclosed quote on to the end
                # of the file, folding every later row into one cell, and glues
                # text after a closing quote onto the cell. Both read as clean.
                reader = csv.reader(handle, delimiter=delimiter, strict=True)
                columns = _next_row(reader, source) or []
                record_count = 0
                while (row := _next_row(reader, source)) is not None:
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
                # Read through _next_row like the scan, so a file edited since
                # the scan still fails with the record's line, not a bare
                # csv.Error.
                reader = csv.reader(fresh, delimiter=delimiter, strict=True)
                header = _next_row(reader, source) or []
                while (row := _next_row(reader, source)) is not None:
                    if not row:
                        continue
                    # A short row is a missing cell, not the string "None".
                    yield {
                        name: (row[i] if i < len(row) else "")
                        for i, name in enumerate(header)
                        if name
                    }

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


def _next_row(reader: Any, source: str) -> list[str] | None:
    """Read the next row of a strict ``csv.reader``, or ``None`` at the end.

    A parse error is raised as ``ValueError`` naming the line the record starts
    on; ``csv`` reports only where it gave up, which for an unclosed quote is
    the end of the file.
    """
    start = reader.line_num + 1
    try:
        return next(reader)
    except StopIteration:
        return None
    except csv.Error as exc:
        message = f"{source} could not be parsed in the record starting on line {start}: {exc}"
        if "field limit" in str(exc):
            # In a large file an unclosed quote hits the limit before the end
            # of the file, so this is not only a long well-formed cell.
            raise ValueError(
                f"{message}. Check the record for an unclosed quote that runs on "
                "into later rows; if the cell is meant to be that long, raise "
                "the limit with csv.field_size_limit()"
            ) from exc
        raise ValueError(
            f"{message}. A quoted cell must end with a closing quote followed by "
            'the delimiter or line end, and a quote inside it is written twice ("")'
        ) from exc
