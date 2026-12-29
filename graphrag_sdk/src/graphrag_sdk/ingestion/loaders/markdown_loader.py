# GraphRAG SDK — Ingestion: Markdown Loader

from __future__ import annotations

import asyncio
import logging
import re
from collections import deque
from pathlib import Path
from typing import Any

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.exceptions import LoaderError
from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput
from graphrag_sdk.ingestion.loaders.base import LoaderStrategy
from graphrag_sdk.ingestion.loaders.pdf_loader import _check_limit

logger = logging.getLogger(__name__)

#: Most lines a Markdown file is parsed for its structure; checked before
#: parsing. A longer file is read as plain text.
MAX_MARKDOWN_LINES = 1_000_000
#: Most parser tokens a Markdown file may make (a few hundred bytes each):
#: past this, parsing stops and the file is read as plain text. Counted at
#: each block, and for a table before it can pass the budget.
MAX_MARKDOWN_TOKENS = 200_000
#: Most characters of a heading kept in the breadcrumbs of the elements under
#: it (the heading's own element keeps all of it). The structural chunker
#: puts the breadcrumbs before every element, so a long heading would
#: otherwise be copied into the text once per paragraph below it.
MAX_BREADCRUMB_CHARS = 200


def _crumb(title: str) -> str:
    """``title`` as a breadcrumb: at most :data:`MAX_BREADCRUMB_CHARS` characters."""
    if len(title) <= MAX_BREADCRUMB_CHARS:
        return title
    return title[: MAX_BREADCRUMB_CHARS - 1] + "…"


class _OverBudget(Exception):
    """The Markdown would make more parser tokens than allowed."""


#: Line endings as the parser reads them: ``\r\n`` and a bare ``\r`` end a line.
_LINE_ENDINGS = re.compile(r"\r\n?")
#: A run of text between pipes: a table cell when it is not only spaces.
_CELL = re.compile(r"[^|]+")
#: The other rules' checks for whether a block ends, which run between its
#: lines and items: an item with nothing in it starts no block, so a list of
#: empty items reaches the budget rule only here.
_BUDGET_ALT = ["paragraph", "reference", "blockquote", "list"]


def _token_budget(max_tokens: int) -> Any:
    """A block rule that matches nothing and stops the parse once the tokens
    made so far pass ``max_tokens``. It runs first at every block, nested
    ones included, and in every check for whether a block ends
    (:data:`_BUDGET_ALT`), where it never ends one; a table is bounded by
    :func:`_bounded_table`."""

    def rule(state: Any, start_line: int, end_line: int, silent: bool) -> bool:
        if len(state.tokens) > max_tokens:
            raise _OverBudget
        return False

    return rule


#: The rules a table can interrupt, as markdown-it-py declares them.
_TABLE_ALT = ["paragraph", "reference"]


def _bounded_table(table: Any, max_tokens: int) -> Any:
    """markdown-it-py's ``table`` rule, stopped before a table makes more than
    ``max_tokens`` tokens in all.

    A table is the one block that makes many tokens with no block inside it:
    every row, the header too, makes three per column and two more, and four
    tokens open and close the table (six with body rows). Once the rule
    accepts a table's header and delimiter rows (its silent check reads only
    those), a table whose header alone passes the budget is refused unparsed,
    and the rule is given only the lines the tokens left allow, plus one. A
    table that fits ends where it would anyway, so it is parsed as before;
    one cut short by those lines made more than ``max_tokens`` tokens, which
    stops the parse. The rule itself finds where a table ends, so each line
    is read once.
    """

    def rule(state: Any, start_line: int, end_line: int, silent: bool) -> bool:
        if not table(state, start_line, end_line, True):
            return False
        if silent:
            return True
        line = start_line + 1
        delimiter = state.src[state.bMarks[line] + state.tShift[line] : state.eMarks[line]]
        # As the rule counts them: the cells between pipes, none of them empty.
        # One at a time: a split holds every cell of a wide row at once.
        per_row = 3 * sum(1 for cell in _CELL.finditer(delimiter) if cell.group().strip()) + 2
        left = max_tokens - len(state.tokens)
        if 4 + per_row > left:
            raise _OverBudget
        body_rows = max((left - 6 - per_row) // per_row, 0)
        found = table(state, start_line, min(end_line, start_line + 3 + body_rows), False)
        if len(state.tokens) > max_tokens:
            raise _OverBudget
        return found

    return rule


#: The line that opens YAML front matter, and the ones that can close it.
_FRONT_MATTER_OPEN = re.compile(r"---[ \t]*")
_FRONT_MATTER_CLOSE = re.compile(r"(?:---|\.\.\.)[ \t]*")
#: A ``key:`` or ``key: value`` line of front matter.
_FRONT_MATTER_KEY = re.compile(r"[^\s#-].*?:(?:\s|$)")
#: A key without a value on its line (a comment, anchor or tag is none), so a
#: list may follow at the margin.
_FRONT_MATTER_LIST_KEY = re.compile(r".*:[ \t]*(?:[#&!].*)?")
_FRONT_MATTER_ITEM = re.compile(r"-(?:\s|$)")


def _front_matter_lines(lines: list[str]) -> int:
    """How many of ``lines`` are the YAML front matter that opens a file, its
    ``---`` lines included; 0 when there is none.

    ``---`` is also a horizontal rule, so every line up to the closing one has
    to read as YAML: a line at the margin is a key, or belongs to one.
    """
    if not _FRONT_MATTER_OPEN.fullmatch(lines[0]):
        return 0
    has_key = takes_list = False
    for i in range(1, len(lines)):
        line = lines[i]
        if _FRONT_MATTER_CLOSE.fullmatch(line):
            return i + 1 if has_key else 0
        if not line.strip() or line[0] in " \t#":
            continue
        if _FRONT_MATTER_KEY.match(line):
            has_key = True
            takes_list = _FRONT_MATTER_LIST_KEY.fullmatch(line) is not None
        elif _FRONT_MATTER_ITEM.match(line):
            if not takes_list:
                return 0
        elif not (has_key and line[0] in "]}"):  # the end of a [...] or {...} value
            return 0
    return 0


def _definition_lines(env: dict[str, Any]) -> list[tuple[int, int]]:
    """``(start, end)`` lines of the link reference definitions
    (``[docs]: https://...``) a parse read, in order. The parser makes no token
    for them."""
    found = [*env.get("references", {}).values(), *env.get("duplicate_refs", [])]
    return sorted((ref["map"][0], ref["map"][1]) for ref in found)


class MarkdownLoader(LoaderStrategy):
    """Load text and structural elements from a markdown file.

    Parses the markdown structure (headers and paragraphs) to build
    a flat list of ``DocumentElement``s. Each element contains ``breadcrumbs``
    representing its header hierarchy, enabling precise structural chunking.
    Link reference definitions (``[docs]: https://...``) are kept as paragraphs.
    YAML front matter is one ``front_matter`` element, before the first heading.

    A file of more than ``max_lines`` lines, or one whose parse would make
    more than ``max_tokens`` parser tokens (each link reference definition
    counts as one), is read as plain text (no
    elements): a few kilobytes of nested lists or table rows can make millions
    of tokens, and so gigabytes of memory, before any later limit runs.
    ``None`` lifts a limit.

    The default encoding reads UTF-8 with or without a byte-order mark, which
    would otherwise hide a heading on the first line.
    """

    def __init__(
        self,
        encoding: str = "utf-8-sig",
        *,
        max_lines: int | None = MAX_MARKDOWN_LINES,
        max_tokens: int | None = MAX_MARKDOWN_TOKENS,
    ) -> None:
        self.encoding = encoding
        self.max_lines = _check_limit("max_lines", max_lines)
        self.max_tokens = _check_limit("max_tokens", max_tokens)

    async def load(self, source: str, ctx: Context) -> DocumentOutput:
        ctx.log(f"Loading markdown file: {source}")
        return await asyncio.to_thread(self._load_sync, source)

    def _load_sync(self, source: str) -> DocumentOutput:
        path = Path(source)
        if not path.exists():
            raise LoaderError(f"File not found: {source}")

        try:
            text = path.read_text(encoding=self.encoding)
        except (OSError, UnicodeError) as exc:
            raise LoaderError(f"Failed to read {source}: {exc}") from exc

        elements = self._parse_markdown(text)

        return DocumentOutput(
            text=text,
            document_info=DocumentInfo(
                path=str(path),
                metadata={
                    "size_bytes": path.stat().st_size,
                    "loader": "markdown",
                    "suffix": path.suffix,
                },
            ),
            elements=elements,
        )

    def _parse_markdown(self, text: str) -> list[DocumentElement]:
        """Parse raw markdown text into structural DocumentElements.

        Returns no elements (the file is then read as plain text) when it has
        more than ``max_lines`` lines or would make more than ``max_tokens``
        parser tokens.
        """
        try:
            from markdown_it import MarkdownIt
        except ImportError:
            raise ImportError(
                "Markdown parsing requires 'markdown-it-py'. Install with:"
                "\n  pip install graphrag-sdk[markdown]"
            )

        # As the parser does, so lines are counted and sliced as it reads them.
        text = _LINE_ENDINGS.sub("\n", text)
        line_count = text.count("\n") + (not text.endswith("\n"))
        if self.max_lines is not None and line_count > self.max_lines:
            logger.warning(
                "Markdown has more than %d lines: read as plain text, without its structure.",
                self.max_lines,
            )
            return []
        # Only block structure is read: an inline token's raw ``content``,
        # never the emphasis/link tokens the inline pass would add (it can
        # make three tokens of every four characters).
        md = MarkdownIt("commonmark").enable("table").disable("inline")
        if self.max_tokens is not None:
            from markdown_it.rules_block import table

            md.block.ruler.at("table", _bounded_table(table, self.max_tokens), {"alt": _TABLE_ALT})
            md.block.ruler.before(
                "table",
                "graphrag_token_budget",
                _token_budget(self.max_tokens),
                {"alt": _BUDGET_ALT},
            )
        lines = text.split("\n")
        front_matter = _front_matter_lines(lines)
        if front_matter:
            # The parser takes it for a heading. Blank lines in its place keep
            # the line numbers of everything below.
            text = "\n" * front_matter + "\n".join(lines[front_matter:])
        env: dict[str, Any] = {}
        try:
            tokens = md.parse(text, env)
            definition_lines = _definition_lines(env)
            # The rule checks before each block; the last one may pass it.
            # A definition makes no token but may make an element: count it as one.
            if (
                self.max_tokens is not None
                and len(tokens) + len(definition_lines) > self.max_tokens
            ):
                raise _OverBudget
        except _OverBudget:
            logger.warning(
                "Markdown would make more than %d parser tokens: read as plain "
                "text, without its structure.",
                self.max_tokens,
            )
            return []

        elements: list[DocumentElement] = []
        current_breadcrumbs: list[tuple[int, str]] = []

        def get_content(t) -> str:
            # Note: We intentionally return the raw markdown source lines here.
            # While this includes syntax "noise" (like table pipes `|`, list dashes `-`,
            # and code fences ```` `), it perfectly preserves structural cues like
            # column alignment and list indentation that LLM extractors rely on
            # to correctly understand relational and hierarchical data.
            if not t.map:
                return ""
            start, end = t.map
            return "\n".join(lines[start:end]).rstrip("\n")

        def skip_to_close(start_idx: int, open_type: str, close_type: str) -> int:
            nesting = 1
            idx = start_idx + 1
            while idx < len(tokens):
                if tokens[idx].type == open_type:
                    nesting += 1
                elif tokens[idx].type == close_type:
                    nesting -= 1
                    if nesting == 0:
                        return idx
                idx += 1
            return idx

        def _emit(el_type: str, content: str) -> None:
            if content:
                elements.append(
                    DocumentElement(
                        type=el_type,
                        content=content,
                        breadcrumbs=[b[1] for b in current_breadcrumbs],
                    )
                )

        _emit("front_matter", "\n".join(lines[:front_matter]))
        definitions = deque(definition_lines)

        def _emit_definitions(before: int) -> None:
            """Emit the definitions above line ``before``. Ones on lines that
            follow each other are one element."""
            while definitions and definitions[0][0] < before:
                start, end = definitions.popleft()
                while definitions and definitions[0][0] == end < before:
                    end = definitions.popleft()[1]
                _emit("paragraph", "\n".join(lines[start:end]))

        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token.map:
                _emit_definitions(token.map[0])
                # The ones inside this block are in its own lines.
                while definitions and definitions[0][0] < token.map[1]:
                    definitions.popleft()

            if token.type == "heading_open":
                level = int(token.tag[1:])

                title = ""
                for j in range(i + 1, len(tokens)):
                    if tokens[j].type == "inline":
                        title = tokens[j].content
                        break
                    if tokens[j].type == "heading_close":
                        break

                while current_breadcrumbs and current_breadcrumbs[-1][0] >= level:
                    current_breadcrumbs.pop()

                current_breadcrumbs.append((level, _crumb(title)))

                elements.append(
                    DocumentElement(
                        type="header",
                        level=level,
                        content=title,
                        breadcrumbs=[b[1] for b in current_breadcrumbs],
                    )
                )
                i = skip_to_close(i, "heading_open", "heading_close")

            elif token.type == "paragraph_open":
                _emit("paragraph", get_content(token))
                i = skip_to_close(i, "paragraph_open", "paragraph_close")

            elif token.type in ("bullet_list_open", "ordered_list_open"):
                _emit("list", get_content(token))
                close_type = token.type.replace("_open", "_close")
                i = skip_to_close(i, token.type, close_type)

            elif token.type == "table_open":
                _emit("table", get_content(token))
                i = skip_to_close(i, "table_open", "table_close")

            elif token.type == "blockquote_open":
                _emit("blockquote", get_content(token))
                i = skip_to_close(i, "blockquote_open", "blockquote_close")

            elif token.type in ("fence", "code_block"):
                _emit("code", get_content(token))

            elif token.type == "html_block":
                _emit("html", get_content(token))

            i += 1

        _emit_definitions(len(lines))
        return elements
