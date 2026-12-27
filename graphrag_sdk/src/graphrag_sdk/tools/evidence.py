# GraphRAG SDK — Tools: numbered evidence and citation checking
# Every result a tool returns that an answer may rely on gets a number [n]
# in the session's evidence ledger. The caller's agent cites those numbers;
# check_citations verifies them against the ledger.

from __future__ import annotations

import bisect
import re
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

#: Evidence kept per session. Older items are dropped first; a citation of a
#: dropped number reports it as invalid rather than matching something else.
DEFAULT_LEDGER_CAPACITY = 2000

#: One cited number or range (``3``, ``1-3``, ``1–3``).
_CITE = r"\d{1,6}(?:\s*[-–]\s*\d{1,6})?"
#: A citation marker: ``[3]``, ``[1, 4]``, ``[1-3]``, also glued to a word or a
#: figure (``plant[1]``, ``1998[2]``) or chained (``[1][2]``). Not for ``[0]``
#: (evidence is numbered from 1, so ``items[0]`` is code), nor when every number
#: has four or more digits and is not in the ledger (``[2024]`` is a year). Markers
#: inside inline code or a fenced code block are code and never touched.
_MARKER_RE = re.compile(rf"\[(\s*{_CITE}(?:\s*[,;]\s*{_CITE})*\s*)\]")
#: Longest range read as citations; ``[1-200]`` is a page span, not 200 cites.
_MAX_RANGE = 50
#: An inline code span (one line) closes on a backtick run of exactly the
#: length that opened it, so ``a ` b`` is one span. An opener is tried only at
#: the start of a run and a closer only at a run start, so matching stays
#: near-linear in the line length.
_INLINE_CODE_RE = re.compile(r"(?<!`)(`+)(?!`)[^\r\n]*?(?<!`)\1(?!`)")
_LINE_END_RE = re.compile(r"\r\n|\r|\n")
#: Block starts, matched on a line whose tabs are expanded to columns.
_LIST_MARKER_RE = re.compile(r"(?:[-+*]|\d{1,9}[.)])(?= |$)")
_HEADING_RE = re.compile(r"#{1,6}(?= |$)")
#: Stands in for a removed marker until the whitespace around it is tidied.
_REMOVED = "\x00"

#: Sentence ends: whitespace after ``.``, ``!`` or ``?`` (``2.8`` stays whole).
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
#: A full stop that ends an abbreviation (``Inc.``, ``Mr.``, ``e.g.``,
#: ``U.S.``), not a sentence.
_ABBREVIATION_END_RE = re.compile(
    r"(?:\b(?:Inc|Corp|Co|Ltd|LLC|Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|Mt)"
    r"|(?i:\be\.g|\bi\.e|\bvs)|(?:\b[A-Z]\.)+[A-Z])\.$"
)
#: Markers that open a split piece belong to the sentence before (``x. [1]``).
_LEADING_MARKERS_RE = re.compile(rf"^(?:\s*\[\s*{_CITE}(?:\s*[,;]\s*{_CITE})*\s*\])+")
#: A full stop with markers glued on (``it.[2] Next``): split after the markers.
_GLUED_END_RE = re.compile(rf"([.!?])((?:\[\s*{_CITE}(?:\s*[,;]\s*{_CITE})*\s*\])+)\s+")
#: Sentence openers that are capitalised without being part of a name.
_OPENERS = frozenset(
    """The A An This That These Those It Its Our Their His Her Both Each All Some
    After Before When While In On At For From With By As If So But And Then
    I We You He She They My Your Me Us Him Them There Here Who What Which Where
    Why How Whose Whom Is Are Was Were Be Been Do Does Did Has Have Had Can Could
    Will Would Should Shall May Might Must Not No Yes None Neither Nor Either Or
    Any Every Such Same Other Another Most Many Much More Less Few Several One
    Only Also Just Even Still Yet Already Now Today Currently Since Because
    Although Though However Unlike Like During Under Over Between Among Without
    Within Through Per About Around Above Below Into Onto Upon Across Along
    Against Toward Towards Beyond Despite Except Including Regarding Following
    Given Due According Based Overall Additionally Furthermore Moreover
    Meanwhile Therefore Thus Hence Instead Otherwise Finally First Second Third
    Last Later Earlier Recently Initially Originally Previously Subsequently
    Eventually Ultimately Specifically Notably Importantly Similarly Likewise
    Conversely Alternatively Unfortunately Fortunately Interestingly Apparently
    Clearly Generally Typically Usually Often Sometimes Never Always Approximately
    Nearly Almost Roughly Please Note See Answer Summary Sources Source Evidence
    Graph Total Unknown Whether Once Until Unless Whereas Where Nothing Everything
    Something Anything Nobody Everyone Someone Anyone To Of Up Out Off Very
    Two Three Four Five Six Seven Eight Nine Ten""".split()
)
#: A list bullet, numbered item, quote or heading prefix on a line.
_LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*+>]|\d+[.)]|#{1,6})\s+")
#: Where a date may start: not inside a number, nor after a dotted one if the date
#: is dotted too.
_DATE_START = r"(?<!\d)(?:(?<!\d\.)|(?=\d+[-/]))"
#: A year-first date (``2024-01-02``, ``2024/01/02``, ``2024.01.02``), kept whole so that its
#: month and day cannot trade places. ``2024.1.2.3`` and ``1.2024.1.2`` are not
#: dates; the one in ``v1.2024-01-02`` is.
_DATE_RE = re.compile(rf"{_DATE_START}(\d{{4}})([-/.])(\d{{1,2}})\2(\d{{1,2}})(?!\.?\d)")
#: No dashed or slashed date starts here, so digits after a dot belong to one figure.
_NOT_A_DATE = r"(?!\d{4}(?:-\d{1,2}-|/\d{1,2}/)\d{1,2}(?!\.?\d))"
#: A figure's next digit after a dot or comma.
_MORE_DIGITS = rf"[.,]{_NOT_A_DATE}\d"
#: Marks a negative figure once :func:`_mark_signs` has told signs from hyphens.
_MINUS = "\u2212"
#: Marks a figure whose sign the text leaves open; it matches either sign.
_EITHER = "\u00b1"
#: Hyphens and the dashes typeset text uses for a minus sign, as a regex class body.
_DASHES = r"\-\u2010-\u2013\uff0d"
#: What stands before a figure as its sign. ``either`` is a sign that can be read
#: two ways: ``+/-5``, a word (``minus 5``, but also ``the negative 2023 results``
#: or a band called ``The Minus 5``), a dash and a space (``- 5``), an em dash
#: (``a loss—5 in all``), parentheses (``(5)``, a loss in accounts or a footnote)
#: or a dash after a figure and a space or two (a column ``120 -5`` or a range
#: ``10 -20``). Any other dash is a minus sign, unless it is inside a range
#: (``3-5``, ``5%-10%``, ``5'-10'``), a date or an identifier (``INC-0314``).
_SIGN_RE = re.compile(
    rf"(?:(?P<either>\+/?[{_DASHES}]|{_EITHER}|(?<!\w)(?:minus|negative)\s+"
    rf"|(?:(?<=\d\s)|(?<=\d\s\s)|(?<=\d[^\w\s]\s)|(?<=\d[^\w\s]\s\s))[{_DASHES}]"
    rf"|[{_DASHES}] |[\u2014\u2015]|\((?=[$€£¥]?\d[\d.,]*\)))"
    rf"|(?<![\w)\]%°{_DASHES}])(?<!\d[^\w\s])[{_DASHES}])"
    r"(?P<currency>[$€£¥]?)(?=\d)(?!\d{4}[-/.]\d{1,2}[-/.]\d)",
    re.I,
)
#: A figure in a claim: ``20``, ``2.8``, ``1,200``, ``-5``, a date, the digits
#: of ``INC-0314``. In ``v1.2024-01-02`` the figure ends before the date.
_FIGURE_RE = re.compile(rf"{_DATE_RE.pattern}|[{_MINUS}{_EITHER}]?\d+(?:{_MORE_DIGITS}+)*")
#: A word; a capitalised one after the first word of a sentence is a name.
_WORD_RE = re.compile(r"[^\W\d_][\w'’-]*")
#: Sentences a check reports, at most, per kind.
_MAX_FLAGGED = 10
#: What the evidence is called when a sentence says it lacks something.
_SOURCE = (
    r"(?:the|these|this|those|my|our|any)\s+(?-i:[a-z]+\s+)?"
    r"(?:knowledge graph|graph|evidence|sources?|context|data(?:set)?|documents?"
    r"|records?|passages?|results?|facts?|search(?:es)?|lookups?|retrieval)"
)
_SAY = (
    r"(?:say|mention|state|include|contain|cover|specify|give|list|show|answer|tell"
    r"|indicate|describe|provide|name|identify|explain|confirm|reveal|have|hold"
    r"|find|locate|determine|verify)"
)
#: A sentence that says the evidence lacks something ("The graph does not say
#: who founded Globex."). Saying so is honest, so it needs no citation. Only
#: sentences about the evidence or a failed lookup count: a negative claim
#: about the world ("Globex does not provide pensions.") still needs one.
_GAP_RE = re.compile(
    # The graph / the sources ... do not say, have no ..., none of them say.
    rf"\b{_SOURCE}\s+(?-i:[a-z]+\s+)?(?:(?:does|do|did|is|are|was|were|has|have|had|can"
    rf"|ca|could)(?: not|n['’]t|not)\s+(?:be\s+)?{_SAY}"
    r"|(?:has|have|had|holds?|contains?|gives?|provides?|returned|returns?|shows?)\s+no\b)"
    rf"|\b(?:none|neither) of {_SOURCE}\s+{_SAY}"
    # Not found / listed / mentioned in the graph.
    rf"|\bnot\s+(?:\w+\s+){{0,2}}?(?:in|from|within|part of|among|by)\s+{_SOURCE}\b"
    rf"|\bnothing\s+(?:in|from)\s+{_SOURCE}\b"
    # A failed lookup: I could not find, could not be determined.
    r"|\b(?:I|we)\s+(?:could|can|ca|did|do)(?: not|n['’]t|not)\s+"
    r"(?:find|locate|confirm|determine|verify|tell|see)\b"
    r"|\b(?:I|we)\s+(?:found|find) (?:no|nothing)\b"
    r"|\b(?:could|can|ca)(?: not|n['’]t|not) be (?:found|determined|confirmed|verified)\b"
    # No information about ... was found; not enough evidence.
    r"|(?:^|[.!?]\s+)(?:there (?:is|are|was|were) )?no (?:information|evidence|mention"
    r"|data|details?|records?|sources?|passages?|facts?|results?)\b"
    r"|\bnot enough (?:information|evidence)"
    # Who founded it is not stated.
    r"|\bnot\s+(?:explicitly\s+)?(?:mentioned|stated|specified)\s*[.!]?\s*$",
    re.I | re.M,
)
#: Where a sentence's clauses meet: ``;``, ``:``, brackets, a spaced dash, or
#: a contrast (``, but``, ``although``). A gap stated in one clause does not
#: excuse a claim made in another ("The graph does not say who founded
#: Globex, but Globex was founded in 1850.").
_CLAUSE_BREAK_RE = re.compile(
    r"\s*(?:;|:(?!\d)|[()])\s*|\s+[-–—]\s+"
    r"|,?\s+\b(?:but|although|though|whereas|while|yet|however)\b,?\s+",
    re.I,
)
#: Curly and other look-alike apostrophes and quotes, read as straight ones so
#: ``O’Brien`` matches ``O'Brien``. The minus sign is read as a hyphen.
_QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "´": "'", "“": '"', "”": '"', "−": "-"})
#: Words that end a company's name without being part of it ("Sensara GmbH"
#: is "Sensara"). Words of fewer than three letters (``AG``, ``Co``) are never
#: checked anyway.
_LEGAL_SUFFIXES = frozenset("gmbh inc corp corporation ltd llc llp plc limited company".split())
#: Trailing zeros of a decimal figure (``2.80``, ``40.0``), dropped before
#: figures are compared.
_TRAILING_ZEROS_RE = re.compile(rf"(?<![\d.])(\d+)\.{_NOT_A_DATE}(\d*?)0+(?![\d.]?\d)")


@dataclass
class Evidence:
    """One numbered piece of evidence a tool returned.

    ``n`` is the number an answer cites as ``[n]``. Numbers run across all
    tools of one session, so a citation is unambiguous whichever tool
    produced it.
    """

    n: int
    tool: str
    kind: str
    content: str
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n": self.n,
            "tool": self.tool,
            "kind": self.kind,
            "content": self.content,
        }
        if self.source:
            out["source"] = self.source
        if self.metadata:
            out["metadata"] = self.metadata
        return out


class EvidenceLedger:
    """A session's numbered evidence, shared by every tool call.

    Numbers only grow; once ``capacity`` items are held the oldest are
    dropped, so a long session keeps bounded memory.
    """

    def __init__(self, capacity: int = DEFAULT_LEDGER_CAPACITY) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._items: OrderedDict[int, Evidence] = OrderedDict()
        self._next = 1
        self._common: tuple[int, frozenset[str]] = (0, frozenset())

    def add(
        self,
        *,
        tool: str,
        kind: str,
        content: str,
        source: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Evidence:
        ev = Evidence(
            n=self._next,
            tool=tool,
            kind=kind,
            content=content,
            source=source,
            metadata=dict(metadata or {}),
        )
        self._next += 1
        self._items[ev.n] = ev
        while len(self._items) > self._capacity:
            self._items.popitem(last=False)
        return ev

    def get(self, n: int) -> Evidence | None:
        return self._items.get(n)

    def snapshot(self) -> EvidenceLedger:
        """A copy holding the same items and numbering, for reading while
        this ledger keeps taking new evidence."""
        copy = EvidenceLedger(self._capacity)
        copy._items = OrderedDict(self._items)
        copy._next = self._next
        copy._common = self._common
        return copy

    @property
    def next_number(self) -> int:
        """The number the next item will get."""
        return self._next

    def discard(self, numbers: Iterable[int]) -> None:
        """Forget items, e.g. ones cut from a result the agent never saw."""
        for n in numbers:
            if self._items.pop(n, None) is not None:
                self._common = (0, frozenset())

    def common_words(self) -> frozenset[str]:
        """Words the evidence writes in lower case: ordinary words, not names."""
        if self._common[0] != self._next:  # numbers only grow: a new one means new items
            words = frozenset(
                w for ev in self._items.values() for w in re.findall(r"(?<!\w)[a-z]+", ev.content)
            )
            self._common = (self._next, words)
        return self._common[1]

    @property
    def items(self) -> list[Evidence]:
        return list(self._items.values())

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, n: object) -> bool:
        return n in self._items


@dataclass
class UnsupportedClaim:
    """A cited sentence naming figures or names its cited evidence lacks.

    Attributes:
        sentence: The sentence as written, with its markers.
        missing: The figures and names found in no evidence it cites.
    """

    sentence: str
    missing: list[str] = field(default_factory=list)


@dataclass
class GroundedAnswer:
    """An answer after its citations were checked.

    Attributes:
        answer: The answer with markers that match no evidence removed.
        grounded: Whether the answer cites at least one real piece of evidence.
        reason: ``"cited"``, ``"no_citations"``, ``"invalid_citations"`` or
            ``"empty"``.
        cited: Evidence numbers the answer cites that exist, in first-use order.
        invalid: Cited numbers that matched no evidence (removed from ``answer``).
        uncited: Sentences stating a figure or a name with no ``[n]`` of their
            own. Checked only on a grounded answer; does not change ``grounded``.
        unsupported: Cited sentences whose figures or names appear in none of
            the evidence they cite. Does not change ``grounded`` either.
    """

    answer: str
    grounded: bool
    reason: str
    cited: list[int] = field(default_factory=list)
    invalid: list[int] = field(default_factory=list)
    uncited: list[str] = field(default_factory=list)
    unsupported: list[UnsupportedClaim] = field(default_factory=list)

    def citations(self, ledger: EvidenceLedger) -> list[Evidence]:
        return [ev for n in self.cited if (ev := ledger.get(n)) is not None]


def _marker_numbers(body: str, valid: set[int] | EvidenceLedger | None = None) -> list[int] | None:
    """The numbers a marker cites, ranges expanded; ``None`` when it is not a
    citation (``[0]``, a backwards range, one longer than ``_MAX_RANGE``, or
    only numbers of four or more digits ``valid`` never numbered, such as a year)."""
    numbers: list[int] = []
    for part in re.split(r"[,;]", body):
        ends = [int(x) for x in re.split(r"[-–]", part)]
        if len(ends) == 2 and not 0 < ends[1] - ends[0] < _MAX_RANGE:
            return None
        numbers.extend(range(ends[0], ends[-1] + 1))
    if _names_a_year(body, valid):
        return None
    return None if numbers == [0] else numbers


def _names_a_year(body: str, valid: set[int] | EvidenceLedger | None) -> bool:
    """Whether every number in a marker has four or more digits and ``valid``
    never numbered it (``[2024]``, ``[2023, 2024]``). A marker that mixes in a
    citation (``[3, 2024]``) is a citation list, whose unknown members are
    reported as invalid. A number the ledger gave out and has since dropped is
    still a citation, of evidence no longer held."""

    def unissued(n: int) -> bool:
        if n < 1000:
            return False
        if isinstance(valid, EvidenceLedger):
            return n >= valid._next
        return valid is None or n not in valid

    numbers = [int(x) for x in re.findall(r"\d+", body)]
    return bool(numbers) and all(unissued(n) for n in numbers)


def _lines(text: str) -> list[tuple[int, int]]:
    """Start and end of each line, without its line ending (LF, CRLF or CR)."""
    out: list[tuple[int, int]] = []
    start = 0
    for end in _LINE_END_RE.finditer(text):
        out.append((start, end.start()))
        start = end.end()
    out.append((start, len(text)))
    return out


def _indent(s: str, i: int) -> int:
    """Index of the first non-space character of ``s`` at or after ``i``."""
    n = len(s)
    while i < n and s[i] == " ":
        i += 1
    return i


def _fence_open(s: str, i: int, limit: int) -> tuple[str, int, int] | None:
    """The fence character, run length and indent when ``s`` opens a fence at ``i``."""
    j = _indent(s, i)
    if j - i > limit or j >= len(s) or s[j] not in "`~":
        return None
    char = s[j]
    k = j
    while k < len(s) and s[k] == char:
        k += 1
    if k - j < 3 or (char == "`" and s.find("`", k) != -1):
        return None
    return char, k - j, j - i


def _tab_in(raw: str, start: int, end: int) -> bool:
    """Whether a tab of ``raw`` covers any of its expanded columns ``start``-``end``."""
    col = 0
    for ch in raw:
        if col >= end:
            break
        stop = col + 4 - col % 4 if ch == "\t" else col + 1
        if ch == "\t" and stop > start:
            return True
        col = stop
    return False


def _paragraph_fence_limit(raw: str, s: str, i: int) -> int:
    """Indent a fence may have to interrupt a paragraph: three columns, or one tab."""
    j = _indent(s, i)
    return 4 if j - i == 4 and _tab_in(raw, i, j) else 3


def _list_interrupts(s: str, marker: re.Match[str], last: int) -> bool:
    """Whether a list item may interrupt a paragraph: it is not empty, and an
    ordered one starts at 1."""
    token = marker.group()
    return _indent(s, marker.end()) < last and (token in "-+*" or int(token[:-1]) == 1)


def _starts_block(s: str, raw: str, i: int, last: int, tail: int) -> bool:
    """Whether the rest of ``s`` from ``i`` interrupts a paragraph."""
    j = _indent(s, i)
    if j >= last or _fence_open(s, i, _paragraph_fence_limit(raw, s, i)) is not None:
        return True
    if j - i > 3:
        return False
    marker = _LIST_MARKER_RE.match(s, j)
    return (
        s[j] == ">"
        or _is_thematic_break(s, j, tail)
        or (marker is not None and _list_interrupts(s, marker, last))
        or _HEADING_RE.match(s, j) is not None
    )


def _is_thematic_break(s: str, j: int, tail: int) -> bool:
    """Whether ``s`` from ``j`` is a thematic break (``- - -``, ``***``).

    ``tail`` starts the line's longest suffix made of its last non-space
    character and spaces, so a position before it is never a break.
    """
    return j >= tail and s[j] in "-*_" and s.count(s[j], j) >= 3


def _code_spans(text: str) -> list[tuple[int, int]]:
    """Start and end of each fenced code block and inline code span.

    Lines are read once, keeping the open blockquotes and list items as
    CommonMark does. A fence opens at the start of a line's content (after its
    container markers) and closes on a line holding only a run of the same
    character at least as long as the opener, so a ```` block may hold ```
    lines and a run in the middle of a line opens or closes nothing. A
    backtick fence has no backtick on its opening line; ```code``` is an inline
    span. A fence also ends where its blockquote or list item ends, else at the
    end of the text. Tabs count to the next multiple of four columns.
    """
    fences: list[tuple[int, int]] = []
    # Open containers, outermost first: -1 for a blockquote, else the columns
    # from a list item's parent content to its own (marker and spaces).
    containers: list[int] = []
    quotes: list[int] = []  # indexes of the blockquotes in ``containers``
    paragraph = False  # whether the innermost open block is a paragraph
    fence: tuple[int, str, int, int] | None = None  # depth, char, length, closer indent
    fence_start = prev_end = 0
    for line_start, line_end in _lines(text):
        raw = text[line_start:line_end]
        s = raw.expandtabs(4)
        last = len(s.rstrip(" "))  # the rest of the line from i is blank iff i >= last
        tail = last
        while tail > 0 and s[tail - 1] in (s[last - 1], " "):
            tail -= 1

        # Match the open containers: a blank line continues list items but
        # ends blockquotes.
        p = matched = 0
        if last == 0:
            matched = quotes[0] if quotes else len(containers)
        else:
            nb = _indent(s, 0)
            for index, column in enumerate(containers):
                if column < 0:
                    if nb - p > 3 or nb >= len(s) or s[nb] != ">":
                        break
                    p = nb + 1
                    if p < len(s) and s[p] == " ":
                        p += 1
                    nb = _indent(s, p)
                    if nb >= last:
                        # Blank after the marker: list items continue up to
                        # the next blockquote, found without walking them.
                        after = bisect.bisect_right(quotes, index)
                        matched = quotes[after] if after < len(quotes) else len(containers)
                        break
                elif nb - p >= column:
                    p += column
                else:
                    break
                matched += 1

        if fence is not None:
            depth, char, length, limit = fence
            if matched >= depth:
                j = _indent(s, p)
                k = j
                while k < len(s) and s[k] == char:
                    k += 1
                if j - p <= limit and k - j >= length and k >= last:
                    fences.append((fence_start, line_end))
                    fence = None
                prev_end = line_end
                continue
            fences.append((fence_start, prev_end))
            fence = None
            paragraph = False

        if matched < len(containers):
            if paragraph and p < last and not _starts_block(s, raw, p, last, tail):
                prev_end = line_end  # a lazy continuation of the open paragraph
                continue
            del containers[matched:]
            while quotes and quotes[-1] >= matched:
                quotes.pop()
            paragraph = False

        # Open new containers.
        while True:
            j = _indent(s, p)
            if j >= last or j - p > 3 or _is_thematic_break(s, j, tail):
                break
            if s[j] == ">":
                quotes.append(len(containers))
                containers.append(-1)
                p = j + 1
                if p < len(s) and s[p] == " ":
                    p += 1
            else:
                marker = _LIST_MARKER_RE.match(s, j)
                if marker is None or (paragraph and not _list_interrupts(s, marker, last)):
                    break
                e = marker.end()
                k = _indent(s, e)
                content = e + 1 if k >= last or k - e >= 5 else k
                containers.append(content - p)
                p = content
            paragraph = False

        j = _indent(s, p)
        # Fences are read leniently, as the earlier patterns did: indented by
        # four or more columns when no paragraph is open, and by one tab right
        # after a paragraph line.
        limit = _paragraph_fence_limit(raw, s, p) if paragraph else len(s)
        opener = _fence_open(s, p, limit)
        if opener is not None:
            char, length, indent = opener
            fence = (len(containers), char, length, max(3, indent))
            fence_start = line_start
            paragraph = False
        elif j >= last or (
            j - p <= 3 and (_HEADING_RE.match(s, j) or _is_thematic_break(s, j, tail))
        ):
            paragraph = False
        elif j - p > 3 and not paragraph:
            paragraph = False  # an indented code line
        else:
            paragraph = True
        prev_end = line_end
    if fence is not None:
        fences.append((fence_start, len(text)))

    spans: list[tuple[int, int]] = []
    prose_start = 0
    for fence_start, fence_end in [*fences, (len(text), len(text))]:
        spans.extend(m.span() for m in _INLINE_CODE_RE.finditer(text, prose_start, fence_start))
        spans.append((fence_start, fence_end))
        prose_start = fence_end
    spans.pop()
    return spans


def _clean_markers(text: str, valid: set[int] | EvidenceLedger) -> tuple[str, list[int], list[int]]:
    cited: dict[int, None] = {}
    invalid: dict[int, None] = {}

    def replace(match: re.Match[str]) -> str:
        numbers = _marker_numbers(match.group(1), valid)
        if numbers is None:
            return match.group(0)
        keep: list[int] = []
        for n in numbers:
            if n in valid:
                keep.append(n)
                cited[n] = None
            else:
                invalid[n] = None
        if keep == numbers and re.search(r"[-–]", match.group(1)):
            return match.group(0)  # a range that is all valid stays as written
        return f"[{', '.join(str(n) for n in keep)}]" if keep else _REMOVED

    # Code (fenced blocks, inline spans) is kept verbatim: odd pieces of the
    # split are code, even pieces are prose.
    pieces: list[str] = []
    codes: list[str] = []
    start = 0
    for code_start, code_end in _code_spans(text):
        pieces.append(text[start:code_start])
        codes.append(text[code_start:code_end])
        start = code_end
    pieces.append(text[start:])
    out: list[str] = []
    for i, prose in enumerate(pieces):
        out.append(_MARKER_RE.sub(replace, prose.replace(_REMOVED, "")))
        if i < len(codes):
            out.append(codes[i])
    cleaned = "".join(out)

    # Tidy only where a marker was removed: "word [9]." -> "word.",
    # "a [9] b" -> "a b". Whitespace anywhere else is left as written.
    def tidy(match: re.Match[str]) -> str:
        after = cleaned[match.end() : match.end() + 1]
        if not after or after in ".,;:!?\n":
            return ""
        return " " if (match.group(1) or match.group(2)) else ""

    if _REMOVED in cleaned:
        # Anchored at the start of a whitespace run, so a long run of spaces
        # is scanned once rather than once per space.
        cleaned = re.sub(
            rf"(?<![ \t])([ \t]*){_REMOVED}(?:[ \t]*{_REMOVED})*([ \t]*)", tidy, cleaned
        )
    return cleaned.strip(), list(cited), list(invalid)


def states_a_gap(text: str) -> bool:
    """Whether ``text`` says the evidence lacks something ("not found")."""
    return _GAP_RE.search(text) is not None


def ground_answer(answer: str, ledger: EvidenceLedger) -> GroundedAnswer:
    """Check ``answer``'s ``[n]`` citations against ``ledger``.

    Markers that match no evidence are removed from the returned text. The
    answer is grounded when it cites at least one real piece of evidence.
    The check is that the answer rests on evidence, not that every sentence
    carries a citation.
    """
    raw = (answer or "").strip()
    if not raw:
        return GroundedAnswer("", False, "empty")
    cleaned, cited, invalid = _clean_markers(raw, ledger)
    if cited:
        uncited, unsupported = _check_claims(cleaned, ledger)
        return GroundedAnswer(cleaned, True, "cited", cited, invalid, uncited, unsupported)
    reason = "invalid_citations" if invalid else "no_citations"
    return GroundedAnswer(cleaned, False, reason, cited, invalid)


def _sentences(text: str) -> list[str]:
    """Split prose into sentences, one line (bullet, paragraph) at a time.

    A marker written after the full stop (``x. [1]``) stays with its sentence.
    Code is blanked out first: it is neither a claim nor a citation.
    """
    prose: list[str] = []
    prose_start = 0
    for code_start, code_end in _code_spans(text):
        prose.extend((text[prose_start:code_start], " "))
        prose_start = code_end
    prose.append(text[prose_start:])
    out: list[str] = []
    for line in "".join(prose).splitlines():
        line = _LINE_PREFIX_RE.sub("", line).replace("**", "").replace("__", "").strip()
        line = _GLUED_END_RE.sub(r"\1 \2 ", line)
        pieces: list[str] = []
        for piece in _merge_abbreviations(_SENTENCE_END_RE.split(line)):
            lead = _LEADING_MARKERS_RE.match(piece)
            if lead and pieces:
                pieces[-1] = f"{pieces[-1]} {lead.group(0).strip()}"
                piece = piece[lead.end() :]
            if piece.strip():
                pieces.append(piece.strip())
        out.extend(pieces)
    return out


def _merge_abbreviations(pieces: list[str]) -> list[str]:
    """Join a piece that ends with an abbreviation to the piece after it."""
    out: list[str] = []
    for piece in pieces:
        # ``Inc. [1] Next`` ends a sentence: the marker closes the piece before.
        if out and _ABBREVIATION_END_RE.search(out[-1]) and not _LEADING_MARKERS_RE.match(piece):
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def _claim_terms(sentence: str, common: frozenset[str] = frozenset()) -> list[str]:
    """The figures and names a sentence states, in order, without repeats.

    A name is a run of capitalised words ("Corvane Systems"). A sentence's
    capitalised first word counts too when the sentence names something
    else ("Globex acquired Initech") or starts a run ("Corvane Systems
    ships"), unless it is an opener such as "The" or "However"; a word
    ``common`` holds (written in lower case elsewhere) only counts as the
    start of a run. Alone in its sentence ("Penalty: 2% a week", "Version
    2.8 ships") it is taken as an ordinary word.
    """
    terms: list[str] = []
    for match in _FIGURE_RE.finditer(_mark_signs(sentence)):
        figure = match.group().replace(_MINUS, "-")
        if figure not in terms:
            terms.append(figure)
    words = [re.sub(r"['’]s$", "", w).strip("'’-") for w in _WORD_RE.findall(sentence)]
    run: list[str] = []
    for i, word in enumerate(words):
        capital = word[:1].isupper()
        if i == 0 and capital:
            follows = len(words) > 1 and words[1][:1].isupper()
            names_more = any(w[:1].isupper() and len(w) >= 3 for w in words[2:])
            ordinary = word.lower() in common
            capital = word not in _OPENERS and (follows or (names_more and not ordinary))
        if capital:
            run.append(word)
            continue
        if run and " ".join(run) not in terms and any(len(w) >= 3 for w in run):
            terms.append(" ".join(run))
        run = []
    if run and " ".join(run) not in terms and any(len(w) >= 3 for w in run):
        terms.append(" ".join(run))
    return terms


def _mark_signs(text: str) -> str:
    """Signs as one mark next to the digits: :data:`_MINUS` for ``-5`` and
    ``-$5``, :data:`_EITHER` for ``+/-5`` and ``minus 5``. A sign that can be
    read two ways is kept, so a word (``The Minus 5``) still matches."""
    return _SIGN_RE.sub(
        lambda m: (m["either"] or "") + m["currency"] + (_EITHER if m["either"] else _MINUS), text
    )


def _drop_trailing_zeros(text: str) -> str:
    """``2.80`` -> ``2.8`` and ``40.0`` -> ``40``, so equal figures compare equal."""
    return _TRAILING_ZEROS_RE.sub(lambda m: m[1] + (f".{m[2]}" if m[2] else ""), text)


def _normalise_evidence(content: str) -> str:
    """Evidence text as :func:`_in_evidence` reads it: lower-case, straight
    quotes, marked minus signs, no thousands separators, no trailing zeros on
    decimals."""
    text = _mark_signs(content.lower().translate(_QUOTES))
    # A thousands separator is dropped even when a unit follows it at once
    # ("10,000km"): a word boundary after the group is not required, only that
    # the group is exactly three digits ("1,2345" keeps its comma).
    return _drop_trailing_zeros(re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text))


def _date_in_evidence(date: re.Match[str], text: str) -> bool:
    """A date must appear with its parts in the same order, whatever the
    separator or zero padding. A year-last date (``01/02/2024``) does not say
    which part is the month, so it matches either reading."""
    year, _, *parts = date.groups()
    if year not in text:
        return False
    first, second = (rf"0?{int(part)}" for part in parts)
    orders = ((year, first, second), (first, second, year), (second, first, year))
    return any(
        re.search(rf"{_DATE_START}{'[-/.]'.join(o)}(?!\.?\d)", text) is not None for o in orders
    )


def _in_evidence(term: str, text: str) -> bool:
    """A figure must appear as a number with the same sign (``2.8`` matches
    ``2.80``, ``-5`` does not match ``5``) unless either text leaves the sign
    open (:data:`_EITHER`), and a date in the same order. A name
    must have every word of three or more letters in the text as a whole
    word ("Corvane Systems" needs both; "Smith" alone still needs "smith"),
    except a company's legal form at its end ("Acme Corporation" matches
    "Acme Corp."). Case is ignored; ``text`` is normalised by
    :func:`_normalise_evidence`."""
    # A plain substring test first: it rules out most terms much faster.
    if date := _DATE_RE.fullmatch(term):
        return _date_in_evidence(date, text)
    digits = term.lstrip(f"-{_EITHER}")
    if digits[:1].isdigit():
        if term.startswith("-"):
            before = f"(?<=[{_MINUS}{_EITHER}])"
        elif term.startswith(_EITHER):
            before = r"(?<![\d.])"
        else:
            before = rf"(?<![\d.{_MINUS}])"
        figure = _drop_trailing_zeros(digits.replace(",", ""))
        return figure in text and (
            re.search(rf"{before}{re.escape(figure)}(?!\d|{_MORE_DIGITS})", text) is not None
        )
    words = [w.lower() for w in term.split() if len(w) >= 3]
    while len(words) > 1 and words[-1] in _LEGAL_SUFFIXES:
        words.pop()
    return all(
        w in text and re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text) is not None for w in words
    )


def _outside_gaps(sentence: str) -> str:
    """``sentence`` without the clauses that say the evidence lacks something.

    The whole clause goes, not just the gap phrase: its subject ("who
    founded Globex") names what is missing, and is no claim. What is left
    is checked as a claim like any other sentence.
    """
    gaps = [m.span() for m in _GAP_RE.finditer(sentence)]
    kept: list[str] = []
    start = 0
    for brk in [*_CLAUSE_BREAK_RE.finditer(sentence), None]:
        end = brk.start() if brk else len(sentence)
        clause = sentence[start:end].strip()
        # A gap phrase may span a clause break; one that ends a clause
        # ("Who founded Globex is not stated, but ...") is found in the
        # clause alone.
        in_gap = any(s < end and e > start for s, e in gaps) or _GAP_RE.search(clause)
        if clause and not in_gap:
            kept.append(clause)
        if brk:
            start = brk.end()
    return " ".join(kept)


def _check_claims(answer: str, ledger: EvidenceLedger) -> tuple[list[str], list[UnsupportedClaim]]:
    """Find claims an answer does not back with what it cites.

    A claim is a sentence of three or more words stating a figure or a name;
    questions and lead-ins ending in ``:`` are not claims. A claim with no
    marker of its own is uncited. A cited claim whose figures or names are in
    none of the evidence it cites is unsupported. The check is literal, with
    no LLM: a figure written as a word ("two") counts as missing. A clause
    that says the evidence lacks something ("The graph does not say who
    founded Globex.") needs no marker; the rest of its sentence still does.
    Figures and names are checked against the cited evidence's content, not
    its source path.
    """
    uncited: list[str] = []
    unsupported: list[UnsupportedClaim] = []
    # Words written in lower case in the evidence or the answer are ordinary
    # words, not names, when they open a sentence.
    common = ledger.common_words() | frozenset(re.findall(r"(?<!\w)[a-z]+", answer))
    # Each piece of evidence is normalised once, and the text of each set of
    # cited numbers joined once, however many sentences cite them.
    normalised: dict[int, str] = {}
    joined: dict[frozenset[int], str] = {}
    found: dict[tuple[frozenset[int], str], bool] = {}
    for sentence in _sentences(answer):
        if sentence.endswith(("?", ":")):
            continue
        cites: dict[int, None] = {}
        for marker in dict.fromkeys(_MARKER_RE.findall(sentence)):
            cites.update(dict.fromkeys(_marker_numbers(marker, ledger) or []))
        numbers = list(cites)
        # A bracketed year stays in the claim as a figure; every other marker
        # (a citation, ``[0]``, a page span ``[1-200]``) is blanked.
        bare = _MARKER_RE.sub(
            lambda m: m.group(0) if _names_a_year(m.group(1), ledger) else " ", sentence
        )
        bare = " ".join(bare.translate(_QUOTES).split())
        terms = _claim_terms(bare, common)
        if not terms or len(bare.split()) < 3:
            continue
        if not numbers:
            # Only what the sentence says beside a stated gap is a claim.
            rest = _outside_gaps(bare) if _GAP_RE.search(bare) else bare
            if (
                len(uncited) < _MAX_FLAGGED
                and len(rest.split()) >= 3
                and _claim_terms(rest, common)
            ):
                uncited.append(sentence)
            continue
        key = frozenset(numbers)
        cited_text = joined.get(key)
        if cited_text is None:
            parts = []
            for n in numbers:
                if n not in normalised and (ev := ledger.get(n)) is not None:
                    normalised[n] = _normalise_evidence(ev.content)
                if n in normalised:
                    parts.append(normalised[n])
            cited_text = joined[key] = " ".join(parts)
        missing = []
        for term in terms:
            if (key, term) not in found:
                found[key, term] = _in_evidence(term, cited_text)
            shown = term.removeprefix(_EITHER)
            if not found[key, term] and shown not in missing:
                missing.append(shown)
        if missing and len(unsupported) < _MAX_FLAGGED:
            unsupported.append(UnsupportedClaim(sentence, missing))
    return uncited, unsupported
