# GraphRAG SDK — Ingestion: where a chunk names an entity, and the text around it
#
# Each mention of an entity records its spans (every place the chunk names it)
# on its MENTIONED_IN edge, with what the chunk says the entity is. That is the
# extraction model's description; when the model gave none — a chunk whose
# verification step failed keeps the NER entities, which carry none — it is the
# sentence around the spans, cut from the chunk here. Nothing here calls a
# model, so the same chunk and spans always give the same text.

from __future__ import annotations

import bisect
import itertools
import re
import unicodedata
from collections.abc import Iterable, Iterator

#: Longest text cut for one mention, in characters.
MAX_EVIDENCE_CHARS = 400
#: How far a window reaches on each side of a span when no sentence boundary is
#: closer — a table row or a PDF line without punctuation is not a sentence.
_REACH = 180
#: Joins two windows of one chunk that do not touch.
WINDOW_JOIN = " … "

# The marks that end a sentence but not a name, unlike the Latin ones ("Acme
# Inc.", "Yahoo!"): an Indic or Arabic mark followed by whitespace, or a CJK
# mark, which needs none. The marks and closing quotes or brackets right after
# a CJK mark belong to its sentence (！！！, 。」).
_NON_LATIN_END = r"[।॥؟۔](?=\s)|[。！？｡][。！？｡!?」』｣”’）)】》〉〕］\]｝]*"
#: Where a sentence ends, here and in the default chunker: at one of those, or
#: at a Latin mark followed by whitespace.
SENTENCE_END = r"[.!?](?=\s)|" + _NON_LATIN_END

# A sentence ends at SENTENCE_END; at a blank line; or at a
# line break that starts a new block (a list item, a table row, a heading). A
# single line break inside a paragraph does not end it: PDFs and e-mails wrap
# lines mid-sentence.
_END = re.compile(SENTENCE_END + r"|\n[ \t]*\n|\n(?=[ \t]*(?:[-*•|#>]|\d+[.)]\s))")
_SPAN_END = re.compile(_NON_LATIN_END)


def _sentence_window(text: str, start: int, end: int) -> tuple[int, int]:
    """The sentence holding ``text[start:end]``, at most ``_REACH`` characters
    on either side of it."""
    lo_limit = max(0, start - _REACH)
    hi_limit = min(len(text), end + _REACH)
    # A span that touches a sentence's end mark belongs to that sentence, so
    # look for its boundaries from where the mark starts.
    head, tail = start, end
    for m in _SPAN_END.finditer(text, lo_limit, hi_limit):
        if m.start() < start < m.end():
            head = m.start()
        if m.start() < end <= m.end():
            tail = m.start()
    lo = lo_limit
    for m in _END.finditer(text, lo_limit, head):
        lo = m.end()
    if lo == lo_limit and lo > 0 and not text[lo - 1].isspace():
        # No boundary in reach: start at a word, not inside one.
        while lo < start and not text[lo].isspace():
            lo += 1
    while lo < start and text[lo].isspace():
        lo += 1
    if lo < start:
        line_lo, line_hi = _line_at(text, lo)
        if lo == line_lo and _TABLE_SEPARATOR.match(text[line_lo:line_hi]):
            # A table's separator line ("--- | ---") is markup, not a row, so
            # the window starts at the row under it and the header above it.
            lo = min(start, line_hi + 1)
    hi = hi_limit
    m = _END.search(text, tail, hi_limit)
    if m:
        hi = m.end() if text[m.start()] != "\n" else m.start()
    elif hi < len(text):
        while hi > end and not text[hi - 1].isspace():
            hi -= 1
    line_lo, line_hi = _line_at(text, start)
    if _in_table(text, line_lo, line_hi):
        # A table row is cut at its line, whatever its pipes and the rows or
        # separator around it.
        lo, hi = max(lo, line_lo), min(hi, line_hi)
    return lo, max(hi, end)


_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _line_at(text: str, pos: int) -> tuple[int, int]:
    lo = text.rfind("\n", 0, pos) + 1
    hi = text.find("\n", pos)
    return lo, len(text) if hi < 0 else hi


# A heading or a list item ends a table, even with a pipe in it.
_NOT_A_ROW = re.compile(r"^\s*(?:#|[-*+•]\s|\d+[.)]\s)")


def _is_table_row(line: str) -> bool:
    """Whether a line can be a Markdown table row. The leading pipe is
    optional, so ``Name | Role`` heads a table just as ``| Name | Role |``
    does."""
    return "|" in line and not _NOT_A_ROW.match(line)


def _cells(line: str) -> int:
    line = line.strip()
    # An escaped pipe (`\|`) is cell content, not a column break.
    return len(re.split(r"(?<!\\)\|", line.removeprefix("|").removesuffix("|")))


def _heads_table(text: str, line_lo: int, line_hi: int) -> bool:
    """Whether the line ``text[line_lo:line_hi]`` has a separator right below it
    with its own number of cells. A pipe-free rule ("---") below a table ends
    it; it does not make the table's last row a header."""
    if line_hi >= len(text):
        return False
    next_lo, next_hi = _line_at(text, line_hi + 1)
    sep = text[next_lo:next_hi]
    if "|" not in sep or not _TABLE_SEPARATOR.match(sep):
        return False
    return _cells(sep) == _cells(text[line_lo:line_hi])


def _table_header(text: str, pos: int) -> tuple[int, int] | None:
    """The header line of the markdown table whose row holds ``pos``, when
    ``pos`` is on a table row below the header. A row alone ("| AOI | 5 of 24 |
    pass |") does not say what its cells are; its header does."""
    lo, hi = _line_at(text, pos)
    if not _is_table_row(text[lo:hi]) or _TABLE_SEPARATOR.match(text[lo:hi]):
        return None
    if _heads_table(text, lo, hi):
        # A line right above a separator is a header itself, even with a
        # table above it.
        return None
    # Up the rows to the nearest separator ("|---|---|"); the line right above
    # it is the header. A line that is not a row (a blank line, a heading, a
    # list item) ends the table first.
    while lo > 0:
        prev_lo, prev_hi = _line_at(text, lo - 1)
        if not _is_table_row(text[prev_lo:prev_hi]):
            return None
        if _TABLE_SEPARATOR.match(text[prev_lo:prev_hi]):
            if prev_lo == 0:
                return None
            head_lo, head_hi = _line_at(text, prev_lo - 1)
            if _is_table_row(text[head_lo:head_hi]) and _heads_table(text, head_lo, head_hi):
                return head_lo, head_hi
            return None
        lo = prev_lo
    return None


def _in_table(text: str, line_lo: int, line_hi: int) -> bool:
    """Whether the line ``text[line_lo:line_hi]`` is a row or the header of a
    markdown table."""
    if _table_header(text, line_lo) is not None:
        return True
    return _is_table_row(text[line_lo:line_hi]) and _heads_table(text, line_lo, line_hi)


def _with_table_headers(text: str, windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    headers = [h for lo, _hi in windows if (h := _table_header(text, lo)) is not None]
    return windows + headers


def _merge(windows: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(windows):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _render(text: str, windows: list[tuple[int, int]], max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    parts = [" ".join(text[lo:hi].split()) for lo, hi in windows]
    joined = WINDOW_JOIN.join(p for p in parts if p)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
    return joined


def evidence_text(
    text: str, spans: Iterable[tuple[int, int]], *, max_chars: int = MAX_EVIDENCE_CHARS
) -> str:
    """The sentence around each span of ``text``, overlapping sentences merged,
    whitespace collapsed, capped at ``max_chars``. Empty when no span lies
    inside ``text``."""
    windows = [_sentence_window(text, s, e) for s, e in spans if 0 <= s < e <= len(text)]
    if not windows:
        return ""
    return _render(text, _merge(_with_table_headers(text, windows)), max_chars)


# Scripts written without spaces between words: a name inside a longer run of
# them is still the name (杭州 in 在杭州成立), so no word boundary is asked for.
_UNSPACED_SCRIPTS = (
    "CJK",
    "HIRAGANA",
    "KATAKANA",
    "HALFWIDTH KATAKANA",
    "THAI",
    "LAO",
    "KHMER",
    "MYANMAR",
    "TIBETAN",
)


def _word_char(c: str) -> bool:
    """A letter, digit or combining mark (an accent written apart, a Devanagari
    vowel sign), or ``_``."""
    return c == "_" or unicodedata.category(c)[0] in "LNM"


def _script(c: str, *prefixes: str) -> bool:
    return unicodedata.name(c, "").startswith(prefixes)


# Korean writes a name's particles and copula endings onto it, as one word:
# 서울에서, 서울에서는, Samsung은, 서울이다. Up to three in a row. Any other
# Hangul after a name makes a longer word (서울대학교, Samsung전자).
_KOREAN_PARTICLES = (
    "이 가 은 는 을 를 의 에 에서 에게 에게서 께 께서 한테 한테서 로 으로 로서 으로서 로써 "
    "으로써 와 과 랑 이랑 하고 도 만 까지 부터 처럼 보다 마다 조차 마저 밖에 뿐 나 이나 든 "
    "이든 며 이며 다 이다 입니다 였다 이었다 고 이고 인 인데 라고 이라고 라는 이라는 란 이란 "
    "예요 이에요 지만 이지만"
).split()
_PARTICLES = re.compile(
    "(?:" + "|".join(sorted(_KOREAN_PARTICLES, key=len, reverse=True)) + "){1,3}"
)


def _one_word(outside: str, inside: str) -> bool:
    """Whether a match's edge character ``inside`` and its neighbour
    ``outside`` read as one word, so the match is cut out of a longer one
    ("us" in "business", ".NET" in "ASP.NET", "C++" in "C++11", "Cafe" before
    a separate accent). Never where either is of a script without spaces."""
    if not _word_char(outside):
        return False
    return not (_script(outside, *_UNSPACED_SCRIPTS) or _script(inside, *_UNSPACED_SCRIPTS))


def is_whole_word(text: str, start: int, end: int) -> bool:
    """Whether ``text[start:end]`` is not part of a longer word ("US" is in
    "the US." but not in "business", nor "Al" in "Algorithm"). Hangul right
    after it must be Korean particles on the name (``_KOREAN_PARTICLES``)."""
    if not 0 <= start < end <= len(text):
        return False
    if start > 0 and _one_word(text[start - 1], text[start]):
        return False
    if end < len(text) and _script(text[end], "HANGUL"):
        run = end
        while run < len(text) and _script(text[run], "HANGUL"):
            run += 1
        return _PARTICLES.fullmatch(text, end, run) is not None
    return not (end < len(text) and _one_word(text[end], text[end - 1]))


def _folded_spans(text: str, name: str) -> Iterator[tuple[int, int]]:
    """Every (possibly overlapping) occurrence of ``name`` in ``text`` when both
    are case folded, as spans of the original ``text``."""
    needle = name.casefold()
    # Folding can change a length ("ß" -> "ss"), so an index into the folded
    # text is mapped back through the folded offset where each character ends.
    # A match that starts or ends inside one character's folding is no match.
    ends = list(itertools.accumulate(len(c.casefold()) for c in text))
    folded = "".join(c.casefold() for c in text)
    at = {0: 0} | {end: i + 1 for i, end in enumerate(ends)}
    pos = folded.find(needle)
    while pos != -1:
        start, end = at.get(pos), at.get(pos + len(needle))
        if start is not None and end is not None:
            yield start, end
        pos = folded.find(needle, pos + 1)


def find_spans(text: str, name: str) -> list[tuple[int, int]]:
    """Every occurrence of ``name`` in ``text`` as a whole word
    (:func:`is_whole_word`), whatever its case, none overlapping another.

    A name written with capitals is not found all-lowercase when it is found
    otherwise ("Apple" and "APPLE" the company, not "apple" the fruit); a name
    in capitals never is ("US" is not the pronoun "us", while "NASA" is found
    as "Nasa"). Where two occurrences overlap, the one written as the name is
    kept. Case is compared by Unicode case folding, so "I" is not the Turkish
    dotless "ı"."""
    name = name.strip()
    if not name:
        return []
    found = [(s, e) for s, e in _folded_spans(text, name) if is_whole_word(text, s, e)]
    if any(c.isupper() for c in name):
        cased = [(s, e) for s, e in found if not text[s:e].islower()]
        found = cased if cased or name.isupper() else found
    # ``found`` is in text order. The occurrences written as the name are
    # kept first (none overlapping the one before), then the others that
    # overlap neither one of those nor the other kept before them.
    exact: list[tuple[int, int]] = []
    for s, e in found:
        if text[s:e] == name and (not exact or exact[-1][1] <= s):
            exact.append((s, e))
    other: list[tuple[int, int]] = []
    for s, e in found:
        if text[s:e] == name or (other and other[-1][1] > s):
            continue
        i = bisect.bisect_left(exact, (s, e))
        if (i == 0 or exact[i - 1][1] <= s) and (i == len(exact) or exact[i][0] >= e):
            other.append((s, e))
    return sorted(exact + other)


def flat_spans(spans: Iterable[tuple[int, int]]) -> list[int]:
    """Spans as one flat list of ints, ``[start, end, start, end, ...]`` — the
    form a graph property can hold (a list of primitives)."""
    out: list[int] = []
    seen: set[tuple[int, int]] = set()
    for s, e in spans:
        pair = (int(s), int(e))
        if pair not in seen:
            seen.add(pair)
            out += [pair[0], pair[1]]
    return out
