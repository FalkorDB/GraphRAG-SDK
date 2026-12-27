# GraphRAG SDK — Storage: near-miss identity
#
# Finding entities that are probably the same thing but did not merge, because
# the exact phase groups by canonical name, real sources do not always agree on
# spelling in ways it can unify, and the judge did not merge them. An HR export
# says "Maya Ellison"; the board review says "M. Ellison"; the graph keeps two
# people, one holding her age and the other holding what she did, and every
# question that needs both comes back wrong.
#
# This module only *finds* pairs. It never merges. See the note on recall below.

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# Suffixes that name a company's legal form rather than the company. Dropped
# from the tail only: "Group" is noise in "Kestrel Grid Group" and is the whole
# name in "Group".
_LEGAL_SUFFIXES: frozenset[str] = frozenset(
    {
        "ab",
        "ag",
        "as",
        "asa",
        "bv",
        "co",
        "company",
        "corp",
        "corporation",
        "gmbh",
        "group",
        "holding",
        "holdings",
        "inc",
        "incorporated",
        "kk",
        "limited",
        "llc",
        "llp",
        "ltd",
        "nv",
        "oy",
        "plc",
        "pte",
        "pty",
        "sa",
        "sarl",
        "spa",
        "srl",
    }
)

# The subset of the above that is safe to strip when the answer DELETES A NODE.
#
# _LEGAL_SUFFIXES serves why_same, which only reports: over-stripping there costs
# a reader one line. canonical_key drives an irreversible merge, so it gets this
# shorter list instead. Every word left out — group, holding, holdings, spa, co,
# company — is an ordinary English word that routinely carries meaning rather
# than marking a legal form. Stripping them merged a parent company into its
# subsidiary: "Sony Group Corporation" into "Sony Corporation", "Roche Holding
# AG" into "Roche AG", "Blue Man Group" into "Blue Man", and the real surname
# "Lucio Co" into "Lucio". Those are separate legal entities and separate people.
_MERGE_SAFE_SUFFIXES: frozenset[str] = frozenset(
    {
        "ab",
        "ag",
        "as",
        "asa",
        "bv",
        "corp",
        "corporation",
        "gmbh",
        "inc",
        "incorporated",
        "kk",
        "limited",
        "llc",
        "llp",
        "ltd",
        "nv",
        "oy",
        "plc",
        "pte",
        "pty",
        "sa",
        "sarl",
        "srl",
    }
)

# Written short in one source and long in another. Expanded before comparison so
# "Acme Corp" and "Acme Corporation" normalise to the same tokens.
_ABBREVIATIONS: dict[str, str] = {
    "co": "company",
    "corp": "corporation",
    "inc": "incorporated",
    "intl": "international",
    "ltd": "limited",
    "mfg": "manufacturing",
    "natl": "national",
    "svcs": "services",
    "tech": "technology",
    "univ": "university",
}

# Unicode-aware on purpose. An ASCII-only class ([^A-Za-z0-9]) treats every
# accented letter as a separator, which collapses "Müller" and "Möller" — two
# real and different surnames — onto one key, and reduces any name with no Latin
# characters at all ("日本電力", "Газпром") to the empty string, putting every
# such name in a single group. Both are wrong merges, and a merge deletes a node.
_WORD = re.compile(r"[\W_]+")

# Characters that join a word rather than separate it. Splitting on an apostrophe
# turns "O'Brien" into two tokens and "OBrien" into one, so the two spellings of
# one name stop matching; dropping it first makes them agree.
_JOINERS = re.compile(r"['’ʼ]")

# Read aloud the same way, written either way.
_SYMBOL_WORDS = {"&": " and ", "+": " and ", "@": " at "}

# Every combining mark. Python's \w leaves out most of them, the vowel signs of
# Hindi, Thai and Bengali included, so the patterns below have to name them.
_MARKS = "".join(ch for ch in map(chr, range(0x20000)) if unicodedata.category(ch)[0] == "M")

# A symbol glued to the end of a word is part of the name, not punctuation
# between names: C# is not C, A+ is not A, C++ is neither. Splitting on it gave
# all of them the key of the bare letter and merged three languages into one
# node. Read aloud as the word, so "C sharp" and "C#" still agree. A word may end
# in a mark that _fold keeps: "ド#" is not "ド".
_GLUED_SYMBOLS = (
    (re.compile(rf"(?<=[\w{_MARKS}])\+\+(?!\w)"), " plus plus"),
    (re.compile(rf"(?<=[\w{_MARKS}])\+(?!\w)"), " plus"),
    (re.compile(rf"(?<=[\w{_MARKS}])#(?!\w)"), " sharp"),
)


def _uninvert(text: str) -> str:
    """Turn a single ``Surname, Given`` into ``Given Surname``.

    One comma is explicit evidence that a name was written back-to-front, which
    a bare reordering is not — see the note in :func:`canonical_key` on why word
    order is otherwise preserved. Skipped when the tail is a legal form, so
    ``Acme, Inc.`` keeps its suffix in the position the suffix rule looks for.
    """
    head, comma, tail = text.partition(",")
    if not comma or "," in tail:
        return text
    head, tail = head.strip(), tail.strip()
    if not head or not tail:
        return text
    tail_tokens = [t for t in _WORD.split(tail) if t]
    if any(_ABBREVIATIONS.get(t, t) in _LEGAL_SUFFIXES for t in tail_tokens):
        return text
    return f"{tail} {head}"


# A dot after a letter, before a word character or closing a word, is an
# abbreviation mark and not a separator: split on it, "A.I." becomes the single
# letter "i" and "U.S. Steel" becomes "u s steel". Removed, the two spellings of
# an initialism agree ("A.I." = "AI", "L.L.C." = "LLC"). A dot followed by a
# space is left to the splitter, so "J. Doe" still tokenises as two words.
#
# A dot between two digits is not an abbreviation mark: it is a decimal point or
# a date or version separator. Removing it gave "Model 1.5" and "Model 15", or
# the dates "1.12.2020" and "11.2.2020", one key and merged them. It is kept, and
# _SEPARATOR keeps the number whole.
#
# A letter may carry a mark that _fold keeps: "बी.जे.पी." = "बीजेपी".
_ABBREVIATION_DOT = re.compile(rf"(?<=[^\W\d_]|[{_MARKS}])\.(?=\w|$)|(?<=\d)\.(?=[^\W\d_]|$)")

# _WORD, except that a dot between two digits joins them: "1.5" stays one token,
# so it cannot meet "15", "1 5" or "1-5" on one key. A mark that _fold keeps is
# part of its word: split on it, "कमल" and "कमला" are one token.
_SEPARATOR = re.compile(rf"(?:(?!(?<=\d)\.(?=\d))[^\w{_MARKS}]|_)+")

# Scripts whose marks are accents or optional vowel points, by the start of the
# Unicode name of their letters. In any other script a mark can make a different
# letter or vowel ("パリ" is Paris, "バリ" is Bali), so it is kept.
_ACCENTED_SCRIPTS = ("LATIN", "GREEK", "CYRILLIC", "ARABIC", "HEBREW")

# English only. Stripping foreign articles turned "Los Angeles" into "angeles"
# and "Le Mans" into "mans" — collisions, not variants.
_LEADING_ARTICLES = frozenset({"the", "a", "an"})


def _fold(name: str) -> str:
    """Case and diacritics folded: ``Jardín`` reads as ``jardin``.

    Only combining marks of the NFKD form are dropped, so a letter of any
    other script survives: transliterating to ASCII instead threw those letters
    away and reduced "Отдел 5" and "Кабинет 5" both to "5". A base letter is
    kept as it is, which is why "Müller" and "Möller" stay two names.

    A mark is dropped after a letter of :data:`_ACCENTED_SCRIPTS` or after
    anything that is not a letter, and kept after any other letter, where it is
    part of the spelling: "パリ" and "バリ" stay two names. A variation selector
    only picks a glyph and is always dropped.
    """
    kept: list[str] = []
    base = ""
    for ch in unicodedata.normalize("NFKD", name):
        if unicodedata.category(ch)[0] != "M":
            base = ch
        elif (
            not base.isalpha()
            or unicodedata.name(base, "").startswith(_ACCENTED_SCRIPTS)
            or "VARIATION SELECTOR" in unicodedata.name(ch, "")
        ):
            continue
        kept.append(ch)
    return "".join(kept).casefold()


def _tokens(name: str) -> list[str]:
    text = _ABBREVIATION_DOT.sub("", _JOINERS.sub("", _fold(name)))
    for glued, word in _GLUED_SYMBOLS:
        text = glued.sub(word, text)
    for symbol, word in _SYMBOL_WORDS.items():
        text = text.replace(symbol, word)
    tokens = [token for token in _SEPARATOR.split(_uninvert(text)) if token]
    # "The Guardian" and "Guardian" are one paper. A name that *is* an article
    # keeps it, so it does not vanish into the empty key.
    if len(tokens) > 1 and tokens[0] in _LEADING_ARTICLES:
        tokens = tokens[1:]
    return tokens


def _core(name: str) -> list[str]:
    """Comparable tokens: abbreviations expanded, trailing legal forms dropped."""
    expanded = [_ABBREVIATIONS.get(token, token) for token in _tokens(name)]
    while len(expanded) > 1 and expanded[-1] in _LEGAL_SUFFIXES:
        expanded.pop()
    return expanded


def _merge_core(name: str) -> list[str]:
    """Tokens for the merge path: at most ONE trailing legal form removed.

    The reporting variant pops a whole run of suffixes, which is how "Sony Group
    Corporation" lost both words and landed on "sony". Removing one is enough for
    every real spelling difference ("Kestrel Grid Ltd." / "Kestrel Grid") and
    leaves a second, meaning-bearing word where it is.
    """
    expanded = [_ABBREVIATIONS.get(token, token) for token in _tokens(name)]
    if len(expanded) > 1 and expanded[-1] in _MERGE_SAFE_SUFFIXES:
        expanded.pop()
    return expanded


def canonical_key(name: str) -> str:
    """The form two spellings of one name must share to be merged automatically.

    Case and diacritics folded, punctuation-split, abbreviation dots removed
    (``A.I.`` = ``AI``), apostrophes and ``&`` normalised, a leading English
    article dropped, ``Surname, Given`` un-inverted, abbreviations expanded,
    trailing legal forms dropped. Because both sides are reduced independently,
    the join is an equality rather than a pairwise comparison, so the order two
    sources arrive in does not change what merges.

    **Word order is deliberately preserved.** Sorting the tokens would join one
    more realistic pair (``Priya Raman`` / ``Raman, Priya``, which the comma rule
    now handles anyway) and would wrongly merge three: ``James Morgan`` with
    ``Morgan James``, ``Grace Newman`` with ``Newman Grace``, and ``Stanley
    Morgan`` with ``Morgan Stanley`` — a person and a bank. A merge is not
    reversible, so a pure reordering stays a *report* (:func:`why_same`) rather
    than becoming a merge.

    **Only one trailing legal form is removed, from a shorter list than the
    reporter uses** (:data:`_MERGE_SAFE_SUFFIXES`). Stripping a run from the full
    list merged nine realistic pairs that are separate entities, a parent company
    into its subsidiary among them. See that constant for why each word is out.

    Measured over seventeen realistic same-thing pairs and twenty-five that must
    stay apart: this merges fourteen with **zero** wrong merges. The three it does
    not reach are initial-against-full-given-name — ``M. Ellison`` and ``Maya
    Ellison`` — which no canonical form can unify without also merging every
    other M-surname person. Those are reported by :func:`why_same`, never merged,
    and so is every pair this deliberately declines to join.
    """
    return " ".join(_merge_core(name))


# The SDK's own default entity types that never name a person: every one of
# DEFAULT_ENTITY_TYPES but Person. Under these the initial rule is skipped,
# because a leading letter there is a word, not a given name: "J Records" is
# not "Jive Records" and "I-League" is not "Indonesia Super League". Measured
# on a 1,660-paragraph MuSiQue corpus, such pairs and dates were more than half
# of the report. Any other label keeps the rule: the SDK cannot know that
# "Employee" or "Author" holds no people, and a pair missed there is a silent
# wrong answer.
_NEVER_A_PERSON: frozenset[str] = frozenset(
    {
        "concept",
        "dataset",
        "date",
        "event",
        "law",
        "location",
        "method",
        "organization",
        "product",
        "technology",
    }
)


def _may_name_a_person(label: str | None) -> bool:
    """False only for a label the SDK itself defines as not a person."""
    return not label or label.strip().casefold() not in _NEVER_A_PERSON


def _is_initial(token: str) -> bool:
    return len(token) == 1 and token.isalpha()


def _abbreviates(short: list[str], full: list[str]) -> bool:
    """``short`` is ``full`` with its first given name cut to an initial.

    Letters only: "1" is a prefix of "10", which made "1 November 1950" look
    like "10 September 1950" with an initialled day. A short form drops given
    names or cuts them to initials, and may add one middle name the full form
    leaves out ("F. Scott Fitzgerald" / "Francis Fitzgerald"); more than one
    added word is not a short form, so "C. K. Schoonmaker Stone House" is no
    short form of "Custom House".
    """
    initial, given = short[0], full[0]
    if not (_is_initial(initial) and given.isalpha() and given.startswith(initial)):
        return False
    kept = set(full[1:-1])
    added = [t for t in short[1:-1] if not _is_initial(t) and t not in kept]
    return len(added) <= 1


def _initialled(a: list[str], b: list[str]) -> bool:
    """One given name written as an initial, same surname: Maya / M. Ellison."""
    if len(a) < 2 or len(b) < 2 or a[-1] != b[-1] or a[0] == b[0]:
        return False
    return _abbreviates(a, b) or _abbreviates(b, a)


def why_same(name_a: str, name_b: str, *, label: str | None = None) -> str | None:
    """Why these two names might be one thing, or ``None``.

    Tuned for **recall**, not precision, and deliberately so: a pair this misses
    is a silent wrong answer, while a pair it wrongly surfaces costs the reader
    one line to dismiss. Nothing here merges anything, so a false positive is
    cheap and a false negative is not.

    Embeddings were measured on the same question and cannot do it: over pairs
    like these, "same" scored 0.601–0.980 and "different" scored 0.706–0.930, so
    the ranges overlap and no threshold exists. At the usual 0.90 cut that is two
    of seven real matches found and one wrong merge made — and a merge is not
    reversible. ``Maya Ellison`` / ``M. Ellison`` scores 0.601, *below*
    ``Acme Corporation`` / ``Acme Industries`` at 0.930.

    The initial rule is the one exception to recall-first: it fires only where
    the letter can be a person's initial, so on letters and not under a label
    the SDK defines as not a person (``label``; ``None`` keeps the rule).
    Without that it paired dates such as "1 November 1950" and "10 September
    1950", which made up most of a report and buried the real near misses.
    """
    core_a, core_b = _core(name_a), _core(name_b)
    if not core_a or not core_b or core_a == core_b == []:
        return None
    if name_a.strip().lower() == name_b.strip().lower():
        return None  # already merged by exact matching; not a near miss

    if core_a == core_b:
        return "the same name once legal suffixes and abbreviations are normalised"
    if _may_name_a_person(label) and _initialled(core_a, core_b):
        return "the same surname, with one given name written as an initial"
    if len(core_a) > 1 and sorted(core_a) == sorted(core_b):
        return "the same words in a different order"
    return None


@dataclass(frozen=True)
class NearMiss:
    """Two entities of one label that are probably one thing and did not merge."""

    label: str
    name_a: str
    name_b: str
    id_a: str
    id_b: str
    reason: str
    #: True when exactly one side came from a declared mapping. That is the case
    #: this feature exists for — a table row and a prose mention of one thing —
    #: and the one worth showing a user first.
    bridges_a_declared_source: bool

    def __str__(self) -> str:
        return f"{self.label} {self.name_a!r} ~ {self.name_b!r} — {self.reason}"


def find_near_misses(
    entities: Iterable[dict[str, Any]],
    *,
    limit: int = 50,
    involving: Collection[str] | None = None,
) -> list[NearMiss]:
    """Pairs of same-label entities whose names probably denote one thing.

    ``entities`` are dicts with ``id``, ``name``, ``label`` and ``is_stub`` — the
    shape the deduplicator already fetches. Comparison is within a label, because
    across labels the pair is a different problem with its own report.

    When ``involving`` is given, only pairs where at least one side's ``id`` is in
    ``involving`` are considered, so ``limit`` caps relevant pairs rather than
    pairs a caller would later discard.

    Linear in the number of entities, not quadratic. :func:`why_same` accepts a
    pair on one of three grounds, and each implies something the two names
    share once reduced to their comparable tokens: the same tokens (as a set,
    which covers the reordering too), or the same surname with given names
    that start alike. So every name is filed under those two keys and only the
    names sharing a key are compared — the same pairs the all-against-all scan
    found, without the scan. Measured: 1k entities under one label took 12 s
    pairwise and 5k was skipped outright; blocked, 5k takes under a second.

    ``_MAX_PER_LABEL`` still bounds one *block*: a label where thousands of
    entities reduce to one key — a graph of Smiths — is the one shape that stays
    quadratic, and it is skipped with a warning rather than allowed to dominate
    a finalize, so an empty report for it reads as "not checked", not "clean".
    """
    if limit <= 0:
        return []
    required = set(involving) if involving is not None else None
    if required is not None and not required:
        return []

    by_label: dict[str, list[dict[str, Any]]] = {}
    for entity in entities:
        label = (entity.get("label") or "").strip()
        name = (entity.get("name") or "").strip()
        if label and name:
            by_label.setdefault(label, []).append(entity)

    found: list[NearMiss] = []
    for label, group in sorted(by_label.items()):
        if required is not None and not any(entity["id"] in required for entity in group):
            continue
        for left, right in _candidate_pairs(label, group, required=required):
            reason = why_same(left["name"], right["name"], label=label)
            if not reason:
                continue
            declared = (left.get("is_stub") is not None) != (right.get("is_stub") is not None)
            found.append(
                NearMiss(
                    label=label,
                    name_a=left["name"],
                    name_b=right["name"],
                    id_a=left["id"],
                    id_b=right["id"],
                    reason=reason,
                    bridges_a_declared_source=declared,
                )
            )
            if len(found) >= limit:
                # Sorted below anyway; stopping early keeps a pathological graph
                # from turning finalize into a report generator.
                return _ranked(found)
    return _ranked(found)


#: Above this many entities sharing one blocking key, that block is skipped.
_MAX_PER_LABEL = 5_000


def _blocking_keys(core: list[str], *, initials: bool = True) -> list[tuple[str, ...]]:
    """The keys two names must share for :func:`why_same` to accept them.

    ``("tokens", *sorted core)`` catches the same core and the same words in
    another order. ``("initial", surname, first letter)`` catches the initialled
    given name: both first tokens start with the same letter, one of them being
    that letter alone. Anything :func:`why_same` says yes to shares one of these
    with its partner, so filing under both loses nothing. The second key is left
    out where the initial rule cannot fire: under a label that names no person
    (``initials=False``), or when the first token is not all letters.
    """
    keys: list[tuple[str, ...]] = [("tokens", *sorted(core))]
    if initials and len(core) >= 2 and core[0].isalpha():
        keys.append(("initial", core[-1], core[0][0]))
    return keys


def _candidate_pairs(
    label: str,
    group: list[dict[str, Any]],
    *,
    required: set[str] | None = None,
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Pairs within ``group`` that share a blocking key, each pair once.

    When ``required`` is provided, blocks containing no required entity ID are
    skipped before any pairs are generated or stored in ``seen``, and only
    pairs where at least one side's ``id`` is in ``required`` are emitted.
    """
    blocks: dict[tuple[str, ...], list[int]] = {}
    initials = _may_name_a_person(label)
    for index, entity in enumerate(group):
        core = _core(entity["name"])
        if not core:
            continue
        for key in _blocking_keys(core, initials=initials):
            blocks.setdefault(key, []).append(index)

    seen: set[tuple[int, int]] = set()
    for key, members in sorted(blocks.items()):
        if len(members) < 2:
            continue
        required_members: set[int] | None = None
        if required is not None:
            required_members = {idx for idx in members if group[idx]["id"] in required}
            if not required_members:
                continue
        if len(members) > _MAX_PER_LABEL:
            logger.warning(
                "%s: %d entities reduce to one comparable form (%s); no probable "
                "duplicates were computed among them",
                label,
                len(members),
                " ".join(key[1:]),
            )
            continue
        if required_members is None:
            for position, left in enumerate(members):
                for right in members[position + 1 :]:
                    pair = (left, right)
                    if pair in seen:
                        continue
                    seen.add(pair)
                    yield group[left], group[right]
        else:
            for left in members:
                if left not in required_members:
                    continue
                for right in members:
                    if right == left:
                        continue
                    pair = (left, right) if left < right else (right, left)
                    if pair in seen:
                        continue
                    seen.add(pair)
                    yield group[pair[0]], group[pair[1]]


def _ranked(found: list[NearMiss]) -> list[NearMiss]:
    """A row-meets-prose pair first: that is the one this feature is about."""
    return sorted(found, key=lambda m: (not m.bridges_a_declared_source, m.label, m.name_a))
