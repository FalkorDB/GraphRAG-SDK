# GraphRAG SDK — Retrieval: Text-to-Cypher Generation
# Adapted from FalkorDB/GraphRAG-SDK upstream for the unified RELATES ontology.
# Generates read-only Cypher queries from natural language questions.
#
# Design: Uses typed entity node labels (Person, Organization, Location, etc.)
# for routing and aggregation rather than matching rel_type on RELATES edges.
# Cypher results go directly to the LLM context — NOT through the reranker.

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from typing import Any

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.exceptions import LatencyBudgetExceededError
from graphrag_sdk.core.models import RESERVED_NODE_LABELS, Ontology
from graphrag_sdk.retrieval.strategies.result_assembly import alias_list
from graphrag_sdk.utils.cypher import sanitize_cypher_label

logger = logging.getLogger(__name__)

# ── Valid labels for our graph ontology ────────────────────────────

_ENTITY_LABELS = frozenset(
    {
        "Person",
        "Organization",
        "Technology",
        "Product",
        "Location",
        "Date",
        "Event",
        "Concept",
        "Law",
        "Dataset",
        "Method",
    }
)

_STRUCTURAL_LABELS = RESERVED_NODE_LABELS | {"__Entity__"}

_ALL_LABELS = _ENTITY_LABELS | _STRUCTURAL_LABELS

_RESERVED_ENTITY_PROPS = (
    ("name", "STRING", "entity name"),
    ("description", "STRING", "entity description"),
    # Written by dedup: the names a merge folded into this entity, including
    # its name before a rename. A question may use any of them.
    ("aliases", "LIST", "other names this entity is known by (may be absent)"),
)
_RESERVED_REL_PROPS = (
    ("rel_type", "STRING", "original relation type as a string"),
    ("description", "STRING", "evidence text for the relation"),
    ("fact", "STRING", "the relation as text: (source, TYPE, target): evidence"),
    # A dedup merge moves the edge but keeps these as extracted, so they can
    # name an entity that no longer exists; the endpoints are authoritative.
    (
        "src_name",
        "STRING",
        "source name at extraction time (may be outdated; use startNode(r).name)",
    ),
    (
        "tgt_name",
        "STRING",
        "target name at extraction time (may be outdated; use endNode(r).name)",
    ),
)

# Default extraction vocabulary, shown as a hint when the ontology declares no
# relations: extraction prefers these labels but keeps others verbatim.
_COMMON_REL_TYPES_SHOWN = 31

# Columns that hold relation labels or types rather than entity names.
# A label Cypher can name without backticks.
_PLAIN_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _pattern_label(label: str) -> str:
    """``label`` as a query writes it: backtick-quoted unless a plain identifier.

    Ontology labels are not restricted (``Sales Team``), and the SDK writes
    them backtick-quoted, so ``(:Sales Team)`` would teach invalid syntax.
    """
    if _PLAIN_IDENTIFIER.fullmatch(label):
        return label
    return f"`{sanitize_cypher_label(label)}`"


def _names_a_label(label: str) -> bool:
    """Whether ``label`` is left with a name once quoted (not blank, not only backticks)."""
    try:
        sanitize_cypher_label(label)
    except ValueError:
        return False
    return True


_NON_ENTITY_COLUMNS = re.compile(
    r"(^|_)(rel|rels|relation|relationship|type|types|label|labels)(_|$|\d)"
)

_NUMERIC_TYPES = frozenset({"INTEGER", "FLOAT"})

#: Rows a generated query returns at most: a final ``LIMIT`` above it is
#: lowered to it, and a query without one gets ``LIMIT`` this.
MAX_GENERATED_ROWS = 25
#: Longest variable-length pattern (``-[*1..N]->``) a generated query may use.
MAX_GENERATED_HOPS = 5
#: Longest a generated query may run (ms), whatever the connection's own
#: ``query_timeout_ms`` says (``None`` there means no limit).
MAX_GENERATED_QUERY_MS = 10_000

#: A clause that can follow a ``LIMIT``: a ``LIMIT`` with one of these after
#: it limits an inner part of the query, not the rows it returns.
_LATER_CLAUSE = re.compile(r"\b(RETURN|WITH|MATCH|UNWIND|CALL|UNION)\b", re.IGNORECASE)
_LIMIT = re.compile(r"\bLIMIT\b", re.IGNORECASE)
_UNION = re.compile(r"\bUNION\b", re.IGNORECASE)
#: A ``:`` after a word makes it a map key (``{limit: 1}``), not a clause.
_MAP_KEY_COLON = re.compile(r"\s*:")
#: A whole number that is all of a ``LIMIT``'s expression (not ``10 * 1000``).
_WHOLE_NUMBER = re.compile(r"\s+(\d+)\b(?!\s*[-+*/%^.(\[])")
#: Where a relationship's brackets open: ``-[...]-``, ``<-[...]-``, ``-[...]->``.
#: Every opening is read, those nested in a pattern comprehension included
#: (``1 - [(a)-[*]->(b) | 1][0]``).
_RELATIONSHIP_OPEN = re.compile(r"-\s*\[")
#: A variable-length marker where a relationship has one, matched from just
#: inside its brackets: after an optional variable (any characters up to a
#: space, ``:`` or ``*``: FalkorDB 4.x accepts ``r$x``) and types
#: (``r:A|B*1..3``), followed by the properties' ``{`` (group 2) or the
#: closing ``]``. Group 1 is the range after the ``*``, read by :data:`_RANGE`.
#: A ``*`` elsewhere is arithmetic, not a path: in the properties
#: (``-[r {w: 2 * 9}]-``) or in a list after a minus (``x - [y IN l | y * 9]``).
#: Each part ends at a character the next cannot start with, so a match takes
#: linear time.
_VARIABLE_LENGTH = re.compile(r"\s*(?:[^\s*{\[\]:]+\s*)?(?::[^*{\[\]]*)?\*([^{\[\]]*)(?:(\{)|\])")
#: A range this check can read: ``*``, ``*3``, ``*1..3``, ``*..3``, ``*2..``,
#: in decimal digits. Any other (``*1..0x9``, ``*..$n``) is refused, as one
#: without an upper bound is.
_RANGE = re.compile(r"\s*(?:([0-9]+)\s*)?(?:(\.\.)\s*(?:([0-9]+)\s*)?)?")
#: What follows a relationship's brackets: ``]-`` or ``]->``.
_AFTER_RELATIONSHIP = re.compile(r"\s*-")
#: What follows a relationship's properties: its ``]``, then ``-`` or ``->``.
_AFTER_PROPERTIES = re.compile(r"\s*\]\s*-")
_BRACE = re.compile(r"[{}]")


def _closing_braces(code: str) -> dict[int, int]:
    """Where each ``{`` in ``code`` (from :func:`_code_only`) is closed: its
    position to that of its ``}``. One pass, so a query is read in linear
    time however many maps it opens."""
    pairs: dict[int, int] = {}
    open_at: list[int] = []
    for brace in _BRACE.finditer(code):
        if brace.group() == "{":
            open_at.append(brace.start())
        elif open_at:
            pairs[open_at.pop()] = brace.start()
    return pairs


_WRITE_KEYWORDS = re.compile(
    r"\b(CREATE|DELETE|DETACH|SET|REMOVE|MERGE|DROP|CALL\s+db\.idx)\b",
    re.IGNORECASE,
)

#: Strings, backticked names and comments, read left to right as FalkorDB
#: reads them: a backslash escapes a quote, only a newline ends ``//``. One
#: left open runs to the end of the query (FalkorDB refuses such a query), so
#: each is matched once and a malformed query is read in linear time.
_CYPHER_TOKENS = re.compile(
    r"'(?:[^'\\]|\\.)*(?:'|\\?\Z)"
    r'|"(?:[^"\\]|\\.)*(?:"|\\?\Z)'
    r"|`[^`]*(?:`|\Z)"
    r"|//[^\n]*"
    r"|/\*.*?(?:\*/|\Z)",
    re.DOTALL,
)
#: One of those tokens, closed.
_CLOSED_TOKEN = re.compile(
    r"'(?:[^'\\]|\\.)*'"
    r'|"(?:[^"\\]|\\.)*"'
    r"|`[^`]*`"
    r"|//.*"
    r"|/\*.*\*/",
    re.DOTALL,
)


def _left_open(cypher: str) -> bool:
    """Whether a string, backticked name or ``/*`` comment is never closed."""
    return any(not _CLOSED_TOKEN.fullmatch(m.group(0)) for m in _CYPHER_TOKENS.finditer(cypher))


def _blank_strings_and_comments(cypher: str) -> str:
    """``cypher`` with each string emptied and each comment made a space.

    A comment becomes a space, as it separates tokens (``SET/**/n.x`` is a
    ``SET``); a string is emptied so text in it (``'//'``, ``';'``) is not
    read as a comment, a keyword or a statement break.
    """

    def blank(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("/"):
            return " "
        return token if token.startswith("`") else "''"

    return _CYPHER_TOKENS.sub(blank, cypher)


def _code_only(cypher: str) -> str:
    """``cypher`` with each comment made spaces, and each string and
    backticked name ``#``, of the same length: what is left is code, at the
    same positions, so a keyword found in it (``LIMIT``) is a keyword, not a
    value or an alias such as ``AS `LIMIT```. A comment separates tokens as a
    space does; a string or name stays a token, so a clause just after one
    (``n.`name` UNION``) is not read as part of it."""

    def mask(match: re.Match[str]) -> str:
        token = match.group(0)
        return (" " if token.startswith("/") else "#") * len(token)

    return _CYPHER_TOKENS.sub(mask, cypher)


def _clauses(pattern: re.Pattern[str], code: str, pos: int = 0) -> Iterator[re.Match[str]]:
    """The matches of a keyword ``pattern`` in ``code`` (from
    :func:`_code_only`) that are clauses, not a name spelled the same: a
    property (``n.limit``, ``n {.limit}``), label or type (``:Limit``,
    ``:KNOWS|Limit``), parameter (``$limit``) or map key (``{limit: 1}``).
    No clause these patterns find follows a ``|``: a comprehension has an
    expression there, and ``FOREACH`` only update clauses."""
    for match in pattern.finditer(code, pos):
        # The whitespace before a match is its own, so this scan is linear.
        i = match.start()
        while i and code[i - 1].isspace():
            i -= 1
        if (i and code[i - 1] in ".:$|") or _MAP_KEY_COLON.match(code, match.end()):
            continue
        yield match


def _limit_rows(cypher: str, max_rows: int) -> str:
    """``cypher`` returning at most ``max_rows`` rows.

    The query's final ``LIMIT`` (one no later clause follows) is lowered to
    ``max_rows`` if it is above it. A query without one, or whose only
    ``LIMIT`` is on an inner part (``WITH n LIMIT 5 MATCH ...``), gets
    ``LIMIT max_rows`` on a line of its own, so a trailing ``//`` comment
    ends before it. A ``LIMIT`` that is not a whole number is left as is:
    :func:`validate_cypher` refuses it.
    """
    code = _code_only(cypher)
    limits = list(_clauses(_LIMIT, code))
    if limits and next(_clauses(_LATER_CLAUSE, code, limits[-1].end()), None) is None:
        count = _WHOLE_NUMBER.match(code, limits[-1].end())
        if count and int(count.group(1)) > max_rows:
            return cypher[: count.start(1)] + str(max_rows) + cypher[count.end(1) :]
        return cypher
    return _without_final_semicolons(cypher).rstrip() + f"\nLIMIT {max_rows}"


def _outside_strings_and_comments(cypher: str, rewrite: Callable[[str], str]) -> str:
    """``cypher`` with ``rewrite`` applied to the text between its strings,
    backticked names and comments, which are kept as written."""
    parts: list[str] = []
    end = 0
    for match in _CYPHER_TOKENS.finditer(cypher):
        parts.append(rewrite(cypher[end : match.start()]))
        parts.append(match.group(0))
        end = match.end()
    parts.append(rewrite(cypher[end:]))
    return "".join(parts)


def _without_final_semicolons(cypher: str) -> str:
    """``cypher`` without the ``;`` that only whitespace and comments follow,
    so a clause can be added after it: ``RETURN n; // done`` gives
    ``RETURN n // done``."""
    pieces: list[tuple[str, bool]] = []  # (text, whether it is code)
    end = 0
    for match in _CYPHER_TOKENS.finditer(cypher):
        pieces.append((cypher[end : match.start()], True))
        pieces.append((match.group(0), False))
        end = match.end()
    pieces.append((cypher[end:], True))
    for n in range(len(pieces) - 1, -1, -1):
        text, is_code = pieces[n]
        if not is_code:
            if text.startswith("/"):  # a comment: look before it
                continue
            break  # a string or a backticked name
        i = len(text)
        while i and (text[i - 1].isspace() or text[i - 1] == ";"):
            i -= 1
        pieces[n] = (text[:i] + text[i:].replace(";", ""), True)
        if i:
            break
    return "".join(text for text, _ in pieces)


def _labels_from_ontology(ontology: Ontology | None) -> frozenset[str]:
    """Return the entity labels declared in ``ontology``, falling back to the
    historical hardcoded set when the ontology is empty (open-ontology mode).
    """
    if ontology is None or not ontology.entities:
        return _ENTITY_LABELS
    return frozenset(e.label for e in ontology.entities)


def render_ontology_block(ontology: Ontology | None) -> str:
    """Render a Markdown ontology block listing declared entity / relation
    properties, derived from the live ``Ontology``.

    Mirrors LangChain's ``Neo4jGraph.get_schema()`` and LlamaIndex's
    ``Neo4jPropertyGraphStore.get_schema_str()``. Always emits the reserved
    SDK keys (``name``, ``description`` on entities; ``rel_type``, ``fact``,
    ``src_name``, ``tgt_name`` on RELATES) so the LLM still knows about them
    even when the ontology declares no custom properties. A relation with
    declared ``patterns`` is shown with the labels it connects, source first.
    """
    labels: list[str]
    rel_labels: list[str]
    ent_props: dict[str, list[tuple[str, str, str | None]]] = {}
    rel_props: dict[str, list[tuple[str, str, str | None]]] = {}

    if ontology is not None and ontology.entities:
        labels = [e.label for e in ontology.entities]
        for e in ontology.entities:
            ent_props[e.label] = [(p.name, p.type, p.description) for p in e.properties]
    else:
        labels = sorted(_ENTITY_LABELS)

    if ontology is not None and ontology.relations:
        rel_labels = [r.label for r in ontology.relations]
        for r in ontology.relations:
            rel_props[r.label] = [(p.name, p.type, p.description) for p in r.properties]
    else:
        rel_labels = []

    lines: list[str] = []
    lines.append(
        "### Entity node labels (all entities also carry `__Entity__`; a merged "
        "entity can carry more than one type label):"
    )
    for label in labels:
        lines.append(f"- {label}")
        lines.append("    Properties:")
        for name, typ, desc in _RESERVED_ENTITY_PROPS:
            lines.append(f"      - {name} ({typ}) — {desc}")
        for name, typ, desc in ent_props.get(label, []):
            d = f" — {desc}" if desc else ""
            lines.append(f"      - {name} ({typ}){d}")
    # Extraction keeps an entity it could not type under ``Unknown`` (not an
    # ontology label), so a query on the declared labels alone misses it.
    if "Unknown" not in labels:
        lines.append(
            "- Unknown: an entity extraction found but could not type "
            "(`(e:Unknown)`; `(e:__Entity__)` includes these too)"
        )

    lines.append("")
    lines.append("### Edge types:")
    lines.append("- RELATES: connects any entity to any entity.")
    lines.append("    Properties:")
    for name, typ, desc in _RESERVED_REL_PROPS:
        lines.append(f"      - {name} ({typ}) — {desc}")
    union_rel_props: dict[str, tuple[str, str | None]] = {}
    for label in rel_labels:
        for name, typ, desc in rel_props.get(label, []):
            if name not in union_rel_props:
                union_rel_props[name] = (typ, desc)
    for name, (typ, desc) in union_rel_props.items():
        d = f" — {desc}" if desc else ""
        lines.append(f"      - {name} ({typ}){d}  # declared on RELATES via rel_type filters")
    # A pattern with an endpoint that names no label (blank, or only
    # backticks; ``Relation`` accepts either) is left out: quoting it would
    # raise and fail the prompt.
    shown = [
        (r, [(s, t) for s, t in r.patterns if _names_a_label(s) and _names_a_label(t)])
        for r in (ontology.relations if ontology is not None else [])
    ]
    patterned = [(r, pairs) for r, pairs in shown if pairs]
    if patterned:
        # Every edge is RELATES, so only the declared patterns say which
        # labels a relation joins, and in which direction: ingestion keeps
        # only the edges that match one, pointing from source to target.
        # Without them the model guesses the far label and a valid query
        # returns no rows (issue #412).
        lines.append(
            "    Allowed `rel_type` values, with the entity labels each one connects "
            "(edges point from the first label to the second):"
        )
        for r, pairs in shown:
            text = ", ".join(
                f"(:{_pattern_label(src)})->(:{_pattern_label(tgt)})" for src, tgt in pairs
            )
            lines.append(f"      - {r.label}: {text}" if text else f"      - {r.label}")
        # The example sits in backticks with the relation as a string
        # literal, so it uses the first pattern whose names need no quoting
        # or escaping; with none, the list above stands alone.
        example = next(
            (
                (r.label, src, tgt)
                for r, pairs in patterned
                for src, tgt in pairs
                if all(_PLAIN_IDENTIFIER.fullmatch(x) for x in (r.label, src, tgt))
            ),
            None,
        )
        if example is not None:
            rel, src, tgt = example
            lines.append(
                f"    For example: `MATCH (a:{src})-[r:RELATES]->(b:{tgt}) "
                f"WHERE r.rel_type = '{rel}'`"
            )
    elif rel_labels:
        lines.append("    Allowed `rel_type` values: " + ", ".join(rel_labels))
    else:
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import (
            DEFAULT_RELATION_TYPES,
        )

        lines.append(
            "    Common `rel_type` values (UPPER_SNAKE_CASE; preferred, not exhaustive): "
            + ", ".join(DEFAULT_RELATION_TYPES[:_COMMON_REL_TYPES_SHOWN])
        )
    lines.append(
        "- MENTIONED_IN: connects entity to Chunk node (provenance); its `description` "
        "is what that chunk says about the entity"
    )
    lines.append("- PART_OF: connects Document to Chunk")
    lines.append("- NEXT_CHUNK: connects Chunk to next sequential Chunk")
    return "\n".join(lines)


def _render_attribute_examples(ontology: Ontology | None) -> str:
    """Synthesize one filter example per declared numeric attribute.

    Helps the LLM learn that custom numeric properties exist and can be used
    in ``WHERE`` / ``ORDER BY`` / aggregations. Returns ``""`` when no
    numeric attributes are declared.
    """
    if ontology is None:
        return ""
    examples: list[str] = []
    for et in ontology.entities:
        for p in et.properties:
            if p.type in _NUMERIC_TYPES and len(examples) < 2:
                var = et.label[0].lower()
                examples.append(
                    f'Question: "Which {et.label} has the highest {p.name}?"\n'
                    f"```cypher\n"
                    f"MATCH ({var}:{et.label})\n"
                    f"WHERE {var}.{p.name} IS NOT NULL\n"
                    f"RETURN {var}.name AS name, {var}.{p.name} AS {p.name}\n"
                    f"ORDER BY {var}.{p.name} DESC\n"
                    f"LIMIT 10\n"
                    f"```"
                )
    if not examples:
        return ""
    # No leading newline — the template places ``{attribute_examples}`` on its
    # own line already, so this block stays cleanly separated from the closing
    # code fence above it.
    return "\n\n".join(examples)


# ── Schema prompt ────────────────────────────────────────────────

_ONTOLOGY_PROMPT_TEMPLATE = """\
You are a Cypher query generator for a FalkorDB graph database.

## Graph Schema

{ontology_block}

## FalkorDB-specific rules (CRITICAL — violating these causes execution errors):
1. Do NOT use shortestPath() or allShortestPaths() — FalkorDB returns
   Path objects that cause "Type mismatch: expected List or Null but was Path".
2. Every column in RETURN must have a UNIQUE name. Use aliases:
   `RETURN a.name AS a_name, b.name AS b_name` — NEVER return
   columns without aliases when both are `.name`.
3. Do NOT use the `path =` variable syntax. Instead use explicit node/edge variables.
4. Keep queries simple: 1-2 MATCH clauses maximum. Add LIMIT 25 to prevent huge result sets.
   A LIMIT must be a whole number, never a parameter or an expression. Do not
   use UNION: write one query. Give a variable-length pattern an upper bound of
   at most 5 hops, such as -[*1..3]-.
5. Use CONTAINS for fuzzy name matching, and check aliases too, since a merged
   entity keeps its other names there. `aliases` may be a list or a single
   string, so read it through the CASE below, never `coalesce(e.aliases, [])`:
   `WHERE toLower(e.name) CONTAINS 'keyword'
      OR any(a IN CASE typeOf(e.aliases) WHEN 'List' THEN e.aliases
                  WHEN 'String' THEN [e.aliases] ELSE [] END
                WHERE toLower(a) CONTAINS 'keyword')`
6. Generate READ-ONLY queries only — no CREATE, DELETE, SET, MERGE, REMOVE.
7. Always include a RETURN clause.
8. Give the first node pattern a label (`__Entity__`, an entity type, `Chunk`
   or `Document`), and RETURN properties, never whole nodes or edges: `name`
   and the schema's properties that answer the question. Return an entity's
   `description` only when the question asks what the entity is: it sums up
   every passage that mentions the entity, so for any other question it is
   off topic and can hide the answer.

## Strategy: use entity TYPE LABELS for routing, not rel_type
Instead of guessing the exact rel_type string, leverage the typed entity labels:
- To find people related to something: `MATCH (p:Person)-[:RELATES]-(target)`
- To find locations: `MATCH (l:Location)-[:RELATES]-(e)`
- To find connections: `MATCH (a)-[:RELATES]-(b)` with entity name filters
- To count: `RETURN count(DISTINCT e)` or `RETURN count(r)`
- To list all of a type: `MATCH (e:Technology) RETURN e.name LIMIT 25`

## Examples

Question: "Who is connected to the old lighthouse?"
```cypher
MATCH (e:__Entity__)-[r:RELATES]-(other:__Entity__)
WHERE toLower(e.name) CONTAINS 'lighthouse'
   OR any(a IN CASE typeOf(e.aliases) WHEN 'List' THEN e.aliases
               WHEN 'String' THEN [e.aliases] ELSE [] END
             WHERE toLower(a) CONTAINS 'lighthouse')
RETURN other.name AS name, labels(other) AS type, r.rel_type AS relation, r.fact AS evidence
LIMIT 25
```

Question: "What locations are mentioned in the story?"
```cypher
MATCH (l:Location)
RETURN l.name AS location
LIMIT 25
```

Question: "How are Alice and the castle connected?"
```cypher
MATCH (a:__Entity__)-[r1:RELATES]-(mid:__Entity__)-[r2:RELATES]-(b:__Entity__)
WHERE (toLower(a.name) CONTAINS 'alice'
       OR any(x IN CASE typeOf(a.aliases) WHEN 'List' THEN a.aliases
                   WHEN 'String' THEN [a.aliases] ELSE [] END
                 WHERE toLower(x) CONTAINS 'alice'))
  AND (toLower(b.name) CONTAINS 'castle'
       OR any(x IN CASE typeOf(b.aliases) WHEN 'List' THEN b.aliases
                   WHEN 'String' THEN [b.aliases] ELSE [] END
                 WHERE toLower(x) CONTAINS 'castle'))
RETURN a.name AS from_entity, r1.rel_type AS rel1,
  mid.name AS via_entity, r2.rel_type AS rel2, b.name AS to_entity
LIMIT 15
```

Question: "How many people are in the story?"
```cypher
MATCH (p:Person)
RETURN count(p) AS person_count
```

Question: "What did the professor discover?"
```cypher
MATCH (p:Person)-[r:RELATES]->(thing:__Entity__)
WHERE toLower(p.name) CONTAINS 'professor'
   OR any(a IN CASE typeOf(p.aliases) WHEN 'List' THEN p.aliases
               WHEN 'String' THEN [p.aliases] ELSE [] END
             WHERE toLower(a) CONTAINS 'professor')
RETURN p.name AS person, thing.name AS discovery, r.rel_type AS relationship, r.fact AS evidence
LIMIT 20
```

Question: "What organizations are related to the technology?"
```cypher
MATCH (o:Organization)-[r:RELATES]-(t:Technology)
RETURN o.name AS organization, t.name AS technology, r.rel_type AS relation, r.fact AS evidence
LIMIT 20
```

{attribute_examples}

## Your task

Generate a single Cypher query to answer the following question.
If you cannot generate a valid query, return an empty code block.
Return ONLY the Cypher query inside triple backticks.

Question: {question}
"""


def build_ontology_prompt(ontology: Ontology | None, question: str) -> str:
    """Build the full Cypher generation prompt for ``question`` from ``ontology``.

    When ``ontology`` is empty, the prompt falls back to the historical
    hardcoded label set and matches today's behavior bit-for-bit aside from
    the new ontology block formatting.
    """
    return _ONTOLOGY_PROMPT_TEMPLATE.format(
        ontology_block=render_ontology_block(ontology),
        attribute_examples=_render_attribute_examples(ontology),
        question=question,
    )


# Backwards-compatible alias for callers that import ONTOLOGY_PROMPT.
# It exposes the template form (still expects ``{ontology_block}``,
# ``{attribute_examples}``, and ``{question}`` placeholders) — direct
# ``.format(question=...)`` callers should migrate to ``build_ontology_prompt``.
ONTOLOGY_PROMPT = _ONTOLOGY_PROMPT_TEMPLATE


# ── Cypher extraction ────────────────────────────────────────────


def extract_cypher(text: str) -> str:
    """Extract Cypher from LLM response, handling markdown code blocks."""
    if not text or not text.strip():
        return ""
    text = text.strip()
    pattern = r"```(?:cypher)?\s*(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        return matches[0].strip()
    if text.upper().startswith(("MATCH", "OPTIONAL", "WITH", "CALL", "UNWIND")):
        return text.strip()
    return ""


# ── Cypher sanitization ─────────────────────────────────────────


def _sanitize_cypher(cypher: str, max_rows: int = MAX_GENERATED_ROWS) -> str:
    """Fix common LLM-generated Cypher issues before execution.

    Catches patterns that would cause FalkorDB runtime errors, and limits the
    rows the query returns to ``max_rows`` (see :func:`_limit_rows`). Strings,
    backticked names and comments are kept as written, so a value such as
    ``'shortestPath('`` is searched for as given.
    """

    def rewrite(code: str) -> str:
        # Remove shortestPath / allShortestPaths wrappers
        code = re.sub(
            r"\b(allShortestPaths|shortestPath)\s*\(",
            "(",
            code,
            flags=re.IGNORECASE,
        )
        # Remove path variable assignments: "MATCH path = (a)" -> "MATCH (a)";
        # a property of that name (n.path = 'x') is kept.
        return re.sub(r"(?<!\.)\bpath\s*=\s*", "", code, flags=re.IGNORECASE)

    cypher = _outside_strings_and_comments(cypher, rewrite)
    # A LIMIT in a string or a backticked name is no LIMIT.
    return _limit_rows(cypher, max_rows)


# ── Cypher validation ────────────────────────────────────────────


def _pop_schema_alias(kwargs: dict, ontology: Ontology | None, func: str) -> Ontology | None:
    """Back-compat helper: pop a legacy ``schema=`` kwarg, warn, and return
    the resolved ``ontology`` value. Raises if both names were supplied.
    """
    if "schema" in kwargs:
        import warnings

        legacy = kwargs.pop("schema")
        if kwargs:
            raise TypeError(f"{func}() got unexpected keyword arguments: {sorted(kwargs)}")
        if ontology is not None:
            raise TypeError(
                f"{func}() received both `ontology=` and `schema=`. "
                f"Use `ontology=` only; `schema=` is deprecated."
            )
        warnings.warn(
            f"The `schema=` keyword argument on {func}() has been renamed "
            f"to `ontology=` (graphrag_sdk v1.2+). Update your call site "
            f"— the alias will be removed in a future release.",
            DeprecationWarning,
            stacklevel=3,
        )
        return legacy
    if kwargs:
        raise TypeError(f"{func}() got unexpected keyword arguments: {sorted(kwargs)}")
    return ontology


def validate_cypher(cypher: str, ontology: Ontology | None = None, **legacy: Any) -> list[str]:
    """Validate generated Cypher for safety and correctness.

    Uses an allowlist approach: the query must start with a read-only
    keyword, and dangerous constructs are explicitly rejected. The checks
    read the query with its strings emptied and its comments made spaces.
    They tell the model what to fix on a retry; they are not what keeps a
    query from writing: :func:`execute_cypher_retrieval` runs it read-only.

    When ``ontology`` is provided, label validation uses the labels declared
    in the ontology (plus structural labels); otherwise it falls back to the
    historical hardcoded label set.

    Returns list of error strings; empty list means valid.
    """
    ontology = _pop_schema_alias(legacy, ontology, "validate_cypher")
    errors: list[str] = []
    if not cypher:
        errors.append("Empty Cypher query")
        return errors

    # Normalize: blank strings and comments, strip trailing semicolons
    cypher_norm = _blank_strings_and_comments(cypher)
    cypher_norm = re.sub(r";\s*$", "", cypher_norm).strip()

    if not cypher_norm:
        errors.append("Cypher query is empty after removing comments")
        return errors

    # An unclosed one runs to the end of the query, and FalkorDB refuses it.
    if _left_open(cypher):
        errors.append("Unclosed string, backticked name or /* comment")

    # Allowlist: must start with a read-only keyword
    if not re.match(r"^(MATCH|OPTIONAL\s+MATCH|UNWIND|WITH)\b", cypher_norm, re.IGNORECASE):
        errors.append("Query must start with MATCH, OPTIONAL MATCH, UNWIND, or WITH")

    # Reject multi-statement queries
    if ";" in cypher_norm:
        errors.append("Multiple Cypher statements are not allowed")

    # Reject procedures and bulk import
    if re.search(r"\bCALL\b", cypher_norm, re.IGNORECASE):
        errors.append("CALL procedures are not allowed in generated queries")
    if re.search(r"\bLOAD\s+CSV\b", cypher_norm, re.IGNORECASE):
        errors.append("LOAD CSV is not allowed in generated queries")

    # No write operations
    if _WRITE_KEYWORDS.search(cypher_norm):
        errors.append("Write operation detected — query must be read-only")

    # Must have RETURN
    if not re.search(r"\bRETURN\b", cypher_norm, re.IGNORECASE):
        errors.append("Missing RETURN clause")
    # Bounded work: the rows are limited before the query runs (a LIMIT
    # must be a number to be lowered), and a path may not be unbounded.
    code = _code_only(cypher)
    if any(not _WHOLE_NUMBER.match(code, m.end()) for m in _clauses(_LIMIT, code)):
        errors.append("LIMIT must be followed by a whole number, such as LIMIT 25")
    # A final LIMIT bounds only the last part of a UNION.
    if next(_clauses(_UNION, code), None) is not None:
        errors.append("UNION is not allowed in generated queries; write one query instead")
    braces: dict[int, int] | None = None
    for opening in _RELATIONSHIP_OPEN.finditer(code):
        star = _VARIABLE_LENGTH.match(code, opening.end())
        if star is None:
            continue
        # Without properties the "]" closes it, and a list such as
        # ``x - [k * 9][0]`` reads like ``-[k * 9]-`` up to there.
        if not star.group(2) and not _AFTER_RELATIONSHIP.match(code, star.end()):
            continue
        # Properties close just before the "]-", while a map in a list is an
        # operand (``x - [k * {w: 2}.w][0]``). An unclosed map is kept: the
        # query fails anyway.
        if star.group(2):
            if braces is None:
                braces = _closing_braces(code)
            close = braces.get(star.start(2))
            if close is not None and not _AFTER_PROPERTIES.match(code, close + 1):
                continue
        hops = _RANGE.fullmatch(star.group(1))
        upper = hops and (hops.group(3) if hops.group(2) else hops.group(1))
        if not upper or int(upper) > MAX_GENERATED_HOPS:
            # The query's own text: ``code`` has the same length.
            pattern = cypher[opening.start() : star.end() - 1].rstrip() + "]"
            errors.append(
                f"Variable-length pattern {pattern} needs an upper "
                f"bound of at most {MAX_GENERATED_HOPS} hops, such as -[*1..3]-"
            )
            break

    # Check referenced labels exist in ontology
    # ``Unknown`` is no ontology label, but extraction stores untyped entities
    # under it, and the schema prompt says so.
    allowed_labels = _labels_from_ontology(ontology) | _STRUCTURAL_LABELS | {"Unknown"}
    label_pattern = re.findall(r"\((?:\w+)?:(\w+)", cypher_norm)
    for label in label_pattern:
        if label not in allowed_labels:
            errors.append(f"Unknown label: {label}")

    return errors


# ── Text-to-Cypher execution ────────────────────────────────────


async def generate_cypher(
    llm: Any,
    question: str,
    *,
    ontology: Ontology | None = None,
    max_retries: int = 3,
    ctx: Context | None = None,
    max_rows: int = MAX_GENERATED_ROWS,
    **legacy: Any,
) -> str | None:
    """Generate a Cypher query from a natural language question.

    When ``ontology`` is provided, the prompt and validator both use the
    declared labels and properties. The query returns at most ``max_rows``
    rows.

    Returns the Cypher string, or None if all retries fail.
    """
    ontology = _pop_schema_alias(legacy, ontology, "generate_cypher")
    prompt = build_ontology_prompt(ontology, question)
    last_error = ""

    for attempt in range(max_retries):
        try:
            if ctx is not None:
                ctx.ensure_budget("Cypher generation LLM call")
            if attempt > 0 and last_error:
                prompt_with_feedback = (
                    prompt + f"\n\nPrevious attempt failed with error: {last_error}\n"
                    "Remember: no shortestPath, every RETURN column must have a "
                    "unique alias, add LIMIT, keep it simple."
                )
                response = await llm.ainvoke(
                    prompt_with_feedback,
                    timeout=(
                        ctx.provider_timeout_seconds("Cypher generation LLM call")
                        if ctx is not None
                        else None
                    ),
                )
            else:
                response = await llm.ainvoke(
                    prompt,
                    timeout=(
                        ctx.provider_timeout_seconds("Cypher generation LLM call")
                        if ctx is not None
                        else None
                    ),
                )

            cypher = extract_cypher(response.content)
            if not cypher:
                last_error = "Empty query generated"
                continue

            errors = validate_cypher(cypher, ontology)
            if errors:
                last_error = "; ".join(errors)
                continue

            # Sanitize before returning
            cypher = _sanitize_cypher(cypher, max_rows)
            return cypher

        except LatencyBudgetExceededError:
            raise
        except Exception as exc:
            last_error = str(exc)
            logger.debug("Cypher generation attempt %d failed: %s", attempt + 1, exc)

    logger.debug("Cypher generation exhausted %d retries: %s", max_retries, last_error)
    return None


_MAX_VALUE_DESCRIPTION_CHARS = 300


def _graph_value_names(val: Any) -> list[str]:
    """The ``name`` of each node in a value, lists and maps included."""
    if isinstance(val, list):
        return [n for v in val for n in _graph_value_names(v)]
    if isinstance(val, dict):
        return [n for v in val.values() for n in _graph_value_names(v)]
    props = getattr(val, "properties", None)
    if isinstance(props, dict) and hasattr(val, "labels"):
        name = props.get("name")
        if isinstance(name, str) and name.strip():
            return [name.strip()]
    return []


def _render_value(val: Any) -> str:
    """A result value as context text.

    A node or edge printed whole would carry every property, including the
    embedding vector and dedup bookkeeping (``descriptions``,
    ``merged_labels``, ``*__dropped``); only what reads as an answer is kept.
    Lists and maps are rendered element by element, so nodes inside them read
    the same way, and a whole Chunk node reads as its passage.
    """
    if isinstance(val, list):
        return "[" + ", ".join(_render_value(v) for v in val) + "]"
    if isinstance(val, dict):
        return "{" + ", ".join(f"{k}: {_render_value(v)}" for k, v in val.items()) + "}"
    props = getattr(val, "properties", None)
    if not isinstance(props, dict):
        return str(val)
    if "Chunk" in (getattr(val, "labels", None) or []):
        # A whole Chunk node: its passage is the value, even when finalize()
        # gave it a name. ContextualChunking's ``text`` opens with a
        # model-written sentence; the document's own passage is
        # ``original_chunk``.
        text = props.get("original_chunk")
        if not (isinstance(text, str) and text.strip()):
            text = props.get("text")
        return text if isinstance(text, str) else ""
    desc = props.get("description") or ""
    if isinstance(desc, str) and len(desc) > _MAX_VALUE_DESCRIPTION_CHARS:
        desc = desc[:_MAX_VALUE_DESCRIPTION_CHARS].rsplit(" ", 1)[0] + " …"
    head = props.get("name") if hasattr(val, "labels") else props.get("rel_type")
    head = head or getattr(val, "relation", "") or ""
    if head and desc:
        return f"{head}: {desc}"
    return str(head or desc or "")


async def _resolve_entities(
    graph_store: Any, names: list[str], ctx: Context | None
) -> dict[str, dict]:
    """Entity id -> {name, description} for the names that match an entity."""
    # First seen first: the cap must not favour names early in the alphabet.
    # Lower-cased by FalkorDB on both sides: its toLower and Python's
    # str.lower differ on some letters (İ).
    first_spelling: dict[str, str] = {}
    for n in names:
        if n:
            first_spelling.setdefault(n.lower(), n)
    wanted = list(first_spelling.values())[:50]
    if not wanted:
        return {}
    try:
        if ctx is not None:
            ctx.ensure_budget("Cypher entity resolution")
        result = await graph_store.query_raw(
            "WITH [n IN $names | toLower(n)] AS names "
            "MATCH (e:__Entity__) "
            "WHERE toLower(e.name) IN names "
            "   OR (e.aliases IS NOT NULL "
            f"       AND any(a IN {alias_list('e')} WHERE toLower(a) IN names)) "
            "RETURN e.id, e.name, e.description "
            # Direct-name matches first, so alias matches cannot fill the cap.
            "ORDER BY CASE WHEN toLower(e.name) IN names THEN 0 ELSE 1 END, e.id LIMIT 50",
            {"names": wanted},
        )
    except LatencyBudgetExceededError:
        raise
    except Exception as exc:
        logger.debug("Cypher entity resolution failed: %s", exc)
        return {}
    return {
        row[0]: {"name": row[1] or "", "description": (row[2] or "") if len(row) > 2 else ""}
        for row in result.result_set
        if row and row[0]
    }


def _column_names(result: Any) -> list[str]:
    """Best-effort column names for a query result.

    FalkorDB exposes ``header`` as a list of ``(type_code, name)`` pairs, but the
    shape is driver-dependent and a header is never essential, so anything
    unexpected degrades to no labels rather than failing the retrieval.
    """
    header = getattr(result, "header", None)
    if not header:
        return []
    names: list[str] = []
    for entry in header:
        if isinstance(entry, (list, tuple)) and entry:
            raw = entry[-1]
        else:
            raw = entry
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        names.append(str(raw).strip())
    return names


def _connection_timeout(graph_store: Any) -> Any:
    """The connection's own query timeout (ms), None when it sets none."""
    conn = getattr(graph_store, "_conn", None)
    return getattr(getattr(conn, "config", None), "query_timeout_ms", None)


def _generated_query_timeout(graph_store: Any) -> int:
    """The timeout (ms) for a generated query: the connection's own, capped at
    :data:`MAX_GENERATED_QUERY_MS` (also when the connection sets none)."""
    own = _connection_timeout(graph_store)
    if isinstance(own, int) and not isinstance(own, bool) and 0 < own < MAX_GENERATED_QUERY_MS:
        return own
    return MAX_GENERATED_QUERY_MS


#: FalkorDB's answer to a query ``TIMEOUT`` above its ``TIMEOUT_MAX`` setting.
_OVER_TIMEOUT_MAX = "cannot exceed the TIMEOUT_MAX"


async def _run_generated_query(graph_store: Any, cypher: str) -> Any:
    """Run a generated query read-only, within :func:`_generated_query_timeout`.

    A server whose ``TIMEOUT_MAX`` is below that refuses the query. When the
    connection sets no timeout of its own (``None`` or ``0``), the cap is all
    that was sent, so the query runs again as the connection's own queries
    do: ``TIMEOUT_MAX`` then bounds it, and it is shorter than the cap.
    """
    try:
        return await graph_store.query_raw(
            cypher, read_only=True, timeout=_generated_query_timeout(graph_store)
        )
    except Exception as exc:
        if _OVER_TIMEOUT_MAX not in str(exc) or _connection_timeout(graph_store):
            raise
    return await graph_store.query_raw(cypher, read_only=True)


async def execute_cypher_retrieval(
    graph_store: Any,
    llm: Any,
    question: str,
    *,
    ontology: Ontology | None = None,
    max_retries: int = 3,
    ctx: Context | None = None,
    max_rows: int = MAX_GENERATED_ROWS,
    **legacy: Any,
) -> tuple[list[str], dict[str, dict]]:
    """Full text-to-cypher retrieval: generate -> validate -> execute -> parse.

    Results are intended to go DIRECTLY to the final LLM context
    (as a dedicated "Cypher Query Results" section), NOT through
    the cosine reranker. The generated query runs read-only
    (``GRAPH.RO_QUERY``), so the database refuses a write whatever the
    model wrote. It returns at most ``max_rows`` rows and runs for at most
    :data:`MAX_GENERATED_QUERY_MS`, or the connection's own query timeout if
    that is shorter, or the server's ``TIMEOUT_MAX`` if that is shorter
    still and the connection sets no timeout.

    Returns:
        fact_strings: Formatted rows from Cypher execution.
        entities: Dict of entity_id -> {name, description}.

    On any failure, returns empty results (silent degradation).
    """
    ontology = _pop_schema_alias(legacy, ontology, "execute_cypher_retrieval")
    cypher = await generate_cypher(
        llm, question, ontology=ontology, max_retries=max_retries, ctx=ctx, max_rows=max_rows
    )
    if not cypher:
        return [], {}

    try:
        if ctx is not None:
            ctx.ensure_budget("Cypher execution")
        # GRAPH.RO_QUERY: FalkorDB refuses any write the model slipped past
        # validate_cypher, which is a text check and not the safeguard.
        result = await _run_generated_query(graph_store, cypher)
    except LatencyBudgetExceededError:
        raise
    except Exception as exc:
        logger.debug("Cypher execution failed: %s — query: %s", exc, cypher)
        return [], {}

    if not result.result_set:
        return [], {}

    # Parse results into readable fact lines and entity dict
    fact_strings: list[str] = []
    entities: dict[str, dict] = {}

    # Column names, so a scalar row stays interpretable. Without them an
    # aggregate like `RETURN avg(p.age)` reaches the answering LLM as a bare
    # "39.5", which it cannot attribute to anything and reports as missing
    # context. FalkorDB returns header entries as (type, name) pairs.
    column_names = _column_names(result)

    names: list[str] = []
    for row in result.result_set:
        parts: list[str] = []
        for index, val in enumerate(row):
            if val is None:
                continue
            names.extend(_graph_value_names(val))
            s = _render_value(val).strip()
            if not s or s in ("[]", "{}"):
                continue
            label = column_names[index] if index < len(column_names) else ""
            # Only label values that need it. A node or map already reads as a
            # described thing, and prefixing a name with its column would just
            # add noise for the reranker to chew on.
            if label and not s.startswith(("(", "[", "{")):
                parts.append(f"{label}: {s}")
            else:
                parts.append(s)
        if not parts:
            continue

        line = " | ".join(parts)
        fact_strings.append(line)

        # Candidate entity names: short strings that are not numbers or lists,
        # outside relation/type columns (a `r.rel_type AS relation` column).
        # A value is not judged by its spelling (GPT_4 is a name):
        # _resolve_entities keeps only the ones that name an entity.
        for index, val in enumerate(row):
            label = column_names[index].lower() if index < len(column_names) else ""
            if (
                isinstance(val, str)
                and 1 < len(val) < 100
                and not val.startswith(("(", "[", "{"))
                and not val.replace(".", "").isdigit()
                and not (label and _NON_ENTITY_COLUMNS.search(label))
            ):
                names.append(val.strip())

    # Entities only as the graph knows them: real ids (so relationship
    # expansion and MENTIONED_IN find them) and current names, matched by
    # name or alias. A value that names no entity (an evidence sentence, a
    # date) is context in the fact lines, not an entry point.
    entities = await _resolve_entities(graph_store, names, ctx)

    logger.debug(
        "Cypher retrieval: %d facts, %d entities from: %s",
        len(fact_strings),
        len(entities),
        cypher[:120],
    )
    return fact_strings, entities


# ── Deprecation aliases ──────────────────────────────────────────


def _deprecated_build_schema_prompt(ontology: Ontology | None, question: str) -> str:
    """DEPRECATED: use ``build_ontology_prompt`` instead."""
    import warnings

    warnings.warn(
        "`build_schema_prompt` has been renamed to `build_ontology_prompt` "
        "(graphrag_sdk v1.2+). Update your import — the alias will be "
        "removed in a future release.",
        DeprecationWarning,
        stacklevel=2,
    )
    return build_ontology_prompt(ontology, question)


def _deprecated_render_schema_block(ontology: Ontology | None) -> str:
    """DEPRECATED: use ``render_ontology_block`` instead."""
    import warnings

    warnings.warn(
        "`render_schema_block` has been renamed to `render_ontology_block` "
        "(graphrag_sdk v1.2+). Update your import — the alias will be "
        "removed in a future release.",
        DeprecationWarning,
        stacklevel=2,
    )
    return render_ontology_block(ontology)


def __getattr__(name: str):  # PEP 562
    if name == "SCHEMA_PROMPT":
        import warnings

        warnings.warn(
            "`SCHEMA_PROMPT` has been renamed to `ONTOLOGY_PROMPT` "
            "(graphrag_sdk v1.2+). Update your import — the alias will be "
            "removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return ONTOLOGY_PROMPT
    if name == "build_schema_prompt":
        return _deprecated_build_schema_prompt
    if name == "render_schema_block":
        return _deprecated_render_schema_block
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
