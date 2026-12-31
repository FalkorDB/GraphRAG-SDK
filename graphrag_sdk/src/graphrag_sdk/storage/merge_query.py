# GraphRAG SDK — Storage: one merge, one query
#
# A merge of a duplicate entity into its survivor moves every relationship the
# duplicate has, folds its properties into the survivor, deletes it and ticks
# the run's merge plan — all in ONE query. FalkorDB runs one write at a time per
# graph, so nothing lands between moving the edges and deleting the duplicate:
# an edge ingest adds a moment earlier is moved, one it adds a moment later
# finds no duplicate to attach to, and a merge is never half applied.
#
# Cypher cannot create a relationship whose type is a variable, so the query is
# generated per merge from the relationship types (and directions) the
# duplicate has when it is read. The query checks that the duplicate has no
# type it was not generated for, and that what the fold was computed from is
# unchanged — every property of the duplicate, and the survivor's value on each
# of its keys; otherwise nothing is written and the caller reads again.
# Measured on FalkorDB 4.20.4: 120 edges of five kinds, both directions, moved
# in one 61 ms query.
#
# Edge keys mirror the write path (``GraphStore.upsert_relationships``):
# ``RELATES`` is keyed on ``rel_type`` with ``source_chunk_ids`` unioned, every
# other type on its endpoints, with ``SET r += properties``. An edge between the
# duplicate and the survivor (or a duplicate's self-loop) would become a
# self-loop on the survivor and is dropped.
#
# Two pitfalls every merge query here avoids: the survivor is bound
# before any ``MERGE`` (a MERGE on an unbound path creates a nameless ghost
# entity), and every pattern expands from the bound duplicate (anchored on a
# labelled far end, the planner scans the whole label).

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from graphrag_sdk.core.descriptions import (
    DESCRIPTION_COUNT_KEY,
    DESCRIPTION_SEPARATOR,
    PIECE_BREAK,
    PIPE_STAND_IN,
)
from graphrag_sdk.core.exceptions import GraphRAGError
from graphrag_sdk.core.models import MENTION_ATTRIBUTES_KEY, MENTION_ATTRIBUTES_RECORDED_KEY
from graphrag_sdk.storage.system_store import PLAN, PROCESSING_LABEL, deleted_record_clause
from graphrag_sdk.utils.cypher import sanitize_cypher_label

OUT, IN = "out", "in"

#: What a plan operation did.
APPLIED = "applied"  # written and ticked
CHANGED = "changed"  # an entity is gone, renamed or deleted since judging: recorded, ticked
STALE = "stale"  # the read is out of date: nothing written, read again
# Ticked by an earlier attempt — a reply lost after the server applied it, and
# the connection's retry sent it again — so this one wrote nothing. Which of
# the two the earlier attempt did is on the plan page: a skip is in ``changed``.
ALREADY_APPLIED = "already applied"
ALREADY_CHANGED = "already changed"


class PlanStateError(GraphRAGError):
    """A plan page is missing, or an operation ran before its turn. Never
    treated as "done": it means the plan or the caller is inconsistent."""


# The duplicate's relationship types, each once, by direction. Each pattern
# needs its own relationship variable: FalkorDB 4.20 binds a name reused across
# two pattern comprehensions of one projection to the first, and the second
# list comes back empty.
_DISTINCT_TYPES = (
    "reduce(a = [], t IN [{pattern} | type({var})] | CASE WHEN t IN a THEN a ELSE a + [t] END)"
)

_READ_QUERY = (
    "MATCH (k:__Entity__ {id: $survivor}), (d:__Entity__ {id: $dup}) "
    "RETURN properties(k), properties(d), labels(k), labels(d), "
    f"{_DISTINCT_TYPES.format(pattern='(d)-[ro]->()', var='ro')}, "
    f"{_DISTINCT_TYPES.format(pattern='(d)<-[ri]-()', var='ri')} LIMIT 1"
)


@dataclass
class MergeRead:
    """Both entities as one merge reads them. Labels exclude ``__Entity__``."""

    keep: dict[str, Any]
    dup: dict[str, Any]
    keep_labels: list[str]
    dup_labels: list[str]
    kinds: list[tuple[str, str]]


async def read_for_merge(graph: Any, survivor_id: str, dup_id: str) -> MergeRead | None:
    """Read what :func:`absorb_query` and :func:`fold_query` are generated
    from; ``None`` if either
    entity is not there. Raises what the read raises."""
    result = await graph.query_raw(_READ_QUERY, {"survivor": survivor_id, "dup": dup_id})
    rows = result.result_set or []
    if not rows:
        return None
    keep, dup, keep_labels, dup_labels, out_types, in_types = rows[0]
    return MergeRead(
        keep=keep or {},
        dup=dup or {},
        keep_labels=[lab for lab in keep_labels or [] if lab != "__Entity__"],
        dup_labels=[lab for lab in dup_labels or [] if lab != "__Entity__"],
        kinds=edge_kinds(out_types or [], in_types or []),
    )


def edge_kinds(out_types: Iterable[str], in_types: Iterable[str]) -> list[tuple[str, str]]:
    """``(type, direction)`` pairs, each once, in a stable order."""
    return sorted({(t, OUT) for t in out_types if t} | {(t, IN) for t in in_types if t})


def handled(kinds: list[tuple[str, str]]) -> list[str]:
    """The ``$handled`` parameter of :func:`absorb_query` and
    :func:`fold_query` for ``kinds``."""
    return [f"{t}:{d}" for t, d in kinds]


#: Properties the freshness check leaves out of its property-by-property
#: comparison: the name and the description, descriptions, aliases and merged
#: labels and the description's piece count have clauses of their own, and the
#: name vector does not survive the client round trip and is replaced only with
#: the name, which is checked.
_OWN_CLAUSES = frozenset(
    {
        "name",
        "description",
        "descriptions",
        DESCRIPTION_COUNT_KEY,
        "aliases",
        "merged_labels",
        "embedding",
    }
)


def snapshot_params(
    read: MergeRead, carry: dict[str, Any], seen: Iterable[str] = ()
) -> dict[str, Any]:
    """The preconditions :func:`absorb_query` checks: everything the fold was
    computed from, as read. That is every property of the duplicate — the
    set of its keys, so one added since the read counts, and each value — and
    the survivor's value on each of those keys, absent staying absent. A
    shared value is not folded, but the duplicate is deleted: an edit to it
    after the read would go with it. ``carry`` is what the fold copies from
    the duplicate; ``seen`` are further survivor properties it read (a
    collision's ``__dropped`` history). Both nodes' labels too: the fold's
    label writes are computed from them."""
    d_keys = sorted(k for k in read.dup if k not in _OWN_CLAUSES)
    on_survivor = {*d_keys, *seen} - _OWN_CLAUSES
    s_read = {k: read.keep[k] for k in on_survivor if read.keep.get(k) not in (None, "", [])}
    params: dict[str, Any] = {
        "carry": carry,
        "d_keys": d_keys,
        "own_clauses": sorted(_OWN_CLAUSES),
        "s_absent": sorted(on_survivor - s_read.keys()),
        "s_labels": list(read.keep_labels),
        "d_labels": list(read.dup_labels),
    }
    for side, values in (("s", s_read), ("d", {k: read.dup[k] for k in d_keys})):
        exact, near, near_lists = _split_decimals(values)
        params[f"{side}_seen"] = exact
        params[f"{side}_near"] = near
        params[f"{side}_near_list"] = near_lists
    for side, props in (("s", read.keep), ("d", read.dup)):
        for param, key, empty in (
            ("desc", "description", ""),
            ("descs", "descriptions", []),
            # A description reads differently with a count and without one,
            # so a write of the count alone is a change too.
            ("dcount", DESCRIPTION_COUNT_KEY, -1),
            ("aliases", "aliases", []),
            ("merged", "merged_labels", ""),
        ):
            value = props.get(key)
            params[f"{side}_{param}"] = empty if value is None else value
    return params


def _split_decimals(
    values: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float], dict[str, list[Any]]]:
    """``values`` as ``(compared exactly, decimals, lists holding a decimal)``.

    FalkorDB sends a decimal to the client rounded to 15 significant digits:
    ``0.1 + 0.2`` is stored as ``0.30000000000000004`` and read as ``0.3``. A
    value read that way and compared with ``=`` against the stored one is
    never equal, so every merge touching it was stale forever. Decimals are
    compared within :data:`DECIMAL_TOLERANCE` instead; everything else, which
    survives the round trip, exactly."""
    exact: dict[str, Any] = {}
    near: dict[str, float] = {}
    near_lists: dict[str, list[Any]] = {}
    for key, value in values.items():
        if not round_trips(value):
            # Read back in a form no parameter compares equal to (a point
            # reads as a map): left out, or the merge reads as changed on
            # every run. The key-count check still sees it added or removed.
            continue
        if isinstance(value, float):
            near[key] = value
        elif isinstance(value, list) and any(isinstance(item, float) for item in value):
            near_lists[key] = value
        else:
            exact[key] = value
    return exact, near, near_lists


def _unchanged_labels(side: str) -> str:
    """Cypher: ``side`` has exactly the labels read, besides ``__Entity__``,
    in any order."""
    return (
        f"AND size([l IN labels({side}) WHERE l <> '__Entity__']) = size(${side}_labels) "
        f"AND all(l IN ${side}_labels WHERE l IN labels({side})) "
    )


def copy_on_server(carry: dict[str, Any]) -> list[str]:
    """``SET`` items that copy, on the server, the values of ``carry`` that do
    not survive the trip to the client and back, removing them from it. A
    point reads as a map, which no property may hold: sent back as read, the
    query was refused. The query copies it from the duplicate ``d`` it holds."""
    items = []
    for key in [k for k, v in carry.items() if not round_trips(v)]:
        carry.pop(key)
        name = key.replace("`", "``")
        items.append(f"s.`{name}` = d.`{name}`")
    return items


def round_trips(value: Any) -> bool:
    """Whether a value read from FalkorDB can be sent back and compared: not
    a map (how a point reads) and not a list holding one."""
    if isinstance(value, dict):
        return False
    return not (isinstance(value, list) and any(isinstance(v, (list, dict)) for v in value))


def outcome(row: list[Any], op: int) -> str:
    """:data:`APPLIED`, :data:`CHANGED`, :data:`STALE`, or for an operation an
    earlier attempt ticked, :data:`ALREADY_APPLIED` / :data:`ALREADY_CHANGED`,
    from a plan query's row (ownership is checked by ``SystemStore.fenced``)."""
    _owned, plan_found, nxt, my_turn, present, fresh, unhandled, was_changed = row
    if not plan_found:
        raise PlanStateError(f"The merge plan page of operation {op} is missing")
    if not my_turn:
        if int(nxt) > op:
            return ALREADY_CHANGED if was_changed else ALREADY_APPLIED
        raise PlanStateError(f"Operation {op} ran before its turn (the page is at {nxt})")
    if not present:
        return CHANGED
    return APPLIED if fresh and not unhandled else STALE


# ── the queries ──────────────────────────────────────────────────
#
# Each continues from ``SystemStore``'s fence (``WITH _run, owned``) and
# returns ``owned, plan_found, next, my_turn, present, fresh, unhandled,
# was_changed``. ``next`` is the pointer as found, before this query moves it.

# The plan page, and whether this operation is the next one due.
_TURN = (
    f"OPTIONAL MATCH (p:{PROCESSING_LABEL} {{kind: '{PLAN}', plan_run: $plan_run, page: $page}}) "
    "WHERE owned "
    "WITH owned, p, p IS NOT NULL AS plan_found, p.next AS next "
    "WITH owned, p, plan_found, next, (plan_found AND next = $op) AS my_turn "
)
_TICKED = "owned, p, plan_found, next, my_turn"

# Record ``changed`` and tick when the entities are not there; tick when applied.
_TICK = (
    "FOREACH (_ IN CASE WHEN my_turn AND NOT present THEN [1] ELSE [] END | "
    "SET p.changed = p.changed + [$op]) "
    "FOREACH (_ IN CASE WHEN my_turn AND (NOT present OR ok) THEN [1] ELSE [] END | "
    "SET p.next = $op + 1) "
)
_RETURN = (
    "RETURN owned, plan_found, next, my_turn, present, fresh, unhandled, "
    "$op IN coalesce(p.changed, []) AS was_changed"
)

#: How far a stored decimal may be from the value read for it and still count
#: as unchanged, as a fraction of its size. FalkorDB's rounding to 15
#: significant digits moves a value by at most 5e-15 of it. Purely relative,
#: so a float timestamp (1.7e9) notices a change of 1.7 ms, and a value near
#: zero any change at all.
DECIMAL_TOLERANCE = 1e-12


def _number(value: str) -> str:
    """Cypher: ``value`` when it is a number, else null. FalkorDB evaluates
    every ``CASE`` branch, whatever the condition, so a guard written as
    ``CASE WHEN <is a number> THEN value - x`` still fails on text; only the
    value itself may sit in a branch, and arithmetic on null is null."""
    return f"(CASE WHEN typeOf({value}) IN ['Float', 'Integer'] THEN {value} ELSE null END)"


def _near(stored: str, read: str) -> str:
    """Cypher: ``stored`` still equals ``read`` — within the tolerance when
    both are numbers, exactly otherwise (a number ingest turned into text is
    then simply not equal)."""
    s, r = _number(stored), _number(read)
    return f"coalesce(abs({s} - {r}) <= {DECIMAL_TOLERANCE} * abs({r}), {stored} = {read})"


def _unchanged_decimals(node: str) -> str:
    """Cypher: every decimal read on ``node`` (``s`` or ``d``) is still the
    value read, and every list holding one still matches item by item."""
    stored = f"coalesce(CASE WHEN typeOf({node}[k]) = 'List' THEN {node}[k] ELSE null END, [])"
    read = f"${node}_near_list[k]"
    return (
        f"AND all(k IN keys(${node}_near) WHERE {_near(f'{node}[k]', f'${node}_near[k]')}) "
        f"AND all(k IN keys(${node}_near_list) WHERE size({stored}) = size({read}) "
        f"AND all(i IN range(0, size({read}) - 1) WHERE {_near(f'{stored}[i]', f'{read}[i]')})) "
    )


# Everything a fold was computed from, unchanged since the read
# (:func:`snapshot_params`), on the duplicate ``d`` and the survivor ``s``: a
# write in between would otherwise be overwritten by a stale fold, or deleted
# with the duplicate.
_UNCHANGED = (
    "coalesce(s.description, '') = $s_desc AND coalesce(s.descriptions, []) = $s_descs "
    f"AND coalesce(s.{DESCRIPTION_COUNT_KEY}, -1) = $s_dcount "
    "AND coalesce(s.aliases, []) = $s_aliases AND coalesce(s.merged_labels, '') = $s_merged "
    "AND coalesce(d.description, '') = $d_desc AND coalesce(d.descriptions, []) = $d_descs "
    f"AND coalesce(d.{DESCRIPTION_COUNT_KEY}, -1) = $d_dcount "
    "AND coalesce(d.aliases, []) = $d_aliases AND coalesce(d.merged_labels, '') = $d_merged "
    "AND all(k IN keys($s_seen) WHERE s[k] = $s_seen[k]) "
    "AND all(k IN keys($d_seen) WHERE d[k] = $d_seen[k]) "
    # No property added to the duplicate since the read: the values above and
    # below cover every key it had.
    "AND size([k IN keys(d) WHERE NOT k IN $own_clauses]) = size($d_keys) "
    + _unchanged_decimals("s")
    + _unchanged_decimals("d")
    + "AND all(k IN $s_absent WHERE s[k] IS NULL OR s[k] = '' OR s[k] = []) "
    # The labels the fold adds and records come from both nodes' labels: one
    # renamed since the read (rename_entity) would come back on the survivor.
    + _unchanged_labels("s")
    + _unchanged_labels("d")
)
# The duplicate's relationships of a type and direction the query has no block
# for (``$handled``, from :func:`handled`), over ``OPTIONAL MATCH (d)-[x]-()``.
# The parentheses matter: ``a + CASE ... END IN l`` parses as ``a + (... IN l)``.
_UNHANDLED = (
    "sum(CASE WHEN x IS NULL THEN 0 "
    "WHEN (type(x) + CASE WHEN startNode(x) = d THEN ':out' ELSE ':in' END) IN $handled THEN 0 "
    "ELSE 1 END)"
)
# The node-level provenance union, from the values at write time. A survivor
# that had no provenance does not acquire an empty list.
_UNION_PROVENANCE = (
    "SET s.source_chunk_ids = CASE WHEN size(coalesce(d.source_chunk_ids, [])) = 0 "
    "THEN s.source_chunk_ids ELSE coalesce(s.source_chunk_ids, []) + "
    "[c IN d.source_chunk_ids WHERE NOT c IN coalesce(s.source_chunk_ids, [])] END"
)

# Only ``deleted`` records carry ``eid``, so the lookup is one index seek. Each
# entity is aggregated to one node: there is no uniqueness constraint on
# ``__Entity__.id``, and no write below may run once per copy.
_ABSORB_HEAD = (
    _TURN + f"OPTIONAL MATCH (g:{PROCESSING_LABEL}) WHERE my_turn AND g.eid IN [$dup, $survivor] "
    f"WITH {_TICKED}, count(g) = 0 AS kept "
    "OPTIONAL MATCH (d:__Entity__ {id: $dup}) WHERE my_turn AND kept AND d.name = $dup_name "
    f"WITH {_TICKED}, head(collect(d)) AS d "
    "OPTIONAL MATCH (s:__Entity__ {id: $survivor}) "
    "WHERE d IS NOT NULL AND s.name = $survivor_name AND s <> d "
    f"WITH {_TICKED}, d, head(collect(s)) AS s "
    f"WITH {_TICKED}, d, s, (d IS NOT NULL AND s IS NOT NULL) AS present "
    f"WITH {_TICKED}, d, s, present, present AND {_UNCHANGED}AS fresh "
    # Every relationship type the duplicate has must have a block below.
    "OPTIONAL MATCH (d)-[x]-() WHERE present "
    f"WITH {_TICKED}, d, s, present, fresh, {_UNHANDLED} AS unhandled "
    f"WITH {_TICKED}, d, s, present, fresh, unhandled, "
    "(present AND fresh AND unhandled = 0) AS ok "
)
_CARRIED = f"{_TICKED}, d, s, present, fresh, unhandled, ok"


#: Most descriptions a write may leave on a node or a mention edge. Past it, a
#: new mention's description is kept on its MENTIONED_IN edge only, so a node
#: stays bounded however much is ingested before the next finalize(); an edge
#: (one chunk, ingested again after an incomplete run) stops taking new
#: wordings. A write never cuts what either already holds (a merge can leave
#: more); finalize() summarises a node.
MAX_DESCRIPTION_MEMBERS = 20

#: On a MENTIONED_IN edge: this version wrote it when it was created, so it
#: records everything its chunk put on the entity's description. An edge an
#: earlier version wrote has none, even after a later write adds a
#: description to it: the text its chunk put on the node then was never
#: recorded, so the node cannot be rebuilt from its edges.
SAID_VERSION_KEY = "said_version"
SAID_VERSION = 1

#: On a RELATES edge, what each document's write said: four parallel lists,
#: one entry per source chunk of each write that carried a fact or a
#: description -- the chunk, and the fact (``false`` for none, ``''`` for one
#: it emptied), description (likewise) and description piece count (0 for
#: none) it wrote. The edge's own
#: ``fact`` and ``description`` are the last write's; when a delete or an
#: update removes a document's chunks, its entries go and text only they
#: supported is rebuilt from the entries left
#: (``GraphStore.delete_stale_relationships``). An edge an earlier version
#: wrote has none until its next write.
SAID_CHUNKS_KEY = "said_chunk_ids"
SAID_FACTS_KEY = "said_facts"
SAID_DESCRIPTIONS_KEY = "said_descriptions"
SAID_PIECE_COUNTS_KEY = "said_description_piece_counts"
RELATES_SAID_KEYS = (
    SAID_CHUNKS_KEY,
    SAID_FACTS_KEY,
    SAID_DESCRIPTIONS_KEY,
    SAID_PIECE_COUNTS_KEY,
)


def _tidy(text: str) -> str:
    """Cypher for ``core.descriptions._tidy``: carriage returns, newlines and
    tabs made spaces, then trimmed (``trim`` alone differs from Python's
    ``strip()``)."""
    return "trim(replace(replace(replace(" + text + ", '\\r', ' '), '\\n', ' '), '\\t', ' '))"


def _piece(text: str) -> str:
    """Cypher for ``core.descriptions.description_piece``: carriage returns,
    newlines and tabs made spaces; ``" | "``, then any other ``|``, made
    ``" ¦ "``; trimmed."""
    stand_in = f" {PIPE_STAND_IN} "
    spaced = f"replace(replace(replace({text}, '\\r', ' '), '\\n', ' '), '\\t', ' ')"
    return (
        f"trim(replace(replace({spaced}, '{DESCRIPTION_SEPARATOR}', '{stand_in}'), "
        f"'{PIECE_BREAK}', '{stand_in}'))"
    )


def description_members(holder: str, seen: str = "[]") -> str:
    """Cypher: the description pieces ``holder`` (a node, an edge or a map)
    holds, as a list, each kept once in order, blanks left out. With a
    ``description_piece_count``: ``description`` split at ``|``. Without one, the
    text read whole, as an earlier version or a single piece left it: an
    earlier version's ``descriptions`` items and what the string holds beyond
    them (where the list has text), or else the whole string, each made one
    piece. They follow the pieces in ``seen`` (a list in scope), which are not
    repeated. The Python rule is ``core.descriptions.description_pieces``.

    Kept shallow on purpose: the C engine (4.x) takes about twice as long to
    parse a query for every bracket, call or CASE an expression sits in, and
    its cache of parsed queries (25 by default) is smaller than one update."""
    # Every part null-safe: the C engine evaluates CASE branches it does not
    # take, and a null where substring() wants a number fails.
    h = holder
    text = f"coalesce({h}.description, '')"
    items = f"coalesce({h}.descriptions, [])"
    counted = f"{h}.{DESCRIPTION_COUNT_KEY} IS NOT NULL"
    sep = f"'{DESCRIPTION_SEPARATOR}'"
    # The items joined, with a separator before the first one too: as long as
    # what the string starts with when it holds them and more.
    joined = f"reduce(dj = '', dw IN {items} | dj + {sep} + coalesce(dw, ''))"
    beyond = (
        f"CASE WHEN NOT any(dz IN {items} WHERE {_tidy('dz')} <> '') THEN {text} "
        f"WHEN {sep} + {text} = {joined} THEN '' "
        f"WHEN left({sep} + {text}, size({joined}) + {len(DESCRIPTION_SEPARATOR)}) "
        f"= {joined} + {sep} THEN substring({text}, size({joined}), size({text})) "
        f"ELSE {text} END"
    )
    return (
        f"reduce(dseen = {seen}, du IN "
        f"[dt IN split({text}, '{PIECE_BREAK}') WHERE {counted} | {_tidy('dt')}] "
        f"+ [dt IN {items} + [{beyond}] WHERE NOT {counted} | {_piece('dt')}] "
        "| CASE WHEN du <> '' AND NOT du IN dseen THEN dseen + [du] ELSE dseen END)"
    )


def description_count_of(pieces: str) -> str:
    """Cypher: the ``description_piece_count`` stored with list ``pieces``: their
    number when two or more, else null."""
    return f"CASE WHEN size({pieces}) > 1 THEN size({pieces}) ELSE null END"


def joined_description(pieces: str) -> str:
    """Cypher: list ``pieces`` as one stored description, joined with
    ``" | "``; null when there are none."""
    return (
        f"CASE WHEN size({pieces}) = 0 THEN null "
        f"ELSE reduce(acc = head({pieces}), x IN tail({pieces}) "
        f"| acc + '{DESCRIPTION_SEPARATOR}' + x) END"
    )


def combined_descriptions(old: str, new: str, *, cap: bool = True) -> str:
    """``old`` (a list in scope) plus ``new``'s description members it lacks:
    up to ``MAX_DESCRIPTION_MEMBERS`` and never fewer than ``old`` holds, or,
    without ``cap`` (a merge, which must keep what both edges recorded), all
    of them."""
    added = description_members(new, seen=old)
    if not cap:
        return added
    return (
        f"{added}[..CASE WHEN size({old}) > {MAX_DESCRIPTION_MEMBERS} "
        f"THEN size({old}) ELSE {MAX_DESCRIPTION_MEMBERS} END]"
    )


def combined_mention_attributes(old: str, new: str) -> str:
    """Union native [name, value] pairs without changing their types."""
    return (
        f"CASE WHEN {new} IS NULL THEN {old} ELSE coalesce({old}, []) + "
        f"[item IN {new} WHERE NOT item IN coalesce({old}, [])] END"
    )


def mention_update(edge: str, new: str) -> str:
    """The SET items that combine what mention edge ``edge`` holds with what
    ``new`` (an edge or a map) brings: the spans, each pair once, and the
    description pieces, each once and each whole, stored as on a node (one
    string; an earlier version's ``descriptions`` list is dropped). Needs
    ``old_spans`` (``edge``'s spans) and ``all_ds``
    (:func:`combined_descriptions`) and ``old_attrs`` in scope."""
    spans = f"coalesce({new}.spans, [])"
    return (
        f"{edge}.spans = CASE WHEN size(old_spans) + size({spans}) = 0 "
        "THEN null ELSE old_spans + reduce(acc = [], "
        f"i IN range(0, size({spans}) - 2, 2) | "
        "CASE WHEN any(j IN range(0, size(old_spans) - 2, 2) "
        f"WHERE old_spans[j] = {new}.spans[i] AND old_spans[j + 1] = {new}.spans[i + 1]) "
        "OR any(k IN range(0, size(acc) - 2, 2) "
        f"WHERE acc[k] = {new}.spans[i] AND acc[k + 1] = {new}.spans[i + 1]) "
        f"THEN acc ELSE acc + [{new}.spans[i], {new}.spans[i + 1]] END) END, "
        f"{edge}.description = {joined_description('all_ds')}, "
        f"{edge}.{DESCRIPTION_COUNT_KEY} = {description_count_of('all_ds')}, "
        f"{edge}.descriptions = null, "
        f"{edge}.{MENTION_ATTRIBUTES_KEY} = "
        f"{combined_mention_attributes('old_attrs', f'{new}.{MENTION_ATTRIBUTES_KEY}')}"
    )


def _described_fact_head(edge: str) -> str:
    """Cypher: the ``(source, TYPE, target)`` head of ``edge``'s ``fact`` when
    the fact is that head plus ``": "`` plus the edge's description, as
    extraction writes it; else null. Null-safe in every branch (the C engine
    evaluates CASE branches it does not take)."""
    fact = f"coalesce({edge}.fact, '')"
    desc = f"coalesce({edge}.description, '')"
    return (
        f"CASE WHEN {desc} <> '' AND size({fact}) > size({desc}) + 2 "
        f"AND {fact} ENDS WITH (': ' + {desc}) "
        f"THEN left({fact}, CASE WHEN size({fact}) > size({desc}) + 2 "
        f"THEN size({fact}) - size({desc}) - 2 ELSE 0 END) ELSE null END"
    )


def _fact_head(edge: str) -> str:
    """Cypher: :func:`_described_fact_head`, or, for an edge with no
    description, its whole ``fact`` (a relationship table's template); else
    null."""
    return (
        f"CASE WHEN {edge}.fact IS NULL THEN null "
        f"WHEN coalesce({edge}.description, '') = '' THEN {edge}.fact "
        f"ELSE {_described_fact_head(edge)} END"
    )


def _whole_text(edge: str) -> str:
    """Cypher: ``edge``'s description as stored when it is read whole as one
    piece — no piece count, no earlier version's ``descriptions`` list, not
    blank; else null."""
    text = f"coalesce({edge}.description, '')"
    return (
        f"CASE WHEN {edge}.{DESCRIPTION_COUNT_KEY} IS NULL "
        f"AND size(coalesce({edge}.descriptions, [])) = 0 "
        f"AND {_tidy(text)} <> '' THEN {edge}.description ELSE null END"
    )


def _move_block(rel_type: str, direction: str, carried: str = _CARRIED) -> str:
    """Move the duplicate's ``rel_type`` edges of one direction to the survivor.
    ``carried`` are the variables in scope, ``d``, ``s`` and ``ok`` among them."""
    safe = sanitize_cypher_label(rel_type)
    key = " {rel_type: coalesce(e.rel_type, '')}" if safe == "RELATES" else ""
    if direction == OUT:
        old, new, existing = (
            f"(d)-[e:`{safe}`]->(b)",
            f"(s)-[nr:`{safe}`{key}]->(b)",
            f"(s)-[ex:`{safe}`{key}]->(b)",
        )
    else:
        old, new, existing = (
            f"(b)-[e:`{safe}`]->(d)",
            f"(b)-[nr:`{safe}`{key}]->(s)",
            f"(b)-[ex:`{safe}`{key}]->(s)",
        )
    if key:
        # Provenance and evidence are combined, not overwritten: the survivor's
        # edge keeps the chunks that already vouched for it
        # (``delete_stale_relationships``), the relationship tables that own it
        # (``structured_sources``), and both edges' description pieces (joined
        # and deduplicated, as on nodes). When both edges collapse into one,
        # ``fact`` (the text an edge is embedded from) is rebuilt as
        # ``(source, TYPE, target): <combined description>`` and, when that
        # changes it, the embedding is cleared so finalize() re-embeds it.
        # The head is taken from an edge whose fact carries its description
        # (the duplicate's first, as ``+=`` keeps its names), before a
        # relationship table's template; with no usable head the duplicate's
        # fact stays, or the survivor's if the duplicate has none. Left to
        # ``+=`` it kept only the duplicate's tables,
        # description and fact, so evidence text was lost and dropping one
        # table deleted an edge another still lists.
        # When both edges say one thing, the text stays as either stored it
        # (the duplicate's first): one piece read whole needs no rewrite of
        # its ``|``, so the fact, and the embedding of it, stay too.
        # Read before the MERGE, which inside FOREACH cannot be followed by WITH.
        head = f"coalesce({_described_fact_head('e')}, old_dhead, {_fact_head('e')}, old_head)"
        all_text = (
            f"CASE WHEN size(all_ds) = 1 THEN coalesce({_whole_text('e')}, old_whole, "
            f"{joined_description('all_ds')}) ELSE {joined_description('all_ds')} END"
        )
        read_old = (
            f"OPTIONAL MATCH {existing} "
            f"WITH {carried}, e, b, coalesce(ex.source_chunk_ids, []) AS old, "
            f"coalesce(ex.structured_sources, []) AS old_sources, "
            f"{description_members('ex')} AS old_ds, ex IS NULL AS no_ex, "
            f"{_described_fact_head('ex')} AS old_dhead, {_fact_head('ex')} AS old_head, "
            f"{_whole_text('ex')} AS old_whole, ex.fact AS old_fact, ex.embedding AS old_emb, "
            f"[{', '.join(f'ex.{k}' for k in RELATES_SAID_KEYS)}] AS old_said "
            f"WITH {carried}, e, b, old, old_sources, no_ex, old_dhead, old_head, "
            "old_whole, old_fact, old_emb, old_said, "
            f"{combined_descriptions('old_ds', 'e', cap=False)} AS all_ds "
            f"WITH {carried}, e, b, old, old_sources, no_ex, all_ds, old_fact, old_emb, old_said, "
            f"{all_text} AS all_text, {head} AS fact_head "
            f"WITH {carried}, e, b, old, old_sources, no_ex, all_ds, all_text, old_fact, old_emb, "
            "old_said, "
            "CASE WHEN no_ex THEN e.fact "
            "WHEN fact_head IS NULL THEN coalesce(e.fact, old_fact) "
            "WHEN all_text IS NULL THEN fact_head "
            "ELSE fact_head + ': ' + all_text END AS new_fact "
        )
        update = (
            "SET nr += properties(e) "
            "SET nr.source_chunk_ids = old + "
            "[c IN coalesce(e.source_chunk_ids, []) WHERE NOT c IN old], "
            # Not on edges no table owns: they keep having no such property.
            "nr.structured_sources = CASE WHEN size(old_sources) = 0 "
            "AND size(coalesce(e.structured_sources, [])) = 0 THEN null "
            "ELSE old_sources + [x IN coalesce(e.structured_sources, []) "
            "WHERE NOT x IN old_sources] END, "
            "nr.description = CASE WHEN no_ex THEN e.description ELSE all_text END, "
            f"nr.{DESCRIPTION_COUNT_KEY} = CASE WHEN no_ex THEN e.{DESCRIPTION_COUNT_KEY} "
            f"ELSE {description_count_of('all_ds')} END, "
            "nr.descriptions = CASE WHEN no_ex THEN e.descriptions ELSE null END, "
            "nr.fact = new_fact, "
            # Both edges' records of what each document said: a later delete
            # of either's document rebuilds the text from what is left. An
            # empty record stays one: it marks text that may be a deleted
            # document's (``GraphStore.delete_stale_relationships``).
            + "".join(
                f"nr.{k} = CASE WHEN old_said[0] IS NULL AND e.{SAID_CHUNKS_KEY} IS NULL "
                f"THEN null ELSE coalesce(old_said[{i}], []) + coalesce(e.{k}, []) END, "
                for i, k in enumerate(RELATES_SAID_KEYS)
            )
            +
            # The embedding is of ``fact``: the duplicate's, or the survivor's
            # edge's, still matches when the fact is still that edge's. One
            # not embedded yet gives way to the other's.
            "nr.embedding = CASE WHEN e.embedding IS NOT NULL "
            "AND coalesce(new_fact, '') = coalesce(e.fact, '') THEN e.embedding "
            "WHEN NOT no_ex AND old_emb IS NOT NULL "
            "AND coalesce(new_fact, '') = coalesce(old_fact, '') THEN old_emb ELSE null END"
        )
    elif safe == "MENTIONED_IN":
        # Both entities mention the chunk: the survivor's edge keeps what each
        # said there — both spans, each pair once, and both edges' description
        # members, each once and each whole, stored as on a node. Left to
        # ``+=`` the duplicate's edge replaced the survivor's, and its
        # description, the only record of what that chunk said about the
        # survivor, was gone.
        # The combined edge records everything only if both did: one an
        # earlier version wrote keeps the merged edge an earlier version's.
        read_old = (
            f"OPTIONAL MATCH {existing} "
            f"WITH {carried}, e, b, coalesce(ex.spans, []) AS old_spans, "
            f"{description_members('ex')} AS old_ds, ex IS NULL AS no_ex, "
            f"ex.{SAID_VERSION_KEY} AS old_v, ex.{MENTION_ATTRIBUTES_KEY} AS old_attrs, "
            f"ex.{MENTION_ATTRIBUTES_RECORDED_KEY} AS old_recorded "
            f"WITH {carried}, e, b, old_spans, no_ex, old_v, old_attrs, old_recorded, "
            f"{combined_descriptions('old_ds', 'e', cap=False)} AS all_ds "
        )
        update = (
            f"SET nr += properties(e) SET {mention_update('nr', 'e')}, "
            f"nr.{SAID_VERSION_KEY} = CASE WHEN no_ex THEN e.{SAID_VERSION_KEY} "
            f"WHEN old_v IS NULL OR e.{SAID_VERSION_KEY} IS NULL THEN null ELSE old_v END, "
            f"nr.{MENTION_ATTRIBUTES_RECORDED_KEY} = "
            f"CASE WHEN no_ex OR old_recorded THEN e.{MENTION_ATTRIBUTES_RECORDED_KEY} END"
        )
    else:
        read_old, update = "", "SET nr += properties(e)"
    return (
        # Filtered in the collect, not in a WHERE on the match: on FalkorDB 6.0
        # (Rust engine) a WHERE that reads ``s`` on an OPTIONAL MATCH after an
        # earlier block's UNWIND drops every row, so only the first edge type
        # moved and the rest went with the duplicate.
        f"OPTIONAL MATCH {old} "
        f"WITH {carried}, collect(CASE WHEN ok AND b <> s AND b <> d THEN [e, b] END) AS rows "
        "UNWIND CASE WHEN size(rows) = 0 THEN [null] ELSE rows END AS row "
        f"WITH {carried}, row[0] AS e, row[1] AS b "
        f"{read_old}"
        "FOREACH (_ IN CASE WHEN ok AND e IS NOT NULL THEN [1] ELSE [] END | "
        f"MERGE {new} {update}) "
        f"WITH {carried}, count(*) AS _moved "
    )


def absorb_query(kinds: list[tuple[str, str]], sets: list[str], labels: list[str]) -> str:
    """The fenced query that applies one ``absorb`` operation.

    ``kinds`` are the duplicate's relationship types by direction
    (:attr:`MergeRead.kinds`). ``sets`` are ``SET`` items on ``s`` computed
    from the read, using the caller's own parameters; ``labels`` are labels to
    add to ``s``, already admitted by ``label_for_merge``. The node-level
    ``source_chunk_ids`` union is done here, from the values at write time.

    Parameters, besides the caller's: ``plan_run``, ``page``, ``op``, ``dup``,
    ``dup_name``, ``survivor``, ``survivor_name``, ``handled`` (from
    :func:`handled`) and :func:`snapshot_params`.
    """
    fold = [
        _UNION_PROVENANCE,
        *(f"SET {item}" for item in sets),
        *(f"SET s:`{sanitize_cypher_label(label)}`" for label in labels),
    ]
    return (
        _ABSORB_HEAD
        + "".join(_move_block(t, d) for t, d in kinds)
        + f"FOREACH (_ IN CASE WHEN ok THEN [1] ELSE [] END | {' '.join(fold)}) "
        + _TICK
        + "FOREACH (_ IN CASE WHEN ok THEN [1] ELSE [] END | DETACH DELETE d) "
        + _RETURN
    )


def fold_query(kinds: list[tuple[str, str]], sets: list[str]) -> str:
    """One query that folds the node ``$old`` into the node ``$new``, outside
    any plan: a table re-key whose new id is already taken. All or nothing,
    and built from :func:`absorb_query`'s own parts: every edge moves as it
    moves them; provenance is unioned from the values at write time; ``sets``
    (``SET`` items on ``s``, as for :func:`absorb_query`) are applied; the
    name vector is dropped — the node now holds the row's identity, which no
    dedup run has checked; both ids get a ``deleted`` record while a dedup
    run exists; the old node is deleted. As several queries, a dedup merge
    applied in between saw the old node half-moved and split the entity.

    Returns ``ok``, false — and nothing written — when either node is gone,
    when anything the fold was computed from changed since the read
    (:func:`snapshot_params`, with ``d`` the old node and ``s`` the new), or
    when the old node has a relationship type ``kinds`` lacks (``$handled``,
    from :func:`handled`); the caller reads again."""
    carried = "d, s, ok"
    fold = [_UNION_PROVENANCE, *(f"SET {item}" for item in sets), "SET s.embedding = null"]
    return (
        "OPTIONAL MATCH (d:__Entity__ {id: $old}) WITH head(collect(d)) AS d "
        "OPTIONAL MATCH (s:__Entity__ {id: $new}) WHERE d IS NOT NULL AND s <> d "
        "WITH d, head(collect(s)) AS s "
        "WITH d, s, (d IS NOT NULL AND s IS NOT NULL) AS present "
        f"WITH d, s, present, present AND {_UNCHANGED}AS fresh "
        "OPTIONAL MATCH (d)-[x]-() WHERE present "
        f"WITH d, s, present, fresh, {_UNHANDLED} AS unhandled "
        "WITH d, s, (present AND fresh AND unhandled = 0) AS ok "
        + "".join(_move_block(t, direction, carried) for t, direction in kinds)
        + f"FOREACH (_ IN CASE WHEN ok THEN [1] ELSE [] END | {' '.join(fold)}) "
        + deleted_record_clause("CASE WHEN ok THEN [$old, $new] ELSE [] END")
        + "FOREACH (_ IN CASE WHEN ok THEN [1] ELSE [] END | DETACH DELETE d) "
        "RETURN ok"
    )


def rename_query(*, with_vector: bool) -> str:
    """The fenced query that applies one ``rename`` operation.

    The survivor takes the judge's name ``$name`` and its old name joins its
    aliases (the new one leaves them). Its name vector is replaced by
    ``$vector``, or removed when the new name could not be embedded — the
    entity is then pending again, and the next run embeds and checks it.
    ``$apply`` is false when none of the group's absorbs was applied: the
    operation is then ticked without renaming anything.
    """
    vector = "SET s.embedding = vecf32($vector)" if with_vector else "SET s.embedding = null"
    return (
        _TURN + f"OPTIONAL MATCH (g:{PROCESSING_LABEL}) WHERE my_turn AND g.eid = $survivor "
        f"WITH {_TICKED}, count(g) = 0 AS kept "
        "OPTIONAL MATCH (s:__Entity__ {id: $survivor}) "
        "WHERE my_turn AND kept AND s.name = $survivor_name "
        f"WITH {_TICKED}, head(collect(s)) AS s "
        f"WITH {_TICKED}, s, s IS NOT NULL AS present, true AS fresh, 0 AS unhandled, true AS ok "
        "FOREACH (_ IN CASE WHEN present AND $apply THEN [1] ELSE [] END | "
        "SET s.aliases = reduce(acc = [], a IN coalesce(s.aliases, []) + [s.name] | "
        "CASE WHEN a = $name OR a IN acc THEN acc ELSE acc + [a] END) "
        f"SET s.name = $name {vector}) " + _TICK + _RETURN
    )


#: Tick an operation as ``changed`` without applying it: an absorb whose read
#: kept going out of date. Its group is judged again next run.
SKIP_QUERY = (
    _TURN
    + f"WITH {_TICKED}, false AS present, true AS fresh, 0 AS unhandled, false AS ok "
    + _TICK
    + _RETURN
)
