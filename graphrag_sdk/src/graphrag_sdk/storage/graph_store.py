# GraphRAG SDK — Storage: Graph Store
# Pattern: Repository — all Cypher operations behind clean methods.
# Origin: Neo4j batched upserts + User design for storage separation.
#
# Strategies never write raw Cypher — they call graph_store methods.

from __future__ import annotations

import asyncio
import json
import logging
import math
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

from graphrag_sdk.core.connection import FalkorDBConnection
from graphrag_sdk.core.descriptions import (
    DESCRIPTION_COUNT_KEY,
    DESCRIPTION_SEPARATOR,
    LEGACY_LIST_KEY,
    PIECE_BREAK,
    description_count,
    description_piece,
    description_pieces,
    join_description,
    set_description,
    shared_earlier_pieces,
    split_description,
)
from graphrag_sdk.core.exceptions import DatabaseError
from graphrag_sdk.core.models import (
    MENTION_ATTRIBUTES_KEY,
    MENTION_ATTRIBUTES_RECORDED_KEY,
    RESERVED_NODE_LABELS,
    SAID_ENTRY_KEY,
    ChunkEntityRow,
    ChunkRelationshipRow,
    DocumentRecord,
    GraphNode,
    GraphRelationship,
    is_prose_attribute_name,
    merge_mention_attributes,
)
from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import compute_entity_id
from graphrag_sdk.storage.deduplicator import properties_to_carry
from graphrag_sdk.storage.merge_query import (
    MAX_DESCRIPTION_MEMBERS,
    RELATES_SAID_KEYS,
    SAID_VERSION,
    SAID_VERSION_KEY,
    _described_fact_head,
    _piece,
    _tidy,
    combined_descriptions,
    combined_mention_attributes,
    copy_on_server,
    description_count_of,
    description_members,
    fold_query,
    handled,
    joined_description,
    mention_update,
    read_for_merge,
    snapshot_params,
)
from graphrag_sdk.storage.system_store import (
    CONFIG_LABEL,
    PROCESSING_LABEL,
    deleted_record_clause,
    is_system_label,
)
from graphrag_sdk.utils.cypher import merge_key_value, sanitize_cypher_label


class ReferenceNode(NamedTuple):
    """An entity a record points at without describing.

    A foreign key asserts that something exists and gives its key. It does not
    know the thing's name or any of its attributes, so the name is applied ON
    CREATE only — whichever source arrives first creates the node, and the source
    that owns the entity fills in the rest — while the key lands either way.

    ``properties`` carries the key column, so the placeholder is queryable and
    joinable by the same key the mapping declared. Without it a stub exists but
    ``MATCH (o:Organization {org_id: 'ORG-42'})`` finds nothing, which reads as
    missing data rather than as a placeholder.
    """

    id: str
    label: str
    name: str
    properties: dict[str, Any] = {}


logger = logging.getLogger(__name__)

_CLEANUP_ATTRIBUTES_KEY = "cleanup_prose_attributes"
_ATTRIBUTE_CLEANUP_PASSES = 3

#: Reads of a re-keyed row's two nodes before its fold gives up: a fold writes
#: nothing when either node changed since the read (a property, a new edge
#: type, a node gone), and is read again.
_FOLD_READS = 3

# An entity carries no ``source_chunk_ids``: which chunks mention it is what its
# MENTIONED_IN edges say, one edge per chunk, written once and deleted with the
# chunk. A list on the node grew with every mention and was rewritten on every
# write; ``_ENTITY_ONLY_ON_EDGES`` are the keys an entity write leaves off.
_ENTITY_ONLY_ON_EDGES = ("source_chunk_ids", "spans")


# An entity's description pieces are JOINED across writes: a second document
# mentioning the entity adds what it says instead of replacing what the first
# said (``SET n += props`` alone kept only the last write's). ``d_old`` is what
# the node holds, ``d_new`` what this write brings, each read by
# ``description_members`` (split at "|" when there is a count, else read whole);
# the node keeps them as one string joined with " | ", with their count. The
# total is bounded by ``MAX_DESCRIPTION_MEMBERS`` per write and by finalize()'s
# ``summarise_long_descriptions``.

# What a write leaves on the node: what it held, plus this write's new members,
# up to ``$cap`` — but never fewer than it held (a merge can leave more).
_KEEP_DESCRIPTIONS = (
    "CASE WHEN size(d_old) >= $cap THEN d_old "
    "ELSE (d_old + [d IN d_new WHERE NOT d IN d_old])[..$cap] END"
)

# One string; an earlier version's ``descriptions`` list goes with the write.
_JOIN_DESCRIPTION = (
    f"SET n.description = {joined_description('d_all')}, "
    f"n.{DESCRIPTION_COUNT_KEY} = {description_count_of('d_all')}, n.descriptions = null"
)


# A RELATES write that changes the edge's fact drops its embedding, which was
# made from the old text: finalize() embeds only edges without one (#431).
# Runs last, after a relationship-table write may have restored the old fact.
# A FOREACH, not a WITH ... WHERE: every row must reach the count that follows.
_DROP_STALE_FACT_EMBEDDING = (
    " FOREACH (_ IN CASE WHEN coalesce(r.fact, '') <> coalesce(prev_fact, '') "
    "THEN [1] ELSE [] END | SET r.embedding = null)"
)


def _held(var: str) -> str:
    """What a read returns beside ``description`` for
    :meth:`GraphStore._members`: the piece count and an earlier version's list."""
    count = DESCRIPTION_COUNT_KEY
    return f"{{descriptions: {var}.descriptions, {count}: {var}.{count}}}"


def _reported_count(result: Any, attempted: int) -> int:
    """The number a write query's ``RETURN`` reports, at most ``attempted``.
    An aggregate always returns a row, so a reply without a number is from a
    store that does not count, and is read as everything written. So is no
    reply at all (``None``), an empty row or a non-finite number, which a
    custom connection may return."""
    rows = getattr(result, "result_set", None)
    row = rows[0] if isinstance(rows, list) and rows else None
    value = row[0] if isinstance(row, list | tuple) and row else None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return attempted
    return min(int(value), attempted)


def _mention_union(props: str, carry: str = "") -> str:
    """What a mention-edge write does after its MERGE of ``r``: mark an edge
    it creates as this version's (``SAID_VERSION_KEY``; one that existed
    keeps what it had), set the write's ``props``, then combine its spans and
    descriptions and attributes with what the edge held, as a merge does
    (``merge_query.mention_update``). ``carry`` (``", item"``) names a variable
    the caller reads afterwards."""
    return (
        f"ON CREATE SET r.{SAID_VERSION_KEY} = {SAID_VERSION}, "
        f"r.{MENTION_ATTRIBUTES_RECORDED_KEY} = {props}.{MENTION_ATTRIBUTES_RECORDED_KEY} "
        f"WITH r{carry}, {props} AS props, coalesce(r.spans, []) AS old_spans, "
        f"{description_members('r')} AS old_ds, r.{MENTION_ATTRIBUTES_KEY} AS old_attrs, "
        f"r.{MENTION_ATTRIBUTES_RECORDED_KEY} AS old_recorded "
        f"WITH r{carry}, props, old_spans, old_attrs, old_recorded, "
        f"{combined_descriptions('old_ds', 'props')} AS all_ds "
        f"SET r += props SET {mention_update('r', 'props')}, "
        f"r.{MENTION_ATTRIBUTES_RECORDED_KEY} = "
        f"CASE WHEN old_recorded THEN props.{MENTION_ATTRIBUTES_RECORDED_KEY} END"
    )


def _link_entity(links: str, carry: str = "") -> str:
    """Appended to an entity write that holds the entity as ``n``: create its
    ``MENTIONED_IN`` edges in the same query. ``links`` are
    :meth:`GraphStore._links_by_entity` rows; the reply is read by
    :func:`_add_linked`.

    Existing edges take the new attribute evidence now, with the entity's
    value. Their costlier description union is left to :func:`_mention_union`.
    The reply says if another entity has the same id, under another label:
    its edge may need a write too."""
    keep = f", {carry}" if carry else ""
    attrs = combined_mention_attributes(
        f"r.{MENTION_ATTRIBUTES_KEY}", f"link.properties.{MENTION_ATTRIBUTES_KEY}"
    )
    return (
        f" WITH n{keep} UNWIND {links} AS link "
        "MATCH (c:Chunk {id: link.chunk}) "
        "OPTIONAL MATCH (n)-[prev:MENTIONED_IN]->(c) "
        "WITH n, c, link, prev IS NULL AS fresh "
        "MERGE (n)-[r:MENTIONED_IN]->(c) "
        f"ON CREATE SET r += link.properties, r.{SAID_VERSION_KEY} = {SAID_VERSION} "
        f"ON MATCH SET r.{MENTION_ATTRIBUTES_KEY} = {attrs}, "
        f"r.{MENTION_ATTRIBUTES_RECORDED_KEY} = CASE WHEN link.properties."
        f"{MENTION_ATTRIBUTES_RECORDED_KEY} THEN r.{MENTION_ATTRIBUTES_RECORDED_KEY} END "
        f"WITH n, collect(CASE WHEN fresh THEN c.id END) AS linked "
        "OPTIONAL MATCH (o:__Entity__ {id: n.id}) "
        "RETURN n.id, linked, sum(CASE WHEN o IS NULL OR o = n THEN 0 ELSE 1 END)"
    )


def _add_linked(written: set[tuple[str, str]], result: Any) -> None:
    """Add to ``written`` the (entity, chunk) pairs a :func:`_link_entity` write
    reports. One row per entity: a row per edge would be cut at the server's
    result limit (10,000 by default), and the edges past it written a second
    time. A pair names every entity with that id, so with another one it is
    taken out: :meth:`GraphStore.upsert_relationships` writes all their edges."""
    for entity, chunks, others in getattr(result, "result_set", None) or []:
        pairs = {(entity, chunk) for chunk in chunks}
        if others:
            written -= pairs
        else:
            written |= pairs


#: A node with more descriptions than this is summarised into one by finalize().
SUMMARISE_OVER_MEMBERS = 5
#: Longest summary written, in characters: the prompt asks for a length, this
#: enforces it.
MAX_SUMMARY_CHARS = 1000
#: Entities one batch of summary calls covers, so a large graph is summarised
#: page by page rather than with every prompt built at once.
SUMMARY_PAGE = 200
#: Marks an entity whose description holds an LLM summary. Text cannot be taken
#: out of a summary, so after a delete that touched it, it is rebuilt from its
#: mention edges instead.
SUMMARISED_KEY = "description_summarised"
#: Reads of an entity's description before a cleanup gives up taking a removed
#: document's text off it: the write is skipped when something else wrote the
#: description since the read, and the entity is read again, after a wait that
#: grows by ``_DESCRIPTION_READ_WAIT_S`` each time.
_DESCRIPTION_READS = 5
_DESCRIPTION_READ_WAIT_S = 0.05

_DESCRIPTION_SUMMARY_PROMPT = (
    "Summarise the following descriptions of the entity '{name}' into a single "
    "concise description (max {max_tokens} tokens). Keep every fact that "
    "identifies it or tells it apart from similar entities, with names, "
    "numbers, dates and codes exactly as written.\n\n"
    "Descriptions:\n{passages}\n\n"
    "Summary:"
)

# How long a write waits for an index it just created to finish building before
# it gives up with a warning and runs anyway. ``CREATE INDEX`` returns at once
# and FalkorDB plans queries without the index until it is built: the first
# 500-key lookup on a 1M-node label scanned the label once per key and timed
# out. A 1M-node range index builds in about 1.5 s.
_INDEX_READY_WAIT_S = 60.0


def _relates_said(said: str) -> tuple[str, str]:
    """Cypher recording what each RELATES write in one call said
    (``RELATES_SAID_KEYS``): the old lists and the edge's current fact to
    read before the write, and the SET items that replace the entries of the
    writes' source chunks, or add them. ``said`` is the
    ``_said_records`` map sent with the row; a row without one records
    nothing.

    A write without a fact records, for each of its chunk's earlier entries
    (a dedup merge can leave a chunk several), the fact that entry said, or
    none (``false``, which no fact is: ``''`` is a write that emptied it):
    the fact the edge kept may be another document's, which a
    description-only write does not support. Likewise a write without a
    description.

    An edge an earlier version wrote has no lists. When one chunk is its only
    support, its text is read as that chunk's entry, so deleting the new
    write's document gives it back. With several, which of them said it is
    not known, and a guess could bring back a deleted document's text.
    """
    c, f, d, n = RELATES_SAID_KEYS
    sole = (
        f"r.{c} IS NULL AND size(coalesce(r.source_chunk_ids, [])) = 1 "
        "AND size(coalesce(r.structured_sources, [])) = 0 "
        "AND coalesce(r.fact, r.description) IS NOT NULL"
    )
    legacy = {
        c: "r.source_chunk_ids",
        f: "[coalesce(r.fact, false)]",
        d: "[coalesce(r.description, false)]",
        n: f"[coalesce(r.{DESCRIPTION_COUNT_KEY}, 0)]",
    }
    # The row's lists go into variables of their own: read through the map in
    # the nested scan below, the server copies the list at every step.
    read = "".join(
        f", CASE WHEN {sole} THEN {legacy[k]} ELSE coalesce(r.{k}, []) END AS old_{k}"
        f", coalesce({said}.{part}, []) AS new_{k}"
        for k, part in zip(RELATES_SAID_KEYS, "cfdn", strict=True)
    )
    kept = f"[i IN range(0, size(old_{c}) - 1) WHERE NOT old_{c}[i] IN new_{c}]"
    # Each new entry ``i`` as ``[i, j]`` for each earlier entry ``j`` of its
    # chunk when it lacks a fact or a description, so every one of them keeps
    # what it said there; else, or with none, as ``[i, -1]``.
    pairs = (
        f"reduce(acc = [], m IN [i IN range(0, size(new_{c}) - 1) | [[i, -1]] + "
        f"[j IN range(0, size(old_{c}) - 1) WHERE (new_{f}[i] IS NULL OR new_{d}[i] IS NULL) "
        f"AND old_{c}[j] = new_{c}[i] | [i, j]]] | "
        "acc + [p IN m WHERE size(m) = 1 OR p[1] >= 0])"
    )

    def earlier(k: str) -> str:
        return f"CASE WHEN p[1] >= 0 THEN old_{k}[p[1]] END"

    new = {
        c: f"new_{c}[p[0]]",
        f: f"coalesce(new_{f}[p[0]], {earlier(f)}, false)",
        d: f"coalesce(new_{d}[p[0]], {earlier(d)}, false)",
        n: (
            f"CASE WHEN new_{d}[p[0]] IS NOT NULL THEN new_{n}[p[0]] "
            f"ELSE coalesce({earlier(n)}, 0) END"
        ),
    }
    write = "".join(
        f", r.{k} = CASE WHEN size(new_{c}) > 0 "
        f"THEN [i IN {kept} | old_{k}[i]] + [p IN {pairs} | {new[k]}] ELSE r.{k} END"
        for k in RELATES_SAID_KEYS
    )
    return read, write


def _said_records(writes: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """What each input write of one RELATES edge said, before the writes are
    folded into one row: for each of the write's source chunks, its fact,
    description and piece count (0 for none). Folding keeps only the last
    write's text, so recorded after it, every chunk of the call would have
    vouched for that text.

    A later write from the same chunk replaces an earlier one, keeping its
    fact and description when it has none of its own (each of the chunk's
    earlier entries' when it has several); so does each of a
    chunk's ``SAID_ENTRY_KEY`` entries (several writes folded into one) after
    the one before it, which goes when it said nothing the later one does
    not. A write without a fact records null under ``f``, for
    ``_relates_said`` to fill in from its chunk's stored entry, else none. A
    write that carries ``SAID_ENTRY_KEY`` (cached chunks replaying the edge's
    text) records those entries instead of its text, and nothing for a chunk
    without one: the text it replays may be another document's. A write
    without source chunks, or with neither a fact nor a description, records
    nothing.
    """
    by_chunk: dict[str, list[tuple[Any, Any, int]]] = {}
    for props in writes:
        entries = props.get(SAID_ENTRY_KEY)
        if entries is not None:
            replayed: dict[str, list[tuple[Any, Any, int]]] = {}
            for cid, fact, description, count in entries:
                said = replayed.setdefault(cid, [])
                before = said[-1] if said else (by_chunk.get(cid) or [None])[-1]
                if fact is None and before:
                    fact = before[0]
                if description is None and before:
                    description, count = before[1], before[2]
                if said and all(
                    v is None or v == w
                    for v, w in zip(said[-1][:2], (fact, description), strict=True)
                ):
                    said.pop()
                said.append((fact, description, count or 0))
            for cid, said in replayed.items():
                by_chunk.pop(cid, None)
                by_chunk[cid] = said
            continue
        fact, description = props.get("fact"), props.get("description")
        count = props.get(DESCRIPTION_COUNT_KEY) or 0
        if fact is None and description is None:
            continue
        for cid in props.get("source_chunk_ids") or []:
            earlier = by_chunk.pop(cid, None)
            said = []
            for ef, ed, en in earlier or [(None, None, 0)]:
                entry = (
                    ef if fact is None else fact,
                    ed if description is None else description,
                    en if description is None else count,
                )
                if entry not in said:
                    said.append(entry)
            by_chunk[cid] = said
    records = [(cid, *entry) for cid, said in by_chunk.items() for entry in said]
    return {
        "c": [r[0] for r in records],
        "f": [r[1] for r in records],
        "d": [r[2] for r in records],
        "n": [r[3] for r in records],
    }


def left_in_place(label: str, key: str, node_id: str, held: Any, name: Any = None) -> bool:
    """Whether reconciling ``key`` leaves its row's node at ``node_id`` in place.

    True when the node, at an id ``key`` derives (plain or with its digest),
    holds another spelling of it as ``entity_key``: a node two keys collapsed
    onto before #420. See :meth:`GraphStore.reconcile_keyed_identity`.

    Not when the node's ``name`` derives that id and is no key's spelling: two
    rows naming ``Alice Smith`` share ``alice_smith__person`` by name, keyed
    ``ALICE_SMITH`` and ``alice_smith`` or not, and the node follows a rename.
    A placeholder's name is its key, so a node raised as one is still a key's.
    """
    key_id = compute_entity_id(key, label)
    return (
        isinstance(held, str)
        and held != key
        and compute_entity_id(held) == compute_entity_id(key)
        and (node_id == key_id or node_id.startswith(f"{key_id}#"))
        and not (
            isinstance(name, str)
            and name not in (key, held)
            and compute_entity_id(name, label) == node_id
        )
    )


class GraphStore:
    """Unified graph data access layer for FalkorDB.

    Provides:
    - Batched node upserts (MERGE)
    - Batched relationship upserts (MERGE)
    - Connected entity queries (for retrieval)
    - Schema introspection

    All operations use parameterised queries to prevent injection.

    Args:
        connection: FalkorDB connection instance.

    Example::

        store = GraphStore(connection)
        await store.upsert_nodes([node1, node2])
        await store.upsert_relationships([rel1])
    """

    def __init__(self, connection: FalkorDBConnection) -> None:
        self._conn = connection
        # ``(label, property)`` pairs known to be range-indexed. Seeded from the
        # graph on first use, then extended as this instance creates indexes.
        self._indexed: set[tuple[str, str]] | None = None

    # ── Write Operations ─────────────────────────────────────────

    _BATCH_SIZE = 500
    _STRUCTURAL_LABELS = RESERVED_NODE_LABELS
    #: Property written by entity resolution holding labels absorbed on merge.
    _MERGED_LABELS_KEY = "merged_labels"
    _REL_LABEL_HINTS: dict[str, tuple[str, str]] = {
        "PART_OF": ("Document", "Chunk"),
        "NEXT_CHUNK": ("Chunk", "Chunk"),
        "MENTIONED_IN": ("__Entity__", "Chunk"),
        "RELATES": ("__Entity__", "__Entity__"),
    }

    _LABEL_INDEXED_PROPERTIES = ("id", "entity_key")

    async def _ensure_label_id_index(self, label: str, *extra: str) -> None:
        """Range-index ``id`` and ``entity_key`` on a label before writing into it.

        Every node write is ``MERGE (n:`Label` {id: ...})``, and a MERGE can only
        use an index on the label in the *pattern*. Indexing ``__Entity__.id`` does
        not help, because that label is added by a later ``SET`` — the MERGE still
        scans every node of the specific label, which makes writing n nodes cost
        O(n^2). Measured on a structured ingest: 25k rows took 95s with an
        ``__Entity__`` index alone. ``entity_key`` is the other property a table
        write looks nodes up by — a foreign key finding its target, a row finding
        the placeholder or the renamed node it wrote last time — and those
        lookups run once per keyed row, so they get the same treatment.

        Labels come from the ontology and from mappings, so they cannot be known
        up front and are indexed the first time they are written. What the graph
        already has is read once per instance, so reopening an existing graph
        creates nothing rather than failing a CREATE per label. Failure is not
        fatal, it only costs speed. ``extra`` names further properties a caller
        is about to look nodes up by, such as a table's signed key.

        Every missing field goes into one ``CREATE INDEX``: on FalkorDB 6.0.2 the
        last of several statements sent back to back for one label sometimes
        stayed empty while reporting OPERATIONAL, so every lookup on it, and
        any plain ``MATCH`` filtering on it, found nothing. It then waits for
        the build, so the caller's first query can use the index.
        """
        if self._indexed is None:
            self._indexed = await self._read_range_indexes()
        safe_label = sanitize_cypher_label(label)
        wanted = list(dict.fromkeys((*self._LABEL_INDEXED_PROPERTIES, *extra)))
        sent = False
        for _ in range(3):
            missing = [prop for prop in wanted if (label, prop) not in self._indexed]
            if not missing:
                break
            fields = ", ".join(
                f"n.{prop}"
                if prop in self._LABEL_INDEXED_PROPERTIES
                else f"n.`{sanitize_cypher_label(prop)}`"
                for prop in missing
            )
            try:
                await self._conn.query(
                    f"CREATE INDEX FOR (n:`{safe_label}`) ON ({fields})",
                    expected_errors=("already indexed",),
                )
            except Exception as exc:
                if "already indexed" not in str(exc).lower():
                    # The graph refused, or the connection blipped: not
                    # remembered, so the next write tries again.
                    logger.debug("Range index on %s %s not created: %s", safe_label, missing, exc)
                    break
                # Another instance indexed one of these first, and FalkorDB
                # then creates none of them. Read which, and ask for the rest.
                sent = True
                self._indexed |= await self._read_range_indexes()
                continue
            logger.debug("Created range index on %s %s", safe_label, missing)
            self._indexed.update((label, prop) for prop in missing)
            sent = True
            break
        if sent:
            await self._wait_for_index(label, "NODE")

    async def _wait_for_index(self, label: str, entity_type: str) -> None:
        """Wait, up to ``_INDEX_READY_WAIT_S``, until ``label``'s index is built.

        Both 4.x and 6.0.x report ``"[Indexing] x/y: UNDER CONSTRUCTION"`` while
        building and exactly ``"OPERATIONAL"`` after. Giving up only costs
        speed: until the build ends FalkorDB plans without the index.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _INDEX_READY_WAIT_S
        delay = 0.1
        while True:
            try:
                result = await self._conn.query(
                    "CALL db.indexes() YIELD label, status, entitytype "
                    "WHERE label = $label AND entitytype = $entity_type RETURN status",
                    {"label": label, "entity_type": entity_type},
                )
            except Exception:
                logger.debug("Could not read index status for %s", label, exc_info=True)
                return
            statuses = [row[0] for row in getattr(result, "result_set", None) or [] if row]
            if all(status == "OPERATIONAL" for status in statuses):
                return
            if loop.time() >= deadline:
                logger.warning(
                    "Index on %s still building after %.0fs (%s); queries on it run "
                    "without the index until it finishes",
                    label,
                    _INDEX_READY_WAIT_S,
                    "; ".join(str(status) for status in statuses),
                )
                return
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 1.0)

    async def _read_range_indexes(self) -> set[tuple[str, str]]:
        """Every ``(label, property)`` the graph already indexes; empty if unreadable."""
        try:
            result = await self._conn.query(
                "CALL db.indexes() YIELD label, properties RETURN label, properties"
            )
        except Exception:
            logger.debug("Could not list indexes; will attempt each CREATE", exc_info=True)
            return set()
        rows = getattr(result, "result_set", None) or []
        return {
            (row[0], prop)
            for row in rows
            if isinstance(row, (list, tuple)) and len(row) >= 2 and isinstance(row[1], list)
            for prop in row[1]
            if isinstance(prop, str)
        }

    async def upsert_nodes(self, nodes: list[GraphNode]) -> int:
        """Batch upsert nodes using UNWIND, grouped by label.

        Extracted entity nodes get ``__Entity__`` as an additional label.
        Structural nodes (Chunk, Document) do NOT get ``__Entity__``.

        Args:
            nodes: List of nodes to upsert.

        Returns:
            Number of nodes upserted.
        """
        return await self._upsert_nodes(nodes, {}, set())

    async def upsert_nodes_with_mentions(
        self, nodes: list[GraphNode], mentions: list[GraphRelationship]
    ) -> list[GraphRelationship]:
        """Upsert entities, each in one query with its new ``MENTIONED_IN`` edges.

        A cleanup deletes an entity no chunk mentions
        (:meth:`delete_orphan_entities`), and one run by another client can
        fall between any two queries. FalkorDB applies one write query whole
        and one at a time per graph, so an entity written here is never in the
        graph without its edges, and what its description gained from a chunk
        is never there without the edge that records it.

        The chunks must already be written.

        Returns:
            The mentions left for :meth:`upsert_relationships`: those whose
            edge existed, whose chunk does not, whose entity is not among
            ``nodes``, or whose entity id another entity has too.
        """
        links = self._links_by_entity(mentions)
        written: set[tuple[str, str]] = set()
        await self._upsert_nodes(nodes, links, written)
        return self._not_written(mentions, written)

    def _mention_key(self, mention: GraphRelationship) -> tuple[str, str]:
        return (
            self._clean_identifier(mention.start_node_id),
            self._clean_identifier(mention.end_node_id),
        )

    def _not_written(
        self, mentions: list[GraphRelationship], written: set[tuple[str, str]]
    ) -> list[GraphRelationship]:
        return [m for m in mentions if self._mention_key(m) not in written]

    def _links_by_entity(
        self, mentions: list[GraphRelationship]
    ) -> dict[str, list[dict[str, Any]]]:
        """``mentions`` as the ``links`` rows of an entity write, by entity, one
        per chunk (folded as :meth:`upsert_relationships` folds them)."""
        links: dict[str, dict[str, dict[str, Any]]] = {}
        for mention in mentions:
            eid, cid = self._mention_key(mention)
            props = self._clean_mention_properties(mention.properties)
            rows = links.setdefault(eid, {})
            if cid in rows:
                props, _ = self._fold_properties(
                    rows[cid]["properties"],
                    props,
                    union_provenance=False,
                    join_descriptions=True,
                    union_spans=True,
                )
            rows[cid] = {"chunk": cid, "properties": props}
        return {eid: list(rows.values()) for eid, rows in links.items()}

    def _batches(self, rows: list[Any], size: Callable[[Any], int]) -> Iterator[list[Any]]:
        """``rows`` in batches of at most ``_BATCH_SIZE`` rows, and of at most
        that many links unless one row alone has more: an entity's links are
        never split from it."""
        batch: list[Any] = []
        total = 0
        for row in rows:
            n = size(row)
            if batch and (len(batch) >= self._BATCH_SIZE or total + n > self._BATCH_SIZE):
                yield batch
                batch, total = [], 0
            batch.append(row)
            total += n
        if batch:
            yield batch

    async def _upsert_nodes(
        self,
        nodes: list[GraphNode],
        links: dict[str, list[dict[str, Any]]],
        written: set[tuple[str, str]],
    ) -> int:
        """:meth:`upsert_nodes`, with ``links`` (:meth:`_links_by_entity`) in the
        same queries; the edges created are added to ``written``."""
        if not nodes:
            return 0
        if links:
            await self._ensure_label_id_index("Chunk")
            await self._ensure_label_id_index("__Entity__")

        # Group nodes by label
        by_label: dict[str, list[GraphNode]] = {}
        for node in nodes:
            by_label.setdefault(node.label, []).append(node)

        count = 0
        promotable: list[tuple[GraphNode, str]] = []
        for label, group in by_label.items():
            await self._ensure_label_id_index(label)
            safe_label = sanitize_cypher_label(label)
            is_entity = label not in self._STRUCTURAL_LABELS
            # Sanitize IDs once and filter out None / empty (bad LLM extraction)
            pre_filter = len(group)
            cleaned_group: list[tuple[GraphNode, str]] = [
                (n, self._clean_identifier(n.id)) for n in group if n.id is not None
            ]
            cleaned_group = [(n, cid) for n, cid in cleaned_group if cid.strip()]
            dropped = pre_filter - len(cleaned_group)
            if dropped:
                logger.warning(
                    "Dropped %d %s node(s) with empty id after sanitization",
                    dropped,
                    safe_label,
                )
            if not cleaned_group:
                continue
            if is_entity:
                promotable.extend(cleaned_group)
                # Relationship writes MATCH endpoints as ``__Entity__ {id}``.
                await self._ensure_label_id_index("__Entity__")
            # One row per id: see _fold_properties. Each row keeps how many
            # input nodes it stands for, so the returned count is unchanged.
            folded: dict[str, tuple[GraphNode, dict[str, Any], int, set[Any] | None]] = {}
            for n, cid in cleaned_group:
                props = self._clean_properties(n.properties)
                if is_entity:
                    for key in _ENTITY_ONLY_ON_EDGES:
                        props.pop(key, None)
                if cid in folded:
                    first, acc, weight, seen = folded[cid]
                    props, seen = self._fold_properties(
                        acc,
                        props,
                        union_provenance=False,
                        seen=seen,
                        join_descriptions=is_entity,
                    )
                    folded[cid] = (first, props, weight + 1, seen)
                else:
                    folded[cid] = (n, props, 1, None)
            rows = [(n, cid, props, weight) for cid, (n, props, weight, _) in folded.items()]
            # Process in batches
            has_links = is_entity and any(cid in links for _, cid, _, _ in rows)
            for batch in self._batches(rows, lambda row: len(links.get(row[1], ()))):
                batch_data = [{"id": cid, "properties": props} for _, cid, props, _ in batch]
                if has_links:
                    for item in batch_data:
                        item["links"] = links.get(item["id"], [])
                query = f"UNWIND $batch AS item MERGE (n:`{safe_label}` {{id: item.id}}) "
                if is_entity:
                    # Nothing marks a new entity for dedup: it has no name
                    # vector, and that is what the next finalize() looks for.
                    query += (
                        "WITH n, item, "
                        f"     {description_members('n')} AS d_old, "
                        f"     {description_members('item.properties')} AS d_new "
                        "WITH n, item, "
                        f"     {_KEEP_DESCRIPTIONS} AS d_all "
                        "SET n += item.properties "
                        f"{_JOIN_DESCRIPTION} "
                        "SET n:__Entity__"
                    )
                    if has_links:
                        query += _link_entity("item.links", "item")
                else:
                    query += "SET n += item.properties"
                try:
                    result = await self._conn.query(
                        query, {"batch": batch_data, "cap": MAX_DESCRIPTION_MEMBERS}
                    )
                    count += sum(weight for *_, weight in batch)
                    if has_links:
                        _add_linked(written, result)
                except Exception as exc:
                    logger.warning(
                        f"Batch upsert failed for {safe_label} ({len(batch)} nodes), "
                        f"falling back to individual: {exc}"
                    )
                    # Per-item fallback, mirroring the batch query so a transient
                    # batch failure cannot regress to overwriting provenance.
                    for node, cid, props, weight in batch:
                        safe_node_label = sanitize_cypher_label(node.label)
                        q = f"MERGE (n:`{safe_node_label}` {{id: $id}}) "
                        if is_entity:
                            q += (
                                "WITH n, $properties AS props, "
                                f"     {description_members('n')} AS d_old, "
                                f"     {description_members('$properties')} AS d_new "
                                "WITH n, props, "
                                f"     {_KEEP_DESCRIPTIONS} AS d_all "
                                "SET n += props "
                                f"{_JOIN_DESCRIPTION} "
                                "SET n:__Entity__"
                            )
                        else:
                            q += "SET n += $properties"
                        params = {"id": cid, "properties": props, "cap": MAX_DESCRIPTION_MEMBERS}
                        if has_links:
                            q += _link_entity("$links")
                            params["links"] = links.get(cid, [])
                        try:
                            result = await self._conn.query(q, params)
                            count += weight
                            if has_links:
                                _add_linked(written, result)
                        except Exception as inner_exc:
                            logger.warning(
                                f"Failed to upsert node {cid} "
                                f"(label={safe_node_label}): {inner_exc}"
                            )
                            raise DatabaseError(f"Node upsert failed: {inner_exc}") from inner_exc

        await self._promote_merged_labels(promotable)

        logger.debug(f"Upserted {count} nodes")
        return count

    async def _promote_merged_labels(self, nodes: list[tuple[GraphNode, str]]) -> None:
        """Add labels absorbed during resolution as real Cypher labels.

        Entity resolution collapses duplicates into one node and records the
        losers' labels in a ``merged_labels`` property, because
        ``GraphNode.label`` holds a single string. A property is not a type:
        measured against a real FalkorDB, a ``Person`` that absorbed
        ``Engineer`` was invisible to ``MATCH (n:Engineer)`` (0 rows) while the
        property lookup found it. Promoting them here keeps the merged node
        reachable under every type it was extracted as, which is the whole
        point of preserving the label.

        Failures are logged, not raised -- the labels are an enrichment and
        must not cost us the nodes themselves.
        """
        by_labels: dict[tuple[str, ...], list[str]] = {}
        for node, cid in nodes:
            raw = node.properties.get(self._MERGED_LABELS_KEY)
            if not isinstance(raw, str):
                continue
            extra: set[str] = set()
            # The exact delimiter every writer joins with; a bare "|" would
            # read a label such as "A|B" back as two.
            for part in raw.split(" | "):
                part = part.strip()
                # The survivor already carries its own label.
                if not part or part == node.label:
                    continue
                # Sanitize *before* the structural check, not after. The guard
                # compares strings, and sanitizing strips backticks, so a raw
                # "`Document`" would pass the check and then become Document —
                # landing a structural label on an entity, which is the exact
                # case this guard exists to prevent.
                try:
                    safe = sanitize_cypher_label(part)
                except ValueError:
                    logger.warning("Skipping unusable merged label %r", part)
                    continue
                # Never stamp a structural or marker label onto an entity: it
                # would surface in every MATCH (:Document) / (:Chunk) query.
                if safe in self._STRUCTURAL_LABELS or safe == "__Entity__":
                    logger.warning("Skipping structural merged label %r", part)
                    continue
                if safe == node.label:
                    continue
                extra.add(safe)
            if extra:
                by_labels.setdefault(tuple(sorted(extra)), []).append(cid)

        for labels, ids in by_labels.items():
            clause = "".join(f":`{lab}`" for lab in labels)
            # Batched like every other write in this class. Unbatched, a
            # cross-label-heavy ingest puts every matching id in one parameter
            # list, and the except below would then drop the promoted labels
            # for all of them at once.
            for start in range(0, len(ids), self._BATCH_SIZE):
                chunk = ids[start : start + self._BATCH_SIZE]
                try:
                    await self._conn.query(
                        f"UNWIND $ids AS nid MATCH (n:__Entity__ {{id: nid}}) SET n{clause}",
                        {"ids": chunk},
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to add merged labels %s to %d node(s): %s",
                        ", ".join(labels),
                        len(chunk),
                        exc,
                    )

    async def set_document_path(self, document_id: str, path: str) -> None:
        """Point a Document at the file it is now read from.

        ``update()``'s cutover rewrites the path as part of promoting the pending
        Document, but a no-op re-sync (same content hash) never reaches the
        cutover — so a table re-loaded under a new filename with identical rows
        would keep pointing at the old file.
        """
        await self._conn.query(
            "MATCH (d:Document {id: $id}) SET d.path = $path",
            {"id": document_id, "path": path},
        )

    async def resolve_by_entity_key(self, label: str, keys: Sequence[str]) -> dict[str, list[str]]:
        """``key_value -> ids`` of every node under ``label`` already carrying that key.

        Every structured node — real or placeholder — carries ``entity_key``, the
        value its row is keyed by, whoever wrote it. A foreign key arriving
        *after* its target's source must find the real node rather than create a
        placeholder beside it; this is that lookup. One batched query.

        A key is returned with **every** node holding it, not the last one the
        graph happened to list: two tables that both number ``Person`` from 1
        leave two nodes with ``entity_key = "1"``, and a third table's foreign
        key ``1`` cannot tell which it means. The caller decides what to do with
        more than one; choosing here would choose arbitrarily.
        """
        if not keys:
            return {}
        await self._ensure_label_id_index(label)
        safe_label = sanitize_cypher_label(label)
        found = await self.query_raw(
            f"UNWIND $keys AS k MATCH (n:`{safe_label}` {{entity_key: k}}) "
            f"RETURN k, collect(DISTINCT n.id)",
            {"keys": list(dict.fromkeys(keys))},
        )
        return {
            row[0]: [node_id for node_id in row[1] if node_id]
            for row in getattr(found, "result_set", None) or []
            if row[1]
        }

    async def keys_held_at(
        self, label: str, ids: Sequence[str], signed_key: str | None = None
    ) -> dict[str, tuple[Any, Any, bool, Any]]:
        """``id -> (entity_key, signed key, is_stub, name)`` of each ``label`` node at ``ids``.

        ``signed_key`` names one table's key property, read back as the second
        value -- ``None`` when not asked for or not set. One query per batch.
        """
        if not ids:
            return {}
        await self._ensure_label_id_index(label)
        safe_label = sanitize_cypher_label(label)
        signed = f"n.`{sanitize_cypher_label(signed_key)}`" if signed_key else "null"
        held: dict[str, tuple[Any, Any, bool, Any]] = {}
        unique = list(dict.fromkeys(ids))
        for start in range(0, len(unique), self._BATCH_SIZE):
            found = await self.query_raw(
                f"UNWIND $ids AS i MATCH (n:`{safe_label}` {{id: i}}) "
                f"RETURN n.id, n.entity_key, {signed}, coalesce(n.is_stub, false), n.name",
                {"ids": unique[start : start + self._BATCH_SIZE]},
            )
            for row in getattr(found, "result_set", None) or []:
                held[row[0]] = (row[1], row[2], bool(row[3]), row[4])
        return held

    async def entity_names(
        self, label: str, ids: Sequence[str]
    ) -> dict[str, tuple[str | None, str | None]]:
        """``id -> (name, entity_key)`` of every node under ``label`` with one of ``ids``.

        What a table edge's ``fact`` calls an endpoint that resolved onto a
        node another source wrote. One batched query.
        """
        if not ids:
            return {}
        await self._ensure_label_id_index(label)
        safe_label = sanitize_cypher_label(label)
        found = await self.query_raw(
            f"UNWIND $ids AS i MATCH (n:`{safe_label}` {{id: i}}) RETURN i, n.name, n.entity_key",
            {"ids": list(dict.fromkeys(ids))},
        )
        return {row[0]: (row[1], row[2]) for row in getattr(found, "result_set", None) or []}

    async def resolve_by_property(
        self, label: str, property_name: str, keys: Sequence[str]
    ) -> dict[str, list[str]]:
        """Resolve exact endpoint keys without crossing declared key spaces."""
        if not keys:
            return {}
        await self._ensure_label_id_index(label, property_name)
        safe_label = sanitize_cypher_label(label)
        safe_property = sanitize_cypher_label(property_name)
        resolved: dict[str, list[str]] = {}
        unique = list(dict.fromkeys(keys))
        for start in range(0, len(unique), self._BATCH_SIZE):
            batch = unique[start : start + self._BATCH_SIZE]
            found = await self.query_raw(
                f"UNWIND $keys AS k "
                f"MATCH (n:__Entity__:`{safe_label}` {{`{safe_property}`: k}}) "
                # Not DISTINCT: two nodes sharing one id (nothing makes ids
                # unique) are two matches, refused as ambiguous, rather than
                # one candidate the write then MATCHes twice.
                "RETURN k, collect(n.id)",
                {"keys": batch},
            )
            for row in getattr(found, "result_set", None) or []:
                if not (isinstance(row, list) and len(row) >= 2 and row[0]):
                    continue
                resolved[str(row[0])] = [node_id for node_id in row[1] if node_id]
        return resolved

    async def reconcile_keyed_identity(
        self, label: str, signed_key: str, rows: Sequence[tuple[str, str]]
    ) -> dict[str, str]:
        """Point every node carrying one of these keys at the id its name now gives it.

        An entity's id comes from its **name**, for a table row exactly as for a
        prose mention, so the two halves land on one node without a merge step.
        The row's key is an attribute — ``entity_key`` — and it is what two
        cases resolve through:

        - a **placeholder** a foreign key created before this source arrived,
          whose id was derived from the key because the name was not yet known;
        - a **rename** between exports — the row still says ``E-1`` but the name,
          and so the id, changed; the node written last time must follow rather
          than be orphaned with its prose description.

        Only nodes this table is entitled to move are considered: a placeholder
        (``is_stub = true``) carrying the key as ``entity_key``, or a row whose
        ``signed_key`` -- the key property as this table signs it -- **equals**
        the key. ``entity_key`` alone cannot decide: it is one slot every table
        writes, so a person ``hr.csv`` numbers ``1`` and ``crm.csv`` numbers ``2``
        holds whichever key was written last, and matching on it would let
        ``hr.csv``'s row ``2`` claim that person's node -- measured: Alice's CRM
        email and record provenance moved onto Bob. The signed key is the one
        value only this table writes, under this table's meaning of the key.

        ``rows`` are ``(entity_key, new_id)``. A qualifying node under ``label``
        with that key and a different id is **renamed in place** when nothing is
        at ``new_id`` (edges stay on the node), or **merged** into what is (edges
        remapped, properties carried, old node deleted). One batched lookup.

        Returns ``old_id -> new_id`` for every node moved either way. A caller
        holding ids it read before this ran -- ``update()`` snapshots the live
        document's entities for its cleanup -- has to apply it, or the cleanup
        looks for nodes under ids that no longer exist and the stale edges
        between renamed rows outlive the export that dropped them.
        """
        if not rows:
            return {}
        await self._ensure_label_id_index(label, signed_key)
        safe_label = sanitize_cypher_label(label)
        safe_key = sanitize_cypher_label(signed_key)
        params = {"rows": [{"k": key, "new_id": new_id} for key, new_id in rows]}
        # Two patterns rather than one OR, so each can use its index.
        signed = await self.query_raw(
            f"UNWIND $rows AS it "
            f"MATCH (n:`{safe_label}` {{`{safe_key}`: it.k}}) "
            f"WHERE n.id <> it.new_id "
            f"RETURN it.new_id, it.k, n.id, n.entity_key, n.name",
            params,
        )
        # Before #420 keys differing only in case or spacing derived one id, so
        # two tables keying ``ab-1`` and ``AB-1`` wrote one node. Whichever key
        # it now holds is that node's; moving it for the other would carry the
        # first key along, and the first key's re-sync would move it back. It
        # stays, and this table's row is written fresh at its own id: the
        # re-sync then takes this table's columns off the node it left. Only
        # at an id the key derives, plain or with its digest, and not its
        # name's: a node two keys share because both rows name it still
        # follows a rename.
        owned: dict[str, list[str]] = {}
        for new_id, key, old_id, held, name in getattr(signed, "result_set", None) or []:
            if left_in_place(label, key, old_id, held, name):
                continue
            ids = owned.setdefault(new_id, [])
            if old_id not in ids:
                ids.append(old_id)
        placeholders = await self.query_raw(
            f"UNWIND $rows AS it "
            f"MATCH (n:`{safe_label}` {{entity_key: it.k}}) "
            f"WHERE n.id <> it.new_id AND n.is_stub = true "
            f"RETURN it.new_id AS new_id, collect(DISTINCT n.id) AS old_ids",
            params,
        )
        # A placeholder is "the row keyed thus", and a link was parked on one
        # because more than one real node answered to the key (two tables
        # numbering this label from 1). Claiming it here for whichever table
        # re-syncs first would make the choice the link refused to make. A
        # real node under another table's key is such an owner; this table's
        # own row for the key -- possibly still under last export's id -- is not.
        contested = await self.query_raw(
            f"UNWIND $rows AS it "
            f"MATCH (n:`{safe_label}` {{entity_key: it.k}}) "
            f"WHERE n.id <> it.new_id AND NOT coalesce(n.is_stub, false) "
            f"AND (n.`{safe_key}` IS NULL OR n.`{safe_key}` <> it.k) "
            f"RETURN DISTINCT it.new_id",
            params,
        )
        contested_ids = {row[0] for row in getattr(contested, "result_set", None) or []}
        to_move: dict[str, list[str]] = {new_id: list(ids) for new_id, ids in owned.items()}
        for new_id, old_ids in getattr(placeholders, "result_set", None) or []:
            if new_id in contested_ids:
                logger.warning(
                    "%s: placeholder for a key another table's row also carries left "
                    "in place rather than claimed for %s",
                    label,
                    new_id,
                )
                continue
            seen = to_move.setdefault(new_id, [])
            seen.extend(old_id for old_id in old_ids if old_id not in seen)
        moved: dict[str, str] = {}
        renamed = merged = 0
        # Two rows that swapped names: each one's new id is the other's current
        # id. Moving either directly would merge it into a node that is itself
        # about to leave. Such a node steps aside under a transient id first and
        # takes its place once the other has gone.
        movers = {old_id for old_ids in to_move.values() for old_id in old_ids}
        deferred: list[tuple[str, str]] = []
        for new_id, old_ids in to_move.items():
            for old_id in old_ids:
                moved[old_id] = new_id
                if new_id in movers:
                    aside = f"{old_id}__swapping"
                    await self.query_raw(
                        "MATCH (n:__Entity__ {id: $old}) SET n.id = $aside "
                        + deleted_record_clause("[$old]"),
                        {"old": old_id, "aside": aside},
                    )
                    deferred.append((aside, new_id))
                    continue
                renamed_here, merged_here = await self._move_entity(old_id, new_id)
                renamed += renamed_here
                merged += merged_here
        for aside, new_id in deferred:
            renamed_here, merged_here = await self._move_entity(aside, new_id)
            renamed += renamed_here
            merged += merged_here
        if moved:
            logger.info(
                "%s: %d node(s) renamed to their name-derived id, %d merged into an "
                "existing node of that name",
                label,
                renamed,
                merged,
            )
        return moved

    async def _move_entity(self, old_id: str, new_id: str) -> tuple[int, int]:
        """Rename the node at ``old_id`` to ``new_id``, or fold it into what is there.

        Returns ``(renamed, merged)`` -- one of them 1.

        Raises:
            DatabaseError: the two nodes changed between every read and its
                fold (``_FOLD_READS`` tries), or a query failed.
        """
        for _ in range(_FOLD_READS):
            read = await read_for_merge(self, new_id, old_id)
            if read is None:
                # The embedding is of the old name; left on the node, vector
                # search kept finding the row under a name it no longer has.
                # Without it the node is pending dedup again — the new name is
                # new to dedup too — and the next finalize() embeds and checks
                # it. The old id leaves a deleted record, so a merge planned on
                # it is not applied to the node.
                await self.query_raw(
                    "MATCH (n:__Entity__ {id: $old}) SET n.id = $new REMOVE n.embedding "
                    + deleted_record_clause("[$old]"),
                    {"old": old_id, "new": new_id},
                )
                return 1, 0
            # Something already sits at new_id — a prose mention of the same
            # name, typically. Fold the old node into it in one query, which
            # also makes the result pending dedup again: it now carries the
            # row's identity, which no dedup run has seen with it. The query
            # unions provenance itself, from the values at write time, and
            # writes nothing if anything this read saw has changed since.
            carry = properties_to_carry(read.keep, read.dup, never=self._NEVER_CARRY_ON_RECONCILE)
            sets = copy_on_server(carry)
            if carry:
                sets.append("s += $carry")
            if "description" in carry:
                # Written in this version's form: an earlier version's list
                # on the survivor goes (read first, it would hide what the
                # fold added), and a one-piece description has no count.
                sets.append(f"s.{LEGACY_LIST_KEY} = null")
                if DESCRIPTION_COUNT_KEY not in carry:
                    sets.append(f"s.{DESCRIPTION_COUNT_KEY} = null")
            result = await self.query_raw(
                fold_query(read.kinds, sets),
                {
                    "old": old_id,
                    "new": new_id,
                    "handled": handled(read.kinds),
                    **snapshot_params(read, carry),
                },
            )
            if result.result_set and result.result_set[0][0] is True:
                return 0, 1
        raise DatabaseError(
            f"Could not fold entity {old_id!r} into {new_id!r}: one of them kept changing "
            "between its read and the fold"
        )

    # The row about to be written sets ``is_stub`` itself; a placeholder's
    # ``True`` must not land on the node first and then have to be undone.
    _NEVER_CARRY_ON_RECONCILE = frozenset({"id", "embedding", "is_stub"})
    #: Nodes a label-wide delete removes per query. Each query writes the
    #: deleted records of its own nodes, so no query holds the whole label.
    _DELETE_BATCH = 10_000

    async def upsert_reference_nodes(self, references: Sequence[ReferenceNode]) -> int:
        """Write foreign-key reference nodes: the key always, the name never.

        A reference is a claim that an entity *exists* under a key, never a
        claim about what it is called. ``upsert_nodes`` issues ``SET n +=
        properties`` unconditionally, so a row referencing ORG-42 would
        overwrite the ``name`` a dimension source already supplied ("Acme Corp")
        with the raw key ("ORG-42"). Entity vector search embeds ``name``, so
        that silently makes the organisation unfindable while every structural
        metric stays green.

        The write is split so the order of sources cannot decide the graph:

        - **ON CREATE** the reference creates a keyed placeholder — its
          properties, the fallback ``name``, ``is_stub: true`` — for the owning
          source to fill in when it arrives.
        - **ON MATCH** it adds only what a pointer knows: its own signed key
          column, ``entity_key`` if the node has none yet, and ``is_stub: true``
          if nothing has said otherwise. The name and every other property stay
          as the owner — or the document that mentioned the entity first —
          wrote them.

        ON CREATE alone left a node a document had already created without any
        key at all, so the next table pointing at the same key could not find
        it and raised a placeholder beside it.

        Args:
            references: :class:`ReferenceNode` entries.

        Returns:
            Number of references written.
        """
        return await self._upsert_reference_nodes(references, {}, set())

    async def upsert_reference_nodes_with_mentions(
        self, references: Sequence[ReferenceNode], mentions: list[GraphRelationship]
    ) -> list[GraphRelationship]:
        """:meth:`upsert_reference_nodes`, each reference in one query with its new
        ``MENTIONED_IN`` edges, as :meth:`upsert_nodes_with_mentions` does.
        Returns the mentions left, likewise."""
        written: set[tuple[str, str]] = set()
        await self._upsert_reference_nodes(references, self._links_by_entity(mentions), written)
        return self._not_written(mentions, written)

    async def _upsert_reference_nodes(
        self,
        references: Sequence[ReferenceNode],
        links: dict[str, list[dict[str, Any]]],
        written: set[tuple[str, str]],
    ) -> int:
        if not references:
            return 0
        if links:
            await self._ensure_label_id_index("Chunk")
            await self._ensure_label_id_index("__Entity__")
        by_label: dict[str, list[dict[str, Any]]] = {}
        for reference in references:
            node_id, label, fallback, properties = ReferenceNode(*reference)
            cleaned = self._clean_identifier(node_id)
            if not cleaned.strip():
                continue
            cleaned_properties = self._clean_properties(dict(properties or {}))
            for key in _ENTITY_ONLY_ON_EDGES:
                cleaned_properties.pop(key, None)
            by_label.setdefault(label, []).append(
                {
                    "id": cleaned,
                    "name": fallback,
                    "properties": cleaned_properties,
                    # What may land on a node that already exists: the pointer's
                    # own signed column, never the SDK-owned identity it would
                    # otherwise demote (``is_stub``) or overwrite (``entity_key``),
                    # and not provenance, which is unioned below like any write.
                    "claims": {
                        k: v
                        for k, v in cleaned_properties.items()
                        if k not in ("entity_key", "is_stub", "source_chunk_ids")
                    },
                }
            )

        count = 0
        for label, batch_all in by_label.items():
            await self._ensure_label_id_index(label)
            safe_label = sanitize_cypher_label(label)
            if links:
                for item in batch_all:
                    item["links"] = links.get(item["id"], [])
            for batch in self._batches(batch_all, lambda item: len(item.get("links", ()))):
                query = (
                    f"UNWIND $batch AS item "
                    f"MERGE (n:`{safe_label}` {{id: item.id}}) "
                    f"ON CREATE SET n += item.properties, n.name = item.name, "
                    f"n.is_stub = true "
                    f"ON MATCH SET n += item.claims, "
                    f"n.entity_key = coalesce(n.entity_key, item.properties.entity_key), "
                    f"n.is_stub = coalesce(n.is_stub, true) "
                    f"SET n:__Entity__"
                )
                if links:
                    query += _link_entity("item.links", "item")
                try:
                    result = await self._conn.query(query, {"batch": batch})
                    count += len(batch)
                    if links:
                        _add_linked(written, result)
                except Exception as exc:
                    logger.warning(
                        f"Reference upsert failed for [{safe_label}] ({len(batch)} refs): {exc}"
                    )
                    raise DatabaseError(f"Reference upsert failed: {exc}") from exc
        logger.debug(f"Upserted {count} reference nodes")
        return count

    @staticmethod
    def _members(description: Any, held: Any) -> list[str]:
        """The description pieces of a node or a mention edge
        (:func:`description_pieces`). ``held`` is what a read returned beside
        the string (:func:`_held`: the count and an earlier version's list),
        or a bare list, read as an earlier version's."""
        return description_pieces(GraphStore._held_props(description, held))

    @staticmethod
    def _held_props(description: Any, held: Any) -> dict[str, Any]:
        """``description`` and what a read returned beside it, as properties."""
        props: dict[str, Any] = {"description": description}
        if isinstance(held, dict):
            props.update(held)
        else:
            props[LEGACY_LIST_KEY] = held
        return props

    async def _write_description(
        self,
        eid: str,
        old: str,
        members: list[str],
        *,
        summarised: bool | None = None,
        taken: Sequence[str] = (),
    ) -> int:
        """Set an entity's description to ``members`` — only if it still reads
        ``old``, so a write made meanwhile is never lost. ``summarised`` sets
        (True) or clears (False) the summary marker; ``None`` leaves it.
        ``taken``: only if no mention edge says any of these. A write that adds
        a text the description already holds leaves it reading ``old``."""
        pieces = split_description(join_description(members))
        desc, count = join_description(pieces), description_count(pieces)
        marker = ""
        if summarised is not None:
            marker = f", e.{SUMMARISED_KEY} = " + ("true" if summarised else "null")
        r = await self._conn.query(
            "MATCH (e:__Entity__ {id: $id}) WHERE coalesce(e.description, '') = $old "
            + (
                "OPTIONAL MATCH (e)-[m:MENTIONED_IN]->(:Chunk) WHERE m.description IS NOT NULL "
                f"AND any(d IN {description_members('m')} WHERE d IN $taken) "
                "WITH e, count(m) AS saying WHERE saying = 0 "
                if taken
                else ""
            )
            + f"SET e.description = $desc, e.{DESCRIPTION_COUNT_KEY} = $count, "
            "e.descriptions = null" + marker + " RETURN count(e)",
            # A summary is one piece: join_description replaces a "|" in it.
            {"id": eid, "old": old, "desc": desc or None, "count": count}
            | ({"taken": list(taken)} if taken else {}),
        )
        return r.result_set[0][0] if r.result_set else 0

    async def summarise_long_descriptions(
        self,
        llm: Any,
        *,
        over: int = SUMMARISE_OVER_MEMBERS,
        max_tokens: int = 150,
        failures: list[str] | None = None,
    ) -> int:
        """finalize()'s description pass: every entity holding more than
        ``over`` descriptions gets one, the LLM's summary of the descriptions
        it holds — an earlier summary among them, so the input is bounded by
        what a node holds however often the entity is mentioned. Found by one
        scan, summarised ``SUMMARY_PAGE`` entities at a time (the LLM's own
        concurrency limit applies within a page), cut to ``MAX_SUMMARY_CHARS``,
        and each written only if the description is unchanged since it was
        read. Returns how many were replaced; ``failures``, when given, gets
        each entity whose summary failed, with its error. A page whose LLM
        call or write raises is listed there and the pass goes on, so it
        raises only when its scan fails, before anything is written."""
        rows = (
            await self._conn.query(
                # The count says how many pieces; only an earlier version's
                # list, which has none, is read and counted.
                "MATCH (e:__Entity__) "
                f"WHERE e.{DESCRIPTION_COUNT_KEY} > $over OR (e.{LEGACY_LIST_KEY} IS NOT NULL "
                f"AND size({description_members('e')}) > $over) "
                f"RETURN e.id, e.name, coalesce(e.description, ''), {_held('e')}",
                {"over": over},
            )
        ).result_set or []
        # A count left stale by a direct write of ``description`` selects a
        # node whose text no longer holds that many pieces: it is not long.
        found = [
            (eid, name or eid, current, self._members(current, held))
            for eid, name, current, held in rows
        ]
        found = [row for row in found if len(row[3]) > over]
        written = 0
        failed: list[str] = failures if failures is not None else []
        for start in range(0, len(found), SUMMARY_PAGE):
            page = found[start : start + SUMMARY_PAGE]
            prompts = [
                _DESCRIPTION_SUMMARY_PROMPT.format(
                    name=name,
                    max_tokens=max_tokens,
                    passages="\n".join(f"- {m}" for m in members),
                )
                for _, name, _, members in page
            ]
            done = 0
            try:
                replies = await llm.abatch_invoke(prompts)
                for (eid, _name, current, _members), item in zip(page, replies):
                    # Made one piece before it is measured: a "|" becomes
                    # " ¦ ", so the limit holds for what is stored.
                    text = description_piece(
                        item.response.content if item.ok and item.response else ""
                    )
                    if not text:
                        failed.append(f"{eid} ({item.error or 'empty reply'})")
                    if len(text) > MAX_SUMMARY_CHARS:
                        text = text[: MAX_SUMMARY_CHARS - 1].rsplit(" ", 1)[0].rstrip() + "…"
                    if text:
                        written += await self._write_description(
                            eid, current, [text], summarised=True
                        )
                    done += 1
            except Exception as exc:
                failed.extend(f"{eid} ({exc})" for eid, *_ in page[done:])
        if failed:
            # Still over the limit, so the next finalize() tries them again.
            logger.warning(
                "Could not summarise %d long entity description(s); kept as they are: %s",
                len(failed),
                ", ".join(failed[:10]),
            )
        logger.info("Summarised %d of %d long entity descriptions", written, len(found))
        return written

    async def capture_cleanup_said(self, document_id: str, chunk_ids: list[str]) -> None:
        """Record on the Document what its ``chunk_ids``' mention edges say,
        before those chunks are deleted: ``cleanup_said_ids[i]`` is the entity
        and ``cleanup_said[i]`` what one chunk said about it. The cleanup that
        follows takes exactly that text off the entities' descriptions
        (:meth:`rebuild_entity_descriptions`); stored with the rest of the
        cleanup state, so a resumed cleanup still has it."""
        ids: list[str] = []
        said: list[str] = []
        seen: set[tuple[str, str]] = set()
        for start in range(0, len(chunk_ids), self._BATCH_SIZE):
            rows = (
                await self._conn.query(
                    "UNWIND $cids AS cid "
                    "MATCH (:Chunk {id: cid})<-[m:MENTIONED_IN]-(e:__Entity__) "
                    f"RETURN e.id, m.description, {_held('m')}",
                    {"cids": chunk_ids[start : start + self._BATCH_SIZE]},
                )
            ).result_set or []
            for eid, description, descriptions in rows:
                for d in self._members(description, descriptions):
                    if (eid, d) not in seen:
                        seen.add((eid, d))
                        ids.append(eid)
                        said.append(d)
        await self._conn.query(
            "MATCH (d:Document {id: $id}) SET d.cleanup_said_ids = $ids, d.cleanup_said = $said",
            {"id": document_id, "ids": ids, "said": said},
        )

    async def get_cleanup_said(self, document_id: str) -> dict[str, set[str]]:
        """What :meth:`capture_cleanup_said` recorded, by entity, as pieces:
        each recorded text is one piece (:func:`description_piece`), so a
        piece holding "|" that a cleanup an earlier version started recorded
        is read whole, as that version's descriptions are."""
        rows = (
            await self._conn.query(
                "MATCH (d:Document {id: $id}) RETURN d.cleanup_said_ids, d.cleanup_said LIMIT 1",
                {"id": document_id},
            )
        ).result_set or []
        out: dict[str, set[str]] = {}
        if rows:
            ids, said = rows[0]
            for eid, d in zip(ids or [], said or []):
                if isinstance(eid, str) and isinstance(d, str):
                    # One piece as recorded: a cleanup an earlier version
                    # started recorded a piece holding "|" whole.
                    piece = description_piece(d)
                    if piece:
                        out.setdefault(eid, set()).add(piece)
        return out

    async def get_cleanup_attribute_names(self, document_id: str) -> list[str]:
        """Read the property names with recorded evidence to reconcile."""
        rows = (
            await self._conn.query(
                "MATCH (d:Document {id: $id}) "
                f"UNWIND d.{_CLEANUP_ATTRIBUTES_KEY} AS item RETURN DISTINCT item[1]",
                {"id": document_id},
                read_only=True,
            )
        ).result_set or []
        names: list[str] = []
        for (name,) in rows:
            if not isinstance(name, str) or not is_prose_attribute_name(name):
                raise DatabaseError(f"Invalid prose attribute evidence key on {document_id!r}")
            names.append(name)
        return names

    async def rebuild_entity_attributes(
        self, document_id: str, names: list[str], protected: dict[str, set[str]]
    ) -> int:
        """Retract unsupported prose attributes after cutover, without an LLM.

        Each write reads the removed values, the current property and the
        remaining mention evidence in that same statement. A concurrent delete
        cannot invalidate a replacement between reading it and setting it.
        Legacy mentions with unknown evidence conservatively prevent retraction.
        """
        written = 0
        # A concurrent attribute rename can change which keys are left to
        # process. Check again before allowing the caller to clear cleanup state.
        for _ in range(_ATTRIBUTE_CLEANUP_PASSES):
            for name in names:
                prop = f"e.`{sanitize_cypher_label(name)}`"
                result = await self._conn.query(
                    "MATCH (d:Document {id: $id}) "
                    "CALL { WITH d "
                    f"UNWIND [a IN d.{_CLEANUP_ATTRIBUTES_KEY} WHERE a[1] = $name] AS a "
                    "WITH a[0] AS eid, collect(a[2]) AS removed "
                    "MATCH (e:__Entity__ {id: eid}) "
                    f"WHERE {prop} IN removed AND none(l IN labels(e) WHERE l IN $protected) "
                    "OPTIONAL MATCH (e)-[m:MENTIONED_IN]->(c:Chunk) "
                    f"WITH e, c, [a IN coalesce(m.{MENTION_ATTRIBUTES_KEY}, []) "
                    "WHERE a[0] = $name | a[1]] AS vals, "
                    f"m IS NOT NULL AND NOT coalesce(m.{MENTION_ATTRIBUTES_RECORDED_KEY}, false) "
                    "AND c.record_key IS NULL AS unknown "
                    "ORDER BY c.id "
                    f"WITH e, count(CASE WHEN {prop} IN vals OR unknown THEN 1 END) AS kept, "
                    "head(collect(head(vals))) AS replacement "
                    f"WHERE kept = 0 SET {prop} = replacement RETURN count(e) AS changed }} "
                    f"SET d.{_CLEANUP_ATTRIBUTES_KEY} = "
                    f"[a IN d.{_CLEANUP_ATTRIBUTES_KEY} WHERE a[1] <> $name] RETURN changed",
                    {"id": document_id, "name": name, "protected": sorted(protected.get(name, ()))},
                )
                if result.result_set:
                    written += result.result_set[0][0]
            names = await self.get_cleanup_attribute_names(document_id)
            if not names:
                return written
        raise DatabaseError(
            f"Prose attribute cleanup for {document_id!r} did not finish; "
            "cleanup state retained for recovery"
        )

    async def rebuild_entity_descriptions(self, ids: list[str], said: dict[str, set[str]]) -> int:
        """After a delete or an update cut some chunks away: take what those
        chunks said (``said``, from :meth:`capture_cleanup_said`) off the
        descriptions of the entities in ``ids`` (only those ``said`` has text
        for are read), so nothing a removed document said stays on them. No
        LLM call.

        - A description only a removed chunk said is dropped; one a remaining
          mention edge still says (an unchanged chunk an update kept) stays.
          Everything else on the node stays: text from documents ingested by
          an earlier version, whose edges record nothing, is never lost.
        - A node that was full (``MAX_DESCRIPTION_MEMBERS``) may have left a
          later mention's description on its edge only; the places the
          removed text frees are filled from the remaining edges.
        - An entity whose description holds an LLM summary cannot have the
          removed text taken out of the summary. When every remaining mention
          edge says something, it is rebuilt from them
          (``MAX_DESCRIPTION_MEMBERS`` of them, in chunk-id order, summarised
          again by the next finalize()); otherwise its summary is kept and the
          removed text is dropped from beside it, as above. A table row's
          edge never says anything and holds no text, so it does not count.

        Each entity is written only if unchanged since read, and read again
        when something else wrote it meanwhile. One that still changes after
        ``_DESCRIPTION_READS`` reads is logged and left: this runs after the
        delete or update has taken effect, so it does not fail it.
        Returns how many were replaced.
        """
        ids = list(dict.fromkeys(eid for eid in ids if said.get(eid)))
        written = 0
        for start in range(0, len(ids), self._BATCH_SIZE):
            batch = ids[start : start + self._BATCH_SIZE]
            for attempt in range(_DESCRIPTION_READS):
                if attempt:
                    await asyncio.sleep(_DESCRIPTION_READ_WAIT_S * attempt)
                batch, n = await self._take_said_off(batch, said)
                written += n
                if not batch:
                    break
            else:
                logger.warning(
                    "%d entity description(s) kept changing while a removed "
                    "document's text was taken off them; it may remain on: %s",
                    len(batch),
                    batch[:10],
                )
        return written

    async def _take_said_off(
        self, ids: list[str], said: dict[str, set[str]]
    ) -> tuple[list[str], int]:
        """One read-and-write pass of :meth:`rebuild_entity_descriptions`.
        Returns the entities written meanwhile by something else (to read
        again) and how many were replaced."""
        rows = (
            await self._conn.query(
                "UNWIND $ids AS eid MATCH (e:__Entity__ {id: eid}) "
                "CALL { WITH e OPTIONAL MATCH (e)-[u:MENTIONED_IN]->(c:Chunk) "
                f"RETURN collect(CASE WHEN u IS NOT NULL AND u.{SAID_VERSION_KEY} IS NULL "
                "AND c.record_key IS NULL THEN 1 END)[..1] AS undescribed } "
                f"RETURN e.id, coalesce(e.description, ''), {_held('e')}, "
                f"coalesce(e.{SUMMARISED_KEY}, false), size(undescribed) > 0",
                {"ids": ids},
            )
        ).result_set or []
        changed: list[str] = []
        written = 0
        for eid, current, held, summarised, undescribed in rows:
            gone = said.get(eid, set())
            members = self._members(current, held)
            rebuild = summarised and not undescribed
            if rebuild:
                # An update removes unchanged chunks too, whose new copies say
                # the same: a summary nothing was taken from stays.
                still = await self._remaining_said(eid, among=list(gone))
                if set(still) >= gone:
                    continue
                kept = await self._remaining_said(eid, limit=MAX_DESCRIPTION_MEMBERS)
                taken = gone.difference(still)
            else:
                dropped = [m for m in members if m in gone]
                if not dropped:
                    continue
                still = await self._remaining_said(eid, among=dropped)
                if undescribed:
                    # Two different items of an earlier version's text that
                    # read as one piece: the removed chunk said one of them,
                    # and an edge that records nothing may have said the other.
                    still += shared_earlier_pieces(self._held_props(current, held))
                kept = [m for m in members if m not in gone or m in still]
                taken = set(dropped).difference(still)
                # Not beside a kept summary, which may already cover them.
                if not summarised and len(members) >= MAX_DESCRIPTION_MEMBERS > len(kept):
                    kept += await self._remaining_said(
                        eid, limit=MAX_DESCRIPTION_MEMBERS - len(kept), besides=kept
                    )
            if kept == members:
                continue
            if await self._write_description(
                eid,
                current,
                kept,
                summarised=False if rebuild else None,
                taken=sorted(taken),
            ):
                written += 1
            else:
                changed.append(eid)
        return changed, written

    async def _remaining_said(
        self,
        eid: str,
        *,
        limit: int | None = None,
        among: list[str] | None = None,
        besides: list[str] | None = None,
    ) -> list[str]:
        """What ``eid``'s remaining mention edges say, each description once,
        in the order of the first chunk (by id) that says it: only those in
        ``among`` when given, none in ``besides``, the first ``limit``."""
        rows = (
            await self._conn.query(
                "MATCH (e:__Entity__ {id: $id})-[m:MENTIONED_IN]->(c:Chunk) "
                "WHERE m.description IS NOT NULL "
                f"UNWIND {description_members('m')} AS d "
                "WITH d, min(c.id) AS first "
                "WHERE ($among IS NULL OR d IN $among) AND NOT d IN $besides "
                "RETURN d ORDER BY first" + (" LIMIT $limit" if limit is not None else ""),
                {"id": eid, "among": among, "besides": besides or [], "limit": limit},
            )
        ).result_set or []
        return [d for (d,) in rows if isinstance(d, str) and d.strip()]

    async def upsert_relationships(
        self,
        relationships: list[GraphRelationship],
        *,
        snapshot_property: str | None = None,
    ) -> int:
        """Batch upsert relationships using UNWIND, grouped by type.

        Args:
            relationships: List of relationships to upsert.
            snapshot_property: A RELATES property holding a relationship-table
                run's snapshot number (see :meth:`next_relationship_snapshot`).
                An edge keeps the larger of its stored and incoming number, so a
                run that started earlier and writes later cannot make a newer
                run's edges look stale to that run's cleanup.

        Returns:
            Number of relationships upserted. One whose start or end node is
            not in the graph is not written and not counted. A relationship-table
            ingest that sees such a shortfall records it in ``incomplete_writes``
            and skips :meth:`finalize_relationship_snapshot`, so no stale edges
            are deleted on that run.
        """
        if not relationships:
            return 0

        # Group relationships by type
        by_type: dict[str, list[GraphRelationship]] = {}
        for rel in relationships:
            by_type.setdefault(rel.type, []).append(rel)

        # A snapshot number is read before ``SET r += ...`` overwrites it and
        # the larger of the stored and incoming one is kept.
        #
        # A relationship-table write also keeps the ``fact`` of an edge a
        # document supports: the table's is one template per mapping, and
        # replacing the document's would leave an edge's fact out of step
        # with the text its embedding was made from.
        old_snapshot = batch_snapshot = item_snapshot = ""
        if snapshot_property:
            safe_snapshot = sanitize_cypher_label(snapshot_property)
            old_snapshot = f", r.`{safe_snapshot}` AS old_snapshot, r.fact AS old_fact"
            batch_snapshot, item_snapshot = (
                f" SET r.`{safe_snapshot}` = CASE WHEN old_snapshot > "
                f"{incoming}.`{safe_snapshot}` THEN old_snapshot "
                f"ELSE {incoming}.`{safe_snapshot}` END, "
                "r.fact = CASE WHEN size(old) > 0 AND old_fact IS NOT NULL "
                "THEN old_fact ELSE r.fact END"
                for incoming in ("item.properties", "$properties")
            )

        # A dedup merge that collapses two RELATES edges stores their joined
        # description with a piece count. A write that replaces the
        # description replaces the count with its own (none for one piece);
        # kept, the count would split text it was not written for at ``|``.
        # A write without a description leaves both as they were.
        batch_piece_count, item_piece_count = (
            f", r.{DESCRIPTION_COUNT_KEY} = CASE WHEN {incoming}.description IS NOT NULL "
            f"THEN {incoming}.{DESCRIPTION_COUNT_KEY} ELSE r.{DESCRIPTION_COUNT_KEY} END"
            for incoming in ("item.properties", "props")
        )

        # What each document's write said, so removing one document's chunks
        # can take its text off an edge another document still supports.
        batch_said_read, batch_said_write = _relates_said("item.said")
        item_said_read, item_said_write = _relates_said("$said")

        count = 0
        for rel_type, group in by_type.items():
            safe_rel_type = sanitize_cypher_label(rel_type)
            # Sanitize IDs once and filter out empty endpoints
            pre_filter = len(group)
            cleaned_group: list[tuple[GraphRelationship, str, str]] = [
                (
                    rel,
                    self._clean_identifier(rel.start_node_id),
                    self._clean_identifier(rel.end_node_id),
                )
                for rel in group
            ]
            cleaned_group = [
                (rel, sid, eid) for rel, sid, eid in cleaned_group if sid.strip() and eid.strip()
            ]
            dropped = pre_filter - len(cleaned_group)
            if dropped:
                logger.warning(
                    "Dropped %d [%s] relationship(s) with empty endpoint id after sanitization",
                    dropped,
                    safe_rel_type,
                )
            if not cleaned_group:
                continue
            hint_src, hint_tgt = self._REL_LABEL_HINTS.get(rel_type, ("__Entity__", "__Entity__"))
            await self._ensure_label_id_index(hint_src)
            await self._ensure_label_id_index(hint_tgt)
            # One row per MERGE key — the pair, plus ``rel_type`` for RELATES —
            # see _fold_properties. Each row keeps how many input relationships
            # it stands for, so the returned count is unchanged.
            is_relates = rel_type == "RELATES"
            folded: dict[
                tuple[str, str, Any],
                tuple[GraphRelationship, dict[str, Any], int, set[Any] | None],
            ] = {}
            # Each RELATES key's input writes as written, for _said_records.
            writes: dict[tuple[str, str, Any], list[dict[str, Any]]] = {}
            for rel, sid, eid in cleaned_group:
                props = (
                    self._clean_mention_properties(rel.properties)
                    if rel_type == "MENTIONED_IN"
                    else self._clean_properties(rel.properties)
                )
                props.pop(SAID_ENTRY_KEY, None)
                # Read before cleaning, which drops an empty list; its text
                # cleaned as the stored text is, for cleanup to match it.
                entry = (rel.properties or {}).get(SAID_ENTRY_KEY)
                if entry is not None:
                    entry = [
                        [self._sanitize_string(v) if isinstance(v, str) else v for v in e]
                        for e in entry
                    ]
                # A blank signed property (a relationship table's empty cell,
                # or a LIST cell with no items, which ``_clean_properties``
                # drops) is sent as null, which ``SET r += ...`` removes;
                # left out, the edge kept the value an earlier run wrote. A
                # REMOVE clause per combination of blank cells split each
                # batch into up to one query per row.
                # Relationship-table writes only: a node table's link edges keep
                # leaving a blank property out, as before, so a later blank row
                # in one batch cannot clear what an earlier row wrote.
                if snapshot_property:
                    props.update(
                        (name, None)
                        for name, value in rel.properties.items()
                        if "__" in name
                        and name not in props
                        and (value is None or isinstance(value, list))
                    )
                rel_key = merge_key_value(props.get("rel_type", "")) if is_relates else ""
                key = (sid, eid, rel_key)
                if is_relates:
                    # Copies the lists, which folding extends in place.
                    said_props = {
                        k: list(v) if isinstance(v, list) else v for k, v in props.items()
                    }
                    if entry is not None:
                        said_props[SAID_ENTRY_KEY] = entry
                    writes.setdefault(key, []).append(said_props)
                if key in folded:
                    first, acc, weight, seen = folded[key]
                    props, seen = self._fold_properties(
                        acc,
                        props,
                        union_provenance=is_relates,
                        seen=seen,
                        join_descriptions=rel_type == "MENTIONED_IN",
                        union_spans=rel_type == "MENTIONED_IN",
                    )
                    folded[key] = (first, props, weight + 1, seen)
                else:
                    folded[key] = (rel, props, 1, None)
            rows = [
                (
                    rel,
                    sid,
                    eid,
                    props,
                    _said_records(writes[key]) if is_relates else None,
                    weight,
                )
                for key, (rel, props, weight, _) in folded.items()
                for sid, eid, _ in (key,)
            ]
            for start in range(0, len(rows), self._BATCH_SIZE):
                batch = rows[start : start + self._BATCH_SIZE]
                batch_data = [
                    {"start_id": sid, "end_id": eid, "properties": props, "weight": weight}
                    | ({"said": said} if said is not None else {})
                    for _, sid, eid, props, said, weight in batch
                ]
                src_label, tgt_label = self._REL_LABEL_HINTS.get(
                    rel_type, ("__Entity__", "__Entity__")
                )
                safe_src = sanitize_cypher_label(src_label)
                safe_tgt = sanitize_cypher_label(tgt_label)
                # RELATES edges carry ``source_chunk_ids`` provenance. A
                # plain ``SET r += item.properties`` on MERGE-found edges
                # overwrites the survivor's list with the incoming write's,
                # silently destroying earlier docs' contribution and
                # breaking ``delete_stale_relationships`` (a later delete
                # of the new doc would drop the edge even though earlier
                # docs still support it). Special-case RELATES to UNION
                # the lists — same idiom as the merge queries' RELATES block.
                if rel_type == "RELATES":
                    # The MERGE is keyed on ``rel_type`` as well as the pair.
                    # Without it, one edge exists per (start, end) and a second
                    # fact between the same two entities overwrites the first:
                    # ``Alice WORKS_AT Acme`` then ``Alice FOUNDED Acme`` ends as
                    # a single edge, one fact destroyed and its source chunk
                    # attached to the surviving fact. ``coalesce(..., '')`` keeps
                    # the merge key non-null — FalkorDB rejects a MERGE keyed on
                    # a null property outright.
                    query = (
                        f"UNWIND $batch AS item "
                        f"MATCH (a:`{safe_src}` {{id: item.start_id}}), "
                        f"(b:`{safe_tgt}` {{id: item.end_id}}) "
                        f"MERGE (a)-[r:`{safe_rel_type}` "
                        f"{{rel_type: coalesce(item.properties.rel_type, '')}}]->(b) "
                        f"WITH r, item, "
                        f"     coalesce(r.source_chunk_ids, []) AS old, "
                        f"     coalesce(item.properties.source_chunk_ids, []) AS contrib, "
                        f"     coalesce(r.structured_sources, []) AS old_sources, "
                        f"     coalesce(item.properties.structured_sources, []) AS sources, "
                        f"     r.fact AS prev_fact"
                        f"{batch_said_read}{old_snapshot} "
                        f"SET r += item.properties "
                        f"SET r.source_chunk_ids = old + [c IN contrib WHERE NOT c IN old], "
                        f"    r.structured_sources = old_sources + "
                        f"[s IN sources WHERE NOT s IN old_sources]"
                        f"{batch_said_write}"
                        f"{batch_piece_count}"
                        f"{batch_snapshot}"
                        f"{_DROP_STALE_FACT_EMBEDDING}"
                    )
                elif rel_type == "MENTIONED_IN":
                    # A mention edge is the only record of what its chunk
                    # said: a second write of one (a backfill of an entity
                    # extraction already found there) adds its spans and
                    # descriptions instead of replacing them.
                    query = (
                        f"UNWIND $batch AS item "
                        f"MATCH (a:`{safe_src}` {{id: item.start_id}}), "
                        f"(b:`{safe_tgt}` {{id: item.end_id}}) "
                        f"MERGE (a)-[r:MENTIONED_IN]->(b) "
                        f"{_mention_union('item.properties', ', item')}"
                    )
                else:
                    query = (
                        f"UNWIND $batch AS item "
                        f"MATCH (a:`{safe_src}` {{id: item.start_id}}), "
                        f"(b:`{safe_tgt}` {{id: item.end_id}}) "
                        f"MERGE (a)-[r:`{safe_rel_type}`]->(b) "
                        f"SET r += item.properties"
                    )
                # A row whose MATCH finds no endpoint is dropped, not an error.
                # DISTINCT: one that matches several nodes with its id counts once.
                query += " WITH DISTINCT item RETURN sum(item.weight)"
                attempted = sum(weight for *_, weight in batch)
                try:
                    result = await self._conn.query(query, {"batch": batch_data})
                    written = _reported_count(result, attempted)
                    count += written
                    if written < attempted:
                        logger.warning(
                            f"{attempted - written} of {attempted} [{safe_rel_type}] "
                            f"relationship(s) not written: no start or end node "
                            f"({safe_src}→{safe_tgt}) with the given id"
                        )
                except Exception as exc:
                    logger.warning(
                        f"Batch upsert failed for [{safe_rel_type}] "
                        f"({safe_src}→{safe_tgt}, {len(batch)} rels), "
                        f"falling back to individual: {exc}"
                    )
                    # Per-item fallback
                    for rel, sid, eid, props, said, weight in batch:
                        fb_src, fb_tgt = self._REL_LABEL_HINTS.get(
                            rel.type, ("__Entity__", "__Entity__")
                        )
                        safe_fb_src = sanitize_cypher_label(fb_src)
                        safe_fb_tgt = sanitize_cypher_label(fb_tgt)
                        safe_fb_rel = sanitize_cypher_label(rel.type)
                        # Mirror the batch-path RELATES special case so
                        # the per-item fallback doesn't silently regress
                        # to overwriting source_chunk_ids when the batch
                        # query fails (e.g. transient Cypher error).
                        if rel.type == "RELATES":
                            q = (
                                f"MATCH (a:`{safe_fb_src}` {{id: $start_id}}), "
                                f"(b:`{safe_fb_tgt}` {{id: $end_id}}) "
                                f"MERGE (a)-[r:`{safe_fb_rel}` "
                                f"{{rel_type: coalesce($properties.rel_type, '')}}]->(b) "
                                f"WITH r, $properties AS props, "
                                f"     coalesce(r.source_chunk_ids, []) AS old, "
                                f"     coalesce($properties.source_chunk_ids, []) AS contrib, "
                                f"     coalesce(r.structured_sources, []) AS old_sources, "
                                f"     coalesce($properties.structured_sources, []) AS sources, "
                                f"     r.fact AS prev_fact"
                                f"{item_said_read}{old_snapshot} "
                                f"SET r += props "
                                f"SET r.source_chunk_ids = old + "
                                f"[c IN contrib WHERE NOT c IN old], "
                                f"    r.structured_sources = old_sources + "
                                f"[s IN sources WHERE NOT s IN old_sources]"
                                f"{item_said_write}"
                                f"{item_piece_count}"
                                f"{item_snapshot}"
                                f"{_DROP_STALE_FACT_EMBEDDING}"
                            )
                        elif rel.type == "MENTIONED_IN":
                            q = (
                                f"MATCH (a:`{safe_fb_src}` {{id: $start_id}}), "
                                f"(b:`{safe_fb_tgt}` {{id: $end_id}}) "
                                f"MERGE (a)-[r:MENTIONED_IN]->(b) "
                                f"{_mention_union('$properties')}"
                            )
                        else:
                            q = (
                                f"MATCH (a:`{safe_fb_src}` {{id: $start_id}}), "
                                f"(b:`{safe_fb_tgt}` {{id: $end_id}}) "
                                f"MERGE (a)-[r:`{safe_fb_rel}`]->(b) "
                                f"SET r += $properties"
                            )
                        params = {"start_id": sid, "end_id": eid, "properties": props}
                        if said is not None:
                            params["said"] = said
                        try:
                            result = await self._conn.query(f"{q} RETURN count(r)", params)
                            if _reported_count(result, 1):
                                count += weight
                            else:
                                logger.warning(
                                    f"Relationship {sid}-[{safe_fb_rel}]->{eid} not written: "
                                    f"no such start or end node ({safe_fb_src}→{safe_fb_tgt})"
                                )
                        except Exception as inner_exc:
                            logger.warning(
                                f"Failed to upsert relationship "
                                f"{sid}-[{safe_fb_rel}]->{eid} "
                                f"({safe_fb_src}→{safe_fb_tgt}): {inner_exc}"
                            )

        logger.debug(f"Upserted {count} relationships")
        return count

    # Rows one cleanup query strips or deletes, so dropping a large table is a
    # series of short writes rather than one that holds the graph for seconds.
    _RELATIONSHIP_CLEANUP_BATCH = 10_000

    async def _ensure_relationship_source_index(self) -> None:
        """Range-index ``RELATES.structured_sources``, once for every relationship table.

        A table's snapshot and cleanup queries then read only the edges that
        list it, through ``$signature IN r.structured_sources`` -- without the
        index each one read every RELATES edge in the graph, document edges
        included. One index for all tables: adding a field to RELATES makes
        FalkorDB rebuild the whole RELATES index, embeddings included, so a
        per-table index would rebuild it for every new table. Created here
        rather than with the other indexes, so a graph that never ingests a
        relationship table never pays that rebuild.
        """
        if self._indexed is None:
            self._indexed = await self._read_range_indexes()
        if ("RELATES", "structured_sources") in self._indexed:
            return
        # Not while the RELATES embedding index is still building: on FalkorDB
        # 6.0.2 a field added while another one builds could come up empty.
        await self._wait_for_index("RELATES", "RELATIONSHIP")
        try:
            await self._conn.query(
                "CREATE INDEX FOR ()-[r:RELATES]-() ON (r.structured_sources)",
                expected_errors=("already indexed",),
            )
        except Exception as exc:
            if "already indexed" not in str(exc).lower():
                logger.debug("Range index on RELATES.structured_sources not created: %s", exc)
                return
        self._indexed.add(("RELATES", "structured_sources"))
        await self._wait_for_index("RELATES", "RELATIONSHIP")

    async def next_relationship_snapshot(self, marker_property: str, signature: str) -> int:
        """Return the snapshot number for a new relationship-table run.

        It is the server clock in milliseconds, so a run that starts later
        outranks one already running, and that run's cleanup leaves the later
        run's edges alone. When one of the source's edges already holds that
        number or a larger one (two runs in one millisecond, or a clock set
        back) it is one more than the largest, so a re-ingest always outranks
        the run before it.

        The ``structured_sources`` index this reads through is created by the
        run's cleanup, after its endpoint lookups: FalkorDB builds one index at
        a time, and on a graph with many embedded edges the endpoint key index
        those lookups need waited behind the RELATES rebuild. Without the index
        this query reads every RELATES edge, once.
        """
        marker = sanitize_cypher_label(marker_property)
        result = await self._conn.query(
            "MATCH ()-[r:RELATES]->() "
            # Not wrapped in coalesce(): FalkorDB 4.x then skips the index.
            "WHERE $signature IN r.structured_sources "
            f"AND r.`{marker}` IS NOT NULL "
            f"WITH max(r.`{marker}`) AS newest "
            "WITH newest, timestamp() AS now "
            "RETURN CASE WHEN newest IS NULL OR now > newest THEN now ELSE newest + 1 END",
            {"signature": signature},
        )
        return int(result.result_set[0][0])

    async def finalize_relationship_snapshot(
        self,
        signature: str,
        marker_property: str,
        snapshot_token: int,
        signed_properties: Sequence[str],
    ) -> int:
        """Remove stale contributions after a complete relationship-table write.

        Current rows carry ``marker_property`` set to this run's
        ``snapshot_token`` or a newer run's (:meth:`upsert_relationships` never
        lowers it). Rows whose number is older than this run's lose only this
        mapping's signed properties and source marker; a newer run's rows are
        left alone, so two runs of one source at once cannot delete each
        other's edges. The physical edge is deleted only when no structured
        table and no document chunk still supports it.

        Stale edges are found through the ``structured_sources`` index, so only
        this source's edges are read, and changed ``_RELATIONSHIP_CLEANUP_BATCH``
        at a time. Finding and changing them are two queries: FalkorDB 6.0.2
        crashed (a RediSearch lock assertion) when one query set
        ``structured_sources`` on edges while its LIMIT left the scan of that
        index open. The change finds each edge again by the ids of both its
        nodes and checks it is still stale: matching only the start node made
        every row walk all of that node's RELATES edges, so cleanup took time
        rows x out-degree (38 s for 20,000 edges from one node).
        """
        await self._ensure_relationship_source_index()
        marker = sanitize_cypher_label(marker_property)
        removed = ", ".join(
            f"r.`{sanitize_cypher_label(name)}`"
            for name in dict.fromkeys((marker_property, *signed_properties))
        )
        params: dict[str, Any] = {"signature": signature, "snapshot": snapshot_token}
        find = (
            "MATCH (a)-[r:RELATES]->(b) "
            # Not wrapped in coalesce(): FalkorDB 4.x then skips the index.
            "WHERE $signature IN r.structured_sources "
            f"AND coalesce(r.`{marker}`, 0) < $snapshot "
            "RETURN id(a), id(r), id(b) LIMIT $limit"
        )
        strip = (
            "UNWIND $edges AS edge "
            "MATCH (a) WHERE id(a) = edge.a "
            # WITH between the MATCHes: FalkorDB 6.0.2 loses ``edge`` without it.
            "WITH a, edge "
            "MATCH (b) WHERE id(b) = edge.b "
            "WITH a, b, edge "
            # Both ends bound: the engine checks the edges between a and b only,
            # instead of every edge leaving a.
            "MATCH (a)-[r:RELATES]->(b) WHERE id(r) = edge.r "
            # any() rather than IN, so this query never reads that index.
            "AND any(s IN r.structured_sources WHERE s = $signature) "
            f"AND coalesce(r.`{marker}`, 0) < $snapshot "
            "WITH r, [s IN r.structured_sources WHERE s <> $signature] AS rest "
            "SET r.structured_sources = rest "
            f"REMOVE {removed} "
            "WITH collect(r) AS stale, collect(CASE WHEN size(rest) = 0 "
            "AND size(coalesce(r.source_chunk_ids, [])) = 0 THEN r END) AS unsupported "
            "FOREACH (x IN unsupported | DELETE x) "
            "RETURN size(stale)"
        )
        total = 0
        while True:
            found = await self._conn.query(
                find, {**params, "limit": self._RELATIONSHIP_CLEANUP_BATCH}
            )
            edges = [
                {"a": row[0], "r": row[1], "b": row[2]}
                for row in getattr(found, "result_set", None) or []
            ]
            if not edges:
                return total
            result = await self._conn.query(strip, {**params, "edges": edges})
            rows = getattr(result, "result_set", None) or []
            stripped = int(rows[0][0]) if rows and rows[0] else 0
            total += stripped
            # A stripped edge no longer lists the source, so the next read starts
            # on the ones left; one that could not be stripped would come back.
            if not stripped:
                return total

    async def clear_relationship_source_property(
        self, signature: str, relationship_type: str, property_name: str
    ) -> None:
        """Retract a removed mapping property from surviving source-owned edges.

        In ``_RELATIONSHIP_CLEANUP_BATCH`` edges per write, found and changed
        by two queries as in :meth:`finalize_relationship_snapshot`: one write
        over every edge of a large source could hold the graph or time out.
        An edge drops out of the next read once the property is gone.
        """
        await self._ensure_relationship_source_index()
        safe_property = sanitize_cypher_label(property_name)
        params: dict[str, Any] = {"signature": signature, "type": relationship_type}
        find = (
            "MATCH (a)-[r:RELATES]->(b) "
            "WHERE $signature IN r.structured_sources AND r.rel_type = $type "
            f"AND r.`{safe_property}` IS NOT NULL "
            "RETURN id(a), id(r), id(b) LIMIT $limit"
        )
        clear = (
            "UNWIND $edges AS edge "
            "MATCH (a) WHERE id(a) = edge.a "
            "WITH a, edge "
            "MATCH (b) WHERE id(b) = edge.b "
            "WITH a, b, edge "
            "MATCH (a)-[r:RELATES]->(b) WHERE id(r) = edge.r "
            f"REMOVE r.`{safe_property}` "
            "RETURN count(r)"
        )
        while True:
            found = await self._conn.query(
                find, {**params, "limit": self._RELATIONSHIP_CLEANUP_BATCH}
            )
            edges = [
                {"a": row[0], "r": row[1], "b": row[2]}
                for row in getattr(found, "result_set", None) or []
            ]
            if not edges:
                return
            result = await self._conn.query(clear, {**params, "edges": edges})
            rows = getattr(result, "result_set", None) or []
            if not (rows and rows[0] and rows[0][0]):
                return

    async def drop_relationship_source(
        self, signature: str, signed_properties: Sequence[str]
    ) -> int:
        """Remove one relationship table's contribution without touching peers."""
        return await self.finalize_relationship_snapshot(
            signature,
            f"relationship_mapping_{signature}",
            # Newer than any run's number, so every row of the source is stale.
            2**63 - 1,
            signed_properties,
        )

    # ── Read Operations ──────────────────────────────────────────

    async def get_connected_entities(
        self,
        chunk_id: str,
        max_hops: int = 1,
    ) -> list[dict[str, Any]]:
        """Get entities connected to a chunk within N hops.

        Used by retrieval strategies for graph-augmented context.

        Args:
            chunk_id: ID of the chunk node.
            max_hops: Maximum traversal depth (default: 1). With 1, the 50
                entities kept are those with the lowest ids; beyond one hop,
                which 50 are kept follows the engine's row order.

        Returns:
            List of entity dicts with id, label, properties.
        """
        max_hops = max(1, min(max_hops, 5))
        # Without an order, which 50 survive the LIMIT is the engine's row
        # order — newest-first on FalkorDB 4.x, oldest-first on 6.0.x. Only one
        # hop is ordered: an order needs every path before the LIMIT, and paths
        # multiply with each hop — 3 hops over 40k nodes went from 0.2 s to
        # 16.6 s on 4.x and timed out.
        order = "ORDER BY id " if max_hops == 1 else ""
        query = (
            # Labelled, so the lookup uses the Chunk id index instead of a scan
            # over every node.
            f"MATCH (c:Chunk {{id: $chunk_id}})-[*1..{max_hops}]-(e:__Entity__) "
            f"RETURN DISTINCT e.id AS id, labels(e) AS labels, properties(e) AS props "
            f"{order}LIMIT 50"
        )
        try:
            result = await self._conn.query(query, {"chunk_id": chunk_id})
            entities: list[dict[str, Any]] = []
            for row in result.result_set:
                entities.append(
                    {
                        "id": row[0],
                        "labels": row[1],
                        "properties": row[2] if len(row) > 2 else {},
                    }
                )
            return entities
        except Exception as exc:
            logger.warning(f"Failed to get entities for chunk {chunk_id}: {exc}")
            return []

    async def query_raw(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
        *,
        read_only: bool = False,
        timeout: int | None = None,
    ) -> Any:
        """Execute a raw Cypher query.

        Escape hatch for advanced use cases. Prefer specific methods
        for standard operations.

        Args:
            cypher: The Cypher query string.
            params: Optional query parameters.
            read_only: Run with ``GRAPH.RO_QUERY`` so the database rejects
                any write (use for model- or user-written queries).
            timeout: Optional per-query timeout in milliseconds.
        """
        if not read_only and timeout is None:
            return await self._conn.query(cypher, params)
        return await self._conn.query(cypher, params, timeout=timeout, read_only=read_only)

    # ── Statistics ────────────────────────────────────────────────

    async def get_statistics(self) -> dict[str, Any]:
        """Query basic graph statistics.

        Returns:
            Dict with node_count, edge_count, entity_types,
            relationship_types, graph_density,
            embedded_relationship_count,
            mention_edge_count, relates_edge_count.
        """
        stats: dict[str, Any] = {}

        # The SDK's own system nodes (config, dedup records) are not data.
        r = await self._conn.query(
            "MATCH (n) RETURN count(n) AS n UNION ALL "
            f"MATCH (n:{CONFIG_LABEL}) RETURN -count(n) AS n UNION ALL "
            f"MATCH (n:{PROCESSING_LABEL}) RETURN -count(n) AS n"
        )
        stats["node_count"] = sum(row[0] for row in r.result_set or [])

        r = await self._conn.query("MATCH ()-[r]->() RETURN count(r)")
        stats["edge_count"] = r.result_set[0][0] if r.result_set else 0

        r = await self._conn.query("CALL db.labels()")
        stats["entity_types"] = [
            row[0] for row in r.result_set or [] if not is_system_label(row[0])
        ]

        r = await self._conn.query("CALL db.relationshipTypes()")
        stats["relationship_types"] = [row[0] for row in r.result_set] if r.result_set else []

        n = stats["node_count"]
        stats["graph_density"] = stats["edge_count"] / n if n > 0 else 0

        # Count RELATES edges with embeddings
        try:
            r = await self._conn.query(
                "MATCH ()-[r:RELATES]->() WHERE r.embedding IS NOT NULL RETURN count(r)"
            )
            stats["embedded_relationship_count"] = r.result_set[0][0] if r.result_set else 0
        except Exception:
            logger.debug("Failed to count embedded relationships", exc_info=True)
            stats["embedded_relationship_count"] = 0

        for label, key in [
            ("MENTIONED_IN", "mention_edge_count"),
            ("RELATES", "relates_edge_count"),
        ]:
            try:
                r = await self._conn.query(f"MATCH ()-[r:{label}]->() RETURN count(r)")
                stats[key] = r.result_set[0][0] if r.result_set else 0
            except Exception:
                logger.debug("Failed to count %s edges", label, exc_info=True)
                stats[key] = 0

        return stats

    # ── Cleanup ──────────────────────────────────────────────────

    async def delete_all(self) -> None:
        """Delete all nodes and relationships. Use with caution.

        Uses ``GRAPH.DELETE`` via the connection for speed on large graphs.
        Falls back to ``MATCH (n) DETACH DELETE n`` if ``delete_graph`` is
        not available.

        ``GRAPH.DELETE`` removes the graph's indexes with it, so the
        per-label index memo is reset here; otherwise a re-ingest on the same
        store would skip ``CREATE INDEX`` and run the whole rebuild unindexed.
        The fallback keeps indexes, but clearing there too costs one
        idempotent round trip per label and is always safe.
        """
        try:
            await self._conn.delete_graph()
        except Exception:
            logger.debug("GRAPH.DELETE failed, falling back to DETACH DELETE", exc_info=True)
            await self._conn.query("MATCH (n) DETACH DELETE n")
        # GRAPH.DELETE drops every index; the fallback keeps them. Re-read
        # on the next write rather than guess.
        self._indexed = None
        logger.info("Deleted all graph data")

    # ── Document Lifecycle (incremental ingestion support) ──────
    # Used by GraphRAG.update() / delete_document() / apply_changes().
    # Cypher stays here per the repository pattern — facade calls these.

    async def get_document_record(self, document_id: str) -> DocumentRecord | None:
        """Return persisted Document state (``path``, ``content_hash``, ``kind``,
        ``table``, ``loader``) as a typed ``DocumentRecord``, or ``None`` if no
        such Document.

        Pre-1.1.0 Document nodes lack ``content_hash`` — the field will
        be ``None`` on those records and callers should treat that as
        "always run the full update path" (no stored hash to compare).
        """
        result = await self._conn.query(
            "MATCH (d:Document {id: $id}) RETURN d.path AS path, "
            "d.content_hash AS content_hash, d.kind AS kind, d.table AS table, "
            "d.loader AS loader LIMIT 1",
            {"id": document_id},
        )
        if not result.result_set:
            return None
        row = result.result_set[0]
        return DocumentRecord(
            path=row[0],
            content_hash=row[1],
            kind=row[2] if len(row) > 2 else None,
            table=row[3] if len(row) > 3 else None,
            # Written from the loader's metadata, which a custom loader fills.
            loader=str(row[4]) if len(row) > 4 and row[4] is not None else None,
        )

    async def documents_of_table(self, signature: str) -> list[str]:
        """Ids of the live Documents written from the table signed ``signature``.

        Pending copies an interrupted update left behind are not Documents of
        the table; recovery deals with those under their real id.
        """
        result = await self._conn.query(
            "MATCH (d:Document {table: $table}) "
            "WHERE NOT d.id CONTAINS '__pending__' RETURN d.id ORDER BY d.id",
            {"table": signature},
        )
        return [row[0] for row in result.result_set]

    async def get_document_entity_candidates(self, document_id: str) -> list[str]:
        """Return ids of entities mentioned in this document's chunks.

        Captured before deletion so orphan cleanup can be scoped to just
        these entities — never global. Entities still mentioned by chunks
        of *other* documents will be filtered out by ``delete_orphan_entities``.

        Returns the full DISTINCT id set in one round-trip with no
        ``LIMIT`` — the assumption is that a single document's entity
        cardinality is small (typically <1000) relative to the global
        graph. Documents with millions of distinct entities are out of
        scope for this design and would need a streaming/batched
        variant.
        """
        result = await self._conn.query(
            "MATCH (e:__Entity__)-[:MENTIONED_IN]->(:Chunk)<-[:PART_OF]-"
            "(:Document {id: $id}) RETURN DISTINCT e.id AS eid",
            {"id": document_id},
        )
        return [row[0] for row in result.result_set] if result.result_set else []

    async def find_pending(self, document_id: str) -> tuple[str, str, str | None] | None:
        """Look up any ``__pending__`` Document for this id and report its
        commit state.

        Returns ``None`` if no pending exists for ``document_id``. Otherwise
        returns ``(state, pending_id, content_hash)`` where ``state`` is one
        of:

        - ``"COMMITTED"``  — pending has ``ready_to_commit=true``. The next
          step is rollforward; the pending must NOT be deleted.
        - ``"WRITTEN"``    — pending exists, no marker. The new content
          was written but commit was never reached. Safe to roll back
          (delete the pending and its chunks); the live document is
          untouched.

        State semantics are documented in detail in
        ``GraphRAG.update``'s docstring. The marker is the load-bearing
        commit point — anything that can read it is the source of truth
        for "did the prior attempt cross the commit boundary?".

        Implementation note — we issue TWO queries instead of one
        ``ORDER BY p.id LIMIT 1`` because lexicographic order on the
        pending suffix (``__pending__<8-hex>``) is essentially random.
        Under compounded crashes a graph can briefly hold both a
        WRITTEN and a COMMITTED pending for the same id; if the
        WRITTEN one sorted first, the caller would take the rollback
        branch and ``cleanup_pending_documents`` would skip the
        COMMITTED one (it refuses to touch ``ready_to_commit=true``)
        — but the freshly-started replacement update would also start
        a NEW pending, and on the *next* call the stale COMMITTED
        would replay over the just-written live data. Querying for
        COMMITTED explicitly first eliminates the ordering hazard.
        """
        prefix = f"{document_id}__pending__"
        # Phase 1: prefer COMMITTED pendings — they MUST be rolled
        # forward; never silently replaced by a WRITTEN sibling.
        committed = await self._conn.query(
            "MATCH (p:Document) WHERE p.id STARTS WITH $prefix "
            "AND p.ready_to_commit = true "
            "RETURN p.id AS pid, p.content_hash AS hash LIMIT 1",
            {"prefix": prefix},
        )
        if committed.result_set:
            row = committed.result_set[0]
            return ("COMMITTED", row[0], row[1])
        # Phase 2: fall back to any non-committed pending.
        written = await self._conn.query(
            "MATCH (p:Document) WHERE p.id STARTS WITH $prefix "
            "AND (p.ready_to_commit IS NULL OR p.ready_to_commit = false) "
            "RETURN p.id AS pid, p.content_hash AS hash LIMIT 1",
            {"prefix": prefix},
        )
        if not written.result_set:
            return None
        row = written.result_set[0]
        return ("WRITTEN", row[0], row[1])

    async def mark_pending_committed(self, pending_id: str) -> int:
        """Set ``ready_to_commit=true`` on the pending Document — the
        commit point for the state-machine cutover.

        This single-property write is the load-bearing transition: it
        MUST commit before any destructive Cypher touches the live
        document. Once it commits, recovery on crash is rollforward
        (replay rollforward_cutover); before it commits, recovery is
        rollback (delete pending).

        Returns the number of Document nodes updated (0 if the pending
        id was not found, 1 in the normal path).
        """
        result = await self._conn.query(
            "MATCH (p:Document {id: $pid}) SET p.ready_to_commit = true RETURN count(p) AS n",
            {"pid": pending_id},
        )
        return result.result_set[0][0] if result.result_set else 0

    async def cleanup_pending_documents(self, document_id: str) -> int:
        """Delete UN-COMMITTED leftover pending Document(s) for this id.

        Pending nodes that have ``ready_to_commit=true`` are NEVER
        deleted by this method — those represent a crashed-mid-cutover
        state and the new content must be rolled forward, not discarded.

        Used at the start of ``update()`` whenever ``find_pending``
        reports state ``"WRITTEN"`` (rollback path).

        Returns the number of pending Document nodes removed.

        **Limitation — entities introduced by the killed pending are not
        garbage-collected here.** If the pending's pipeline ran far
        enough to write entity nodes (step 7 of ``IngestionPipeline``)
        before the crash, those entities live on in the global
        ``__Entity__`` namespace. They are typically harmless: a
        subsequent successful ``update()`` for the same document will
        snapshot them as candidates and ``delete_orphan_entities`` will
        sweep any that no longer have ``MENTIONED_IN`` edges. We don't
        sweep here because doing so would require either tracking which
        entities the pending introduced (no snapshot mechanism today)
        or a global O(graph) orphan scan — neither acceptable on the
        hot path.
        """
        prefix = f"{document_id}__pending__"
        result = await self._conn.query(
            "MATCH (p:Document) "
            "WHERE p.id STARTS WITH $prefix "
            "AND (p.ready_to_commit IS NULL OR p.ready_to_commit = false) "
            "OPTIONAL MATCH (p)-[:PART_OF]->(c:Chunk) "
            "DETACH DELETE p, c "
            "RETURN count(DISTINCT p) AS n",
            {"prefix": prefix},
        )
        return result.result_set[0][0] if result.result_set else 0

    async def rollforward_cutover(
        self,
        pending_id: str,
        real_id: str,
        path: str,
        content_hash: str | None,
    ) -> int:
        """Replay the cutover from a (possibly partial) COMMITTED state
        to FINAL. Idempotent — every operation is safe to re-run.

        ``content_hash=None`` promotes the pending *without* certifying it:
        the canonical Document ends up with no ``content_hash`` (any hash the
        pending carried is removed), so the next ``ingest()``/``update()`` of
        that content re-runs in full instead of short-circuiting. Callers
        pass ``None`` when the pipeline reported incomplete writes.

        Sequence:
          0. Precondition: pending_id must still exist. On a successful
             replay (steps 1-2 ran, step 3 didn't) the pending is still
             present because step 3 is what renames it away. If the
             pending is missing here, something is wrong (concurrent
             cleanup, manual delete, or upstream bug) and we refuse to
             proceed rather than silently destroy the live document.
          1. Delete live document's chunks (idempotent: already-gone is a no-op).
          2. Delete live document node (idempotent).
          3. Rename pending → canonical id, write fresh metadata, clear
             ``ready_to_commit``. Single Cypher statement — atomic at
             the per-statement level FalkorDB does guarantee.

        After step 3 the document is in FINAL state. If the process
        crashes between any two steps, the next call's ``find_pending``
        still reports COMMITTED (because the pending node and its
        marker survive until step 3 completes) and this method replays.

        Returns the number of chunks removed from the (possibly already
        empty) live document.

        Raises:
            DatabaseError: if the precondition fails (pending missing).
        """
        # 0. Precondition check — abort before any destructive op if the
        # pending we'd promote isn't there. Without this guard a misuse
        # of the method (or a concurrent cleanup) would delete the live
        # document and then no-op the rename, leaving the graph empty.
        precheck = await self._conn.query(
            "MATCH (p:Document {id: $pid}) RETURN count(p) AS n",
            {"pid": pending_id},
        )
        if not precheck.result_set or precheck.result_set[0][0] != 1:
            from graphrag_sdk.core.exceptions import DatabaseError

            raise DatabaseError(
                f"rollforward_cutover: pending Document '{pending_id}' not found; "
                "refusing to delete live document. The pending may have been "
                "concurrently deleted, or this method was called with a stale id."
            )

        # 1-2. Delete live chunks + Document node. Same Cypher as
        # delete_document_chunks_and_node — share the helper so the
        # delete pattern lives in one place.
        chunks_removed = await self.delete_document_chunks_and_node(
            real_id, cleanup_document_id=pending_id
        )

        # 3. Promote pending → canonical id and remove the commit marker.
        # ``REMOVE p.ready_to_commit`` is the idiomatic way to drop a
        # property; on a replay where the rename already happened this
        # MATCH finds nothing and the whole statement is a no-op. With no
        # hash to certify, ``content_hash`` is removed rather than set so
        # the promoted Document never inherits a stale one.
        params: dict[str, Any] = {
            "pending_id": pending_id,
            "real_id": real_id,
            "path": path,
        }
        set_clause = "SET p.id = $real_id, p.path = $path"
        remove_clause = "REMOVE p.ready_to_commit"
        if content_hash is None:
            remove_clause += ", p.content_hash"
        else:
            set_clause += ", p.content_hash = $hash"
            params["hash"] = content_hash
        await self._conn.query(
            f"MATCH (p:Document {{id: $pending_id}}) {set_clause} {remove_clause}",
            params,
        )
        return chunks_removed

    async def delete_document_chunks_and_node(
        self, document_id: str, *, cleanup_document_id: str | None = None
    ) -> int:
        """Delete all chunks for a document and the Document node itself.

        Used by ``rollforward_cutover`` — the live document is replaced
        wholesale, so removing both in one shot is correct.

        ``delete_document()`` uses ``delete_document_chunks`` and
        ``delete_document_node`` separately so the doc node can stay
        alive (carrying recovery state) during orphan cleanup, then be
        removed once cleanup completes.
        """
        chunks_removed = await self.delete_document_chunks(
            document_id, cleanup_document_id=cleanup_document_id
        )
        await self.delete_document_node(document_id)
        return chunks_removed

    async def delete_document_chunks(
        self, document_id: str, *, cleanup_document_id: str | None = None
    ) -> int:
        """Delete all chunks linked to a Document via ``PART_OF``.

        Leaves the Document node intact. Idempotent — re-running on a
        document whose chunks are already gone is a no-op that returns 0.
        Snapshot typed evidence on the cleanup Document (the pending one for
        an update) in the same statement that removes the mention edges.
        """
        r = await self._conn.query(
            "MATCH (d:Document {id: $id}), (s:Document {id: $state_id}) "
            "CALL { WITH d "
            "MATCH (d)-[:PART_OF]->(:Chunk)<-[m:MENTIONED_IN]-(e:__Entity__) "
            f"UNWIND m.{MENTION_ATTRIBUTES_KEY} AS a "
            "RETURN collect(DISTINCT [e.id, a[0], a[1]]) AS removed } "
            "FOREACH (_ IN CASE WHEN size(removed) > 0 THEN [1] ELSE [] END | "
            f"SET s.{_CLEANUP_ATTRIBUTES_KEY} = "
            f"coalesce(s.{_CLEANUP_ATTRIBUTES_KEY}, []) + removed) "
            "WITH d MATCH (d)-[:PART_OF]->(c:Chunk) "
            "DETACH DELETE c RETURN count(c) AS n",
            {"id": document_id, "state_id": cleanup_document_id or document_id},
        )
        return r.result_set[0][0] if r.result_set else 0

    async def delete_document_node(self, document_id: str) -> None:
        """Delete the Document node itself. Idempotent."""
        await self._conn.query(
            "MATCH (d:Document {id: $id}) DETACH DELETE d",
            {"id": document_id},
        )

    async def get_document_chunk_ids(self, document_id: str) -> list[str]:
        """Snapshot the chunk ids belonging to a document.

        Captured alongside ``get_document_entity_candidates`` before a
        destructive operation; the pair feeds ``delete_stale_relationships``
        after cutover so RELATES facts whose only provenance was these
        chunks can be removed.

        Like the entity-candidate snapshot, this returns the full id set
        in one round trip with no LIMIT — documents with millions of
        chunks are out of scope for incremental update.
        """
        result = await self._conn.query(
            "MATCH (:Document {id: $id})-[:PART_OF]->(c:Chunk) RETURN c.id AS cid",
            {"id": document_id},
        )
        return [row[0] for row in result.result_set] if result.result_set else []

    async def get_document_chunk_texts(self, document_id: str) -> list[tuple[str, str]]:
        """Snapshot ``(chunk_id, text)`` for every chunk of a document.

        Used by ``CachedChunkExtraction`` to hash existing chunk texts
        before an update's cutover deletes them. Rows with a missing id
        or non-string text (tampered/partial graphs) are skipped rather
        than propagated — the caller treats absent rows as cache misses,
        which degrades to full extraction, never to data loss.

        Like the other pre-update snapshots, this returns the full set in
        one round trip with no LIMIT — documents with millions of chunks
        are out of scope for incremental update.
        """
        result = await self._conn.query(
            "MATCH (:Document {id: $id})-[:PART_OF]->(c:Chunk) RETURN c.id AS cid, c.text AS text",
            {"id": document_id},
        )
        out: list[tuple[str, str]] = []
        for row in result.result_set or []:
            cid, text = row[0], row[1]
            if cid and isinstance(text, str):
                out.append((cid, text))
        return out

    async def get_entities_mentioned_in_chunks(self, chunk_ids: list[str]) -> list[ChunkEntityRow]:
        """Read every entity with a ``MENTIONED_IN`` edge to any of
        ``chunk_ids``, one row per (chunk, entity) pair.

        Feeds ``CachedChunkExtraction``: for unchanged chunks, the graph
        itself is the extraction cache, and these rows are what was
        previously extracted. ``label`` is the first non-``__Entity__``
        label (matching how ``upsert_nodes`` writes concrete label +
        ``__Entity__`` marker). ``None`` when no concrete label exists —
        deliberately NO fallback to ``e.type``: a MERGE on a label the
        node doesn't carry would mint a duplicate node with the same id.
        ``CachedChunkExtraction`` treats every chunk mentioning such an
        entity as unrebuildable and sends those chunks to real extraction
        instead.

        Batched by ``_BATCH_SIZE`` to keep parameter sizes bounded.
        """
        rows: list[ChunkEntityRow] = []
        for start in range(0, len(chunk_ids), self._BATCH_SIZE):
            batch = chunk_ids[start : start + self._BATCH_SIZE]
            result = await self._conn.query(
                "UNWIND $cids AS cid "
                "MATCH (e:__Entity__)-[m:MENTIONED_IN]->(c:Chunk {id: cid}) "
                # What this chunk's own edge says — never the entity's
                # description, which joins every chunk's (and a summary) and
                # would put other documents' text on this chunk's new edge.
                "RETURN cid, e.id, labels(e), e.name, e.type, "
                f"m.description, e.source_chunk_ids, m.spans, {_held('m')}, "
                f"m.{SAID_VERSION_KEY} IS NOT NULL OR c.record_key IS NOT NULL, "
                f"m.{MENTION_ATTRIBUTES_KEY}, "
                f"m.{MENTION_ATTRIBUTES_RECORDED_KEY} OR c.record_key IS NOT NULL",
                {"cids": batch},
            )
            for row in result.result_set or []:
                (
                    cid,
                    eid,
                    labels,
                    name,
                    etype,
                    description,
                    source_chunk_ids,
                    spans,
                    descriptions,
                    recorded,
                    attributes,
                    attributes_recorded,
                ) = row
                if not cid or not eid:
                    continue
                # Tampered/partial graphs may hold a scalar where a list is
                # expected — iterating a string would yield characters as
                # bogus labels/provenance, so non-lists are treated as empty.
                if not isinstance(labels, list):
                    labels = []
                if not isinstance(source_chunk_ids, list):
                    source_chunk_ids = []
                label = next((lb for lb in labels if lb != "__Entity__"), None)
                rows.append(
                    ChunkEntityRow(
                        chunk_id=cid,
                        entity_id=eid,
                        label=label,
                        name=name if isinstance(name, str) else None,
                        type=etype if isinstance(etype, str) else None,
                        description=description if isinstance(description, str) else None,
                        descriptions=self._members(description, descriptions),
                        recorded=bool(recorded),
                        attributes=self._mention_attribute_pairs(attributes),
                        attributes_recorded=bool(attributes_recorded),
                        source_chunk_ids=[s for s in source_chunk_ids if isinstance(s, str)],
                        spans=[int(x) for x in spans if isinstance(x, int)]
                        if isinstance(spans, list)
                        else [],
                    )
                )
        return rows

    @staticmethod
    def _said_by_chunk(lists: Any) -> dict[str, list[list[Any]]]:
        """Each chunk's entries in an edge's ``RELATES_SAID_KEYS`` lists, in
        order, each as ``[fact, description, piece count]`` (a dedup merge can
        leave a chunk several), with None for a fact or description the write
        left out; none for lists an earlier version or a tampered edge left
        uneven."""
        lists = list(lists)[:4] + [None] * (4 - len(lists))
        chunks, facts, descriptions, counts = (v if isinstance(v, list) else [] for v in lists)
        if not len(chunks) == len(facts) == len(descriptions) == len(counts):
            return {}
        said: dict[str, list[list[Any]]] = {}
        for cid, fact, description, count in zip(chunks, facts, descriptions, counts, strict=True):
            if isinstance(cid, str) and all(
                isinstance(v, str) or v is False for v in (fact, description)
            ):
                said.setdefault(cid, []).append(
                    [
                        None if fact is False else fact,
                        None if description is False else description,
                        count if isinstance(count, int) and not isinstance(count, bool) else 0,
                    ]
                )
        return said

    async def get_relationships_for_chunks(
        self, chunk_ids: list[str]
    ) -> list[ChunkRelationshipRow]:
        """Read every ``RELATES`` edge whose ``source_chunk_ids``
        provenance includes any of ``chunk_ids``, one row per
        (chunk, edge) pair.

        Counterpart of ``get_entities_mentioned_in_chunks`` for edges;
        feeds ``CachedChunkExtraction``'s rebuild of relationship facts
        for unchanged chunks. Batched by ``_BATCH_SIZE``.

        Query shape: ``source_chunk_ids`` is a plain list property, so no
        index can serve the membership test — but the edge scan runs ONCE
        per batch (``any(c IN r.source_chunk_ids WHERE c IN $cids)``), not
        once per chunk id. The chunk-id intersection is computed client-side
        from the returned provenance list.
        """
        rows: list[ChunkRelationshipRow] = []
        for start in range(0, len(chunk_ids), self._BATCH_SIZE):
            batch = chunk_ids[start : start + self._BATCH_SIZE]
            batch_set = set(batch)
            result = await self._conn.query(
                "MATCH (a:__Entity__)-[r:RELATES]->(b:__Entity__) "
                "WHERE any(c IN r.source_chunk_ids WHERE c IN $cids) "
                "RETURN a.id, b.id, r.rel_type, r.description, r.fact, "
                f"r.src_name, r.tgt_name, r.source_chunk_ids, r.{DESCRIPTION_COUNT_KEY}, "
                + ", ".join(f"r.{k}" for k in RELATES_SAID_KEYS),
                {"cids": batch},
            )
            for row in result.result_set or []:
                start_id, end_id, rel_type, description, fact, src_name, tgt_name, srcs, count = (
                    row[:9]
                )
                if not start_id or not end_id:
                    continue
                # Same scalar-vs-list guard as the entity accessor: a
                # tampered string provenance must not iterate as characters.
                if not isinstance(srcs, list):
                    continue
                said = self._said_by_chunk(row[9:])
                for cid in srcs:
                    if cid not in batch_set:
                        continue
                    rows.append(
                        ChunkRelationshipRow(
                            chunk_id=cid,
                            start_entity_id=start_id,
                            end_entity_id=end_id,
                            rel_type=rel_type if isinstance(rel_type, str) else None,
                            description=description if isinstance(description, str) else None,
                            description_piece_count=(
                                count
                                if isinstance(count, int) and not isinstance(count, bool)
                                else None
                            ),
                            fact=fact if isinstance(fact, str) else None,
                            src_name=src_name if isinstance(src_name, str) else None,
                            tgt_name=tgt_name if isinstance(tgt_name, str) else None,
                            said=said.get(cid),
                        )
                    )
        return rows

    async def set_pending_cleanup_state(
        self,
        document_id: str,
        candidate_ids: list[str],
        old_chunk_ids: list[str],
    ) -> None:
        """Persist post-cutover cleanup inputs onto a Document node so
        the cleanup is recoverable across a crash.

        Writes two properties:

        - ``cleanup_candidates`` — entity ids to orphan-check
        - ``cleanup_old_chunk_ids`` — chunks the cutover will delete,
          needed by ``delete_stale_relationships`` to identify RELATES
          edges whose only provenance was the doc's old chunks.

        MUST be called before ``mark_pending_committed`` in the update
        flow, or before ``mark_document_pending_delete`` in the delete
        flow. A crash before this write leaves the live doc intact
        (rollback is safe); a crash after this write but before the
        commit marker is also safe (the pending will be discarded along
        with its half-written cleanup state).

        Also records what the old chunks' mention edges say
        (:meth:`capture_cleanup_said`), while they still exist.
        """
        await self.capture_cleanup_said(document_id, old_chunk_ids)
        await self._conn.query(
            "MATCH (d:Document {id: $id}) "
            "SET d.cleanup_candidates = $candidates, "
            "    d.cleanup_old_chunk_ids = $chunks",
            {
                "id": document_id,
                "candidates": candidate_ids,
                "chunks": old_chunk_ids,
            },
        )

    async def get_cleanup_state(self, document_id: str) -> tuple[list[str], list[str]] | None:
        """Read persisted cleanup state off a Document node.

        Returns ``(candidate_ids, old_chunk_ids)`` if any cleanup state
        is set, or ``None`` if the document has neither property. Both
        lists are returned as ``[]`` when one property is set and the
        other isn't (a corruption edge that the cleanup still handles
        safely — empty lists are no-ops).
        """
        result = await self._conn.query(
            "MATCH (d:Document {id: $id}) "
            "RETURN d.cleanup_candidates AS cands, "
            "       d.cleanup_old_chunk_ids AS chunks LIMIT 1",
            {"id": document_id},
        )
        if not result.result_set:
            return None
        row = result.result_set[0]
        if row[0] is None and row[1] is None:
            return None
        return (row[0] or [], row[1] or [])

    async def clear_cleanup_state(self, document_id: str) -> None:
        """Remove cleanup-state properties — last step of the
        post-cutover cleanup. Idempotent."""
        await self._conn.query(
            "MATCH (d:Document {id: $id}) "
            "REMOVE d.cleanup_candidates, d.cleanup_old_chunk_ids, "
            f"d.cleanup_said_ids, d.cleanup_said, d.{_CLEANUP_ATTRIBUTES_KEY}",
            {"id": document_id},
        )

    async def clear_document_content_hash(self, document_id: str) -> None:
        """Remove ``content_hash`` from a Document, if it has one.

        A run that writes new chunks onto a stored Document calls this first:
        the hash certified the chunks of an earlier complete run, and kept
        through a run that turns out incomplete, it would certify chunks
        whose extraction failed.
        """
        await self._conn.query(
            "MATCH (d:Document {id: $id}) REMOVE d.content_hash",
            {"id": document_id},
        )

    async def mark_document_pending_delete(
        self,
        document_id: str,
        candidate_ids: list[str],
        chunk_ids: list[str],
    ) -> int:
        """Single atomic write that marks a live Document as undergoing
        deletion AND persists the cleanup inputs — the commit point for
        the delete-side state machine.

        Sets ``pending_delete=true`` plus ``cleanup_candidates`` and
        ``cleanup_old_chunk_ids`` in one Cypher statement. After this
        returns, recovery is rollforward (finish the delete sequence);
        before it returns, recovery is no-op (the live doc is intact).

        Returns the number of Document nodes updated. Callers should
        check for ``== 1`` and refuse to proceed otherwise — a 0
        indicates the doc vanished between the existence check and the
        commit, and pressing on would silently delete nothing.

        First records what the document's chunks' mention edges say
        (:meth:`capture_cleanup_said`): before the marker, so a resumed delete
        finds it; a crash between the two leaves the live document intact.
        """
        await self.capture_cleanup_said(document_id, chunk_ids)
        result = await self._conn.query(
            "MATCH (d:Document {id: $id}) "
            "SET d.pending_delete = true, "
            "    d.cleanup_candidates = $candidates, "
            "    d.cleanup_old_chunk_ids = $chunks "
            "RETURN count(d) AS n",
            {
                "id": document_id,
                "candidates": candidate_ids,
                "chunks": chunk_ids,
            },
        )
        return result.result_set[0][0] if result.result_set else 0

    async def has_pending_delete(self, document_id: str) -> bool:
        """Return True iff this Document has ``pending_delete=true`` set
        — i.e. a prior ``delete_document()`` call crossed its commit
        point but never finished. Recovery should resume the delete
        before any other operation touches this id.
        """
        result = await self._conn.query(
            "MATCH (d:Document {id: $id}) WHERE d.pending_delete = true "
            "RETURN count(d) AS n LIMIT 1",
            {"id": document_id},
        )
        if not result.result_set:
            return False
        return result.result_set[0][0] > 0

    async def delete_stale_relationships(
        self,
        candidate_ids: list[str],
        old_chunk_ids: list[str],
    ) -> int:
        """Strip ``old_chunk_ids`` from RELATES edges' ``source_chunk_ids``
        provenance lists for edges incident to ``candidate_ids``; delete
        edges whose list becomes empty.

        Scoped to ``candidate_ids`` — never globally scans the graph,
        mirroring the discipline of ``delete_orphan_entities``. The
        ``source_chunk_ids`` property is written by the extractor (see
        ``ingestion/extraction_strategies/graph_extraction.py``); this
        method is its post-cutover counterpart, garbage-collecting facts
        no longer supported by any current document's chunks.

        Idempotent: chunk ids already stripped from a list don't appear
        a second time, so re-runs are no-ops.

        Why both inputs must be non-empty: with no candidates there's
        nothing to scope to (refuses global scan), and with no old
        chunks there's nothing to subtract (returns 0 trivially).
        """
        if not candidate_ids or not old_chunk_ids:
            return 0
        deleted = 0
        for start in range(0, len(candidate_ids), self._BATCH_SIZE):
            batch = candidate_ids[start : start + self._BATCH_SIZE]
            # Two-query implementation. FalkorDB's planner quirks bite
            # both ``WITH DISTINCT r, <expr> AS remaining ... SET r.X``
            # (SET silently no-ops) and ``... SET ... WITH DISTINCT ...
            # DELETE r`` (the SET is undone or skipped). Splitting into
            # two queries — strip-then-delete — avoids both issues and
            # is easier to reason about. Both are idempotent: re-running
            # is a no-op once the list shrinks to the stable set.
            await self._conn.query(
                "UNWIND $ids AS eid "
                "MATCH (e:__Entity__ {id: eid})-[r:RELATES]-(:__Entity__) "
                "WHERE r.source_chunk_ids IS NOT NULL "
                "AND any(c IN r.source_chunk_ids WHERE c IN $old_chunks) "
                "WITH r, "
                "  [c IN r.source_chunk_ids WHERE NOT c IN $old_chunks] AS remaining "
                # An edge an earlier version wrote now holds text that may be
                # the removed chunks': an empty record keeps the next write
                # from reading it as the one chunk left's (_relates_said).
                "SET r.source_chunk_ids = remaining, "
                f"r.{RELATES_SAID_KEYS[0]} = coalesce(r.{RELATES_SAID_KEYS[0]}, [])",
                {"ids": batch, "old_chunks": old_chunk_ids},
            )
            # Delete edges whose provenance went empty. Scoped to the
            # same candidate set so we still avoid a global scan, and
            # we use DISTINCT to handle the undirected-match fan-out
            # without errors from double-deleting the same row.
            r = await self._conn.query(
                "UNWIND $ids AS eid "
                "MATCH (e:__Entity__ {id: eid})-[r:RELATES]-(:__Entity__) "
                "WHERE r.source_chunk_ids IS NOT NULL "
                "AND size(r.source_chunk_ids) = 0 "
                "AND size(coalesce(r.structured_sources, [])) = 0 "
                "WITH DISTINCT r "
                "DELETE r "
                "RETURN count(r) AS n",
                {"ids": batch},
            )
            await self._rebuild_relationship_text(batch, old_chunk_ids)
            # An edge a relationship table still owns survives without its
            # last chunk; it is no longer embedded (see embed_relationships),
            # so its old vector goes too rather than keep taking search slots.
            await self._conn.query(
                "UNWIND $ids AS eid "
                "MATCH (e:__Entity__ {id: eid})-[r:RELATES]-(:__Entity__) "
                "WHERE r.source_chunk_ids IS NOT NULL "
                "AND size(r.source_chunk_ids) = 0 "
                "AND size(coalesce(r.structured_sources, [])) > 0 "
                "AND r.embedding IS NOT NULL "
                "WITH DISTINCT r "
                "REMOVE r.embedding",
                {"ids": batch},
            )
            deleted += r.result_set[0][0] if r.result_set else 0
        return deleted

    async def _rebuild_relationship_text(
        self, candidate_ids: list[str], old_chunk_ids: list[str]
    ) -> None:
        """Take the removed chunks' entries off the surviving RELATES edges'
        records of what each document said (``RELATES_SAID_KEYS``), and take
        off the edge the text only those entries said.

        A fact a removed entry said and no remaining one does is replaced by
        the latest remaining entry's fact; with none left that has one (the
        rest of the edge's support is a relationship table, a description-only
        write, or documents an earlier version wrote) it becomes the bare
        ``(source, TYPE, target)``, the form a table writes, plus ``": "`` and
        the edge's description when it has one. The edge's description is
        read piece by piece (a dedup merge joins the pieces both edges held):
        a piece only removed entries said goes, and the rest stay. With none
        left it is replaced, with its piece count, by the latest remaining
        description said beside the edge's fact, or by a description-only
        write, else the latest remaining one at all, else none; entries
        without one (a node table's link) never displace one. A fact written
        as ``"(source, TYPE, target): description"`` follows its description.
        Text no removed entry said stays; a rebuilt fact loses its embedding,
        so finalize() embeds it.
        """
        c, f, d, n = RELATES_SAID_KEYS

        # Built up over WITH steps rather than nested: see description_members
        # on what each level of nesting costs the C engine.
        def pieces(indexes: str) -> str:
            """The pieces of those entries' descriptions; may hold blanks."""
            return (
                f"reduce(acc = [], i IN {indexes} | acc "
                f"+ [t IN split(sd[i], '{PIECE_BREAK}') WHERE sn[i] > 1 | {_tidy('t')}] "
                f"+ [t IN [sd[i]] WHERE NOT coalesce(sn[i] > 1, false) | {_piece('t')}])"
            )

        bare = (
            "'(' + coalesce(r.src_name, a.name, a.id) + ', ' + coalesce(r.rel_type, '') "
            "+ ', ' + coalesce(r.tgt_name, b.name, b.id) + ')'"
        )
        # A fact written as a ``(source, TYPE, target)`` head plus a
        # description (one a dedup merge joined, or one rebuilt here) that
        # holds a piece only removed entries said: a later description-only
        # write left it in place. The head may name the endpoints as an
        # earlier write did (a later one can rename them), so the description
        # is found after the head's ``TYPE`` as well as after the current
        # bare form. Each candidate is read as a piece, as the pieces it is
        # matched to are (a whole description's ``|`` is stored there as ``¦``).
        fact = "coalesce(r.fact, '')"
        mid = "(', ' + coalesce(r.rel_type, '') + ', ')"
        after = f"substring({fact}, size(head(split({fact}, {mid}))) + size({mid}))"
        tails = (
            f"[t IN [[{fact} STARTS WITH ({bare} + ': '), "
            f"substring({fact}, size({bare}) + 2)], "
            f"[{fact} STARTS WITH '(' AND size(split({fact}, {mid})) > 1 "
            "AND size(split(after, '): ')) > 1, "
            "substring(after, size(head(split(after, '): '))) + 3)]] WHERE t[0] = true | t[1]]"
        )
        # Each tail whole, and the pieces it is joined from.
        tail_pieces = (
            f"reduce(acc = [], x IN tails | acc + [{_piece('x')}] "
            f"+ [t IN split(x, '{DESCRIPTION_SEPARATOR}') | {_piece('t')}])"
        )
        built_gone = "any(p IN tail_ps WHERE p <> '' AND p IN gone_pieces AND NOT p IN kept_pieces)"
        await self._conn.query(
            "UNWIND $ids AS eid "
            "MATCH (e:__Entity__ {id: eid})-[r:RELATES]-(:__Entity__) "
            f"WHERE any(x IN coalesce(r.{c}, []) WHERE x IN $old_chunks) "
            # Not MATCH (a)-[r]->(b), which the server answers by scanning.
            "WITH DISTINCT r "
            "WITH startNode(r) AS a, endNode(r) AS b, r, "
            f"coalesce(r.{c}, []) AS sc, coalesce(r.{f}, []) AS sf, "
            f"coalesce(r.{d}, []) AS sd, coalesce(r.{n}, []) AS sn "
            "WITH a, b, r, sf, sd, sn, sc, "
            "[i IN range(0, size(sc) - 1) WHERE NOT sc[i] IN $old_chunks] AS kept, "
            "[i IN range(0, size(sc) - 1) WHERE sc[i] IN $old_chunks] AS gone "
            # false marks an entry that said no description.
            "WITH a, b, r, sf, sd, sn, sc, kept, gone, [i IN kept WHERE sd[i] <> false] AS kept_d, "
            f"[i IN gone WHERE sd[i] <> false] AS gone_d, {after} AS after "
            f"WITH a, b, r, sf, sd, sn, sc, kept, gone, {pieces('kept_d')} AS kept_pieces, "
            f"{pieces('gone_d')} AS gone_pieces, {description_members('r')} AS held, "
            f"{tails} AS tails "
            "WITH a, b, r, sf, sd, sn, sc, kept, gone, kept_pieces, gone_pieces, held, "
            f"{tail_pieces} AS tail_ps "
            "WITH a, b, r, [i IN kept | sc[i]] AS ids, [i IN kept | sf[i]] AS facts, "
            "[i IN kept | sd[i]] AS ds, [i IN kept | coalesce(sn[i], 0)] AS ns, "
            "[i IN gone | sf[i]] AS gone_facts, [i IN gone | sd[i]] AS gone_ds, held, "
            "[p IN held WHERE p IN gone_pieces AND NOT p IN kept_pieces] AS dropped, "
            f"{built_gone} AS built_gone "
            "WITH a, b, r, ids, facts, ds, ns, dropped, "
            "[p IN held WHERE NOT p IN dropped] AS left, "
            "size(dropped) > 0 OR (size(held) = 0 AND '' IN gone_ds AND NOT '' IN ds) "
            "AS d_changed, "
            "(coalesce(r.fact, '') <> '' AND NOT r.fact IN facts "
            "AND (r.fact IN gone_facts OR built_gone)) "
            # A fact a removed write emptied: a remaining one's comes back.
            "OR (coalesce(r.fact, '') = '' AND '' IN gone_facts AND NOT '' IN facts "
            "AND any(x IN facts WHERE x <> false AND x <> '')) AS fact_gone, "
            "[i IN range(0, size(facts) - 1) WHERE facts[i] <> false AND facts[i] <> ''] "
            "AS told "
            "WITH a, b, r, ids, facts, ds, ns, left, d_changed, fact_gone, told, "
            "CASE WHEN fact_gone AND size(told) > 0 THEN facts[told[size(told) - 1]] "
            "WHEN fact_gone THEN '' ELSE r.fact END AS base_f, "
            "[i IN range(0, size(ds) - 1) WHERE ds[i] <> false AND ds[i] <> ''] AS described "
            "WITH a, b, r, ids, facts, ds, ns, left, d_changed, fact_gone, told, base_f, "
            "described, [i IN described WHERE facts[i] = base_f OR facts[i] = false "
            "OR facts[i] = ''] AS beside "
            "WITH a, b, r, ids, facts, ds, ns, left, d_changed, fact_gone, told, "
            "CASE WHEN size(beside) > 0 THEN beside[size(beside) - 1] "
            "WHEN size(described) > 0 THEN described[size(described) - 1] "
            "ELSE -1 END AS pick "
            "WITH a, b, r, ids, facts, ds, ns, d_changed, fact_gone, told, "
            "CASE WHEN NOT d_changed THEN r.description "
            f"WHEN size(left) > 0 THEN {joined_description('left')} "
            "WHEN pick < 0 THEN '' ELSE ds[pick] END AS new_d, "
            f"CASE WHEN NOT d_changed THEN r.{DESCRIPTION_COUNT_KEY} "
            f"WHEN size(left) > 0 THEN {description_count_of('left')} "
            "WHEN pick < 0 OR ns[pick] = 0 THEN null ELSE ns[pick] END AS new_n, "
            f"{_described_fact_head('r')} AS head "
            "WITH r, ids, facts, ds, ns, d_changed, new_d, new_n, "
            "CASE WHEN fact_gone AND size(told) > 0 THEN facts[told[size(told) - 1]] "
            f"WHEN fact_gone THEN {bare} + "
            "CASE WHEN coalesce(new_d, '') <> '' THEN ': ' + coalesce(new_d, '') ELSE '' END "
            "WHEN d_changed AND head IS NOT NULL AND NOT r.fact IN facts THEN head + "
            "CASE WHEN coalesce(new_d, '') <> '' THEN ': ' + coalesce(new_d, '') ELSE '' END "
            "ELSE r.fact END AS new_f "
            f"SET r.{c} = ids, r.{f} = facts, r.{d} = ds, r.{n} = ns, "
            "r.embedding = CASE WHEN coalesce(r.fact, '') <> coalesce(new_f, '') "
            "THEN null ELSE r.embedding END, "
            "r.fact = new_f, r.description = new_d, "
            f"r.{DESCRIPTION_COUNT_KEY} = new_n, "
            "r.descriptions = CASE WHEN d_changed THEN null ELSE r.descriptions END",
            {"ids": candidate_ids, "old_chunks": old_chunk_ids},
        )

    async def strip_stale_provenance(
        self,
        candidate_ids: list[str],
        old_chunk_ids: list[str],
    ) -> int:
        """Strip ``old_chunk_ids`` from the ``source_chunk_ids`` of the entities
        in ``candidate_ids``. The node counterpart of
        :meth:`delete_stale_relationships`.

        ``upsert_nodes`` unions a node's provenance across documents, so once a
        document's chunks are deleted their ids would otherwise stay on every
        entity the document mentioned, pointing at chunks that no longer exist.
        The list is trimmed, never the node: whether the entity itself survives
        is ``delete_orphan_entities``'s question, answered from ``MENTIONED_IN``.

        Scoped to the candidates, so it never scans the graph, and idempotent.

        Returns the number of entities whose list changed.
        """
        if not candidate_ids or not old_chunk_ids:
            return 0
        touched = 0
        for start in range(0, len(candidate_ids), self._BATCH_SIZE):
            batch = candidate_ids[start : start + self._BATCH_SIZE]
            r = await self._conn.query(
                "UNWIND $ids AS eid "
                "MATCH (e:__Entity__ {id: eid}) "
                "WHERE e.source_chunk_ids IS NOT NULL "
                "AND any(c IN e.source_chunk_ids WHERE c IN $old_chunks) "
                "SET e.source_chunk_ids = [c IN e.source_chunk_ids WHERE NOT c IN $old_chunks] "
                "RETURN count(e) AS n",
                {"ids": batch, "old_chunks": old_chunk_ids},
            )
            touched += r.result_set[0][0] if r.result_set else 0
        return touched

    async def delete_orphan_entities(self, candidate_ids: list[str]) -> int:
        """Delete entities from ``candidate_ids`` that no longer have any
        ``MENTIONED_IN`` edge to a chunk.

        Scoped to the candidate list — never touches entities outside it,
        so a document update can never orphan an entity belonging to
        another document. ``DETACH DELETE`` cascades incident ``RELATES``
        edges automatically; FalkorDB drops vector-index entries for
        deleted nodes/edges.
        """
        if not candidate_ids:
            return 0
        deleted = 0
        # Batch to keep param size bounded.
        for start in range(0, len(candidate_ids), self._BATCH_SIZE):
            batch = candidate_ids[start : start + self._BATCH_SIZE]
            r = await self._conn.query(
                "UNWIND $ids AS eid "
                "MATCH (e:__Entity__ {id: eid}) "
                "WHERE NOT (e)-[:MENTIONED_IN]->(:Chunk) "
                "WITH collect(e) AS orphans, collect(DISTINCT e.id) AS gone "
                + deleted_record_clause("gone")
                + "FOREACH (e IN orphans | DETACH DELETE e) RETURN size(orphans) AS n",
                {"ids": batch},
            )
            deleted += r.result_set[0][0] if r.result_set else 0
        return deleted

    async def entities_outside_document(
        self, candidate_ids: list[str], document_id: str
    ) -> list[str]:
        """The entities in ``candidate_ids`` that ``document_id`` no longer mentions.

        After a table is re-synced the rows and foreign keys the new export has
        are ``MENTIONED_IN`` its new record chunks, and the ones it dropped are
        not: they survive only because a document or another table still holds
        them. Those are the nodes the table has to take its columns back from.
        Scoped to the candidates, so it never scans the graph.
        """
        if not candidate_ids:
            return []
        outside: list[str] = []
        for start in range(0, len(candidate_ids), self._BATCH_SIZE):
            batch = candidate_ids[start : start + self._BATCH_SIZE]
            r = await self._conn.query(
                "UNWIND $ids AS eid "
                "MATCH (e:__Entity__ {id: eid}) "
                "WHERE NOT (e)-[:MENTIONED_IN]->(:Chunk)<-[:PART_OF]-(:Document {id: $doc}) "
                "RETURN e.id",
                {"ids": batch, "doc": document_id},
            )
            outside.extend(row[0] for row in r.result_set or [] if row and row[0])
        return outside

    async def rows_outside_document(
        self, candidate_ids: list[str], document_id: str, label: str, signed_key: str
    ) -> list[str]:
        """The nodes in ``candidate_ids`` this table wrote as rows and no longer does.

        A row is current when a record chunk of ``document_id`` keyed on its
        ``entity_key`` mentions it. Being mentioned at all is not enough: a
        table whose link points at its own label (``manager_id``) still mentions
        a row that left the export, through the rows that report to it, so
        :meth:`entities_outside_document` keeps it and its stale columns with
        it. Scoped to nodes carrying ``signed_key`` — this table's own rows — so
        a placeholder it merely points at is not counted.
        """
        if not candidate_ids:
            return []
        safe_label = sanitize_cypher_label(label)
        safe_key = sanitize_cypher_label(signed_key)
        outside: list[str] = []
        for start in range(0, len(candidate_ids), self._BATCH_SIZE):
            batch = candidate_ids[start : start + self._BATCH_SIZE]
            r = await self._conn.query(
                f"UNWIND $ids AS eid "
                f"MATCH (e:`{safe_label}` {{id: eid}}) WHERE e.`{safe_key}` IS NOT NULL "
                f"OPTIONAL MATCH (e)-[:MENTIONED_IN]->(c:Chunk {{record_key: e.entity_key}})"
                f"<-[:PART_OF]-(:Document {{id: $doc}}) "
                f"WITH e, count(c) AS current WHERE current = 0 "
                f"RETURN e.id",
                {"ids": batch, "doc": document_id},
            )
            outside.extend(row[0] for row in r.result_set or [] if row and row[0])
        return outside

    # ── Ontology evolution (data-graph migration primitives) ────
    #
    # The ``GraphRAG`` evolution methods orchestrate ontology-graph writes
    # (via ``OntologyStore``) with data-graph writes (via the helpers
    # below). All are idempotent — re-running on already-converged state
    # is a no-op that returns count=0.

    async def rename_label(self, old: str, new: str) -> int:
        """Move every node from ``:old`` to ``:new``.

        Idempotent: nodes already moved no longer match the source label
        so the second call's MATCH yields zero. Preserves any other
        labels on the node (e.g. ``__Entity__``).

        Returns the number of nodes relabelled.
        """
        safe_old = sanitize_cypher_label(old)
        safe_new = sanitize_cypher_label(new)
        if safe_old == safe_new:
            return 0
        r = await self._conn.query(
            f"MATCH (n:`{safe_old}`) SET n:`{safe_new}` REMOVE n:`{safe_old}` RETURN count(n) AS n",
        )
        return r.result_set[0][0] if r.result_set else 0

    async def rename_node_property(self, label: str, old: str, new: str) -> int:
        """Rename a declared attribute on nodes and in their prose evidence."""
        if sanitize_cypher_label(old) == sanitize_cypher_label(new):
            return 0
        return await self._evolve_entity_attribute(label, old, new)

    async def drop_entity_attribute(self, label: str, name: str) -> int:
        """A schema drop retires the attribute's live and pending prose evidence."""
        return await self._evolve_entity_attribute(label, name, None)

    async def _evolve_entity_attribute(self, label: str, old: str, new: str | None) -> int:
        """Rename or drop a property and its evidence in one data-graph write."""
        safe_label = sanitize_cypher_label(label)
        old_prop = f"n.`{sanitize_cypher_label(old)}`"
        move = f"SET n.`{sanitize_cypher_label(new)}` = {old_prop} " if new else ""
        attrs = f"m.{MENTION_ATTRIBUTES_KEY}"
        pending = f"d.{_CLEANUP_ATTRIBUTES_KEY}"
        new_evidence = new if new and is_prose_attribute_name(new) else None
        kept = (
            f"[a IN {attrs} WHERE a[0] <> $old]"
            if new_evidence is None
            else f"[a IN {attrs} | CASE WHEN a[0] = $old THEN [$new, a[1]] ELSE a END]"
        )
        r = await self._conn.query(
            f"CALL {{ MATCH (n:`{safe_label}`) WHERE {old_prop} IS NOT NULL "
            f"{move}REMOVE {old_prop} RETURN count(n) AS touched }} "
            f"CALL {{ MATCH (:`{safe_label}`)-[m:MENTIONED_IN]->(:Chunk) "
            f"WHERE any(a IN {attrs} WHERE a[0] = $old) "
            f"SET {attrs} = {kept} RETURN count(m) AS mentions }} "
            f"CALL {{ MATCH (d:Document) WHERE {pending} IS NOT NULL "
            f"UNWIND {pending} AS a OPTIONAL MATCH (e:`{safe_label}` {{id: a[0]}}) "
            "WITH d, a, e IS NOT NULL AND a[1] = $old AS affected "
            "WITH d, collect(DISTINCT CASE WHEN NOT affected THEN a "
            "WHEN $new IS NOT NULL THEN [a[0], $new, a[2]] END) AS kept "
            f"SET {pending} = kept RETURN count(d) AS documents }} "
            "RETURN touched",
            {"old": old, "new": new_evidence},
        )
        return r.result_set[0][0] if r.result_set else 0

    async def count_unresolved_references(self) -> dict[str, int]:
        """Per label, reference stubs no source ever filled in.

        A ``Link`` writes its target with ``is_stub: True`` — on create, and onto
        a prose-extracted node it lands on that no table has claimed yet — on the
        promise that the table owning that entity will arrive and describe it. A
        stub still flagged at the end means the promise was not kept: either the
        owning export was never loaded, or the key it is joined on does not match
        the one that table declares. Both look like a working graph until a
        question needs the target's columns.
        """
        result = await self._conn.query(
            "MATCH (e:__Entity__) WHERE e.is_stub = true "
            "RETURN head([l IN labels(e) WHERE l <> '__Entity__']) AS label, "
            "count(e) AS n"
        )
        rows = getattr(result, "result_set", None) or []
        return {
            row[0]: int(row[1])
            for row in rows
            if isinstance(row, list) and len(row) >= 2 and row[0]
        }

    async def count_entities_without_a_name(self) -> dict[str, int]:
        """Per label, mapped entities carrying no display name.

        A table is entitled to have no name column — a fact export keyed on a
        reading id is a reasonable thing to declare — so this is a report and not
        an error. But it is also exactly what a wrong ``name=`` column looks like,
        and without a name nothing can ever join to a mention in prose.

        Scoped to ``is_stub IS NOT NULL``: only a mapped source writes that, so an
        extracted entity that happens to lack a name is not counted here.
        """
        result = await self._conn.query(
            "MATCH (e:__Entity__) WHERE e.name IS NULL AND e.is_stub IS NOT NULL "
            "RETURN head([l IN labels(e) WHERE l <> '__Entity__']) AS label, "
            "count(e) AS n"
        )
        rows = getattr(result, "result_set", None) or []
        return {
            row[0]: int(row[1])
            for row in rows
            if isinstance(row, list) and len(row) >= 2 and row[0]
        }

    async def find_stale_signed_properties(
        self, label: str, signature: str, source: str
    ) -> list[tuple[str, list[str]]]:
        """Entities carrying a source's signed properties that it no longer mentions.

        When a row disappears from one export but another source still describes
        the same entity, the entity correctly survives — the orphan predicate is
        global, so a remaining mention from any source keeps it. The re-sync
        takes the first source's signed properties back from it; this is the
        check that nothing escaped — a graph written before that retraction
        existed, a cleanup interrupted before it ran.

        Not fixed here: the difference between "this source dropped the row" and
        "this source has not been reloaded yet" is not visible from the graph,
        and guessing would delete live data. Reported instead.

        Returns ``(entity_id, [orphaned property names])`` pairs.
        """
        safe_label = sanitize_cypher_label(label)
        # Resolve the source to concrete Document ids first. The id is the source
        # once ingest() looks a mapping up by name, but a caller may still pass a
        # path — so accept the id itself or a path ending in it, with the
        # separator required so `my_hr.csv` cannot masquerade as `hr.csv`.
        doc_result = await self._conn.query(
            "MATCH (d:Document) WHERE d.id = $source OR d.id ENDS WITH $suffix "
            "RETURN collect(d.id) AS ids",
            {"source": source, "suffix": f"/{source}"},
        )
        doc_rows = getattr(doc_result, "result_set", None) or []
        document_ids = list(doc_rows[0][0]) if doc_rows and doc_rows[0] and doc_rows[0][0] else []
        if not document_ids:
            # The source was never loaded into this graph, so nothing it wrote can
            # be stale — there is nothing to compare against.
            return []

        # A pattern comprehension collects the documents that do mention the
        # entity, and the filter happens in the WITH. Neither `EXISTS(pattern)`
        # nor a WHERE inside the comprehension is supported here — both fail with
        # "Unable to resolve filtered alias".
        result = await self._conn.query(
            f"MATCH (e:`{safe_label}`) "
            f"WHERE any(k IN keys(e) WHERE k STARTS WITH $prefix) "
            f"WITH e, [(e)-[:MENTIONED_IN]->(:Chunk)<-[:PART_OF]-(d:Document) | d.id] AS docs "
            f"WHERE none(x IN docs WHERE x IN $ids) "
            f"RETURN e.id AS id, [k IN keys(e) WHERE k STARTS WITH $prefix] AS orphaned",
            {"prefix": f"{signature}__", "ids": document_ids},
        )
        rows = getattr(result, "result_set", None) or []
        return [
            (row[0], list(row[1]))
            for row in rows
            if isinstance(row, list) and len(row) >= 2 and row[0]
        ]

    async def count_shared_property_values(
        self, label: str, properties: Sequence[str]
    ) -> tuple[int, int]:
        """How often the sources behind one logical property meet on an entity.

        ``properties`` are the signed names two or more tables store the same
        declared property under — ``hr__grade`` and ``finance__grade``. Signing
        keeps every value, so nothing here is lost; what is measured is how many
        entities carry more than one of them, and on how many of those the
        values differ. A value of another type counts as different: ``3`` and
        ``"3"`` are two answers to the same question.

        Returns ``(entities holding two or more, entities where they differ)``.
        """
        safe_label = sanitize_cypher_label(label)
        refs = ", ".join(f"e.`{sanitize_cypher_label(prop)}`" for prop in properties)
        result = await self._conn.query(
            f"MATCH (e:`{safe_label}`) "
            f"WITH [v IN [{refs}] WHERE v IS NOT NULL] AS vals "
            f"WHERE size(vals) > 1 "
            f"RETURN count(*) AS shared, "
            f"count(CASE WHEN any(v IN vals WHERE v <> vals[0]) THEN 1 END) AS differing"
        )
        rows = getattr(result, "result_set", None) or []
        if not rows or not isinstance(rows[0], list) or len(rows[0]) < 2:
            return 0, 0
        return int(rows[0][0] or 0), int(rows[0][1] or 0)

    async def drop_node_property(
        self,
        label: str,
        prop: str,
        *,
        ids: Sequence[str] | None = None,
        having: str | None = None,
    ) -> int:
        """Remove ``prop`` from every node carrying ``label``, or from ``ids`` only.

        ``having`` also restricts it to the nodes that hold that property.

        Returns the number of nodes touched.
        """
        safe_label = sanitize_cypher_label(label)
        safe_prop = sanitize_cypher_label(prop)
        if ids is not None and not ids:
            return 0
        scope, params = self._id_scope(ids)
        if having is not None:
            scope += f" AND n.`{sanitize_cypher_label(having)}` IS NOT NULL"
        r = await self._conn.query(
            f"MATCH (n:`{safe_label}`) WHERE n.`{safe_prop}` IS NOT NULL{scope} "
            f"REMOVE n.`{safe_prop}` "
            f"RETURN count(n) AS n",
            params,
        )
        return r.result_set[0][0] if r.result_set else 0

    async def has_node_property(self, label: str, prop: str) -> bool:
        """Whether any node carrying ``label`` holds ``prop``."""
        safe_label = sanitize_cypher_label(label)
        safe_prop = sanitize_cypher_label(prop)
        r = await self._conn.query(
            f"MATCH (n:`{safe_label}`) WHERE n.`{safe_prop}` IS NOT NULL RETURN n.id LIMIT 1"
        )
        return bool(r.result_set)

    @staticmethod
    def _id_scope(ids: Sequence[str] | None) -> tuple[str, dict[str, Any] | None]:
        """A ``WHERE`` clause tail and its parameters restricting a match to ``ids``.

        ``None`` means unscoped: the whole label. An empty sequence is a scope
        that matches nothing, and callers short-circuit on it.
        """
        if ids is None:
            return "", None
        return " AND n.id IN $ids", {"ids": list(ids)}

    async def release_entity_keys(
        self,
        label: str,
        *,
        owned_by: Sequence[str],
        referenced_by: Sequence[str],
        ids: Sequence[str] | None = None,
    ) -> int:
        """Take a dropped table's identity off the nodes of ``label`` that survive it.

        A row's node carries ``entity_key`` and ``is_stub`` on top of the signed
        columns; ``drop_node_property`` removes the columns one by one but these
        two are unsigned, shared by every table that keys the label, so whether
        they go depends on who else is still writing them:

        - no other table keys the node → ``entity_key`` and ``is_stub`` are
          removed; what is left is whatever a document said about it;
        - another table still **owns** rows of the label and its signed key is on
          the node → nothing changes, the node is still that table's row;
        - only other tables' **links** still point at it → it is a placeholder
          again, ``is_stub: true``, exactly as if the dropped table had never
          arrived.

        Args:
            label: The label whose nodes are examined.
            owned_by: Signed key properties of the *other* tables that own rows
                of this label.
            referenced_by: Signed key properties of the *other* tables' links
                into this label.
            ids: Restrict to these nodes — the rows a re-sync no longer has —
                rather than the whole label, which is what a drop wants.

        Returns the number of nodes changed.
        """
        safe_label = sanitize_cypher_label(label)
        if ids is not None and not ids:
            return 0
        scope, params = self._id_scope(ids)

        def absent(properties: Sequence[str]) -> str:
            return "".join(f" AND n.`{sanitize_cypher_label(p)}` IS NULL" for p in properties)

        released = await self._conn.query(
            f"MATCH (n:`{safe_label}`) WHERE n.entity_key IS NOT NULL"
            f"{absent(owned_by)}{absent(referenced_by)}{scope} "
            f"REMOVE n.entity_key, n.is_stub RETURN count(n) AS n",
            params,
        )
        demoted = await self._conn.query(
            f"MATCH (n:`{safe_label}`) WHERE n.is_stub = false{absent(owned_by)}{scope} "
            f"SET n.is_stub = true RETURN count(n) AS n",
            params,
        )
        return sum(r.result_set[0][0] if r.result_set else 0 for r in (released, demoted))

    async def delete_nodes_by_label(self, label: str) -> int:
        """``DETACH DELETE`` every node with this label.

        Returns the count of nodes removed.
        """
        safe_label = sanitize_cypher_label(label)
        # Count first, then delete — FalkorDB's count-after-DELETE returns
        # post-delete cardinality (zero) for a non-aggregated path.
        count_r = await self._conn.query(
            f"MATCH (n:`{safe_label}`) RETURN count(n) AS n",
        )
        count = count_r.result_set[0][0] if count_r.result_set else 0
        if count == 0:
            return 0
        while True:
            r = await self._conn.query(
                f"MATCH (n:`{safe_label}`) WITH n LIMIT $batch "
                "WITH collect(n) AS nodes, "
                "collect(DISTINCT CASE WHEN n:__Entity__ THEN n.id END) AS gone "
                + deleted_record_clause("gone")
                + "FOREACH (n IN nodes | DETACH DELETE n) RETURN size(nodes)",
                {"batch": self._DELETE_BATCH},
            )
            if not r.result_set or r.result_set[0][0] < self._DELETE_BATCH:
                return count

    async def rename_relation_type(self, old: str, new: str) -> int:
        """Recreate every ``[:old]`` edge as ``[:new]``, preserving
        endpoints and properties.

        FalkorDB cannot mutate a relationship's type in place, so the
        operation is recreate-and-delete. Logs a warning when the edge
        count exceeds 10k because the rebuild is O(edges).

        Returns the number of edges relabelled.
        """
        safe_old = sanitize_cypher_label(old)
        safe_new = sanitize_cypher_label(new)
        if safe_old == safe_new:
            return 0
        count_r = await self._conn.query(f"MATCH ()-[r:`{safe_old}`]->() RETURN count(r) AS n")
        count = count_r.result_set[0][0] if count_r.result_set else 0
        if count > 10_000:
            logger.warning(
                "rename_relation_type: %d [%s] edges will be recreated as "
                "[%s] (expensive); FalkorDB lacks in-place type rewrite.",
                count,
                safe_old,
                safe_new,
            )
        if count == 0:
            return 0
        # Two-phase rebuild: collect via id pairs, then re-MERGE.
        await self._conn.query(
            f"MATCH (a)-[r:`{safe_old}`]->(b) "
            f"WITH a, b, r, properties(r) AS props "
            f"CREATE (a)-[r2:`{safe_new}`]->(b) "
            f"SET r2 = props "
            f"DELETE r"
        )
        return count

    async def delete_relations_by_type(self, rel_type: str) -> int:
        """``DELETE`` every edge of type ``rel_type``. Returns the count."""
        safe = sanitize_cypher_label(rel_type)
        count_r = await self._conn.query(f"MATCH ()-[r:`{safe}`]->() RETURN count(r) AS n")
        count = count_r.result_set[0][0] if count_r.result_set else 0
        if count == 0:
            return 0
        await self._conn.query(f"MATCH ()-[r:`{safe}`]->() DELETE r")
        return count

    async def delete_relations_by_pattern(
        self, rel_type: str, src_label: str, tgt_label: str
    ) -> int:
        """Delete edges of ``rel_type`` only when source/target labels match.

        Used for ``drop_relation_pattern``: other patterns of the same
        relation type (with different endpoint labels) are preserved.
        """
        safe_rel = sanitize_cypher_label(rel_type)
        safe_src = sanitize_cypher_label(src_label)
        safe_tgt = sanitize_cypher_label(tgt_label)
        count_r = await self._conn.query(
            f"MATCH (s:`{safe_src}`)-[r:`{safe_rel}`]->(t:`{safe_tgt}`) RETURN count(r) AS n"
        )
        count = count_r.result_set[0][0] if count_r.result_set else 0
        if count == 0:
            return 0
        await self._conn.query(
            f"MATCH (s:`{safe_src}`)-[r:`{safe_rel}`]->(t:`{safe_tgt}`) DELETE r"
        )
        return count

    # ── Chunk-scoped backfill helpers ───────────────────────────

    async def count_chunks_marked_with_op(self, op_id: str) -> int:
        """Count chunks that already carry the given backfill ``op_id``.

        Used to populate ``BackfillResult.chunks_skipped`` — on a fresh
        run this is 0, on an idempotent rerun it equals the work the
        previous run completed.
        """
        r = await self._conn.query(
            "MATCH (c:Chunk) WHERE $op IN coalesce(c.extracted_ops, []) RETURN count(c) AS n",
            {"op": op_id},
        )
        return r.result_set[0][0] if r.result_set else 0

    async def mark_chunk_extracted(self, chunk_id: str, op_id: str) -> None:
        """Append ``op_id`` to a chunk's ``extracted_ops`` list (idempotent).

        Used by ``BackfillExecutor`` to record that a chunk has been
        successfully processed for a given backfill operation, so a
        resumed or repeated run skips it.
        """
        await self._conn.query(
            "MATCH (c:Chunk {id: $id}) "
            "WITH c, coalesce(c.extracted_ops, []) AS ops "
            "WHERE NOT $op IN ops "
            "SET c.extracted_ops = ops + [$op]",
            {"id": chunk_id, "op": op_id},
        )

    async def list_chunks_for_attribute_backfill(
        self,
        owner_label: str,
        prop_name: str,
        *,
        op_id: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return chunks mentioning entities of ``owner_label`` that
        are missing ``prop_name``, excluding already-processed chunks.

        Each row:
            {"chunk_id": str, "chunk_text": str,
             "entities": [{"id": str, "name": str | None}, ...]}
        """
        safe_label = sanitize_cypher_label(owner_label)
        safe_prop = sanitize_cypher_label(prop_name)
        limit_clause = f" LIMIT {int(limit)}" if limit else ""
        result = await self._conn.query(
            f"MATCH (e:`{safe_label}`)-[:MENTIONED_IN]->(c:Chunk) "
            f"WHERE e.`{safe_prop}` IS NULL "
            "AND NOT $op IN coalesce(c.extracted_ops, []) "
            "WITH c, collect(DISTINCT {id: e.id, name: e.name}) AS ents "
            f"RETURN c.id AS chunk_id, c.text AS chunk_text, ents{limit_clause}",
            {"op": op_id},
        )
        rows: list[dict[str, Any]] = []
        for row in result.result_set or []:
            rows.append(
                {
                    "chunk_id": row[0],
                    "chunk_text": row[1],
                    "entities": row[2] or [],
                }
            )
        return rows

    async def list_chunks_for_entity_backfill(
        self,
        *,
        op_id: str,
        chunk_ids: list[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return chunks (entire corpus, or a constrained ``chunk_ids``
        scope) that have not been marked with ``op_id`` yet.

        Each row: ``{"chunk_id": str, "chunk_text": str}``.
        """
        limit_clause = f" LIMIT {int(limit)}" if limit else ""
        if chunk_ids is None:
            result = await self._conn.query(
                "MATCH (c:Chunk) "
                "WHERE NOT $op IN coalesce(c.extracted_ops, []) "
                f"RETURN c.id AS chunk_id, c.text AS chunk_text{limit_clause}",
                {"op": op_id},
            )
        else:
            result = await self._conn.query(
                "UNWIND $ids AS cid "
                "MATCH (c:Chunk {id: cid}) "
                "WHERE NOT $op IN coalesce(c.extracted_ops, []) "
                f"RETURN c.id AS chunk_id, c.text AS chunk_text{limit_clause}",
                {"op": op_id, "ids": chunk_ids},
            )
        return [{"chunk_id": row[0], "chunk_text": row[1]} for row in (result.result_set or [])]

    async def list_chunks_for_relation_pattern_backfill(
        self,
        src_label: str,
        tgt_label: str,
        *,
        op_id: str,
        limit: int | None = None,
        pairs_per_chunk: int = 50,
    ) -> list[dict[str, Any]]:
        """Return chunks where at least one ``src_label`` entity and one
        ``tgt_label`` entity co-occur (both have ``MENTIONED_IN`` to the
        same chunk), excluding already-processed chunks.

        Each row carries the candidate pairs so the LLM can answer
        per-pair without re-scanning. ``pairs_per_chunk`` (default 50)
        caps the candidate Cartesian product per chunk — without it, a
        single chunk with M source-type and N target-type entities
        would emit ``M*N`` pairs and explode both the LLM prompt size
        and the per-call cost. Tune up if you have evidence many of the
        clipped pairs are real edges; leave at the default for typical
        domain corpora.
        """
        safe_src = sanitize_cypher_label(src_label)
        safe_tgt = sanitize_cypher_label(tgt_label)
        limit_clause = f" LIMIT {int(limit)}" if limit else ""
        cap = max(1, int(pairs_per_chunk))
        result = await self._conn.query(
            f"MATCH (s:`{safe_src}`)-[:MENTIONED_IN]->(c:Chunk) "
            f"MATCH (t:`{safe_tgt}`)-[:MENTIONED_IN]->(c) "
            "WHERE s <> t "
            "AND NOT $op IN coalesce(c.extracted_ops, []) "
            # Order before collecting: the cap keeps the first pairs, and
            # collect() order is otherwise the engine's row order, so a capped
            # chunk showed the LLM different pairs on FalkorDB 4.x and 6.0.x.
            "WITH c, s, t ORDER BY s.id, t.id "
            "WITH c, collect(DISTINCT {src_id: s.id, src_name: s.name, "
            "tgt_id: t.id, tgt_name: t.name}) AS pairs "
            f"RETURN c.id AS chunk_id, c.text AS chunk_text, pairs[0..{cap}] AS pairs "
            f"ORDER BY chunk_id{limit_clause}",
            {"op": op_id},
        )
        return [
            {"chunk_id": row[0], "chunk_text": row[1], "pairs": row[2] or []}
            for row in (result.result_set or [])
        ]

    async def set_node_property_by_id(
        self,
        label: str,
        node_id: str,
        prop: str,
        value: Any,
        *,
        prose_chunk_id: str | None = None,
    ) -> None:
        """SET a single property on a node identified by ``label`` + ``id``.

        Used by backfill merge fns. ``value=None`` removes the property.
        A prose value is written together with its evidence, only if the
        mention still exists. Do not mark a legacy mention fully recorded.
        """
        safe_label = sanitize_cypher_label(label)
        safe_prop = sanitize_cypher_label(prop)
        if prose_chunk_id is not None:
            attrs = f"m.{MENTION_ATTRIBUTES_KEY}"
            await self._conn.query(
                f"MATCH (n:`{safe_label}` {{id: $id}})-[m:MENTIONED_IN]->(:Chunk {{id: $chunk}}) "
                f"SET n.`{safe_prop}` = $value, {attrs} = "
                f"{combined_mention_attributes(attrs, '$evidence')}",
                {
                    "id": node_id,
                    "chunk": prose_chunk_id,
                    "value": value,
                    "evidence": [[prop, value]],
                },
            )
        elif value is None:
            await self._conn.query(
                f"MATCH (n:`{safe_label}` {{id: $id}}) REMOVE n.`{safe_prop}`",
                {"id": node_id},
            )
        else:
            await self._conn.query(
                f"MATCH (n:`{safe_label}` {{id: $id}}) SET n.`{safe_prop}` = $value",
                {"id": node_id, "value": value},
            )

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _sanitize_string(value: str) -> str:
        """Strip control chars that can break FalkorDB CYPHER param parsing."""
        return "".join(ch for ch in value if ch in "\t\n\r" or unicodedata.category(ch) != "Cc")

    @classmethod
    def _clean_identifier(cls, value: Any) -> str:
        """Normalise IDs used in Cypher params."""
        return cls._sanitize_string(str(value))

    @staticmethod
    def _mention_attribute_pairs(value: Any) -> list[tuple[str, Any]]:
        return (
            [
                (pair[0], pair[1])
                for pair in value
                if isinstance(pair, list | tuple)
                and len(pair) == 2
                and isinstance(pair[0], str)
                and is_prose_attribute_name(pair[0])
            ]
            if isinstance(value, list)
            else []
        )

    @classmethod
    def _clean_mention_properties(cls, props: dict[str, Any]) -> dict[str, Any]:
        cleaned = cls._clean_properties(props)
        cleaned.pop(MENTION_ATTRIBUTES_KEY, None)
        pairs = []
        for name, value in cls._mention_attribute_pairs(props.get(MENTION_ATTRIBUTES_KEY)):
            # Use the same sanitized value as on the entity, including LIST filtering.
            if val := cls._clean_properties({name: value}):
                pairs.append([name, val[name]])
        if pairs:
            cleaned[MENTION_ATTRIBUTES_KEY] = pairs
        return cleaned

    @staticmethod
    def _fold_properties(
        acc: dict[str, Any],
        props: dict[str, Any],
        *,
        union_provenance: bool,
        seen: set[Any] | None = None,
        join_descriptions: bool = False,
        union_spans: bool = False,
    ) -> tuple[dict[str, Any], set[Any] | None]:
        """Apply a later write of the same key on top of an earlier one.

        Mirrors what the MERGE ... SET statements do row by row: later
        properties win, and where the statement unions ``source_chunk_ids``
        an empty contribution keeps the existing list.

        Writes sharing a key are folded before the batch is sent because the
        engines disagree when one ``UNWIND ... MERGE`` batch holds the same key
        twice: the C engine (4.x) keeps the first row's values, the Rust
        engine (6.0.x) the last; and on both, each row reads
        ``source_chunk_ids`` before any row's SET, so the union kept one row's
        chunks and dropped the others'.

        ``seen`` holds the ids already in ``acc``'s ``source_chunk_ids`` list;
        pass back the set the previous fold of the same key returned. Copying
        and scanning the list on every repeat made a key written n times cost
        O(n²): 28 s for one edge repeated on 100,000 rows of a table. The list
        is extended in place; it is the fresh copy ``_clean_properties`` made.
        """
        merged = {**acc, **props}
        # Relationship-table ownership is unioned like provenance, so two
        # tables' writes of one edge in a call keep both owners.
        owners = acc.get("structured_sources")
        new_owners = props.get("structured_sources")
        if union_provenance and isinstance(owners, list) and isinstance(new_owners, list):
            merged["structured_sources"] = owners + [x for x in new_owners if x not in owners]
        # A RELATES write that replaces the description replaces its piece
        # count too, as the edge write does: the earlier write's count, kept,
        # would split the later text at ``|``.
        if union_provenance and "description" in props:
            merged.pop(DESCRIPTION_COUNT_KEY, None)
            if props.get(DESCRIPTION_COUNT_KEY) is not None:
                merged[DESCRIPTION_COUNT_KEY] = props[DESCRIPTION_COUNT_KEY]
        if join_descriptions:
            members = description_pieces(acc)
            members += [d for d in description_pieces(props) if d not in members]
            if members:
                set_description(merged, members)
            else:
                merged.pop("descriptions", None)
        # A mention edge's flat ``[start, end, ...]`` spans: both writes' pairs,
        # each once, as the edge write itself combines them.
        if union_spans:
            pairs: list[tuple[Any, Any]] = []
            for side in (acc, props):
                flat = side.get("spans")
                if isinstance(flat, list):
                    for pair in zip(flat[0::2], flat[1::2]):
                        if pair not in pairs:
                            pairs.append(pair)
            if pairs:
                merged["spans"] = [x for pair in pairs for x in pair]
            merged_attributes = merge_mention_attributes(
                acc.get(MENTION_ATTRIBUTES_KEY, []), props.get(MENTION_ATTRIBUTES_KEY, [])
            )
            if merged_attributes:
                merged[MENTION_ATTRIBUTES_KEY] = [list(pair) for pair in merged_attributes]
            if not (
                acc.get(MENTION_ATTRIBUTES_RECORDED_KEY)
                and props.get(MENTION_ATTRIBUTES_RECORDED_KEY)
            ):
                merged.pop(MENTION_ATTRIBUTES_RECORDED_KEY, None)
        old = acc.get("source_chunk_ids")
        contrib = props.get("source_chunk_ids")
        if union_provenance and isinstance(old, list):
            if not contrib:
                merged["source_chunk_ids"] = old
                return merged, seen
            if isinstance(contrib, list):
                if seen is None:
                    seen = set(old)
                for chunk_id in contrib:
                    if chunk_id not in seen:
                        seen.add(chunk_id)
                        old.append(chunk_id)
                merged["source_chunk_ids"] = old
                return merged, seen
        return merged, None

    @classmethod
    def _clean_properties(cls, props: dict[str, Any]) -> dict[str, Any]:
        """Remove None values and non-serialisable types from properties.

        - Strings: strip control characters.
        - Lists: filter items to primitives only, strip control chars from strings.
        - Dicts: serialise to JSON string.
        - Other: convert to string and strip control characters.
        """
        cleaned: dict[str, Any] = {}
        for key, value in props.items():
            if value is None:
                continue
            if isinstance(value, str | int | float | bool):
                cleaned[key] = cls._sanitize_string(value) if isinstance(value, str) else value
            elif isinstance(value, list):
                # FalkorDB supports lists of primitives — filter items
                filtered: list[str | int | float | bool] = []
                for item in value:
                    if not isinstance(item, str | int | float | bool):
                        continue
                    if isinstance(item, str):
                        filtered.append(cls._sanitize_string(item))
                    else:
                        filtered.append(item)
                if filtered:
                    cleaned[key] = filtered
            elif isinstance(value, dict):
                cleaned[key] = json.dumps(value)
            else:
                cleaned[key] = cls._sanitize_string(str(value))
        return cleaned
