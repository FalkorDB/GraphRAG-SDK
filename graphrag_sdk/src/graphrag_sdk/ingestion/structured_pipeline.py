# GraphRAG SDK — Ingestion: Structured Pipeline
# The deterministic write path for records: no model is called anywhere in here.
#
# Deliberately generic. It never names a source, a column or a label, so a new
# source costs a declaration and not code.

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Any

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import (
    DocumentInfo,
    GraphNode,
    GraphRelationship,
    TextChunk,
    TextChunks,
)
from graphrag_sdk.core.tables import RelationshipMapping, unclaimed_property_name
from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import compute_entity_id
from graphrag_sdk.ingestion.lexical_graph import LexicalGraphWriter, _reported_short
from graphrag_sdk.ingestion.loaders.record_loader import (
    RecordBatch,
    RecordLoaderStrategy,
    cell_text,
)
from graphrag_sdk.ingestion.mapping import (
    Column,
    MappingError,
    NodeMapping,
    RecordMapping,
    safe_property_name,
)
from graphrag_sdk.ingestion.mapping_proposal import _WHOLE_FILE, profile_columns
from graphrag_sdk.storage.graph_store import ReferenceNode, left_in_place

logger = logging.getLogger(__name__)

# Chunk properties the writer owns. A column named one of these, or whose header
# is not a usable identifier, is stored under a ``col_`` name by
# ``safe_property_name`` rather than overwriting the chunk's identity or reaching
# the driver as something it cannot serialise.
_CHUNK_RESERVED = frozenset({"id", "text", "index", "kind", "record_key", "embedding"})


def record_chunk_uid(document_uid: str, record_key: str, occurrence: int = 0) -> str:
    """Deterministic chunk id for one record.

    Keyed on the *effective* document uid, never on a canonical one. Keying a
    record chunk on a canonical document id makes a pending update MERGE onto the
    live document's chunks, which the cutover then deletes: measured as three
    chunks before and zero after, with no exception raised.

    ``occurrence`` distinguishes rows that share a key. A chunk identifies a
    *row*; only the entity identifies by key. Without this, a source whose key
    column is not unique silently loses rows: two rows keyed K1 produced one
    chunk holding the first row's cells, while the ingest reported two. The
    default reproduces the original digest exactly, so chunk ids already in a
    graph do not move.

    A later occurrence hashes the JSON list ``[document_uid, record_key,
    occurrence]`` instead of appending ``::<n>``. A key may itself contain
    ``::``, so the appended form let the second ``A`` row and a row keyed
    ``A::1`` share one id, and one of the two rows was lost (#423). Every
    ``:`` in that JSON is written as its ``\\u003a`` escape, so the text never
    contains ``::`` and cannot equal the occurrence-0 text of any document and
    key (a document id such as ``["x`` could otherwise reproduce it).
    """
    if occurrence == 0:
        text = f"{document_uid}::{record_key}"
    else:
        text = json.dumps([document_uid, record_key, occurrence]).replace(":", "\\u003a")
    digest = hashlib.sha256(text.encode()).hexdigest()
    return f"rec_{digest[:24]}"


def key_entity_id(key: str, label: str, *, distinct: bool = False) -> str:
    """Deterministic entity id for a row identified by its key rather than a name.

    A key is an exact identifier, so two keys derive one id only when they are
    the same string. :func:`compute_entity_id` normalises a *name* -- lowercase,
    spaces to underscores -- which is right for joining a row to prose and wrong
    for a key: ``AB-1`` and ``ab-1``, or ``x y`` and ``x_y``, landed on one node
    and the later row overwrote the earlier one's properties.

    A key that normalisation leaves unchanged keeps exactly the id it always
    had, so graphs keyed that way do not move. Any other key gets a digest of
    its exact value appended, which keeps it apart from that canonical id and
    from every other key normalising alike.

    ``distinct`` appends the digest to a canonical key too, for when its plain
    id is already another entity's: the id a different row's name derives, or
    a node a different key holds in the graph.
    """
    node_id = compute_entity_id(key, label)
    if not node_id or (not distinct and compute_entity_id(key) == key):
        return node_id
    digest = hashlib.sha256(key.encode()).hexdigest()
    return f"{node_id}#{digest[:16]}"


# Bumped when the edge ``fact`` text a row produces changes. Folded into the
# content hash, so a table written under the old text is re-synced rather than
# skipped as unchanged. 2: facts name the row's entities, not mapping aliases.
_FACT_FORMAT = "2"


def _new_record_digest(mapping: RecordMapping, columns: list[str]) -> hashlib._Hash:
    """Seed a digest with everything about a source other than its rows.

    The mapping is folded in because identical rows under a changed declaration
    produce a different graph, so a re-declared mapping must not look like
    unchanged data to ``update()``'s no-op short circuit.
    """
    digest = hashlib.sha256(mapping.fingerprint.encode("utf-8"))
    digest.update(_RECORD_HASH_VERSION)
    digest.update(_frame(b"C", b"".join(_encode_cell(column) for column in columns)))
    digest.update(_frame(b"X", _FACT_FORMAT.encode("utf-8")))
    return digest


# Bumped whenever the encoding below changes, so a stored hash from an older
# encoding can never be mistaken for one from this encoding.
_RECORD_HASH_VERSION = b"\x00records-v2\x00"


def _frame(tag: bytes, payload: bytes) -> bytes:
    """A tag, the payload's length, then the payload: never ambiguous to concatenate."""
    return tag + len(payload).to_bytes(8, "big") + payload


_CONTAINER_TAGS: dict[type, bytes] = {list: b"L", tuple: b"T", dict: b"D"}
# A column the record lacks, which record_cells() treats unlike an explicit None.
_MISSING = _frame(b"M", b"")
_END = object()


def _encode_scalar(value: Any, nested: bool = False) -> bytes:
    """Encode a value that is not an exact list, tuple or dict.

    ``nested`` marks a value inside a container, where it is rendered by repr().
    """
    kind = type(value)
    if value is None:
        return _frame(b"N", b"")
    if kind is bool:
        return _frame(b"B", b"1" if value else b"0")
    if kind is int:
        return _frame(b"I", str(value).encode("ascii"))
    if kind is float:
        return _frame(b"F", repr(value).encode("ascii"))
    if kind is str:
        return _frame(b"S", value.encode("utf-8", "surrogatepass"))
    if kind is bytes:
        return _frame(b"Y", value)
    if kind is bytearray:
        return _frame(b"A", bytes(value))
    # Dates, decimals, subclasses of built-ins (a namedtuple, an OrderedDict)
    # and loader-specific types: the qualified type keeps "2024-01-02" the date
    # apart from "2024-01-02" the text. A cell reaches the graph through str()
    # and the chunk text through format(); a container renders its items through
    # repr(). So a top-level value keeps str() and format(), skipping a default
    # repr() that carries a per-instance address, and a nested value keeps str()
    # and repr(). Each is normalised to an exact str, since a subclass's
    # __str__ may return itself.
    name = f"{kind.__module__}.{kind.__qualname__}"
    texts = [name, str.__str__(str(value))]
    texts.append(str.__str__(repr(value) if nested else format(value, "")))
    encoded = b"".join(_frame(b"S", t.encode("utf-8", "surrogatepass")) for t in texts)
    # A subclass of a built-in can render two values identically while a cast
    # (float(raw), int(raw), str(raw)) stores them apart, so the underlying
    # value is kept too, read through the base type's own methods since the
    # subclass may override them.
    if isinstance(value, float):
        encoded += _frame(b"F", float.__repr__(value).encode("ascii"))
    elif isinstance(value, int):
        encoded += _frame(b"I", int.__repr__(value).encode("ascii"))
    elif isinstance(value, str):
        encoded += _frame(b"S", str.__str__(value).encode("utf-8", "surrogatepass"))
    elif isinstance(value, (bytes, bytearray)):
        encoded += _frame(b"Y", bytes(memoryview(value)))
    return _frame(b"O", encoded)


def _encode_cell(value: Any) -> bytes:
    """Encode a cell for the content hash so that distinct values never collide.

    Each value carries its exact type, and containers carry their structure.
    Hashing ``str(value)`` alone made the list ``["red", "blue"]`` and the text
    ``"['red', 'blue']"`` identical, though a LIST column casts them to
    different elements and the chunk keeps each verbatim, so ``update()``
    skipped a real change. Length prefixes stop a cell holding a separator from
    reproducing the next cell. Equal inputs still encode identically, which the
    no-op short circuit depends on.

    Containers are walked with an explicit stack, so a deeply nested cell
    cannot exhaust the interpreter's recursion limit.
    """
    if type(value) not in _CONTAINER_TAGS:
        # Most cells are scalars: skip the container walk's setup.
        return _encode_scalar(value)
    root: list[bytes] = []
    # Each open container: its tag, the items still to encode, the encodings
    # gathered so far, and its id for cycle detection.
    stack: list[tuple[bytes, Iterator[Any], list[bytes], int]] = []
    # Open container id -> its depth on the stack.
    open_depths: dict[int, int] = {}

    def visit(item: Any, parts: list[bytes]) -> None:
        tag = _CONTAINER_TAGS.get(type(item))
        if tag is None:
            parts.append(_encode_scalar(item, nested=bool(stack)))
        elif id(item) in open_depths:
            # A self-containing value: mark the cycle rather than looping forever,
            # naming which enclosing container it points back to by its depth.
            parts.append(_frame(b"R", str(open_depths[id(item)]).encode("ascii")))
        else:
            open_depths[id(item)] = len(stack)
            items = chain.from_iterable(item.items()) if tag == b"D" else iter(item)
            stack.append((tag, items, [], id(item)))

    visit(value, root)
    while stack:
        tag, items, parts, item_id = stack[-1]
        nxt = next(items, _END)
        if nxt is _END:
            stack.pop()
            del open_depths[item_id]
            (stack[-1][2] if stack else root).append(_frame(tag, b"".join(parts)))
        else:
            visit(nxt, parts)
    return root[0]


def _encode_columns(columns: list[str]) -> list[tuple[str, bytes]]:
    """Pair each column with its encoded name, once per batch rather than per row."""
    return [(column, _encode_cell(column)) for column in columns]


def _feed_record(
    digest: hashlib._Hash, columns: list[tuple[str, bytes]], record: dict[str, Any]
) -> None:
    """Fold one record into a digest, reading columns in declared order.

    ``columns`` comes from :func:`_encode_columns`.
    """
    cells = b"".join(
        name + (_encode_cell(record[column]) if column in record else _MISSING)
        for column, name in columns
    )
    digest.update(_frame(b"W", cells))


def records_content_hash(batch: RecordBatch, mapping: RecordMapping) -> str:
    """Digest a source's records, for the ``update()`` no-op short circuit.

    Costs one pass over the records. ``update()`` needs the hash *before* it
    decides whether to write anything, which is earlier than the ingest path
    happens to compute the same value, so this walks the stream itself rather
    than duplicating the algorithm.
    """
    digest = _new_record_digest(mapping, batch.columns)
    columns = _encode_columns(batch.columns)
    for record in batch:
        _feed_record(digest, columns, record)
    return digest.hexdigest()


def render_record(record: dict[str, Any]) -> str:
    """Render a record as a sentence.

    ``text`` is the only field chunk embedding and full-text search read, and
    embedders are trained on language. Key-value soup separated by punctuation
    embeds poorly and loses to real prose in vector search, so a record that is
    never retrieved would be a record that may as well not be a chunk.
    """
    parts = [
        f"{key.replace('_', ' ')} {value}"
        for key, value in record.items()
        if value not in (None, "")
    ]
    return ", ".join(parts) + "." if parts else ""


def _ambiguous_names(batch: RecordBatch, mapping: RecordMapping) -> set[str]:
    """The node id of every name the batch gives two different keys.

    A name is the entity's identity, so two rows sharing one would become one
    entity — two John Smiths collapsing into a single Person. Those rows keep
    their key as identity instead, which also means a prose mention of "John
    Smith" joins neither, correctly: it is ambiguous. Reported, so a table with
    many such names is noticed rather than silently half-joined.

    Collisions are found on the id the name would derive, not on the name: the
    derivation folds case and turns spaces into underscores, so ``John Smith``
    and ``John_Smith`` are two spellings of one id. Compared as lowercased
    names they looked distinct, and the two rows wrote to one node in turn,
    the second silently replacing the first.

    Counted per label over rows *and* references, by distinct key. A reference
    names its target too (``manager_id`` plus ``manager_name``), and two managers
    both called John used to derive one id from the name: the edge remap then
    held one entry for the two of them, and Alice, whose row said ``E1``, was
    linked to ``E2``. A row and a reference sharing a name under two keys is the
    same collision. The same key under one name twice is one entity named twice,
    not an ambiguity.
    """
    keys: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    # (label, key column, name column) for nodes that name what they write; the
    # filter is what lets mypy see the name column is a str below.
    named = [(node.label, node.key, node.name) for node in mapping.nodes if node.name]
    if not named:
        return set()
    for record in batch:
        if not cell_text(record, mapping.anchor.key):
            continue  # skipped by _walk_records: it writes nothing to collide with
        for label, key_column, name_column in named:
            display = cell_text(record, name_column)
            key = record.get(key_column)
            key = "" if key is None else str(key).strip()
            if display and key:
                node_id = compute_entity_id(display, label)
                keys.setdefault(node_id, set()).add(key)
                names.setdefault(node_id, display)
    ambiguous = {node_id for node_id, seen in keys.items() if len(seen) > 1}
    if ambiguous:
        sample = ", ".join(repr(names[node_id]) for node_id in sorted(ambiguous)[:5])
        logger.warning(
            "%d name(s) appear on more than one row (e.g. %s). Entity identity is the "
            "name, so those rows are keyed on their declared key instead and a document "
            "mention of that name will not join any of them — it is ambiguous.",
            len(ambiguous),
            sample,
        )
    return ambiguous


def _unique_references(references: list[ReferenceNode]) -> list[ReferenceNode]:
    """First occurrence of each referenced id, in order.

    Order matters: a reference names a node only ON CREATE, so the first entry is
    the one whose name lands on a node that does not exist yet.
    """
    seen: set[str] = set()
    unique: list[ReferenceNode] = []
    for reference in references:
        if reference.id in seen:
            continue
        seen.add(reference.id)
        unique.append(reference)
    return unique


def _reference_key(reference: ReferenceNode) -> tuple[str, str]:
    return reference.label, str(reference.properties.get("entity_key", ""))


def _fact_name(node_id: str, label: str, name: str | None, key: str) -> str:
    """What an entity is called in an edge's ``fact``: its name, or its key
    when it has none. An entity keyed rather than named shares its name with
    another, so the key is added to tell the two apart. A name that is the
    key, as a placeholder's is, already says it."""
    if not name:
        return key or node_id
    if key and name != key and compute_entity_id(name, label) != node_id:
        return f"{name} ({key})"
    return name


def _clashing(texts: dict[str, str]) -> list[str]:
    """The node ids whose text another node id also reads as."""
    readers: dict[str, list[str]] = {}
    for node_id, text in texts.items():
        readers.setdefault(text, []).append(node_id)
    return [node_id for ids in readers.values() if len(ids) > 1 for node_id in ids]


def _set_edge_facts(edges: list[GraphRelationship], names: dict[str, tuple[str, str, str]]) -> None:
    """Write each table edge's ``fact`` from the entities it ends up joining.

    Run once every endpoint is final, so a link resolved onto a row of this
    batch or a node already in the graph is named by that entity, not by the
    key the row carried. ``names`` is ``node_id -> (fact name, label, key)``.

    Two endpoints in the batch must not read the same, or their edges would
    share one text and one vector. A name given to entities of two labels — an
    Organization and a Location both called Paris — is qualified by label; a
    literal name that reads as another entity's key-qualified one — a person
    called ``John Smith (E-1)`` beside the ambiguous John Smith keyed E-1 — is
    qualified by its own key. Qualifying can still land one endpoint on
    another's text, so the final texts are checked: each clash is qualified by
    key, then by node id, and node ids stand in for the endpoints of any clash
    that outlasts that, so an endpoint that never clashed keeps its name.
    """
    relates = [edge for edge in edges if edge.type == "RELATES"]
    ends = {
        node_id: names.get(node_id, (node_id, "", ""))
        for edge in relates
        for node_id in (edge.start_node_id, edge.end_node_id)
    }
    labels: dict[str, set[str]] = {}
    holders: dict[tuple[str, str], int] = {}
    for name, label, _ in ends.values():
        labels.setdefault(name, set()).add(label)
        holders[(name, label)] = holders.get((name, label), 0) + 1
    texts: dict[str, str] = {}
    for node_id, (name, label, key) in ends.items():
        text = name
        if holders[(name, label)] > 1 and key and compute_entity_id(name, label) == node_id:
            text = f"{text} ({key})"
        texts[node_id] = f"{text} ({label})" if len(labels[name]) > 1 else text
    used: dict[str, int] = {}
    rounds = 0
    while clashes := _clashing(texts):
        # Node ids are unique, so a clash that outlasts qualifying swaps only
        # its own texts for ids; one that lands on a kept text swaps that too.
        for node_id in clashes:
            if rounds >= 3:
                texts[node_id] = node_id
                continue
            key = ends[node_id][2]
            tag = key if key and not used.get(node_id) else node_id
            used[node_id] = used.get(node_id, 0) + 1
            texts[node_id] = f"{texts[node_id]} ({tag})"
        rounds += 1
    for edge in relates:
        edge.properties["fact"] = (
            f"({texts[edge.start_node_id]}, {edge.properties['rel_type']}, "
            f"{texts[edge.end_node_id]})"
        )


def _walk_records(
    batch: RecordBatch,
    mapping: RecordMapping,
    document_uid: str,
    skipped: list[int] | None = None,
) -> Iterator[tuple[int, dict[str, Any], str, str]]:
    """Yield ``(index, record, record_key, chunk_uid)`` for every usable row.

    The write path walks the records twice, once for chunks and once for the
    mapping, and both need the *same* chunk id per row. Deriving that in two
    places is how they would drift, so it is derived here and shared. Rows
    without a key are skipped by both passes for the same reason: with no key a
    row has no stable identity, so it could never be updated or deleted later.

    ``skipped`` collects the 1-based source line of every row dropped that way,
    for a caller that wants to report it. A drop used to be invisible: a four-row
    file with one blank key cell reported ``records: 3`` and no warning, so the
    numbers agreed with each other and with nothing else.
    """
    anchor = mapping.anchor
    occurrences: dict[str, int] = {}
    for index, record in enumerate(batch):
        record_key = cell_text(record, anchor.key)
        if not record_key:
            if skipped is not None:
                skipped.append(index + 1)
            continue
        occurrence = occurrences.get(record_key, 0)
        occurrences[record_key] = occurrence + 1
        yield index, record, record_key, record_chunk_uid(document_uid, record_key, occurrence)


def record_cells(record: dict[str, Any]) -> dict[str, Any]:
    """The record's cells verbatim, to sit on the chunk beside the rendered text.

    The typed projection lives on the entity, where queries and aggregation read
    it. This is the faithful record of what the source said, so the original row
    is recoverable from the graph without parsing the rendered sentence.

    Names are allocated over every header, filled or not, so two headers that
    sanitise alike — ``HQ Country`` and ``HQ-Country`` — get the same two names
    on every row of the export, and neither cell overwrites the other.
    """
    cells: dict[str, Any] = {}
    taken: set[str] = set()
    for key, value in record.items():
        name = unclaimed_property_name(safe_property_name(key, _CHUNK_RESERVED), taken)
        taken.add(name)
        if value in (None, ""):
            continue
        cells[name] = value
    return cells


class StructuredIngestionResult:
    """Counts from one structured ingest.

    ``chunks_deleted`` / ``entities_deleted`` are non-zero when the source was
    already in the graph and the write was a re-sync: rows that disappeared from
    the source take their chunks with them, and entities nothing else mentions
    any more go too. A caller watching those numbers is watching for exactly the
    thing that used to be silent.
    """

    __slots__ = (
        "records",
        "chunks",
        "entities",
        "references",
        "edges",
        "document_id",
        "content_hash",
        "chunks_deleted",
        "entities_deleted",
        "replaced_existing",
        "no_op",
        "rows_skipped",
        "rows_in_source",
        "entities_moved",
        "identity_moved",
        "references_ambiguous",
        "incomplete_writes",
    )

    def __init__(self, document_id: str) -> None:
        self.document_id = document_id
        self.records = 0
        self.chunks = 0
        self.entities = 0
        self.references = 0
        self.content_hash = ""
        self.edges = 0
        self.chunks_deleted = 0
        self.entities_deleted = 0
        self.replaced_existing = False
        self.no_op = False
        self.rows_skipped = 0
        self.rows_in_source = 0
        # Nodes the write moved to the id their name now gives them: a renamed
        # row, or a placeholder a row filled in. The map is old id -> new id,
        # for the caller whose bookkeeping still holds the old ones.
        self.entities_moved = 0
        self.identity_moved: dict[str, str] = {}
        # Foreign keys more than one existing node answers to. Each was left on
        # a placeholder carrying the key rather than attached to whichever node
        # the graph listed last; the (label, key) pairs are what to look at.
        self.references_ambiguous: list[tuple[str, str]] = []
        # Writes the store reported short instead of raising on. Any entry
        # means the graph is not this export, so the Document's content hash
        # is withheld and the next ingest of the file re-runs in full.
        self.incomplete_writes: list[str] = []

    def as_dict(self) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "document_id": self.document_id,
            "records": self.records,
            "chunks": self.chunks,
            "entities": self.entities,
            "references": self.references,
            "edges": self.edges,
        }
        # Only when there is something to say. A caller reading a clean load
        # should not have to check a zero, and a caller reading a lossy one
        # should not have to know to look.
        if self.rows_skipped:
            summary["rows_skipped"] = self.rows_skipped
            summary["rows_in_source"] = self.rows_in_source
        if self.entities_moved:
            summary["entities_moved"] = self.entities_moved
            summary["identity_moved"] = dict(self.identity_moved)
        if self.references_ambiguous:
            summary["references_ambiguous"] = [
                f"{label}:{key}" for label, key in self.references_ambiguous
            ]
        if self.incomplete_writes:
            summary["incomplete_writes"] = list(self.incomplete_writes)
        if self.replaced_existing:
            summary["replaced_existing"] = True
            summary["chunks_deleted"] = self.chunks_deleted
            summary["entities_deleted"] = self.entities_deleted
            summary["no_op"] = self.no_op
        return summary

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"StructuredIngestionResult({self.as_dict()})"


class RelationshipIngestionResult:
    """Structured outcome for an edge-only table."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.rows = 0
        self.relationships = 0
        self.relationships_written = 0
        self.relationships_deleted = 0
        self.duplicate_rows = 0
        self.rows_skipped = 0
        self.missing_start = 0
        self.missing_end = 0
        self.ambiguous_start = 0
        self.ambiguous_end = 0
        self.endpoint_errors: list[dict[str, Any]] = []
        self.incomplete_writes: list[str] = []
        self._failed_rows: set[int] = set()

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "rows": self.rows,
            "relationships": self.relationships,
            "relationships_written": self.relationships_written,
            "relationships_deleted": self.relationships_deleted,
            "duplicate_rows": self.duplicate_rows,
            "rows_skipped": self.rows_skipped,
            "missing_start": self.missing_start,
            "missing_end": self.missing_end,
            "ambiguous_start": self.ambiguous_start,
            "ambiguous_end": self.ambiguous_end,
            "endpoint_errors": list(self.endpoint_errors),
            "incomplete_writes": list(self.incomplete_writes),
        }


class RelationshipResolutionError(MappingError):
    """Endpoint resolution failed before any relationship was written."""

    def __init__(self, result: RelationshipIngestionResult) -> None:
        self.result = result
        super().__init__(
            f"{result.source}: relationship endpoints did not resolve uniquely "
            f"(missing start={result.missing_start}, missing end={result.missing_end}, "
            f"ambiguous start={result.ambiguous_start}, "
            f"ambiguous end={result.ambiguous_end}); no relationships were written"
        )


@dataclass(frozen=True)
class _PreparedRelationship:
    row: int
    start_key: str
    end_key: str
    relationship_type: str
    properties: dict[str, Any]
    # A cell that could not be read (a bad type or value). Raised only if the
    # row would be written: a row a skip policy drops cannot fail the file.
    error: str | None = None

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.start_key, self.end_key, self.relationship_type


class RelationshipIngestionPipeline:
    """Resolve and write relationship-only records without creating nodes."""

    def __init__(self, loader: RecordLoaderStrategy, graph_store: Any) -> None:
        self.loader = loader
        self.graph_store = graph_store

    async def run(
        self,
        source: str,
        mapping: RelationshipMapping,
        ctx: Context | None = None,
        *,
        strict: bool = False,
        stale_properties: list[str] | None = None,
    ) -> RelationshipIngestionResult:
        ctx = ctx or Context()
        batch = await self.loader.load_records(source, ctx)
        problems = mapping.validate_against(batch.columns, strict=strict)
        if problems:
            raise MappingError(f"mapping does not fit {source}:\n  " + "\n  ".join(problems))

        result = RelationshipIngestionResult(source)
        seen: dict[tuple[str, str, str], tuple[tuple[str, str], ...]] = {}
        # Rows of one identity with different properties, by the identity's
        # first row. Refused only once resolution shows they would be written:
        # rows a skip policy drops cannot make the result order-dependent, and
        # the error policy reports them as RelationshipResolutionError with its
        # diagnostics.
        conflicts: dict[tuple[str, str, str], int] = {}
        first_rows: dict[tuple[str, str, str], int] = {}
        # Every distinct key, so each is looked up once per ingest rather than
        # once per row batch in each of the two passes below.
        start_keys: dict[str, None] = {}
        end_keys: dict[str, None] = {}
        errored: list[_PreparedRelationship] = []
        for prepared in self._prepared(batch, mapping):
            result.rows += 1
            if prepared.error is not None:
                errored.append(prepared)
            fingerprint = tuple(
                (name, repr(value)) for name, value in sorted(prepared.properties.items())
            )
            prior = seen.get(prepared.identity)
            if prior is not None:
                if prior != fingerprint:
                    conflicts.setdefault(prepared.identity, first_rows[prepared.identity])
                result.duplicate_rows += 1
                continue
            seen[prepared.identity] = fingerprint
            first_rows[prepared.identity] = prepared.row
            if prepared.start_key:
                start_keys[prepared.start_key] = None
            if prepared.end_key:
                end_keys[prepared.end_key] = None
        # A fresh generation marks this attempt, not just the file's bytes.
        # Unchanged rows can resolve differently (e.g. newly ambiguous keys).
        # It is a number from the server clock, not a random token: cleanup
        # removes only rows an older run left, so two runs of this file at
        # once cannot delete each other's edges.
        marker = f"relationship_mapping_{mapping.signature}"
        snapshot_token = await self.graph_store.next_relationship_snapshot(
            marker, mapping.signature
        )

        batch_size = int(getattr(self.graph_store, "_BATCH_SIZE", 500))
        # The write pass reuses these answers, so it writes exactly the rows
        # this check approved.
        starts, ends = await self._resolve_keys(mapping, start_keys, end_keys, batch_size)
        for prepared_batch in self._prepared_batches(batch, mapping, batch_size, unique=True):
            self._resolve_batch(mapping, prepared_batch, result, starts, ends, collect_issues=True)
        result.rows_skipped = len(result._failed_rows)

        has_fatal_missing = mapping.missing_endpoint == "error" and (
            result.missing_start or result.missing_end
        )
        has_fatal_ambiguous = mapping.ambiguous_endpoint == "error" and (
            result.ambiguous_start or result.ambiguous_end
        )
        if has_fatal_missing or has_fatal_ambiguous:
            raise RelationshipResolutionError(result)
        # A bad cell fails the file only on a row that would be written; the
        # resolution pass read each identity's first row.
        for prepared in errored:
            if first_rows.get(prepared.identity, prepared.row) not in result._failed_rows:
                raise MappingError(prepared.error)
        # The resolution pass reads each identity's first row, and every row of
        # an identity resolves alike, so that row says whether any is written.
        for identity, first_row in conflicts.items():
            if first_row not in result._failed_rows:
                raise MappingError(
                    f"{source}: rows resolving to {identity!r} declare "
                    f"different relationship properties; refusing an order-dependent update"
                )

        seen.clear()
        for prepared_batch in self._prepared_batches(batch, mapping, batch_size):
            unique_batch: list[_PreparedRelationship] = []
            for prepared in prepared_batch:
                if prepared.identity in seen:
                    continue
                seen[prepared.identity] = ()
                unique_batch.append(prepared)
            relationships = self._resolve_batch(
                mapping,
                unique_batch,
                result,
                starts,
                ends,
                collect_issues=False,
                snapshot_token=snapshot_token,
            )
            result.relationships += len(relationships)
            written = await self.graph_store.upsert_relationships(
                relationships, snapshot_property=marker
            )
            result.relationships_written += written
            if _reported_short(written, len(relationships)):
                result.incomplete_writes.append(
                    f"relationships {written}/{len(relationships)} in row batch "
                    f"{unique_batch[0].row}-{unique_batch[-1].row}"
                )

        if not result.incomplete_writes:
            result.relationships_deleted = await self.graph_store.finalize_relationship_snapshot(
                mapping.signature,
                marker,
                snapshot_token,
                stale_properties
                or [mapping.signed_name(prop) for prop in mapping.typed_properties],
            )
        ctx.log(
            f"Relationship ingest of {source}: {result.rows} rows, "
            f"{result.relationships_written} relationships written, "
            f"{result.rows_skipped} endpoint failures"
        )
        return result

    @staticmethod
    def _prepared(
        batch: RecordBatch, mapping: RelationshipMapping
    ) -> Iterator[_PreparedRelationship]:
        columns = mapping.typed_properties
        for index, record in enumerate(batch, start=1):
            start = cell_text(record, mapping.start.column)
            end = cell_text(record, mapping.end.column)
            relationship_type = ""
            try:
                relationship_type = mapping.type_for(record)
                properties = {
                    mapping.signed_name(prop): column.cast(record.get(column.name))
                    for prop, column in columns.items()
                }
            except MappingError as exc:
                yield _PreparedRelationship(
                    index,
                    start,
                    end,
                    relationship_type,
                    {},
                    error=f"{mapping.source}: row {index}: {exc}",
                )
                continue
            yield _PreparedRelationship(index, start, end, relationship_type, properties)

    @classmethod
    def _prepared_batches(
        cls,
        batch: RecordBatch,
        mapping: RelationshipMapping,
        batch_size: int,
        *,
        unique: bool = False,
    ) -> Iterator[list[_PreparedRelationship]]:
        pending: list[_PreparedRelationship] = []
        identities: set[tuple[str, str, str]] = set()
        for prepared in cls._prepared(batch, mapping):
            if unique and prepared.identity in identities:
                continue
            if unique:
                identities.add(prepared.identity)
            pending.append(prepared)
            if len(pending) == batch_size:
                yield pending
                pending = []
        if pending:
            yield pending

    async def _resolve_keys(
        self,
        mapping: RelationshipMapping,
        start_keys: dict[str, None],
        end_keys: dict[str, None],
        batch_size: int,
    ) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        """``key -> node ids`` for each endpoint, one lookup per ``batch_size`` keys."""

        async def lookup(entity: str, key: str, keys: list[str]) -> dict[str, list[str]]:
            resolved: dict[str, list[str]] = {}
            for start in range(0, len(keys), batch_size):
                resolved.update(
                    await self.graph_store.resolve_by_property(
                        entity, key, keys[start : start + batch_size]
                    )
                )
            return resolved

        if mapping.start.entity == mapping.end.entity and mapping.start.key == mapping.end.key:
            combined = await lookup(
                mapping.start.entity, mapping.start.key, list({**start_keys, **end_keys})
            )
            return combined, combined
        starts = await lookup(mapping.start.entity, mapping.start.key, list(start_keys))
        ends = await lookup(mapping.end.entity, mapping.end.key, list(end_keys))
        return starts, ends

    def _resolve_batch(
        self,
        mapping: RelationshipMapping,
        prepared_batch: list[_PreparedRelationship],
        result: RelationshipIngestionResult,
        starts: dict[str, list[str]],
        ends: dict[str, list[str]],
        *,
        collect_issues: bool,
        snapshot_token: int | None = None,
    ) -> list[GraphRelationship]:
        relationships: list[GraphRelationship] = []
        for item in prepared_batch:
            start_candidates = starts.get(item.start_key, []) if item.start_key else []
            end_candidates = ends.get(item.end_key, []) if item.end_key else []
            invalid = False
            invalid |= self._record_endpoint_issue(
                mapping,
                result,
                item,
                "start",
                item.start_key,
                start_candidates,
                collect_issues,
            )
            invalid |= self._record_endpoint_issue(
                mapping,
                result,
                item,
                "end",
                item.end_key,
                end_candidates,
                collect_issues,
            )
            if invalid or collect_issues:
                continue
            start_id, end_id = start_candidates[0], end_candidates[0]
            start_entity, end_entity = mapping.start.entity, mapping.end.entity
            if mapping.direction == "INCOMING":
                start_id, end_id = end_id, start_id
                start_entity, end_entity = end_entity, start_entity
            properties = {
                "rel_type": item.relationship_type,
                "fact": f"({start_entity}, {item.relationship_type}, {end_entity})",
                "structured_sources": [mapping.signature],
                f"relationship_mapping_{mapping.signature}": snapshot_token,
                **item.properties,
            }
            relationships.append(
                GraphRelationship(
                    start_node_id=start_id,
                    end_node_id=end_id,
                    type="RELATES",
                    properties=properties,
                )
            )
        return relationships

    @staticmethod
    def _record_endpoint_issue(
        mapping: RelationshipMapping,
        result: RelationshipIngestionResult,
        item: _PreparedRelationship,
        endpoint_name: str,
        key_value: str,
        candidates: list[str],
        collect: bool,
    ) -> bool:
        if len(candidates) == 1:
            return False
        if not collect:
            return True
        status = "missing" if not candidates else "ambiguous"
        counter = f"{status}_{endpoint_name}"
        setattr(result, counter, int(getattr(result, counter)) + 1)
        result._failed_rows.add(item.row)
        if len(result.endpoint_errors) < 100:
            endpoint = mapping.start if endpoint_name == "start" else mapping.end
            result.endpoint_errors.append(
                {
                    "row": item.row,
                    "endpoint": endpoint_name,
                    "status": status,
                    "entity": endpoint.entity,
                    "key_property": endpoint.key,
                    "key_value": key_value,
                    "candidate_count": len(candidates),
                    "candidate_ids": list(candidates[:20]),
                }
            )
        return True


def _warn_about_a_column_typed_narrower_than_declared(
    batch: RecordBatch, mapping: RecordMapping, source: str
) -> None:
    """Say something when a column declared STRING holds only numbers or dates.

    ``properties={"age": "age"}`` is the documented shorthand, and it means
    STRING — so the column that motivated this whole feature ("run a CSV through
    the prose path and ``age`` becomes the string 34, so nothing can be
    averaged") lands as a string anyway, from a declaration that looks right.
    The load succeeds, finalize reports nothing, and the truth arrives much later
    as a Cypher type error on an aggregate.

    Declared types are deliberately not inferred: a column that holds integers
    for five hundred rows and "N/A" on the next one would be silently retyped and
    then fail the load it was meant to describe. But the file is open right here,
    so the mismatch is measurable, and saying so costs one sampled pass.
    """
    declared_strings: dict[str, str] = {}
    for node in mapping.nodes:
        for prop, column in node.typed_properties.items():
            if column.type == "STRING":
                declared_strings[column.name] = prop
    for edge in mapping.edges:
        for prop, column in edge.typed_properties.items():
            if column.type == "STRING":
                declared_strings[column.name] = prop
    if not declared_strings:
        return

    try:
        # The WHOLE file, not a sample -- the same reason natural_mapping does.
        # Sampled, this recommends INTEGER for a column that is clean for 500 rows
        # and holds "N/A" on row 501, and following that advice makes the next
        # load raise. Advice that breaks the thing it advises about is worse than
        # silence. The file is already walked twice here, so this costs nothing.
        profiles = profile_columns(batch, sample_rows=batch.record_count or _WHOLE_FILE)
    except Exception:  # a warning is never worth failing an ingest over
        logger.debug("Column profiling for the type-narrowing check failed", exc_info=True)
        return

    narrower = [
        (profile.name, declared_strings[profile.name], profile.inferred_type)
        for profile in profiles
        if profile.name in declared_strings and profile.inferred_type != "STRING"
    ]
    if not narrower:
        return
    detail = "; ".join(
        f"{column!r} (declared as {prop!r}) reads as {measured}"
        for column, prop, measured in narrower
    )
    logger.warning(
        "%s: %d column(s) declared STRING hold only one narrower type: %s. A STRING "
        "column cannot be averaged, compared numerically or filtered by date, and "
        "text-to-Cypher will not try. Declare the type to get that: "
        "properties={%r: Column(%r, %r)}. Leave it as it is if the column really is "
        "text that happens to look numeric, such as a zero-padded code.",
        source,
        len(narrower),
        detail,
        narrower[0][1],
        narrower[0][0],
        narrower[0][2],
    )


class StructuredIngestionPipeline(LexicalGraphWriter):
    """Writes a structured source into the graph, deterministically.

    Executes a fixed sequence, none of which consults a model:

    1. **Load** — parse the source into a re-openable record stream
    2. **Validate** — check the mapping against the source's real header
    3. **Lexical graph** — a Document, and one Chunk per record
    4. **Map** — declared columns become typed entity nodes and RELATES edges
    5. **Write** — entities, then references (keyed always, named ON CREATE),
       then edges

    The same input always produces the same graph, because identity comes from a
    declared key and every property type is declared rather than inferred.

    Args:
        loader: How to read the source into records.
        graph_store: Storage layer.
    """

    def __init__(self, loader: RecordLoaderStrategy, graph_store: Any) -> None:
        self.loader = loader
        self.graph_store = graph_store

    async def run(
        self,
        source: str,
        mapping: RecordMapping,
        ctx: Context | None = None,
        *,
        document_id: str | None = None,
        strict: bool = False,
        link_sequential: bool = False,
    ) -> StructuredIngestionResult:
        """Ingest one structured source.

        Args:
            source: Path or identifier for the source.
            mapping: The declaration.
            ctx: Execution context.
            document_id: Overrides the Document node id.
            strict: Fail when the source has a column the mapping never reads.
                Off by default because ignoring a column is a legitimate choice.
            link_sequential: Whether to chain NEXT_CHUNK between records. False,
                and that is not cosmetic: records have no reading order, and
                text-to-Cypher is told NEXT_CHUNK means "the next sequential
                Chunk", so chaining unrelated rows asserts a sequence that does
                not exist.

        Raises:
            MappingError: If the mapping does not fit the source. Nothing is
                written in that case.
        """
        ctx = ctx or Context()
        batch = await self.loader.load_records(source, ctx)
        doc_info = batch.document_info
        # The Document remembers how it was written, and update() refuses to
        # re-read a table as prose on the strength of it. Stamped here so a
        # custom loader that says nothing about it still produces a Document
        # that can be re-synced. It also remembers *which* table, by the
        # signature the table's columns are stored under, so a Document loaded
        # under a caller's own id is still found by the table's cleanup and by
        # drop_table(): matching the id to the table's filename found neither.
        stamped: dict[str, Any] = {**dict(doc_info.metadata), "kind": "structured"}
        if mapping.anchor.signature:
            stamped["table"] = mapping.anchor.signature
        doc_info = DocumentInfo(
            uid=document_id or doc_info.uid, path=doc_info.path, metadata=stamped
        )

        problems = mapping.validate_against(batch.columns, strict=strict)
        if problems:
            raise MappingError(f"mapping does not fit {source}:\n  " + "\n  ".join(problems))

        _warn_about_a_column_typed_narrower_than_declared(batch, mapping, source)

        result = StructuredIngestionResult(doc_info.uid)

        # Steps 3 to 5, all in memory. Both passes complete before anything is
        # written, because a declared type that does not hold raises from the
        # second one: `column 'age' declares INTEGER but holds 'N/A'` in row
        # 30,000 of an export. Writing as we went left the Document, a chunk for
        # every row and the content hash committed with no entities at all — and
        # because the document record then existed, the retry after fixing the
        # cell routed through update() and compared hashes instead of writing,
        # so the graph stayed broken with nothing raised. The docs promise a
        # failure "leaves the graph untouched"; this is what makes that true.
        chunks = self._record_chunks(batch, mapping, doc_info, result)
        if not chunks.chunks:
            # Still a state of the table — the one with no rows. The Document is
            # written so a re-sync to it completes its cutover and takes the
            # previous rows out, instead of failing on a pending Document that
            # was never written; with nothing else to write, its hash follows.
            ctx.log(f"{source} produced no records; Document written, nothing else")
            await self._build_lexical_graph(doc_info, chunks, ctx, link_sequential=False)
            await self._mark_content_hash(doc_info.uid, result.content_hash)
            return result
        key_ids = await self._key_ids_in_graph(batch, mapping)
        joining = await self._references_joining_documents(batch, mapping)
        resolved = await self._resolve_references(batch, mapping, result, source)
        nodes, references, edges, keyed, found, names = self._map_records(
            batch, mapping, doc_info, result, key_ids, joining, resolved
        )
        await self._name_resolved(resolved, names)

        # The other direction: a placeholder this source's rows now name, or a row
        # whose name changed since the last export. Both carry the key; both are
        # moved to the id the name gives them before anything is written.
        for (label, signed_key), rows in keyed.items():
            result.identity_moved.update(
                await self.graph_store.reconcile_keyed_identity(label, signed_key, rows)
            )
        result.entities_moved = len(result.identity_moved)
        references = self._follow_moves(references, found, resolved, result)
        # A self loop means both ends landed on one entity, which is a fact about
        # the data, not an edge worth writing. Dropped only now that every end is
        # final: two ends sharing a node the reconciliation then splits apart were
        # dropped before it, and the link was lost.
        kept = [edge for edge in edges if edge.start_node_id != edge.end_node_id]
        result.edges -= len(edges) - len(kept)
        edges = kept
        _set_edge_facts(edges, names)

        # The content hash is what a later ingest of this file short-circuits
        # on, so it is the last thing written, and only when every write before
        # it was reported complete. Written with the Document up front, it
        # certified the table before a row or an edge existed: a Person write
        # that raised, or a RELATES batch the store logged and skipped, left a
        # Document whose hash said "all here", and the retry of the identical
        # file was a no-op against the missing data. The node writes raise on
        # failure; the edge writes return a count instead, which is checked.
        lexical_shortfall = await self._build_lexical_graph(
            doc_info, chunks, ctx, link_sequential=link_sequential
        )
        if lexical_shortfall:
            result.incomplete_writes.append(lexical_shortfall)
        # Rows and references go in one query with their MENTIONED_IN edges, as
        # the prose path writes its entities (_write_entities): another
        # client's orphan cleanup deletes an entity it finds without one.
        mentions = [edge for edge in edges if edge.type == "MENTIONED_IN"]
        left = await self._write_entities(nodes, mentions)
        await self._retract_blank_cells(nodes)
        # One entry per row arrives here, but a foreign key repeats: 25k rows
        # pointing at 50 organizations produced 25k MERGEs for 50 nodes. They are
        # idempotent, so every repeat after the first is pure waste.
        unique = _unique_references(references)
        together = getattr(self.graph_store, "upsert_reference_nodes_with_mentions", None)
        if together is None or not left:
            await self.graph_store.upsert_reference_nodes(unique)
        else:
            left = await together(unique, left)
        edges_written = await self.graph_store.upsert_relationships(
            [*left, *(edge for edge in edges if edge.type != "MENTIONED_IN")]
        )
        if isinstance(edges_written, int) and not isinstance(edges_written, bool):
            edges_written += len(mentions) - len(left)
        if _reported_short(edges_written, len(edges)):
            result.incomplete_writes.append(f"edges {edges_written}/{len(edges)}")

        if result.incomplete_writes:
            logger.warning(
                "%s: some writes were reported incomplete (%s); content_hash not recorded, "
                "so the next ingest of this file re-runs in full",
                doc_info.uid,
                "; ".join(result.incomplete_writes),
            )
        else:
            await self._mark_content_hash(doc_info.uid, result.content_hash)

        ctx.log(
            f"Structured ingest of {doc_info.uid}: {result.records} records, "
            f"{result.entities} entities, {result.references} references, "
            f"{result.edges} edges"
            + (
                f"; incomplete: {'; '.join(result.incomplete_writes)}"
                if result.incomplete_writes
                else ""
            )
        )
        return result

    @staticmethod
    def _follow_moves(
        references: list[ReferenceNode],
        found: list[tuple[GraphRelationship, bool, tuple[str, str]]],
        resolved: dict[tuple[str, str], str],
        result: StructuredIngestionResult,
    ) -> list[ReferenceNode]:
        """Point references found in the graph at where the reconciliation left them.

        A foreign key can resolve to a node this table's own row then moves: a
        node another table keys ``e1`` that this table's re-sync moves to the id
        its key ``AB-1`` now derives. Left on the old id, the reference raised
        a placeholder there and the link missed the person. Only the ends that
        reached the found node follow it, not a row this batch writes at the
        id it freed.
        """
        moved = {
            key: result.identity_moved[node_id]
            for key, node_id in resolved.items()
            if node_id in result.identity_moved
        }
        if not moved:
            return references
        references = [
            reference._replace(id=moved.get(_reference_key(reference), reference.id))
            for reference in references
        ]
        for edge, start, key in found:
            if key in moved and start:
                edge.start_node_id = moved[key]
            elif key in moved:
                edge.end_node_id = moved[key]
        return references

    async def _name_resolved(
        self,
        resolved: dict[tuple[str, str], str],
        names: dict[str, tuple[str, str, str]],
    ) -> None:
        """Name each node a foreign key resolved to as the graph calls it.

        An edge's ``fact`` names the node it lands on; what the row called it
        stays the fallback for a node with no name.
        """
        by_label: dict[str, dict[str, str]] = {}
        for (label, key), node_id in resolved.items():
            by_label.setdefault(label, {})[node_id] = key
        for label, targets in by_label.items():
            found = await self.graph_store.entity_names(label, list(targets))
            for target, reference_key in targets.items():
                name, key = found.get(target, (None, None))
                if name:
                    key = key or reference_key
                    names[target] = (_fact_name(target, label, name, key), label, key)

    async def _resolve_references(
        self,
        batch: RecordBatch,
        mapping: RecordMapping,
        result: StructuredIngestionResult,
        source: str,
    ) -> dict[tuple[str, str], str]:
        """``(label, key) -> id`` of the existing node each foreign key reaches.

        A foreign key arriving AFTER its target's source must attach to the real
        node, not raise a placeholder beside it: the reference and its edges
        take that node's id, and the reference still lands there, so its claim
        does too -- the signed key column is how the graph knows this table
        points at that node, and what a re-sync or a drop reads to decide whose
        row the node still is. Looked up before mapping, so no row of this batch
        is kept off an id only the reference's name would have derived.

        A reference to a row this batch writes is left out. The graph still
        holds that row under last export's id, and the lookup would point the
        reference -- and its edges -- back at it, just before the reconciliation
        moves the row to its new id: measured as Bob reporting to a recreated
        placeholder of Alice's old name beside the renamed Alice. _map_records
        sends such a reference to the row's id.
        """
        rows: set[tuple[str, str]] = set()
        wanted: dict[str, dict[str, None]] = {}
        for record in batch:
            if not cell_text(record, mapping.anchor.key):
                continue  # skipped by _walk_records: nothing of it is mapped
            for node in mapping.nodes:
                key = cell_text(record, node.key)
                if not key:
                    continue
                if node.reference:
                    wanted.setdefault(node.label, {})[key] = None
                else:
                    rows.add((node.label, key))
        resolved: dict[tuple[str, str], str] = {}
        for label, keys in wanted.items():
            found = await self.graph_store.resolve_by_entity_key(
                label, [key for key in keys if (label, key) not in rows]
            )
            for key in keys:
                candidates = found.get(key, [])
                if len(candidates) > 1:
                    # Two tables numbered this label from 1, and this key means a
                    # different row in each. The edge stays on a placeholder that
                    # says only "the one keyed thus"; picking a node would pick one
                    # table's row for the other's link.
                    result.references_ambiguous.append((label, key))
                elif candidates:
                    resolved[(label, key)] = candidates[0]
        if result.references_ambiguous:
            logger.warning(
                "%s: %d foreign key(s) match more than one existing node and were left "
                "on placeholders: %s",
                source,
                len(result.references_ambiguous),
                ", ".join(f"{label}:{key}" for label, key in result.references_ambiguous),
            )
        return resolved

    async def _key_ids_in_graph(
        self, batch: RecordBatch, mapping: RecordMapping
    ) -> dict[tuple[str, str], str]:
        """``(label, key) -> id`` for each key whose id the graph already decides.

        A key's plain id can already hold another key's node: one written before
        #420, when keys derived their id through the name normalisation (key
        ``AB-1``, row or placeholder, under the ``ab-1__part`` that ``ab-1`` now
        derives), or a row whose name derives it (key ``e2`` named ``E1``, under
        the ``e1__person`` that key ``e1`` derives). Writing the key there merged
        it into that node: a link reached the wrong entity, a row overwrote its
        ``entity_key``. Such a key takes its digest id instead. Once one has, it
        keeps it: a row already holding the key at its digest id is where every
        later source keyed so must land too, even after the plain id is freed.
        A placeholder there is not reused: the row takes its plain id, and the
        reconciliation moves the placeholder onto it unless other tables' rows
        contest the key.

        A node this table's own rows sign under a key the batch also carries is
        left out when the reconciliation that follows moves it to the id that
        key now derives, freeing this one. Decided by key, before mapping, so
        only ids that fall back to the key are affected -- never a name-derived
        id, nor a reference already resolved to an existing node.

        The other way round, a key normalisation changes whose pre-#420 node
        another table's row wrote under exactly that key (``AB-1`` at
        ``ab-1__part``) joins that node where it is: a row written at the digest
        id would split the entity, and only the owning table's re-sync can move
        it. That re-sync does, and this table's row follows it there.
        """
        canonical: dict[tuple[str, str | None], set[str]] = {}
        legacy: dict[tuple[str, str | None], set[str]] = {}
        owned: dict[tuple[str, str | None], set[str]] = {}
        for record in batch:
            if not cell_text(record, mapping.anchor.key):
                continue  # skipped by _walk_records: nothing of it is mapped
            for node in mapping.nodes:
                key = cell_text(record, node.key)
                if not key:
                    continue
                signed = None if node.reference else node.signed(node.key_property)
                owned.setdefault((node.label, signed), set()).add(key)
                if compute_entity_id(key) == key:
                    canonical.setdefault((node.label, signed), set()).add(key)
                elif not node.reference:
                    legacy.setdefault((node.label, signed), set()).add(key)
        key_ids: dict[tuple[str, str], str] = {}
        for label, signed in {*canonical, *legacy}:
            keys = canonical.get((label, signed), set())
            own = owned[(label, signed)]
            plain = {key_entity_id(key, label): key for key in keys}
            exact = {key_entity_id(key, label, distinct=True): key for key in keys}
            previous = {compute_entity_id(key, label) for key in legacy.get((label, signed), ())}
            held = await self.graph_store.keys_held_at(label, [*plain, *exact, *previous], signed)
            for node_id, (held_key, signed_value, is_stub, name) in held.items():
                if node_id in exact:
                    if held_key == exact[node_id] and not is_stub:
                        key_ids[(label, exact[node_id])] = node_id
                    continue
                if node_id in plain:
                    key = plain[node_id]
                    if (
                        isinstance(held_key, str)
                        and held_key != key
                        and (
                            signed_value not in own
                            or (
                                signed_value != key
                                and left_in_place(label, signed_value, node_id, held_key, name)
                            )
                        )
                    ):
                        key_ids[(label, key)] = key_entity_id(key, label, distinct=True)
                if (
                    node_id in previous
                    and held_key in legacy[(label, signed)]
                    and signed_value is None
                    and not is_stub
                ):
                    key_ids[(label, held_key)] = node_id
        if key_ids:
            logger.info(
                "%d key(s) take an id another key's node or a pre-#420 one decides",
                len(key_ids),
            )
        return key_ids

    async def _references_joining_documents(
        self, batch: RecordBatch, mapping: RecordMapping
    ) -> set[tuple[str, str]]:
        """``(label, key)`` of foreign keys that point at an entity a document named.

        A foreign key with no name column often holds one (``employer`` reads
        ``Acme Corp``), and the link has always reached the node a document
        mentioned under it: the id the key derives as a name. A key normalisation
        changes now derives its exact id instead (see :func:`key_entity_id`), so
        it keeps that plain id when the node there is a document's alone -- no
        table keys it -- and no other key of this batch derives it too, which
        would make the document's entity both. A key one of this table's rows
        writes is left to the row.
        """
        candidates: dict[str, set[str]] = {}
        spellings: dict[tuple[str, str], set[str]] = {}
        rows: set[tuple[str, str]] = set()
        for record in batch:
            if not cell_text(record, mapping.anchor.key):
                continue  # skipped by _walk_records: nothing of it is mapped
            for node in mapping.nodes:
                key = cell_text(record, node.key)
                if not key:
                    continue
                spellings.setdefault((node.label, compute_entity_id(key, node.label)), set()).add(
                    key
                )
                if not node.reference:
                    rows.add((node.label, key))
                elif compute_entity_id(key) != key:
                    candidates.setdefault(node.label, set()).add(key)
        joining: set[tuple[str, str]] = set()
        for label, keys in candidates.items():
            plain = {
                compute_entity_id(key, label): key
                for key in keys
                if (label, key) not in rows
                and len(spellings[(label, compute_entity_id(key, label))]) == 1
            }
            held = await self.graph_store.keys_held_at(label, list(plain))
            joining.update(
                (label, plain[node_id])
                for node_id, (held_key, *_) in held.items()
                if held_key is None
            )
        return joining

    async def _retract_blank_cells(self, nodes: list[GraphNode]) -> int:
        """Take a column off the rows whose cell is empty in this export.

        ``upsert_nodes`` adds what a row carries and leaves the rest alone, so a
        cell that held a value last time and is blank now would keep the old
        value on the node. The table is the only writer of its signed columns;
        an empty cell means the column is not there, and after a re-sync the
        node has to say so too. Grouped by column, so a batch costs one query
        per column that has a blank in it.
        """
        blank: dict[tuple[str, str], list[str]] = {}
        for node in nodes:
            for prop, value in node.properties.items():
                if value is None or (
                    isinstance(value, list)
                    and not any(isinstance(item, str | int | float | bool) for item in value)
                ):
                    blank.setdefault((node.label, prop), []).append(node.id)
        removed = 0
        for (label, prop), ids in blank.items():
            removed += await self.graph_store.drop_node_property(label, prop, ids=ids)
        return removed

    # ── internals ───────────────────────────────────────────────

    def _record_chunks(
        self,
        batch: RecordBatch,
        mapping: RecordMapping,
        doc_info: DocumentInfo,
        result: StructuredIngestionResult,
    ) -> TextChunks:
        """One TextChunk per record, carrying the cells alongside the text.

        Digests the records on the way past, so the content hash costs no extra
        pass over the source. The digest covers the mapping too: identical rows
        under a changed declaration produce a different graph, so treating them
        as unchanged would skip an update that was needed.
        """
        digest = _new_record_digest(mapping, batch.columns)
        columns = _encode_columns(batch.columns)
        for record in batch:
            _feed_record(digest, columns, record)
        result.content_hash = digest.hexdigest()

        chunks: list[TextChunk] = []
        key_counts: dict[str, int] = {}
        skipped: list[int] = []
        rows_seen = 0
        for index, record, record_key, chunk_uid in _walk_records(
            batch, mapping, doc_info.uid, skipped
        ):
            rows_seen += 1
            key_counts[record_key] = key_counts.get(record_key, 0) + 1
            chunks.append(
                TextChunk(
                    uid=chunk_uid,
                    text=render_record(record),
                    index=index,
                    metadata={
                        "kind": "record",
                        "record_key": record_key,
                        **record_cells(record),
                    },
                )
            )
        result.records = result.chunks = len(chunks)
        result.rows_skipped = len(skipped)
        result.rows_in_source = rows_seen + len(skipped)

        if skipped:
            # The counts alone cannot carry this: "records: 3" for a four-row
            # file is a true statement about what was written and a false one
            # about what the file said, and nothing in the result distinguished
            # the two. A dropped row is not recoverable later, because the next
            # re-sync reads the same blank cell and drops it again.
            shown = ", ".join(str(line) for line in skipped[:10])
            more = f" and {len(skipped) - 10} more" if len(skipped) > 10 else ""
            logger.warning(
                "%s: %d of %d rows have no value in the declared key column %r "
                "and were not loaded (row %s%s). A row without a key has no "
                "stable identity, so it cannot be updated or deleted later. "
                "Give those rows a key, or declare a column that is always "
                "present.",
                doc_info.uid,
                len(skipped),
                result.rows_in_source,
                mapping.anchor.key,
                shown,
                more,
            )

        repeated = {key: count for key, count in key_counts.items() if count > 1}
        if repeated:
            # Each row still gets its own chunk, so no cells are lost. But the
            # key identifies the *entity*, so repeated keys mean several rows
            # describe one entity and only one row's values survive on it. Which
            # one is not worth promising: within a write batch FalkorDB keeps the
            # first, across batches the later one wins. Usually a repeated key
            # means the wrong column was declared, which is worth saying out loud
            # rather than leaving to be discovered.
            sample = ", ".join(f"{key!r} x{count}" for key, count in sorted(repeated.items())[:5])
            logger.warning(
                "%s: column %r is the declared key but is not unique (%d repeated "
                "values, e.g. %s). Every row is kept as its own chunk, but rows "
                "sharing a key describe one entity, so only one row's values "
                "survive on it.",
                doc_info.uid,
                mapping.anchor.key,
                len(repeated),
                sample,
            )
        return TextChunks(chunks=chunks)

    def _map_records(
        self,
        batch: RecordBatch,
        mapping: RecordMapping,
        doc_info: DocumentInfo,
        result: StructuredIngestionResult,
        key_ids: dict[tuple[str, str], str] | None = None,
        joining: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
        resolved: dict[tuple[str, str], str] | None = None,
    ) -> tuple[
        list[GraphNode],
        list[ReferenceNode],
        list[GraphRelationship],
        dict[tuple[str, str], list[tuple[str, str]]],
        list[tuple[GraphRelationship, bool, tuple[str, str]]],
        dict[str, tuple[str, str, str]],
    ]:
        """Second pass: declared columns become nodes and edges.

        Edge ``fact`` texts are left to the caller: an endpoint may still move
        onto a node already in the graph. The last item names every endpoint,
        ``node_id -> (fact name, label, key)``, for ``_set_edge_facts``.

        This is why RecordBatch hands over a factory. A one-shot iterator is
        empty by the time this pass runs, and nothing raises.
        """
        # Normalised once per source rather than once per record: for a large
        # table the difference is millions of redundant dict builds.
        node_columns = {node.handle: node.typed_properties for node in mapping.nodes}
        edge_columns = {
            (edge.type, edge.source, edge.target): edge.typed_properties for edge in mapping.edges
        }
        nodes: list[GraphNode] = []
        references: list[ReferenceNode] = []
        edges: list[GraphRelationship] = []
        # (label, signed key property) -> [(entity_key, node_id)] for every real
        # node, so run() can point placeholders and renamed rows at the id the
        # name now gives them — and only rows this table wrote.
        keyed: dict[tuple[str, str], list[tuple[str, str]]] = {}
        # node_id -> (rank, fact name, label, key). A row names its entity better
        # than a reference does, and a named reference better than a bare key.
        names: dict[str, tuple[int, str, str, str]] = {}

        # An entity's id comes from its NAME — the same derivation a prose mention
        # gets — so a row and a document describing one thing land on one node
        # with no merge step. Two rows sharing a name would then collapse into
        # one entity, so those fall back to the key: a mention of an ambiguous
        # name should not auto-join either row, and this way it cannot.
        key_ids = key_ids or {}
        resolved = resolved or {}
        ambiguous = _ambiguous_names(batch, mapping)

        def name_id(label: str, display: str) -> str:
            node_id = compute_entity_id(display, label) if display else ""
            return "" if node_id in ambiguous else node_id

        # Every id is final before a node or an edge is built from it. A key's
        # references are one node, however each row named it: a citations table
        # whose ``citing`` column carries only an id while ``cited`` adds a title,
        # or a self-referential ``manager_id``, would otherwise raise two nodes
        # for one key -- and an edge built on an id the key later gives up
        # reached the wrong node, or was dropped as a self loop. That node is
        # this batch's row for the key, else the one found in the graph, else
        # the first reference that names it, else the first one.
        rows: dict[tuple[str, str], str] = {}
        named: dict[tuple[str, str], str] = {}
        # The ids names take, so a key standing in for a blank or ambiguous name
        # does not land on another key's: a row keyed ``ab-1`` with no name must
        # not land on the row the name ``AB-1`` identifies. Only names an id ends
        # on count -- a reference found in the graph lands there, one to a row
        # of this batch on the row, and a name its key's first named reference
        # overrides on that one -- so no other name keeps a row off its node.
        reserved: dict[str, set[str]] = {}
        for _index, record, _record_key, _chunk_uid in _walk_records(batch, mapping, doc_info.uid):
            for node in mapping.nodes:
                raw_key = cell_text(record, node.key)
                if not raw_key:
                    continue
                key = (node.label, raw_key)
                display = cell_text(record, node.name)
                if not node.reference:
                    rows.setdefault(key, display)
                    if named_id := name_id(node.label, display):
                        reserved.setdefault(named_id, set()).add(raw_key)
                elif key not in named or (
                    named[key] in ("", raw_key) and display not in ("", raw_key)
                ):
                    named[key] = display
        named = {key: display for key, display in named.items() if key not in rows}
        for (label, raw_key), display in named.items():
            node_id = name_id(label, display)
            if node_id and (label, raw_key) not in resolved:
                reserved.setdefault(node_id, set()).add(raw_key)

        def key_id(label: str, raw_key: str, reference: bool) -> str:
            # A key standing in for a name, or a foreign key carrying none.
            if reference and (label, raw_key) in joining:
                node_id = compute_entity_id(raw_key, label)
            else:
                node_id = key_ids.get((label, raw_key)) or key_entity_id(raw_key, label)
            if reserved.get(node_id, {raw_key}) != {raw_key}:
                node_id = key_entity_id(raw_key, label, distinct=True)
            return node_id

        row_ids = {
            (label, raw_key): name_id(label, display) or key_id(label, raw_key, False)
            for (label, raw_key), display in rows.items()
        }
        reference_ids = {
            (label, raw_key): resolved.get((label, raw_key))
            or name_id(label, display)
            or key_id(label, raw_key, True)
            for (label, raw_key), display in named.items()
        }
        reference_ids.update(row_ids)
        # Edge ends on a node found in the graph, which the reconciliation may
        # yet move; see run().
        found: list[tuple[GraphRelationship, bool, tuple[str, str]]] = []

        for _index, record, _record_key, chunk_uid in _walk_records(batch, mapping, doc_info.uid):
            ids: dict[str, str] = {}
            ends: dict[str, tuple[str, str]] = {}

            for node in mapping.nodes:
                # Stripped, as the row key already is in _walk_records: the id
                # derivation ignores surrounding whitespace, so a key stored
                # with it would derive the same node as one stored without yet
                # never match it by entity_key.
                raw_key = cell_text(record, node.key)
                if not raw_key:
                    continue
                key = (node.label, raw_key)
                display = cell_text(record, node.name)
                if node.reference:
                    node_id = reference_ids[key]
                else:
                    node_id = name_id(node.label, display) or key_id(node.label, raw_key, False)
                if not node_id:
                    continue
                ids[node.handle] = node_id
                if node.reference and key in resolved:
                    ends[node.handle] = key
                rank = 0 if not node.reference else 1 if display else 2
                if rank < names.get(node_id, (3,))[0]:
                    # A node found in the graph is named as the row named it,
                    # not qualified for sitting at an id the name did not derive.
                    said = name_id(node.label, display) if key in resolved else ""
                    names[node_id] = (
                        rank,
                        _fact_name(said or node_id, node.label, display, raw_key),
                        node.label,
                        raw_key,
                    )
                if node.reference:
                    # A record that denormalises the referenced entity's name
                    # ("org_id" plus "org_name") can label the stub properly.
                    # Falling back to the raw key would name a node "ORG-42",
                    # which then resolves against nothing and reads as a real
                    # name to whoever queries it. A reference to a row of
                    # this batch lands on the row, and still writes its claim.
                    references.append(
                        ReferenceNode(
                            id=node_id,
                            label=node.label,
                            name=named.get(key) or raw_key,
                            properties={
                                node.signed(node.key_property): raw_key,
                                # Unsigned and SDK-owned, like is_stub: the value
                                # this row is keyed by, whoever wrote it. It is
                                # how the owning source finds this placeholder.
                                "entity_key": raw_key,
                                "is_stub": True,
                            },
                        )
                    )
                    result.references += 1
                else:
                    keyed.setdefault((node.label, node.signed(node.key_property)), []).append(
                        (raw_key, node_id)
                    )
                    nodes.append(
                        GraphNode(
                            id=node_id,
                            label=node.label,
                            properties=self._node_properties(
                                node, record, raw_key, node_columns[node.handle]
                            ),
                        )
                    )
                    result.entities += 1
                edges.append(
                    GraphRelationship(
                        start_node_id=node_id,
                        end_node_id=chunk_uid,
                        type="MENTIONED_IN",
                    )
                )
                if node.handle in ends:
                    found.append((edges[-1], True, key))

            for edge in mapping.edges:
                start, end = ids.get(edge.source), ids.get(edge.target)
                if not start or not end:
                    continue  # a self loop is dropped in run(), once every end is final
                properties: dict[str, Any] = {
                    "rel_type": edge.type,
                    "source_chunk_ids": [chunk_uid],
                }
                for prop, column in edge_columns[(edge.type, edge.source, edge.target)].items():
                    value = column.cast(record.get(column.name))
                    if value is not None:
                        # Signed, exactly as node properties are. Two tables
                        # declaring one edge property used to overwrite each
                        # other here, silently and irreversibly.
                        properties[edge.signed(prop)] = value
                edges.append(
                    GraphRelationship(
                        start_node_id=start,
                        end_node_id=end,
                        type="RELATES",
                        properties=properties,
                    )
                )
                result.edges += 1
                if edge.source in ends:
                    found.append((edges[-1], True, ends[edge.source]))
                if edge.target in ends:
                    found.append((edges[-1], False, ends[edge.target]))

        return (
            nodes,
            references,
            edges,
            keyed,
            found,
            {node_id: (name, label, key) for node_id, (_, name, label, key) in names.items()},
        )

    @staticmethod
    def _node_properties(
        node: NodeMapping,
        record: dict[str, Any],
        raw_key: str,
        columns: dict[str, Column],
    ) -> dict[str, Any]:
        """Typed properties for one entity, plus the alias that lets it resolve."""
        # Signed with the declaring source, so two tables describing one entity
        # write hr__age and finance__age rather than racing on age. `is_stub`,
        # `entity_key` and `name` stay unsigned: the SDK owns them, and an
        # extracted property is unsigned by construction, which is what makes a
        # collision between prose and a table impossible rather than guarded.
        properties: dict[str, Any] = {
            node.signed(node.key_property): raw_key,
            "entity_key": raw_key,
            "is_stub": False,
        }
        if node.name:
            display = record.get(node.name)
            if display not in (None, ""):
                properties["name"] = str(display)
        for prop, column in columns.items():
            # An empty cell is carried as ``None``: the write skips it, and
            # ``_retract_blank_cells`` takes the column off the node, so a cell
            # cleared between two exports does not keep its old value.
            properties[node.signed(prop)] = column.cast(record.get(column.name))
        return properties
