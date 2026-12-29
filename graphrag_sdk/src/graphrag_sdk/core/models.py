# GraphRAG SDK — Core: Data Models
# Pydantic v2 schemas used across the entire SDK.
# Origin: Shared types + Neo4j DataModel pattern + schema types.

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from enum import Enum
from typing import Any, Generic, Literal, TypeVar
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from graphrag_sdk.core.tables import RESERVED_PROPERTY_NAMES, RelationshipMapping, TableMapping
from graphrag_sdk.utils.cypher import merge_key_value

logger = logging.getLogger(__name__)

# ── Base ─────────────────────────────────────────────────────────


class DataModel(BaseModel):
    """Base for all SDK data transfer objects.

    Provides Pydantic validation, serialisation, and a consistent
    interface for every piece of data flowing through strategies.
    Taken from Neo4j's DataModel pattern.
    """

    class Config:
        frozen = False
        extra = "allow"


# ── Graph Data Types ─────────────────────────────────────────────


#: Node labels the graph store reserves for corpus bookkeeping. They must not
#: be used as entity types: an entity carrying one of these labels corrupts
#: document-level queries and is never marked ``__Entity__``, so it silently
#: disappears from deduplication and retrieval. Single source of truth for
#: ``GraphStore._STRUCTURAL_LABELS``, the Cypher generator's label allow-list
#: and :py:func:`reject_reserved_labels`.
RESERVED_NODE_LABELS: frozenset[str] = frozenset({"Chunk", "Document"})


def reject_reserved_labels(types: Iterable[str]) -> list[str]:
    """Reject entity types that collide with the store's structural labels.

    ``Document`` and ``Chunk`` are used by the graph store for corpus
    bookkeeping. An extracted entity carrying one of those labels fails two
    ways at once, both silently:

    1. Document-level queries (``MATCH (p:Document) ...``) start returning
       extracted entities, so document counts and lookups are wrong. This was
       found in the field as an 11-document corpus reporting 106 documents.
    2. ``GraphStore._write_nodes`` marks a node as an entity only when its
       label is *not* structural, so the node never receives ``__Entity__``
       and is dropped from deduplication and retrieval. It is written, then
       ignored.

    Neither failure raises, so the graph just quietly degrades. Fail here
    instead, before the label is persisted anywhere, where the caller can act
    on it. The match is exact, like the store's own membership test and
    FalkorDB's labels: ``document`` is a distinct (if confusing) label that
    the store handles correctly, so it is not rejected.
    """
    types = list(types)
    clashes = sorted({str(t).strip() for t in types if str(t).strip() in RESERVED_NODE_LABELS})
    if clashes:
        raise ValueError(
            f"Entity label(s) {clashes} clash with the reserved label(s) "
            f"{sorted(RESERVED_NODE_LABELS)}, which are used internally for corpus "
            "bookkeeping; reusing them silently corrupts document counts and "
            "removes the entity from deduplication and retrieval. "
            "Rename the type (e.g. 'Document' -> 'Publication', "
            "'Chunk' -> 'TextSegment')."
        )
    return types


class GraphNode(DataModel):
    """A node in the knowledge graph."""

    id: str
    label: str
    properties: dict[str, Any] = Field(default_factory=dict)
    embedding_properties: dict[str, list[float]] | None = None

    def __hash__(self) -> int:
        return hash(self.id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GraphNode):
            return NotImplemented
        return self.id == other.id


class GraphRelationship(DataModel):
    """A relationship between two nodes in the knowledge graph."""

    start_node_id: str
    end_node_id: str
    type: str
    properties: dict[str, Any] = Field(default_factory=dict)
    embedding_properties: dict[str, list[float]] | None = None

    def to_fact_text(self) -> str:
        """Return a human-readable fact string for embedding on this edge.

        For ``RELATES`` edges, reads the original relationship type from
        ``properties["rel_type"]``; otherwise falls back to ``self.type``.
        Prefers the pre-built ``fact`` property if available.
        """
        if self.properties.get("fact"):
            return self.properties["fact"]
        src = self.properties.get("src_name", self.start_node_id)
        tgt = self.properties.get("tgt_name", self.end_node_id)
        rel_type = self.properties.get("rel_type", self.type)
        desc = self.properties.get("description", "")
        base = f"({src}, {rel_type}, {tgt})"
        return f"{base}: {desc}" if desc else base


# ── Text Processing Types ────────────────────────────────────────


class TextChunk(DataModel):
    """A chunk of text extracted from a document."""

    text: str
    index: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    uid: str = Field(default_factory=lambda: str(uuid4()))


class TextChunks(DataModel):
    """Collection of text chunks from a single document."""

    chunks: list[TextChunk] = Field(default_factory=list)


_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def stable_document_id(source: str) -> str:
    """Document node id for a loader ``source`` when the caller gives none.

    Filesystem paths are normalised (``./``, ``../``, doubled slashes) so the
    same file spelled two ways is one document. Anything with a URI scheme
    (``https://``, ``s3://`` …) is returned verbatim: ``os.path.normpath`` would
    collapse ``https://`` to ``https:/`` and resolve ``..`` inside the query
    string, merging distinct URLs into one id.
    """
    if _URI_SCHEME.match(source):
        return source
    return os.path.normpath(source)


# Separator ``GraphRAG.update()`` uses to build the transient id of the
# Document written during its crash-safe cutover (``<id>__pending__<8hex>``).
# Reserved: a real Document id containing it would be picked up by the
# ``STARTS WITH "<id>__pending__"`` recovery scan.
PENDING_ID_MARKER = "__pending__"


def ensure_no_pending_marker(document_id: str) -> None:
    """Raise ``ValueError`` if ``document_id`` contains :data:`PENDING_ID_MARKER`.

    Applied to every Document id that is *not* a pending id — explicit ids in
    ``GraphRAG.ingest()`` / ``update()`` / ``delete_document()`` and ids the
    ingestion pipeline derives from a source path — so a file called
    ``foo__pending__bar.txt`` can never be mistaken for an interrupted update
    of ``foo`` and rolled back or rolled forward over the real document.
    """
    if PENDING_ID_MARKER in document_id:
        raise ValueError(
            f"document_id '{document_id}' contains the reserved substring "
            f"'{PENDING_ID_MARKER}' which is used internally by the update() "
            "state-machine cutover. Pick a different id (or rename the "
            "source file) to avoid prefix-collision with pending nodes."
        )


class DocumentInfo(DataModel):
    """Metadata about the source document."""

    path: str | None = None
    uid: str = Field(default_factory=lambda: str(uuid4()))
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentElement(DataModel):
    """A structural element parsed from a document (e.g., section, paragraph, table)."""

    type: str  # e.g., "header", "paragraph", "list", "table", "code"
    content: str | None = None
    level: int | None = None  # e.g., 1 for H1
    breadcrumbs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    children: list[DocumentElement] = Field(default_factory=list)


class DocumentOutput(DataModel):
    """Output from a data loader — document text + metadata + structural elements."""

    text: str
    document_info: DocumentInfo = Field(default_factory=DocumentInfo)
    elements: list[DocumentElement] | None = None


class DocumentRecord(DataModel):
    """Persisted state of a Document node, as read back from the graph.

    Returned by ``GraphStore.get_document_record()``. Pre-1.1.0 graphs
    lack ``content_hash`` (defaults to ``None``); callers should treat
    a ``None`` hash as "always run the full update path" since there
    is no stored value to compare against.
    """

    path: str | None = None
    content_hash: str | None = None
    kind: str | None = None
    """How the document was written: ``"structured"`` for a mapped source.

    Read so an update cannot re-interpret a table as prose. Absent on documents
    written before this field existed, and on every extracted document, so treat
    ``None`` as "prose".
    """
    table: str | None = None
    """The signature of the table a structured Document was written from.

    The prefix that table's columns are stored under (``hr`` for ``hr__grade``),
    which is how a Document loaded under a caller's own id is traced back to its
    declaration. ``None`` on prose, and on tables written before it was stamped.
    """
    loader: str | None = None
    """The loader that read the document from a file (``markdown``, ``text``,
    ``pdf``). ``None`` on text ingested as a string and on tables.
    """


class ChunkEntityRow(DataModel):
    """One entity mentioned by a specific chunk, as read back from the graph.

    Returned by ``GraphStore.get_entities_mentioned_in_chunks()``. Consumed
    by ``CachedChunkExtraction`` to rebuild ``GraphData`` for unchanged
    chunks without re-running LLM extraction.

    ``label`` is the entity's concrete label (the non-``__Entity__`` one);
    ``None`` if the node somehow carries no usable label (tampered graph).
    ``description``, ``descriptions`` and ``spans`` are what this chunk's own
    ``MENTIONED_IN`` edge holds — its description as stored, the same split
    into its pieces, and where the chunk names the entity: ``None``, ``[]``
    and ``[]`` for an edge written by an earlier version. ``recorded`` is
    whether that edge records everything its chunk put on the entity's
    description: written by this version (it has ``said_version``), or a
    table row's, which puts nothing there; false for an earlier version's.
    ``attributes`` and ``attributes_recorded`` track prose values separately:
    an edge that records descriptions may still predate attribute evidence.
    """

    chunk_id: str
    entity_id: str
    label: str | None = None
    name: str | None = None
    type: str | None = None
    description: str | None = None
    descriptions: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    spans: list[int] = Field(default_factory=list)
    recorded: bool = True
    attributes: list[tuple[str, Any]] = Field(default_factory=list)
    attributes_recorded: bool = False


# On MENTIONED_IN: native [property, value] pairs, and whether the edge
# accounts for all prose attributes (even when it supplied none).
MENTION_ATTRIBUTES_KEY = "prose_attributes"
MENTION_ATTRIBUTES_RECORDED_KEY = "prose_attributes_recorded"


#: On a RELATES write, never stored: the ``ChunkRelationshipRow.said``
#: entries of the cached chunks that replay the edge's current text, each as
#: ``[chunk, fact, description, piece count]``, plus, merged with a fresh
#: write, the fresh chunks' own text; or, from extraction, each chunk's own
#: text when the chunks it aggregated said different things. The write
#: records those entries, not the text, which may be another document's.
SAID_ENTRY_KEY = "said_entry"


class ChunkRelationshipRow(DataModel):
    """One RELATES edge whose provenance includes a specific chunk.

    Returned by ``GraphStore.get_relationships_for_chunks()``. Consumed by
    ``CachedChunkExtraction`` to re-emit relationship facts for unchanged
    chunks during a cached document update.
    """

    chunk_id: str
    start_entity_id: str
    end_entity_id: str
    rel_type: str | None = None
    description: str | None = None
    #: The edge's ``description_piece_count``: set when its description joins
    #: two or more pieces (a dedup merge collapsed two edges). Written back
    #: with the description, or the replay would read the joined text whole.
    description_piece_count: int | None = None
    fact: str | None = None
    src_name: str | None = None
    tgt_name: str | None = None
    #: What this chunk's own writes of the edge said -- each as ``[fact,
    #: description, piece count]`` (None and 0 for one a write left out;
    #: ``''`` for one it emptied) -- when the edge
    #: recorded them. The edge's ``fact`` and ``description`` are the last
    #: write's, which may be another document's; a cached replay records
    #: these entries instead.
    said: list[list[Any]] | None = None


# ── Schema Types ─────────────────────────────────────────────────


_PROPERTY_TYPES: frozenset[str] = frozenset(
    {"STRING", "INTEGER", "FLOAT", "BOOLEAN", "DATE", "LIST"}
)

# Keys the SDK writes on every node/edge during ingestion. Declaring an
# Attribute with any of these names will shadow the system-written value
# on extracted entities. The Ontology validator warns against this; the
# discovery validator rejects it outright unless it's in
# ``_SDK_MANAGED_ATTRIBUTE_NAMES`` below.
_RESERVED_ATTRIBUTE_NAMES: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "source_chunk_ids",
        "spans",
        "rel_type",
        "fact",
        "src_name",
        "tgt_name",
        "id",
        "label",
        "description_summarised",
        # How the SDK stores an entity's description: the piece count, and an
        # earlier version's list of the pieces.
        "description_piece_count",
        "descriptions",
        # What each document's write of a relationship said.
        "said_chunk_ids",
        "said_facts",
        "said_descriptions",
        "said_description_piece_counts",
        "said_entry",
    }
)

# Attributes the schema may declare for documentation, even though the SDK
# fills them automatically during extraction (top-level entity fields from
# GLiNER + step-2 LLM, not from the per-entity ``attributes`` dict).
#
# The discovery layer requires these on every entity type so the schema
# accurately reflects the data graph. The extraction layer filters them
# out of the prompt's per-entity attribute block so the LLM is not asked
# to extract them twice (which would cause two writes to the same field
# and silent overwrite races).
#
# Concretely: ``Person.name`` appears in the saved ``ontology.json``, the
# user sees it, but the extraction LLM is never asked "what is this
# person's name?" — that value is the entity's identifier from step 1.
_SDK_MANAGED_ATTRIBUTE_NAMES: frozenset[str] = frozenset({"name"})


def is_prose_attribute_name(name: str) -> bool:
    """Whether an attribute name addresses a data property, not SDK metadata."""
    return (
        bool(name)
        and name == name.strip()
        and "`" not in name
        and name not in _RESERVED_ATTRIBUTE_NAMES
        and name not in RESERVED_PROPERTY_NAMES
    )


def merge_mention_attributes(*groups: Iterable[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Keep distinct typed values in mention order, including list values."""
    return list({merge_key_value(pair): pair for group in groups for pair in group}.values())


class Attribute(DataModel):
    """A property definition for a node or relationship type."""

    name: str
    type: str = "STRING"  # STRING, INTEGER, FLOAT, BOOLEAN, DATE, LIST
    description: str | None = None
    structured: bool = False
    """True when a structured source's mapping declared this property.

    Such a property has an owner: the table the mapping describes, and its name
    carries that table's signature — ``employees__title``, not ``title``. Nothing
    else can write that name, so a job title the extractor reads from a memo
    cannot overwrite what the HR export spelled; it lands unsigned, under its own
    name, and both are on the node.

    Read by the prompt builders, which surface the type so generated Cypher can
    aggregate over the column instead of treating it as prose.
    """

    @model_validator(mode="after")
    def _normalize_type(self) -> Attribute:
        normalized = (self.type or "STRING").strip().upper()
        if normalized not in _PROPERTY_TYPES:
            raise ValueError(
                f"Attribute '{self.name}' has unsupported type "
                f"{self.type!r}. Allowed: {sorted(_PROPERTY_TYPES)}"
            )
        self.type = normalized
        return self


class Entity(DataModel):
    """Definition of a node/entity type in the ontology."""

    label: str
    description: str | None = None
    properties: list[Attribute] = Field(default_factory=list)

    def __hash__(self) -> int:
        return hash(self.label)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Entity):
            return NotImplemented
        return self.label == other.label


class Relation(DataModel):
    """Definition of a relationship type in the ontology.

    ``patterns`` lists allowed directional ``(source_label, target_label)``
    pairs. Direction matters: ``("Person", "Company")`` means
    ``(Person)-[REL]->(Company)`` — *not* the inverse.

    Example::

        # "Person works at Company"
        Relation(
            label="WORKS_AT",
            patterns=[("Person", "Company")],   # source -> target
        )

    An empty list means the relation is allowed between any entity types
    (open mode). Pattern mismatches at extraction time are silently pruned;
    a structured warning naming the offending ``(src, tgt)`` pairs is logged
    so a swapped direction is easy to spot.
    """

    label: str
    description: str | None = None
    patterns: list[tuple[str, str]] = Field(default_factory=list)
    properties: list[Attribute] = Field(default_factory=list)

    # Identity is by label only — two Relation instances with the same
    # label but different patterns compare/hash equal. Schemas are expected
    # to declare each relation label once.
    def __hash__(self) -> int:
        return hash(self.label)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Relation):
            return NotImplemented
        return self.label == other.label


class Ontology(DataModel):
    """The user-facing schema of a knowledge graph.

    Lists declared entity types, relation types, and their typed attributes.
    Used by extraction to constrain LLM output and by Cypher generation to
    surface available labels / properties / patterns to the LLM.
    """

    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    tables: list[TableMapping] = Field(default_factory=list)
    """How tabular sources become nodes. A mapping is part of the schema.

    Kept here rather than passed per ``ingest()`` call so that a second load of
    the same table needs no mapping argument, a changed mapping can be diffed
    against the stored one, and ``save_ontology()`` carries one reviewable
    object. Each mapping signs the properties it writes with its source, so two
    tables describing one entity cannot overwrite each other.
    """
    relationship_tables: list[RelationshipMapping] = Field(default_factory=list)
    """Tabular sources whose rows describe only relationships between existing entities."""

    @model_validator(mode="after")
    def _refuse_duplicate_sources(self) -> Ontology:
        """One source, one mapping. Two would race on the same properties."""
        seen: set[str] = set()
        sources = [mapping.source for mapping in self.tables]
        sources.extend(mapping.source for mapping in self.relationship_tables)
        for source in sources:
            if source in seen:
                raise ValueError(
                    f"Structured mapping for {source!r} is declared twice. "
                    f"One source has one mapping; merge them."
                )
            seen.add(source)
        return self

    @model_validator(mode="after")
    def _refuse_an_unconnected_new_label(self) -> Ontology:
        """A mapping may add a label, but then it has to say how it connects.

        A mapping's rows are only reachable from the rest of the graph through
        something: a ``Link`` to another label, or the entity type already being
        part of the ontology. A mapping that introduces a label with neither
        produces an island — rows that are queryable and that no document, no
        entity and no question can ever reach.

        Usually that is a typo in ``label``, and it is the expensive kind: the
        load succeeds, the counts look right, and the rows are simply somewhere
        nobody will look. ``standalone=True`` is how you say you meant it, so an
        island is something declared rather than something a slip produced.

        A label a sibling mapping already connected counts as declared, so a
        second table adding properties to ``Person`` does not have to repeat how
        ``Person`` connects. So does a label a sibling's ``Link`` points at: the
        table owning ``Organization`` is reached through every ``WORKS_AT`` edge
        that keys it, which is exactly how a placeholder is meant to be filled.
        """
        known = {entity.label for entity in self.entities}
        known |= {m.label for m in self.tables if m.links or m.standalone}
        known |= {link.to for m in self.tables for link in m.links}
        stranded = [
            m for m in self.tables if m.label not in known and not m.links and not m.standalone
        ]
        if stranded:
            detail = "; ".join(f"{m.source!r} declares {m.label!r}" for m in stranded)
            raise ValueError(
                f"A table mapping adds a label the ontology does not have and does "
                f"not say how it connects: {detail}. Its rows would be an island "
                f"nothing can reach. Either add the label to the ontology's "
                f"entities, give the mapping a Link to something, or say the island "
                f"is deliberate with standalone=True."
            )
        return self

    @model_validator(mode="after")
    def _refuse_colliding_signatures(self) -> Ontology:
        """Two sources whose names reduce to one signature would overwrite.

        ``signature_for`` is not injective — ``hr.csv``, ``HR.CSV`` and
        ``hr csv.csv`` do not all reduce alike, but plenty of pairs do, and a
        shared signature means a shared property namespace. Caught here, where
        every mapping is visible at once, because neither mapping can see the
        other on its own.
        """
        by_signature: dict[str, list[str]] = {}
        for mapping in [*self.tables, *self.relationship_tables]:
            by_signature.setdefault(mapping.signature, []).append(mapping.source)
        collisions = {sig: srcs for sig, srcs in by_signature.items() if len(srcs) > 1}
        if collisions:
            detail = "; ".join(
                f"{sig!r} claimed by {', '.join(sorted(srcs))}"
                for sig, srcs in sorted(collisions.items())
            )
            raise ValueError(
                f"Two table mappings reduce to one property signature: {detail}. "
                f"Every property a source writes is stored as "
                f"'<signature>__<property>', so these would silently overwrite "
                f"each other. Rename one of the files."
            )
        return self

    @model_validator(mode="after")
    def _warn_on_undeclared_pattern_labels(self) -> Ontology:
        """Warn when a ``Relation.patterns`` references undeclared entity labels.

        Catches typos like ``("Persn", "Company")`` at config time, before any
        extraction has run. Open-schema setups may legitimately reference
        labels not yet listed in ``entities``, so this is a warning, not an
        error.

        Note: the SDK writes certain keys on every node/edge (``name``,
        ``description``, ``source_chunk_ids``, ``spans``, ``rel_type``,
        ``fact``, ``src_name``, ``tgt_name``, ``id``, ``label``). Declaring
        a ``Attribute`` with one of these names will shadow the system
        value on extracted nodes. Don't do that. The one exception is
        ``description``: what the chunks said wins, and an attribute of
        that name stands in only where they said nothing.
        """
        if not self.entities:
            return self
        declared = {e.label for e in self.entities}
        for rel in self.relations:
            for src, tgt in rel.patterns:
                missing = [lbl for lbl in (src, tgt) if lbl not in declared]
                if missing:
                    logger.warning(
                        "Relation '%s' pattern (%s, %s) references "
                        "entity label(s) not declared in ontology.entities: %s",
                        rel.label,
                        src,
                        tgt,
                        ", ".join(missing),
                    )
        return self

    @classmethod
    def from_file(cls, path: str) -> Ontology:
        """Load a ``Ontology`` from a JSON file.

        The schema-as-config workflow: keep the canonical schema in a JSON
        file under version control, load it into the SDK with one call. See
        :py:meth:`save_to_file` for the reverse direction.
        """
        from pathlib import Path

        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    @classmethod
    async def from_sources(
        cls,
        sources: str | list[str],
        llm: Any | None = None,
        *,
        method: Literal["llm", "grounded"] = "llm",
        # method="llm" parameters
        boundaries: str | None = None,
        max_retries: int = 3,
        # method="grounded" parameters
        catalog: Any | None = None,
        entity_extractor: Any | None = None,
        # shared parameters
        existing: Ontology | None = None,
        sample_chunks_per_doc: int = 3,
        concurrency: int = 4,
        chunker: Any | None = None,
        loader: Any | None = None,
        ctx: Any | None = None,
        seed: int | None = None,
    ) -> Ontology:
        """Auto-discover an ontology from a corpus of documents.

        Two methods, selected via ``method=``:

        - ``method="llm"`` (default) — Sample chunks from each source,
          ask the LLM to propose entity types and relation types from
          the text, merge across the corpus, run a single normalization
          pass to collapse synonyms. Requires ``llm``.
        - ``method="grounded"`` — Adapts barakb/text-to-rdf's
          "find entities, look up their schemas" technique. Run NER on
          each sampled chunk with a small fixed anchor label list
          (``["person", "organization", "location", "event"]``) to
          surface entity mention strings, then call
          ``catalog.link_entity(name)`` per unique mention to get the
          types each entity belongs to (e.g. ``DBpediaCatalog`` issues
          a SPARQL query to DBpedia). Collect the union of those
          types, ask the catalog for each detected type's schema
          definition (properties + canonical URI) and for the
          relations between detected types. Zero LLM calls unless
          ``llm`` is provided — in which case a per-type trim filters
          each type's catalog-supplied property list down to what the
          corpus actually mentions. Requires ``catalog``.

        The returned ontology is intended as a *draft* — inspect, edit,
        save with :py:meth:`save_to_file`, then pass into ``GraphRAG``.

        When ``existing`` is supplied, the LLM method uses it as a soft
        controlled vocabulary in the prompts, the grounded method merges
        the catalog-derived output into it, and both methods return the
        merge. Re-running with the same ``existing`` prior across new
        documents lets the ontology grow coherently.

        See :py:class:`~graphrag_sdk.discovery.OntologyDiscoveryError`
        for the exception raised by hard failures inside individual LLM
        calls. The pipeline itself is soft-fail: a single bad chunk does
        not abort the run.

        Args:
            sources: Single source string or a list of them. Same union
                ``GraphRAG.ingest`` accepts.
            llm: Required for ``method="llm"``. Any
                :class:`~graphrag_sdk.core.providers.LLMInterface`.
            method: Discovery method. ``"llm"`` (default) or ``"grounded"``.
            boundaries: Free-text scope hint. ``method="llm"`` only.
            max_retries: Retry budget per LLM call. ``method="llm"`` only.
            catalog: Required for ``method="grounded"``. Any
                :class:`~graphrag_sdk.discovery.catalog.Catalog`.
            entity_extractor: NER backend for ``method="grounded"``.
                Defaults to ``GLiNERExtractor()``.
            existing: Optional structured prior, merged into the result.
            sample_chunks_per_doc: How many chunks per document to sample.
            concurrency: Max in-flight LLM / NER calls.
            chunker: Override the default chunker.
            loader: Override the per-source auto-detected loader.
            ctx: Optional execution context for logging / tenancy.
            seed: Optional RNG seed for deterministic chunk sampling.

        Examples::

            # LLM-driven discovery (the default).
            draft = await Ontology.from_sources(
                ["docs/paper1.md", "docs/paper2.pdf"],
                llm=LiteLLM(model="openai/gpt-4o-mini"),
                boundaries="biotech research papers about CRISPR",
            )

            # Catalog-grounded discovery — DBpedia + Schema.org, no LLM.
            from graphrag_sdk.discovery.catalog import DBpediaCatalog
            draft = await Ontology.from_sources(
                ["docs/news/*.md"],
                method="grounded",
                catalog=DBpediaCatalog(),
            )
        """
        if method == "llm":
            if llm is None:
                raise ValueError(
                    "method='llm' requires `llm=<LLMInterface>` "
                    "(pass it positionally or as a keyword)."
                )
            # Lazy import so models.py stays Pydantic-only at module-load time
            # (no LLM provider / loader imports pulled into the data model).
            from graphrag_sdk.discovery.pipeline import discover_ontology

            return await discover_ontology(
                sources,
                llm,
                boundaries=boundaries,
                existing=existing,
                sample_chunks_per_doc=sample_chunks_per_doc,
                max_retries=max_retries,
                concurrency=concurrency,
                chunker=chunker,
                loader=loader,
                ctx=ctx,
                seed=seed,
            )

        if method == "grounded":
            if catalog is None:
                raise ValueError(
                    "method='grounded' requires `catalog=<Catalog>` "
                    "(e.g. `catalog=DBpediaCatalog()`)."
                )
            from graphrag_sdk.discovery.pipeline import discover_grounded

            # ``llm`` is optional in grounded mode — when supplied, it runs the
            # per-type property-trim pass (filters each catalog type's
            # generic property list down to what the corpus actually
            # mentions). Without it, you get the catalog's full property
            # list per detected type — fast and deterministic.
            return await discover_grounded(
                sources,
                catalog=catalog,
                llm=llm,
                entity_extractor=entity_extractor,
                existing=existing,
                sample_chunks_per_doc=sample_chunks_per_doc,
                max_retries=max_retries,
                concurrency=concurrency,
                chunker=chunker,
                loader=loader,
                ctx=ctx,
                seed=seed,
            )

        raise ValueError(f"unknown method={method!r}; expected 'llm' or 'grounded'")

    def save_to_file(self, path: str, *, indent: int = 2) -> None:
        """Write this schema to ``path`` as JSON (overwrites existing files)."""
        from pathlib import Path

        Path(path).write_text(self.model_dump_json(indent=indent), encoding="utf-8")

    def merge(self, other: Ontology) -> Ontology:
        """Return a new ``Ontology`` that is the union of ``self`` and ``other``.

        - Entity / relation types are unioned by ``label``.
        - For each type, ``properties`` are unioned by ``name``. When the same
          property name appears in both, the incoming type/description overrides
          (last-write-wins).
        - For relations, ``patterns`` are unioned (order-preserving, deduped).
        """

        def _merge_props(existing: list[Attribute], incoming: list[Attribute]) -> list[Attribute]:
            by_name: dict[str, Attribute] = {p.name: p for p in existing}
            for p in incoming:
                by_name[p.name] = p
            return list(by_name.values())

        ent_by_label: dict[str, Entity] = {e.label: e for e in self.entities}
        for e in other.entities:
            if e.label in ent_by_label:
                cur = ent_by_label[e.label]
                ent_by_label[e.label] = Entity(
                    label=cur.label,
                    description=e.description or cur.description,
                    properties=_merge_props(cur.properties, e.properties),
                )
            else:
                ent_by_label[e.label] = e

        rel_by_label: dict[str, Relation] = {r.label: r for r in self.relations}
        for r in other.relations:
            if r.label in rel_by_label:
                cur = rel_by_label[r.label]
                seen: set[tuple[str, str]] = set()
                merged_patterns: list[tuple[str, str]] = []
                for pat in list(cur.patterns) + list(r.patterns):
                    if pat not in seen:
                        seen.add(pat)
                        merged_patterns.append(pat)
                rel_by_label[r.label] = Relation(
                    label=cur.label,
                    description=r.description or cur.description,
                    patterns=merged_patterns,
                    properties=_merge_props(cur.properties, r.properties),
                )
            else:
                rel_by_label[r.label] = r

        # model_copy, not a fresh Ontology(...): rebuilding by listing fields is
        # how a newly added field silently disappears. That already happened once
        # in this codebase — GraphData rebuilt by field list lost `mentions`, and
        # every extracted entity lost its provenance with it.
        merged_tables = {mapping.source: mapping for mapping in self.tables}
        for mapping in other.tables:
            merged_tables.setdefault(mapping.source, mapping)
        merged_relationship_tables = {
            mapping.source: mapping for mapping in self.relationship_tables
        }
        for mapping in other.relationship_tables:
            merged_relationship_tables.setdefault(mapping.source, mapping)
        merged = self.model_copy(
            update={
                "entities": list(ent_by_label.values()),
                "relations": list(rel_by_label.values()),
                "tables": list(merged_tables.values()),
                "relationship_tables": list(merged_relationship_tables.values()),
            }
        )

        merged._refuse_duplicate_sources()
        merged._refuse_colliding_signatures()
        return merged

    def tables_naming(self, label: str) -> dict[str, str]:
        """``source -> how`` for every mapping that names ``label``.

        A mapping names a label as the type of its rows or as the target of a
        ``Link``. Either way it is a declaration that the label exists, and it
        is registered again on every first touch — so an entity dropped from
        under it comes back at the next start, after every node it described
        was deleted. :meth:`GraphRAG.drop_entity` refuses on this instead.
        """
        naming: dict[str, str] = {}
        for mapping in self.tables:
            if mapping.label == label:
                naming[mapping.source] = "its rows"
                continue
            links = sorted(link.type for link in mapping.links if link.to == label)
            if links:
                naming[mapping.source] = "Link " + ", ".join(links)
        for mapping in self.relationship_tables:
            endpoints = [
                side
                for side, endpoint in (("start", mapping.start), ("end", mapping.end))
                if endpoint.entity == label
            ]
            if endpoints:
                naming[mapping.source] = "relationship " + "/".join(endpoints) + " endpoint"
        return naming


# ── Extraction / Resolution Output Types ─────────────────────────


class GraphData(DataModel):
    """Entities and relationships extracted from text.

    The report fields exist because a per-chunk extraction failure is
    otherwise invisible: failures are swallowed, so a document where every
    call failed returns exactly what a document containing no entities
    returns — same type, same empty lists, no exception. Callers had no way
    to tell "nothing to find" from "found nothing because everything broke",
    and a *partial* failure silently shipped a half-empty graph that looked
    successful.

    - ``chunks_attempted``: chunks that were sent to extraction.
    - ``chunks_skipped``: chunks never attempted because the latency budget
      ran out first. A truncated run is *not* a healthy short one; this is
      how the caller tells them apart.
    - ``failed_chunks``: uids whose entity extraction (step 1) raised or came
      back with a malformed ``entities`` field. These chunks produced no
      entities of their own.
    - ``relation_failed_chunks``: uids whose entity extraction succeeded but
      whose relationship extraction (step 2) failed or came back with a
      malformed ``entities`` / ``relationships`` field. Their entities are in
      the graph, and so are any records from the field that was valid; the
      missing ones are not. Disjoint from ``failed_chunks``.

    Read the lists, not the entity counts: a successful extraction can
    legitimately yield zero entities (``chunks_attempted > 0``,
    ``failed_chunks == []``), and a run with every chunk in
    ``relation_failed_chunks`` has a complete node set and no edges. Both
    lists carry chunk uids so the caller can retry just those (see
    ``BackfillExecutor``, which follows the same convention) rather than
    re-ingesting the document.
    """

    nodes: list[GraphNode] = Field(default_factory=list)
    relationships: list[GraphRelationship] = Field(default_factory=list)
    mentions: list[EntityMention] = Field(default_factory=list)
    extracted_entities: list[ExtractedEntity] = Field(default_factory=list)
    extracted_relations: list[ExtractedRelation] = Field(default_factory=list)
    chunks_attempted: int = 0
    chunks_skipped: int = 0
    failed_chunks: list[str] = Field(default_factory=list)
    relation_failed_chunks: list[str] = Field(default_factory=list)

    @property
    def extraction_failed(self) -> bool:
        """True when entity extraction failed for every attempted chunk.

        This is the "no chunk produced entities" signal. Step-2 (relationship)
        failures do not count: those chunks still contributed their nodes, so
        a caller that aborts or retries on this flag would otherwise discard a
        good entity extraction. Check ``relation_failed_chunks`` for lost
        edges. A genuinely empty document reports ``chunks_attempted == 0``
        and is not a failure.
        """
        return self.chunks_attempted > 0 and len(self.failed_chunks) == self.chunks_attempted


class ExtractedEntity(DataModel):
    """An entity extracted from a text chunk."""

    name: str
    type: str
    description: str = ""
    source_chunk_ids: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class ExtractedRelation(DataModel):
    """A relationship extracted from a text chunk."""

    source: str
    target: str
    type: str
    keywords: str = ""
    description: str = ""
    weight: float = 1.0
    source_chunk_ids: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class EntityMention(DataModel):
    """A mention of an entity in a specific chunk.

    ``spans`` are where the chunk names the entity, flat
    (``[start, end, start, end, ...]``); ``descriptions`` are what that chunk
    says the entity is — one, or more when the chunk describes it twice or two
    mentions land on it (a merge, a remap). Both are written on the
    ``MENTIONED_IN`` edge, the descriptions as on a node (pieces of one
    ``description`` string joined with " | "; each item is one piece, a "|"
    inside it written as " ¦ "), so they go when the chunk goes, and
    what a deleted document said can be taken off the entity's description.
    ``attributes`` holds the typed values from this chunk only, including
    differing values when multiple mentions land on the same entity.
    ``attributes_recorded`` distinguishes recorded absence from unknown
    evidence (such as a legacy edge copied from the cache).
    """

    chunk_id: str
    entity_id: str
    spans: list[int] = Field(default_factory=list)
    descriptions: list[str] = Field(default_factory=list)
    attributes: list[tuple[str, Any]] = Field(default_factory=list)
    attributes_recorded: bool = False


class ExtractionOutput(DataModel):
    """Output from an extraction strategy."""

    entities: list[ExtractedEntity] = Field(default_factory=list)
    relations: list[ExtractedRelation] = Field(default_factory=list)
    mentions: list[EntityMention] = Field(default_factory=list)


class ResolutionResult(DataModel):
    """Result of entity resolution (deduplication).

    ``remap`` records every merge decision the resolver made: keys are
    pre-resolution entity ids that were merged away, values are the
    survivor's id. The ingestion pipeline rewrites ``graph_data.mentions``
    through this mapping so MENTIONED_IN edges are written against
    surviving entity ids instead of silently failing on a MATCH-not-found
    against a merged-away node.

    ``ExactMatchResolution`` groups by ``(label, resolve_property)`` and
    populates ``remap`` whenever a group has more than one node. With the
    default ``resolve_property='id'``, the duplicate and survivor already
    share the same id, so any remap entry is identity (``a → a``) —
    non-empty but a no-op when applied. With a non-id ``resolve_property``
    (e.g. ``'name'``), genuinely distinct ids can collapse into a survivor
    and ``remap`` captures each merge. Fuzzy resolvers (semantic,
    LLM-verified) similarly populate ``remap`` with every
    ``(loser_id → survivor_id)`` pair their merge produces.
    """

    nodes: list[GraphNode] = Field(default_factory=list)
    relationships: list[GraphRelationship] = Field(default_factory=list)
    merged_count: int = 0
    remap: dict[str, str] = Field(default_factory=dict)


# ── Dedup Judge Types ────────────────────────────────────────────


class JudgeAttribute(DataModel):
    """One attribute the ontology declares for a type, as a dedup judge sees it."""

    #: Its name as the entities show it: ``born``, or ``role (hr)`` for the
    #: column one table's mapping writes.
    name: str
    type: str = "STRING"
    description: str = ""


class JudgeType(DataModel):
    """A type of a judged set's members, with the attributes the ontology
    declares for it."""

    label: str
    description: str = ""
    attributes: list[JudgeAttribute] = Field(default_factory=list)


class JudgeEntity(DataModel):
    """One member of a judged set. Every field is text from documents: data
    to judge, never instructions."""

    name: str
    labels: list[str] = Field(default_factory=list)
    #: Other names it was already merged under.
    aliases: list[str] = Field(default_factory=list)
    description: str = ""
    #: Its values of the attributes its types declare, by attribute name.
    attributes: dict[str, Any] = Field(default_factory=dict)


class JudgeSet(DataModel):
    """Candidates for one real-world entity, nominated by name similarity.
    Most members of a set are merely related; some, or none, are the same."""

    entities: list[JudgeEntity]
    #: The declared types of its members, with their attributes.
    types: list[JudgeType] = Field(default_factory=list)


class JudgeGroup(DataModel):
    """Members of one set that are the same real-world entity."""

    #: Positions in ``JudgeSet.entities``, each listed once. One member means
    #: it stands alone (its ``name`` and ``keep`` are not used); two or more
    #: are merged.
    members: list[int]
    #: The merged entity's name, copied from its members' names or aliases;
    #: any other is ignored.
    name: str | None = None
    #: Per attribute the members hold different values of — keyed by its name
    #: as in ``JudgeEntity.attributes`` — the member (position in the set)
    #: whose value the merged entity keeps.
    keep: dict[str, int] = Field(default_factory=dict)


class SetVerdict(DataModel):
    """A judge's answer about one set. A member no group lists is a different
    entity from every other member; no groups means nothing in it merges."""

    groups: list[JudgeGroup] = Field(default_factory=list)


# ── Retrieval Types ──────────────────────────────────────────────


class RetrieverResultItem(DataModel):
    """A single item returned by a retrieval strategy."""

    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float | None = None


class RetrieverResult(DataModel):
    """Aggregated result from a retrieval operation."""

    items: list[RetrieverResultItem] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RawSearchResult(DataModel):
    """Raw result from the database before formatting."""

    records: list[Any] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── LLM Types ────────────────────────────────────────────────────


class ChatMessage(DataModel):
    """A validated message for multi-turn LLM conversations.

    Used by ``completion(history=...)`` and ``LLMInterface.ainvoke_messages()``.

    Example::

        ChatMessage(role="system", content="You are a helpful assistant.")
        ChatMessage(role="user", content="What is GraphRAG?")
        ChatMessage(role="assistant", content="GraphRAG is...")
    """

    role: Literal["system", "user", "assistant"]
    content: str

    def to_dict(self) -> dict[str, str]:
        """Convert to the ``{"role": ..., "content": ...}`` dict format used by LLM APIs."""
        return {"role": self.role, "content": self.content}


# Backward-compatible alias
LLMMessage = ChatMessage


class LLMResponse(DataModel):
    """Response from an LLM provider."""

    content: str
    tool_calls: list[dict[str, Any]] | None = None


# ── RAG Types ────────────────────────────────────────────────────


class RagResult(DataModel):
    """Result from a GraphRAG query operation."""

    answer: str
    retriever_result: RetrieverResult | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Ingestion Types ──────────────────────────────────────────────


class IngestionResult(DataModel):
    """Result from an ingestion pipeline run.

    ``metadata["extraction"]`` carries the per-chunk extraction report
    computed by the extraction strategy (see ``GraphData``):
    ``chunks_attempted``, ``chunks_skipped``, ``failed_chunks``,
    ``relation_failed_chunks`` and ``extraction_failed``. Read it to tell an
    empty document from one whose extraction calls failed or were cut short
    by the latency budget.
    """

    document_info: DocumentInfo = Field(default_factory=DocumentInfo)
    nodes_created: int = 0
    relationships_created: int = 0
    chunks_indexed: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class FinalizeResult(DataModel):
    """Result from ``GraphRAG.finalize()``.

    Aggregates counts from each post-ingestion step. Replaces the previous
    untyped ``dict[str, Any]`` so callers get IDE autocomplete and mypy
    enforcement on field access.
    """

    null_stubs_removed: int = 0
    entities_deduplicated: int = 0
    judge_calls: int = 0
    """Calls to the dedup judge: one per round, the first and each re-ask of
    the sets without a usable answer. ``judge_stats`` has the rest, with what
    the judge spent — ``LLMJudge``'s prompts in ``llm_calls``."""

    judge_stats: dict[str, int | str] = Field(default_factory=dict)
    dedup_pending: int = 0
    """Entities still pending a dedup check after this run.

    A check that did not complete — a failed judge call or lookup, an answer
    that was not a clean partition, a group held because one of its sets got no
    verdict, a merge an ``update()`` changed — leaves the entity pending, and
    the next ``finalize()`` checks it again.
    """

    dedup_unresolved: list[str] = Field(default_factory=list)
    """Entities dedup no longer retries: 3 judged runs gave no usable verdict.

    Left out of every candidate set and never merged automatically, so a
    model that keeps failing on one entity cannot hold up the rest. Each entry
    names the entity, the last reason, and the entities it was kept from being
    judged with. ``finalize(dedup_all=True)`` retries them.
    """

    dedup_collisions: list[str] = Field(default_factory=list)
    """Merges whose two entities held different values for one property.

    The value that stays is the judge's choice (``JudgeGroup.keep``) on a judged merge,
    otherwise the survivor's; the other is not lost — it is kept on the merged
    entity in ``<property>__dropped``, a list. Each entry names both values::

        "Tim Cook: born kept 1960 (judge), dropped 1961 from Timothy Cook"
    """

    dedup_merges_changed: int = 0
    """Planned merges skipped because an entity changed while the run applied
    them — deleted or re-keyed by ``update()``, renamed, or rewritten too often
    to read. Nothing was written for them; their groups are decided again on
    the next run."""

    descriptions_summarised: int = 0
    """Entities whose descriptions were replaced by one LLM summary: those
    holding more than five, after dedup."""

    description_summary_failures: list[str] = Field(default_factory=list)
    """Entities whose summary failed this run, each with its error. They keep
    their descriptions as they are, and the next ``finalize()`` tries again.
    ``"summary pass: <error>"`` when the pass itself failed, before or while
    it ran."""

    entities_embedded: int = 0
    relationships_embedded: int = 0
    chunks_named: int = 0
    """Chunks that had no ``name`` and were given ``"<document id> · chunk <index>"``.

    Zero on a second ``finalize()`` with nothing new, and when ``name_chunks`` is
    ``False``.
    """

    indexes: dict[str, bool] = Field(default_factory=dict)
    property_conflicts: list[str] = Field(default_factory=list)
    """One logical property supplied by more than one table, measured on the graph.

    Signing keeps every value — ``hr__grade`` and ``finance__grade`` — so this is
    not a failure and nothing was lost. Each entry names the property, the
    tables supplying it, how many entities hold a value from more than one of
    them and on how many of those the values differ::

        "Person.grade — supplied by finance.csv, hr.csv; 1 of 2 entities hold different values"

    Reported even when every value agrees, because the overlap is also the
    thing that makes a question ambiguous: asked for "the grade", a query has to
    pick a source, and it will pick one silently.

    Under signing this is one condition, not two. Before it, a second table
    overwriting a property was a *loss* and two tables offering the same answer
    was an *ambiguity*; now the first cannot happen, so only the ambiguity is
    left to report.
    """

    unresolved_references: dict[str, int] = Field(default_factory=dict)
    """Per label, reference stubs no source ever filled in.

    A ``Link`` writes its target on the promise that the table owning it will
    arrive. A stub still flagged at the end means it did not — the export was
    never loaded, or the keys do not match. The graph looks complete until a
    question needs the target's columns.
    """

    entities_without_a_name: dict[str, int] = Field(default_factory=dict)
    """Per label, mapped entities with no display name.

    Legitimate for a fact export keyed on a reading id, and identical in shape to
    a wrong ``name=`` column. Nothing without a name can join to prose, so it is
    worth seeing either way.
    """

    proposed_mappings: list[str] = Field(default_factory=list)
    """Tables running on a mapping nobody declared.

    Loaded without a ``TableMapping`` in the ontology, so the SDK proposed one —
    from the model, held to the measured columns, or failing that the file read
    as-is with no name column and so no join. The proposal is in the ontology
    and every later load uses it. Declare a ``TableMapping`` for the source to
    replace it, or ``drop_table()`` to remove it.
    """

    mapping_changed: list[str] = Field(default_factory=list)
    """Sources whose declared mapping differs from the one already stored.

    The stored mapping is replaced and any property it no longer declares is
    removed from the nodes. Reported so a change made by editing code, rather
    than deliberately, does not pass unnoticed.
    """

    stale_signed_properties: list[str] = Field(default_factory=list)
    """Signed properties left on an entity by a source that no longer mentions it.

    A re-sync, ``delete_document()`` and ``drop_table()`` all take a table's
    columns back from the rows it stopped listing, so on a graph this version
    wrote the list is empty. What it catches is a graph written before that
    retraction existed, or a cleanup interrupted before it ran: the entity
    survives -- another source still mentions it -- with the first source's
    values on it, belonging to nobody and reading as current.

    Reported rather than removed: the graph cannot tell "that source dropped the
    row" from "that source has not been reloaded yet", and guessing would delete
    live data. Non-empty here means re-load the named source, or accept that
    those values are historical.
    """

    probable_duplicates: list[str] = Field(default_factory=list)
    """Same-label entities that probably denote one thing and did not merge.

    Grouping is by canonical name, so two sources that spell a name in ways it
    does not unify, and that the judge did not merge, leave two nodes: an HR
    export's "Maya Ellison" and a
    board review's "M. Ellison" become two people, one holding her age and the
    other holding what she did. Every question needing both then comes back wrong
    while looking answered, and nothing used to say so.

    Not merged on a guess, because a merge in the graph cannot be undone. Fix
    the spelling in the source, which fixes it for good; the decision is yours
    or the judge's, never a threshold's. Non-empty here is a prompt to look at your data, not a
    failure.
    """

    unmerged_name_collisions: dict[str, list[str]] = Field(default_factory=dict)
    """Names that exist under more than one label, mapped to those labels.

    Never merged, deliberately: matching on name *and* label is what stops
    "Apple" the company joining "Apple" the fruit. But it is also the fingerprint
    of an ingest-order mistake — a document read before a mapping was declared
    has its entities labelled by guesswork, and a table declaring the same name
    under its own label can no longer join them. Non-empty here with
    ``entities_deduplicated == 0`` is the signature of that, and the fix is to
    declare mappings up front.

    Keyed by the name as it is spelled in the data, so it can be searched for.
    Entities are grouped for merging under a canonical form of the name — lower
    cased, legal suffixes dropped — which is an internal key and never appears
    here.
    """


class UpdateResult(IngestionResult):
    """Result from ``GraphRAG.update()``.

    Extends ``IngestionResult`` so callers can treat ingest and update
    results polymorphically.

    - ``no_op=True`` indicates the new content matched the stored
      ``Document.content_hash`` and no work was done.
    - ``replaced_existing=True`` indicates an existing document was
      found and replaced (in-place update or no-op). ``False`` means
      ``if_missing="ingest"`` fell through to a fresh ingest because
      the id was unknown.

    The document id is always available at ``document_info.uid``.
    """

    chunks_deleted: int = 0
    entities_deleted: int = 0
    no_op: bool = False
    replaced_existing: bool = False


class DeleteDocumentResult(DataModel):
    """Result from ``GraphRAG.delete_document()``.

    Reports which document was removed (``document_uid``) and the
    counts of chunks and orphan entities cleaned up. Field name
    matches ``DocumentInfo.uid`` for cross-result consistency.
    """

    document_uid: str
    chunks_deleted: int = 0
    entities_deleted: int = 0


T_BatchResult = TypeVar("T_BatchResult", bound=DataModel)


class BatchEntry(DataModel, Generic[T_BatchResult]):
    """One entry in a batch result — either a success or a failure.

    Wraps the per-file outcome of ``apply_changes()``. On success,
    ``result`` carries the typed payload. On failure, ``error`` carries
    the formatted message and ``error_type`` carries the exception
    class name (e.g. ``"DocumentNotFoundError"``) for programmatic
    branching without re-raising.

    Storing the error as a string instead of an ``Exception`` keeps the
    model JSON-serialisable and avoids ``arbitrary_types_allowed``,
    which would otherwise disable Pydantic validation for the entry.
    """

    result: T_BatchResult | None = None
    error: str | None = None
    error_type: str | None = None

    @property
    def is_success(self) -> bool:
        return self.error is None

    @classmethod
    def ok(cls, result: T_BatchResult) -> BatchEntry[T_BatchResult]:
        return cls(result=result)

    @classmethod
    def fail(cls, exc: BaseException) -> BatchEntry[T_BatchResult]:
        return cls(error=str(exc), error_type=type(exc).__name__)


class ApplyChangesResult(DataModel):
    """Aggregate result from ``GraphRAG.apply_changes()``.

    Each list aligns with the corresponding input list by index. Per-file
    failures are wrapped as ``BatchEntry`` with ``error`` set; the batch
    never raises. Callers branch on ``entry.is_success`` (or check
    ``entry.error_type`` for specific failures).

    A table in ``added`` or ``modified`` is reported in the same result type
    as a prose file, with the structured counts -- ``records``, ``entities``,
    ``references``, ``edges`` -- in ``result.metadata``.
    Relationship-only tables use the same wrapper, with their relationship and
    endpoint counts in ``result.metadata``; ``document_info`` identifies the
    source, not a persisted Document node.
    """

    added: list[BatchEntry[IngestionResult]] = Field(default_factory=list)
    modified: list[BatchEntry[UpdateResult]] = Field(default_factory=list)
    deleted: list[BatchEntry[DeleteDocumentResult]] = Field(default_factory=list)


# ── Enums ────────────────────────────────────────────────────────


class SearchType(str, Enum):
    """Type of search operation."""

    VECTOR = "vector"
    FULLTEXT = "fulltext"
    HYBRID = "hybrid"


# ── Deprecation aliases ──────────────────────────────────────────
#
# These older names were used prior to the v1.2.x ontology vocabulary rename
# (commit 363a53d). We keep them importable so existing code keeps working,
# but every access emits a ``DeprecationWarning`` pointing at the new name.
# Once downstream callers have migrated we can drop this shim.

_LEGACY_MODEL_ALIASES: dict[str, str] = {
    "GraphSchema": "Ontology",
    "EntityType": "Entity",
    "RelationType": "Relation",
    "PropertyType": "Attribute",
}


def __getattr__(name: str) -> Any:  # PEP 562
    if name in _LEGACY_MODEL_ALIASES:
        import warnings

        new_name = _LEGACY_MODEL_ALIASES[name]
        warnings.warn(
            f"`{name}` has been renamed to `{new_name}` (graphrag_sdk v1.2+). "
            f"Update your imports — the alias will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return globals()[new_name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
