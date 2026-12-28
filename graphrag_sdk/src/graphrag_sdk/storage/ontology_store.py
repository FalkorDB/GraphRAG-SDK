"""Persistent ontology storage in a dedicated FalkorDB graph.

The ontology lives in a separate FalkorDB graph named ``<data_graph>__ontology``
and is the **anchor** for the working ontology:

- **Always-on**: every :py:class:`GraphRAG` has exactly one ontology graph,
  created lazily on first use, dropped on ``delete_all()``.
- **Single source of truth**: retrieval, ``get_ontology()``, and any
  cross-process worker all read from the same graph.
- **Ingest path is constrained**. :py:meth:`register` admits:
    - new entity / relation labels with their declared properties and patterns,
    - re-declarations of existing labels with the *same* properties / patterns
      (or a strict subset — treated as "use the persisted definition"),
    - new properties / patterns on an existing label that **holds no data**
      yet (no node, or no edge, of that label in the data graph) — nothing
      can fall out of line with them. The default seed's bare labels are
      the usual case.

  It refuses:
    - **type contradictions** on existing properties
      (:py:class:`OntologyContradictionError`), and
    - **modifications** to existing labels that hold data — adding
      properties or patterns (:py:class:`OntologyModificationNotAllowedError`).

  The latter goes through the ontology-evolution API instead: for an
  entity, ``add_attribute`` declares the attribute and fills it in from the
  existing chunks; for a relation, ``add_relation_pattern`` declares a
  pattern, populated by ``backfill_relation_pattern``. Relation attributes
  have no evolution operation yet.

The ontology graph **accumulates new labels** across ingest passes, but it is
not free-form additive: labels that hold data are frozen by
:py:meth:`register` to keep the ontology and the data graph aligned.

Users who want a curated, declarative ontology (descriptions, future flags,
properties not yet observed in the data) supply an ``ontology`` to
``GraphRAG``; it gets registered into the ontology graph on first connection.
JSON import/export via :py:meth:`Ontology.save_to_file` / ``from_file`` is a
review / version-control bridge — the ontology graph is the canonical copy.

On-graph shape
--------------
Three node types, connected like a schema diagram::

    (:Entity   {label, description})
    (:Relation {label, description})
    (:Property {label, type, description, structured})

    (:Entity)-[:HAS_PROPERTY]->(:Property)
    (:Relation)-[:SOURCE]->(:Entity)
    (:Relation)-[:TARGET]->(:Entity)
    (:Relation)-[:HAS_PROPERTY]->(:Property)

A relation with N declared patterns materialises as N ``Relation`` nodes (one
per ``(src, tgt)`` triple), each carrying its own ``SOURCE``/``TARGET`` /
``HAS_PROPERTY`` edges. A relation declared without patterns (open mode)
materialises as a single ``Relation`` node with no ``SOURCE`` / ``TARGET``
edges. ``Property`` nodes are scoped to the specific owner that declares
them — no sharing across labels.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from graphrag_sdk.core.connection import FalkorDBConnection, is_missing_graph_error
from graphrag_sdk.core.exceptions import DatabaseError, FalkorDBVersionError
from graphrag_sdk.core.models import (
    Attribute,
    Entity,
    Ontology,
    Relation,
    reject_reserved_labels,
)
from graphrag_sdk.core.tables import (
    Column,
    EndpointMapping,
    Link,
    RelationshipMapping,
    TableMapping,
)
from graphrag_sdk.utils.cypher import sanitize_cypher_label

OwnerKind = Literal["entity", "relation"]
DescriptionKind = Literal["entity", "relation", "entity_property", "relation_property"]

logger = logging.getLogger(__name__)

# Several :Relation nodes share a label, one per (source, target) pattern, and
# where they disagree the first one created wins. Node ids cannot tell which
# that is — FalkorDB reuses the ids of deleted nodes — so each Relation is
# stamped when it is created. Nodes written before the stamp existed have none
# and sort first, which is right: they predate every stamped node.
_STAMP_NEW_RELATION = "ON CREATE SET r.created_at = timestamp()"
_RELATION_AGE = "coalesce(r.created_at, 0), id(r)"


def _is_database_failure(exc: BaseException) -> bool:
    """Whether a read failed at the database: unreachable, timed out, refused,
    or cut short by a schema change.

    What ``load(strict=True)`` raises. Any other exception (from a stand-in
    connection in a test, say) still reads as an empty store, as before.
    """
    failures: list[type[BaseException]] = [OSError, DatabaseError]
    try:
        from redis.exceptions import RedisError

        failures.append(RedisError)
    except ImportError:  # pragma: no cover - redis ships with falkordb
        pass
    try:
        # The driver raises this, after refreshing its view, when another
        # writer changed the graph's schema during the read; the read did
        # not complete, so it is no evidence of an empty store.
        from falkordb.exceptions import SchemaVersionMismatchException

        failures.append(SchemaVersionMismatchException)
    except ImportError:  # pragma: no cover - the driver ships with the SDK
        pass
    return isinstance(exc, tuple(failures))


class OntologyContradictionError(ValueError):
    """Raised when an incoming ontology re-types an existing property.

    Re-typing (e.g., ``Person.age`` STRING → INTEGER) is rejected before any
    partial state is persisted, so downstream Cypher queries can never break
    silently because someone changed a property's type out from under them.
    """


class OntologyModificationNotAllowedError(ValueError):
    """Raised when an incoming ontology tries to MODIFY a label that holds data.

    The ingest path is intentionally constrained: it can add brand-new labels
    (with whatever attributes the user wants), re-declare existing labels
    *exactly* (or with a strict subset of their persisted properties / patterns),
    and add attributes / patterns to a label with no node or edge in the data
    graph yet. It cannot add them to a label that holds data: the existing
    nodes or edges would not have them.

    Declare the label without the additions, then, for an entity,
    ``rag.add_attribute`` declares the attribute and fills it in from the
    existing chunks; for a relation, ``rag.add_relation_pattern`` declares a
    pattern (populate it with ``rag.backfill_relation_pattern``). New
    attributes on a relation that holds data need ``await rag.delete_all()``
    and a re-ingest with the updated ontology. Declaring without the additions
    comes first: when the refused ontology was passed to ``GraphRAG(...)``,
    every call on that instance, ``add_attribute`` included, registers it
    again and is refused the same way.
    """


class OntologyStore:
    """Persists and loads :py:class:`Ontology` in a dedicated FalkorDB graph.

    Owns its own graph handle, derived from the data-graph connection's
    driver. Queries go directly to the FalkorDB driver and bypass the
    connection's retry / circuit-breaker — ontology operations are
    infrequent, idempotent, and tolerant of a single failure. That includes
    the read-only probes of the data graph named ``data_graph_name``, which
    ask whether a label already holds data.
    """

    ONTOLOGY_GRAPH_SUFFIX = "__ontology"

    def __init__(self, connection: FalkorDBConnection, data_graph_name: str) -> None:
        self._conn = connection
        self._data_graph_name = data_graph_name
        self._graph_name = f"{data_graph_name}{self.ONTOLOGY_GRAPH_SUFFIX}"
        self._graph: Any | None = None
        self._data_graph: Any | None = None

    @property
    def graph_name(self) -> str:
        return self._graph_name

    def _ensure_graph(self) -> Any:
        if self._graph is not None:
            return self._graph
        self._graph = self._select_graph(self._graph_name)
        return self._graph

    def _ensure_data_graph(self) -> Any:
        # The store's own data graph, by name: the connection may be bound to
        # another graph, and the probe must ask the graph this ontology governs.
        if self._data_graph is not None:
            return self._data_graph
        self._data_graph = self._select_graph(self._data_graph_name)
        return self._data_graph

    def _select_graph(self, name: str) -> Any:
        self._conn._ensure_client()
        driver = self._conn._driver
        if driver is None:
            raise RuntimeError("FalkorDB driver not initialised on connection")
        return driver.select_graph(name)

    async def _query(
        self, cypher: str, params: dict[str, Any] | None = None, *, read_only: bool = False
    ) -> Any:
        # The connection refuses a FalkorDB too old before its first query;
        # this graph is queried through the driver, so it asks the same here,
        # or a refused server would get the ontology graph written first.
        await self._conn._check_server_version()
        graph = self._ensure_graph()
        if read_only:
            # GRAPH.QUERY on a missing key creates an empty graph, so a plain
            # load() would leave a "<graph>__ontology" key behind.
            return await graph.ro_query(cypher, params=params)
        return await graph.query(cypher, params=params)

    # ── Load ─────────────────────────────────────────────────────

    async def load(self, *, strict: bool = False) -> Ontology:
        """Read the ontology graph and reconstruct an :py:class:`Ontology`.

        Returns an empty ontology if the graph doesn't exist or introspection
        fails. Failure is logged at DEBUG so an unconfigured ``GraphRAG``
        instance doesn't emit warnings.

        With ``strict=True`` a read the database failed (unreachable, timed
        out, an error reply) raises instead; a graph that was never written is
        still an empty ontology. :py:meth:`register` reads that way: an
        unreadable store taken for an empty one would skip every check and let
        the writes retype stored properties.
        """
        try:
            ent_result = await self._query(
                # Every read below is ordered, so the result does not depend
                # on the order the engine lists rows in (FalkorDB 4.x and
                # 6.0.x differ). Node id gives a stable order but not creation
                # order — ids of deleted nodes are reused — so where several
                # Relation nodes describe one label and the first must win,
                # they are ordered by the creation stamp first.
                "MATCH (e:Entity) RETURN e.label AS label, e.description AS description "
                "ORDER BY id(e)",
                read_only=True,
            )
            ent_prop_result = await self._query(
                "MATCH (e:Entity)-[:HAS_PROPERTY]->(p:Property) "
                "RETURN e.label AS owner, p.label AS name, p.type AS type, "
                "p.description AS description, p.structured AS structured "
                "ORDER BY id(e), id(p)",
                read_only=True,
            )
            patterned_rel_result = await self._query(
                "MATCH (r:Relation)-[:SOURCE]->(s:Entity), (r)-[:TARGET]->(t:Entity) "
                "RETURN r.label AS rel_label, r.description AS description, "
                f"s.label AS src, t.label AS tgt ORDER BY {_RELATION_AGE}",
                read_only=True,
            )
            open_rel_result = await self._query(
                "MATCH (r:Relation) WHERE NOT (r)-[:SOURCE]->() "
                "RETURN r.label AS rel_label, r.description AS description "
                f"ORDER BY {_RELATION_AGE}",
                read_only=True,
            )
            rel_prop_result = await self._query(
                "MATCH (r:Relation)-[:HAS_PROPERTY]->(p:Property) "
                "RETURN r.label AS owner, p.label AS name, p.type AS type, "
                "p.description AS description, p.structured AS structured "
                f"ORDER BY {_RELATION_AGE}, id(p)",
                read_only=True,
            )
        except FalkorDBVersionError:
            raise
        except Exception as exc:
            if is_missing_graph_error(exc):  # never written: nothing declared yet
                return Ontology()
            if strict and _is_database_failure(exc):
                raise
            logger.debug("Ontology load failed (returning empty ontology): %s", exc)
            return Ontology()

        # A SEPARATE try/except, on purpose. The five queries above share one,
        # whose handler returns a bare Ontology() and logs at DEBUG — so a failure
        # in a table query placed up there would silently discard every entity and
        # relation as well, and say nothing at any visible level.
        table_rows: list[Any] = []
        column_rows: list[Any] = []
        link_rows: list[Any] = []
        # Bound out here with the others, not inside the try. Assigned only on the
        # success path, a failing table query raised UnboundLocalError out of
        # load() instead of the warning below -- taking the entities and relations
        # this separate handler exists to protect down with it.
        link_column_rows: list[Any] = []
        relationship_table_rows: list[Any] = []
        relationship_column_rows: list[Any] = []
        try:
            table_result = await self._query(
                "MATCH (t:TableMapping) RETURN t.source AS source, t.label AS label, "
                "t.key AS key, t.name AS name, t.standalone AS standalone, t.derived AS derived, "
                "t.description AS description ORDER BY id(t)",
                read_only=True,
            )
            column_result = await self._query(
                "MATCH (t:TableMapping)-[:MAPS_COLUMN]->(c:MappedColumn) "
                "RETURN t.source AS source, c.property AS property, c.column AS column, "
                "c.type AS type, c.description AS description, c.stored_as AS stored_as "
                "ORDER BY id(t), id(c)",
                read_only=True,
            )
            link_result = await self._query(
                "MATCH (t:TableMapping)-[:MAPS_LINK]->(l:MappedLink) "
                "RETURN t.source AS source, l.type AS type, l.to AS to, l.by AS by, "
                "l.name AS name, l.description AS description ORDER BY id(t), id(l)",
                read_only=True,
            )
            link_column_result = await self._query(
                "MATCH (t:TableMapping)-[:MAPS_LINK_COLUMN]->(c:MappedLinkColumn) "
                "RETURN t.source AS source, c.link_type AS link_type, c.link_by AS link_by, "
                "c.property AS property, c.column AS column, c.type AS type, "
                "c.description AS description, c.link_to AS link_to ORDER BY id(t), id(c)",
                read_only=True,
            )
            relationship_table_result = await self._query(
                "MATCH (t:RelationshipMapping) "
                "RETURN t.source AS source, t.start_entity AS start_entity, "
                "t.start_key AS start_key, t.start_column AS start_column, "
                "t.end_entity AS end_entity, t.end_key AS end_key, "
                "t.end_column AS end_column, t.type AS type, "
                "t.type_column AS type_column, t.allowed_types AS allowed_types, "
                "t.direction AS direction, t.missing_endpoint AS missing_endpoint, "
                "t.ambiguous_endpoint AS ambiguous_endpoint, t.description AS description",
                read_only=True,
            )
            relationship_column_result = await self._query(
                "MATCH (t:RelationshipMapping)-[:MAPS_COLUMN]->(c:MappedRelationshipColumn) "
                "RETURN t.source AS source, c.property AS property, c.column AS column, "
                "c.type AS type, c.description AS description",
                read_only=True,
            )
            table_rows = list(getattr(table_result, "result_set", None) or [])
            column_rows = list(getattr(column_result, "result_set", None) or [])
            link_rows = list(getattr(link_result, "result_set", None) or [])
            link_column_rows = list(getattr(link_column_result, "result_set", None) or [])
            relationship_table_rows = list(
                getattr(relationship_table_result, "result_set", None) or []
            )
            relationship_column_rows = list(
                getattr(relationship_column_result, "result_set", None) or []
            )
        except Exception as exc:
            if strict and _is_database_failure(exc):
                raise
            logger.warning(
                "Table mappings could not be loaded (entities and relations are unaffected): %s",
                exc,
            )

        def _rows(result: Any) -> list[Any]:
            rows = getattr(result, "result_set", None) or []
            return rows if isinstance(rows, list) else []

        # Entity properties, deduplicated per (owner, name)
        ent_props_by_owner: dict[str, dict[str, Attribute]] = {}
        for row in _rows(ent_prop_result):
            if not (isinstance(row, list) and len(row) >= 4 and row[0] and row[1]):
                continue
            owner, name, type_, desc = row[0], row[1], row[2], row[3]
            structured = bool(row[4]) if len(row) > 4 else False
            bucket = ent_props_by_owner.setdefault(owner, {})
            if name not in bucket:
                bucket[name] = Attribute(
                    name=name, type=type_ or "STRING", description=desc, structured=structured
                )

        entities = [
            Entity(
                label=row[0],
                description=row[1],
                properties=list(ent_props_by_owner.get(row[0], {}).values()),
            )
            for row in _rows(ent_result)
            if isinstance(row, list) and len(row) >= 2 and row[0]
        ]

        # Relation properties, deduplicated per (owner, name) across all
        # Relation nodes with the same label. ``structured`` is OR-ed across
        # those nodes: the flag is only ever raised, and the row order FalkorDB
        # returns them in is not guaranteed.
        rel_props_by_owner: dict[str, dict[str, Attribute]] = {}
        for row in _rows(rel_prop_result):
            if not (isinstance(row, list) and len(row) >= 4 and row[0] and row[1]):
                continue
            owner, name, type_, desc = row[0], row[1], row[2], row[3]
            structured = bool(row[4]) if len(row) > 4 else False
            bucket = rel_props_by_owner.setdefault(owner, {})
            seen = bucket.get(name)
            if seen is None:
                bucket[name] = Attribute(
                    name=name, type=type_ or "STRING", description=desc, structured=structured
                )
            elif structured and not seen.structured:
                bucket[name] = seen.model_copy(update={"structured": True})

        # Group patterned relations by label, collecting (src, tgt) pairs
        rel_by_label: dict[str, dict[str, Any]] = {}
        for row in _rows(patterned_rel_result):
            if not (isinstance(row, list) and len(row) >= 4 and row[0]):
                continue
            rel_label, description, src, tgt = row
            entry = rel_by_label.setdefault(rel_label, {"description": description, "patterns": []})
            if src and tgt:
                entry["patterns"].append((src, tgt))
            # The first pattern written holds the declared description; a later
            # pattern only fills a gap. Taking the last one let a table's
            # "<source> to <target>" fallback text replace what the user wrote.
            if description and not entry["description"]:
                entry["description"] = description

        # Open-mode relations (Relation node with no SOURCE edge)
        for row in _rows(open_rel_result):
            if not (isinstance(row, list) and len(row) >= 2 and row[0]):
                continue
            rel_label, description = row
            rel_by_label.setdefault(rel_label, {"description": description, "patterns": []})

        relations = [
            Relation(
                label=label,
                description=entry["description"],
                patterns=entry["patterns"],
                properties=list(rel_props_by_owner.get(label, {}).values()),
            )
            for label, entry in rel_by_label.items()
        ]
        return Ontology(
            entities=entities,
            relations=relations,
            tables=self._load_tables_sync(table_rows, column_rows, link_rows, link_column_rows),
            relationship_tables=self._load_relationship_tables_sync(
                relationship_table_rows, relationship_column_rows
            ),
        )

    # ── Register ─────────────────────────────────────────────────

    async def register(self, ontology: Ontology | None = None, **legacy: Any) -> Ontology:
        """Register ``ontology`` into the persisted ontology and return the union.

        The ingest path is constrained:

        - **New labels** — registered with their declared properties and
          (for relations) patterns.
        - **Existing labels that hold data** — the incoming declaration must
          be a subset of what's already persisted: the same property names,
          the same types, the same (or fewer) relation patterns. Re-declaring
          a label with no properties is fine; it just means "I know this
          label exists, use the persisted definition."
        - Trying to **add a property** (or a relation pattern) to an existing
          label that holds data →
          :py:class:`OntologyModificationNotAllowedError`. A label with no
          node or edge in the data graph yet may gain them.
        - Trying to **change the type** of an existing property →
          :py:class:`OntologyContradictionError`.

        Both errors are raised before any partial state is persisted.

        .. deprecated:: 1.2
            Passing the ``schema=`` keyword argument is deprecated; use
            ``ontology=`` (or pass positionally) instead.
        """
        if "schema" in legacy:
            import warnings

            legacy_schema = legacy.pop("schema")
            if legacy:
                raise TypeError(f"register() got unexpected keyword arguments: {sorted(legacy)}")
            if ontology is not None:
                raise TypeError(
                    "OntologyStore.register() received both `ontology=` and "
                    "`schema=`. Use `ontology=` only; `schema=` is deprecated."
                )
            warnings.warn(
                "The `schema=` keyword argument on OntologyStore.register() has "
                "been renamed to `ontology=` (graphrag_sdk v1.2+). Update your "
                "call site — the alias will be removed in a future release.",
                DeprecationWarning,
                stacklevel=2,
            )
            ontology = legacy_schema
        elif legacy:
            raise TypeError(f"register() got unexpected keyword arguments: {sorted(legacy)}")

        if ontology is None:
            raise TypeError("register() missing required argument: 'ontology'")
        # ``tables`` counts: an ontology carrying only mappings is not empty, and
        # returning early here would silently discard every one of them.
        if (
            not ontology.entities
            and not ontology.relations
            and not ontology.tables
            and not ontology.relationship_tables
        ):
            return await self.load()

        # Refuse ``Document``/``Chunk`` before anything is persisted: a stored
        # reserved label would make every later ingest fail mid-pipeline.
        reject_reserved_labels(e.label for e in ontology.entities)

        existing = await self.load(strict=True)
        self._check_no_contradictions(existing, ontology)
        await self._check_no_modifications_to_existing(existing, ontology)
        self._check_no_signature_collision(existing, ontology)
        self._check_one_key_per_label(existing, ontology)

        for et in ontology.entities:
            await self._upsert_entity_type(et)
        stored_relations = {r.label: r for r in existing.relations}
        for rt in ontology.relations:
            prior = stored_relations.get(rt.label)
            if prior is None:
                await self._upsert_relation_type(rt)
            else:
                await self._extend_relation_type(rt, prior)
        for mapping in ontology.tables:
            await self._upsert_table_mapping(mapping)
        for relationship_mapping in ontology.relationship_tables:
            await self._upsert_relationship_mapping(relationship_mapping)

        return await self.load()

    @staticmethod
    def _check_no_signature_collision(existing: Ontology, incoming: Ontology) -> None:
        """Refuse a mapping whose signature a *different, already stored* source owns.

        ``Ontology._refuse_colliding_signatures`` is a pydantic validator, so it
        only ever sees the tables of the one object being built. Two sources
        registered in separate calls — ``/exports/2026-01/hr.csv`` then
        ``/exports/2026-02/hr.csv``, both signing ``hr`` — never meet inside a
        single Ontology and so never reach it.

        That left a trap worse than the overwrite it was meant to prevent: the
        second mapping was written, and every subsequent ``load()`` then built an
        Ontology holding both and raised, so a brand-new ``GraphRAG`` on that
        graph could not start. Checked here, against what is already stored and
        before the first write, the graph stays loadable and the caller gets an
        error naming both paths.
        """
        existing_table_sources = {mapping.source for mapping in existing.tables}
        existing_relationship_sources = {mapping.source for mapping in existing.relationship_tables}
        crossed = [
            mapping.source
            for mapping in incoming.tables
            if mapping.source in existing_relationship_sources
        ]
        crossed.extend(
            mapping.source
            for mapping in incoming.relationship_tables
            if mapping.source in existing_table_sources
        )
        if crossed:
            raise OntologyContradictionError(
                f"{crossed[0]!r} is already registered under the other structured "
                "mapping kind; one source cannot be both entity-anchored and "
                "relationship-only"
            )

        for stored, declared in (
            (
                [*existing.tables, *existing.relationship_tables],
                [*incoming.tables, *incoming.relationship_tables],
            ),
        ):
            owner = {m.signature: m.source for m in stored}
            incoming_signatures = [(m.signature, m.source) for m in declared]
            for signature, source in incoming_signatures:
                prior = owner.get(signature)
                if prior is not None and prior != source:
                    raise OntologyContradictionError(
                        f"{source!r} and the already-registered {prior!r} both reduce "
                        f"to the property signature {signature!r}. Every property a "
                        f"source writes is stored as '<signature>__<property>', so these would "
                        f"share one namespace and overwrite each other. The signature is the "
                        f"file's basename, so give one of them a distinct filename "
                        f"(for example {signature}_2026_02.csv)."
                    )

    @staticmethod
    def _check_one_key_per_label(existing: Ontology, incoming: Ontology) -> None:
        """Refuse a Link to a label that two tables key by different columns.

        A ``Link`` finds its target by the label's unsigned ``entity_key`` — the
        one slot every table writing the label fills. Two tables keying
        ``Person`` by ``employee_id`` and by ``contact_id`` put two id spaces in
        that slot: a person in both exports is keyed by whichever loaded last,
        and ``Link(to="Person", by="lead_id")`` was measured landing on Maya or
        on a placeholder by ingest order, with nothing reported.

        The two tables on their own are fine, and are the point: each row is
        found again by the key as its own table signs it, and a person in both
        exports is one node holding both keys. What cannot be told is which id
        space a foreign key means, so a label keyed two ways is refused as a
        Link target — whichever declaration completes the shape, the second key
        or the link. A mapping replacing its own stored version is read once.
        """
        merged = {m.source: m for m in existing.tables}
        merged.update({m.source: m for m in incoming.tables})
        keys: dict[str, dict[str, str]] = {}
        for mapping in merged.values():
            keys.setdefault(mapping.label, {}).setdefault(mapping.key_column, mapping.source)
        for mapping in merged.values():
            for link in mapping.links:
                by_column = keys.get(link.to, {})
                if len(by_column) < 2:
                    continue
                keyed = " and ".join(
                    f"{column!r} ({source})" for column, source in sorted(by_column.items())
                )
                raise OntologyContradictionError(
                    f"{link.to!r} is keyed by {keyed}, and {mapping.source!r} links to it by "
                    f"{link.by!r}. A Link finds its target by the label's key, so a label a "
                    f"Link points at has one key. Either key both tables by one column, or "
                    f"give the rows the link means a label of their own."
                )

    @staticmethod
    def _check_no_contradictions(existing: Ontology, incoming: Ontology) -> None:
        """Raise :py:class:`OntologyContradictionError` on any type re-declaration."""
        existing_ent_types: dict[tuple[str, str], str] = {
            (e.label, p.name): p.type for e in existing.entities for p in e.properties
        }
        for et in incoming.entities:
            for p in et.properties:
                prior = existing_ent_types.get((et.label, p.name))
                if prior is not None and prior != p.type:
                    raise OntologyContradictionError(
                        f"Property '{et.label}.{p.name}' is already registered as "
                        f"{prior}; refusing to redefine as {p.type}. Type changes "
                        f"on existing properties are not supported via the ingest "
                        f"path; drop the data graph and start fresh if you need to."
                    )

        existing_rel_types: dict[tuple[str, str], str] = {
            (r.label, p.name): p.type for r in existing.relations for p in r.properties
        }
        for rt in incoming.relations:
            for p in rt.properties:
                prior = existing_rel_types.get((rt.label, p.name))
                if prior is not None and prior != p.type:
                    raise OntologyContradictionError(
                        f"Property '{rt.label}.{p.name}' (on relation) is already "
                        f"registered as {prior}; refusing to redefine as {p.type}."
                    )

    async def _holds_data(self, kind: str, label: str) -> bool:
        """Whether the data graph has a node (or edge) of this ontology label.

        Read-only and stops at the first match. A data graph that was never
        written (a new graph, whose ontology the default seed already filled)
        holds nothing; FalkorDB says so as "Invalid graph operation on empty
        key". Any other failure is raised as it is: the answer is unknown,
        nothing has been written yet, and a timeout or an unreachable server
        must not be reported as "this label holds data".
        """
        safe = sanitize_cypher_label(label)
        if kind == "entity":
            queries = [(f"MATCH (n:`{safe}`) RETURN 1 LIMIT 1", None)]
        else:
            # Extraction and relationship tables both store a relation as
            # RELATES edges named by ``rel_type``, so that probe goes first; a
            # typed edge of the relation's own type exists only once
            # backfill_relation_pattern (or a rename) has written one. Two
            # queries rather than one ``OR``, so each can stop at its first
            # row; with no index on ``rel_type``, a relation that has no edge
            # still costs a read of every RELATES edge. Both start and end at
            # entity nodes: the SDK's own structure edges (Document PART_OF
            # Chunk, NEXT_CHUNK, MENTIONED_IN) carry names a declared relation
            # can have too (PART_OF is a default relation type), and are not
            # that relation's data.
            queries = [
                (
                    "MATCH (:__Entity__)-[r:RELATES]->(:__Entity__) "
                    "WHERE r.rel_type = $label RETURN 1 LIMIT 1",
                    {"label": label},
                ),
            ]
            # A relation that is itself named RELATES would match every
            # relationship the SDK writes; its own edges are the RELATES edges
            # whose rel_type names it, which the probe above already finds.
            if safe != "RELATES":
                queries.append(
                    (f"MATCH (:__Entity__)-[r:`{safe}`]->(:__Entity__) RETURN 1 LIMIT 1", None)
                )
        await self._conn._check_server_version()
        data_graph = self._ensure_data_graph()
        for cypher, params in queries:
            try:
                result = await data_graph.ro_query(cypher, params=params)
            except Exception as exc:
                if is_missing_graph_error(exc):
                    return False
                raise
            if getattr(result, "result_set", None):
                return True
        return False

    async def _check_no_modifications_to_existing(
        self, existing: Ontology, incoming: Ontology
    ) -> None:
        """Raise :py:class:`OntologyModificationNotAllowedError` when incoming
        tries to add new properties / patterns to a label that's already
        registered and holds data. New labels are unaffected.

        Subset re-declarations are allowed: an existing label may appear in
        the incoming ontology with fewer (or zero) properties — that's treated
        as "use the persisted definition" rather than "remove things."

        A stored label with no node (or edge) in the data graph has nothing
        for a new attribute or pattern to fall out of line with, so it may
        gain them: the default seed's bare ``Event`` can become the ``Event``
        a first ontology declares. The data graph is asked only about a label
        the declaration adds to, and the first label that holds data ends
        the check.
        """
        existing_ent_by_label = {e.label: e for e in existing.entities}
        for et in incoming.entities:
            prior_et = existing_ent_by_label.get(et.label)
            if prior_et is None:
                continue
            prior_prop_names = {p.name for p in prior_et.properties}
            new_prop_names = {p.name for p in et.properties} - prior_prop_names
            if new_prop_names and await self._holds_data("entity", et.label):
                raise OntologyModificationNotAllowedError(
                    f"Refusing to add new attribute(s) {sorted(new_prop_names)} "
                    f"to existing label '{et.label}', which already holds data: "
                    f"its nodes would not have them. Declare '{et.label}' without "
                    f"them, then add each with "
                    f"`await rag.add_attribute('{et.label}', ...)`, which also "
                    f"fills it in on existing nodes; or `await rag.delete_all()` "
                    f"and re-ingest with the updated ontology."
                )

        existing_rel_by_label = {r.label: r for r in existing.relations}
        for rt in incoming.relations:
            prior_rt = existing_rel_by_label.get(rt.label)
            if prior_rt is None:
                continue
            prior_prop_names = {p.name for p in prior_rt.properties}
            new_prop_names = {p.name for p in rt.properties} - prior_prop_names
            prior_patterns = set(prior_rt.patterns)
            new_patterns = set(rt.patterns) - prior_patterns
            if (new_prop_names or new_patterns) and await self._holds_data("relation", rt.label):
                diffs: list[str] = []
                if new_prop_names:
                    diffs.append(f"new properties {sorted(new_prop_names)}")
                if new_patterns:
                    diffs.append(f"new patterns {sorted(new_patterns)}")
                raise OntologyModificationNotAllowedError(
                    f"Refusing to add {' and '.join(diffs)} to existing relation "
                    f"'{rt.label}', which already holds data. Declare it without "
                    f"them; a new pattern then goes through "
                    f"`await rag.add_relation_pattern(...)`, and new relation "
                    f"attributes need `await rag.delete_all()` and a re-ingest "
                    f"with the updated ontology."
                )

    async def _upsert_entity_type(self, et: Entity) -> None:
        """Upsert an ``:Entity`` node + its ``:Property`` children.

        Each declared attribute becomes a separate ``:Property`` node attached
        via ``HAS_PROPERTY``. Property nodes are scoped to this entity (the
        MERGE pattern includes the owning edge), so ``Person.age`` and
        ``Mountain.age`` are distinct nodes — there's no accidental sharing
        across labels.
        """
        await self._query(
            "MERGE (e:Entity {label: $label}) "
            "SET e.description = coalesce($description, e.description)",
            {"label": et.label, "description": et.description},
        )
        for prop in et.properties:
            await self._upsert_entity_property(et.label, prop)

    async def _upsert_entity_property(self, entity_label: str, prop: Attribute) -> None:
        await self._query(
            "MATCH (e:Entity {label: $owner}) "
            "MERGE (e)-[:HAS_PROPERTY]->(p:Property {label: $name}) "
            "SET p.type = $type, "
            "p.description = coalesce($description, p.description), "
            # Sticky: a property a table owns stays owned even if a later
            # prose-side declaration mentions it without the flag.
            "p.structured = (coalesce(p.structured, false) OR $structured)",
            {
                "owner": entity_label,
                "name": prop.name,
                "type": prop.type,
                "description": prop.description,
                "structured": bool(prop.structured),
            },
        )

    @staticmethod
    def _load_tables_sync(
        table_rows: list[Any],
        column_rows: list[Any],
        link_rows: list[Any],
        link_column_rows: list[Any],
    ) -> list[TableMapping]:
        """Rebuild the declared mappings from their four result sets.

        Rows are guarded on length and on the fields that identify them, the same
        way the entity and relation blocks are: a graph written by an older
        version simply has no ``:TableMapping`` nodes, and a partial row is
        skipped rather than raising.

        Read defensively in two more ways, because this is what every entry point
        goes through and a graph it cannot read is a graph nothing can open:

        - a row that repeats — a second ``:TableMapping`` node for one source,
          or the same link listed under both — is read once. Concurrent first
          writers could leave such a graph behind before the upsert learned to
          collapse them, and a load that raised on it stayed unopenable until
          ``delete_all()``;
        - a mapping whose rows do not add up to a valid ``TableMapping`` is
          logged and left out, rather than taking the entities and relations down
          with it. The next registration of that source writes it whole again.
        """
        columns_by_source: dict[str, dict[str, Column]] = {}
        stored_as_by_source: dict[str, dict[str, str]] = {}
        for row in column_rows:
            if not (isinstance(row, list) and len(row) >= 4 and row[0] and row[1] and row[2]):
                continue
            columns_by_source.setdefault(row[0], {})[row[1]] = Column(
                name=row[2],
                type=row[3] or "STRING",
                description=row[4] if len(row) > 4 else None,
            )
            if len(row) > 5 and row[5]:
                stored_as_by_source.setdefault(row[0], {})[row[1]] = row[5]

        # (source, link type, link to, link by) -> {property: Column}. A column
        # stored before ``link_to`` existed is filed under ``None`` and matched on
        # type and column alone, as it was written.
        link_columns: dict[tuple[str, str, str | None, str], dict[str, Column]] = {}
        for row in link_column_rows:
            if not (
                isinstance(row, list) and len(row) >= 6 and row[0] and row[1] and row[2] and row[3]
            ):
                continue
            link_to = row[7] if len(row) > 7 and row[7] else None
            link_columns.setdefault((row[0], row[1], link_to, row[2]), {})[row[3]] = Column(
                name=row[4],
                type=row[5] or "STRING",
                description=row[6] if len(row) > 6 else None,
            )

        # Keyed by what identifies a link, so a link the graph lists twice is one.
        # Sorted on the same key when read out, so the declaration a process
        # loads does not depend on the order the server returned the rows in —
        # measured as an unchanged file re-syncing in about half of fresh
        # processes, because the two link orders derived two different
        # fingerprints.
        links_by_source: dict[str, dict[tuple[str, str, str], Link]] = {}
        for row in link_rows:
            # ``by`` too: Link() refuses an empty one, and this runs outside the
            # handler that turns a broken table row into a skipped one.
            if not (
                isinstance(row, list) and len(row) >= 4 and row[0] and row[1] and row[2] and row[3]
            ):
                continue
            source, link_type, link_to, link_by = row[0], row[1], row[2], row[3]
            identity = (link_type, link_to, link_by)
            bucket = links_by_source.setdefault(source, {})
            if identity in bucket:
                continue
            columns = link_columns.get((source, link_type, link_to, link_by))
            if columns is None:
                columns = link_columns.get((source, link_type, None, link_by), {})
            bucket[identity] = Link(
                type=link_type,
                to=link_to,
                by=link_by,
                name=row[4] if len(row) > 4 else None,
                properties=dict(columns),
                description=row[5] if len(row) > 5 else None,
            )

        mappings: dict[str, TableMapping] = {}
        for row in table_rows:
            if not (isinstance(row, list) and len(row) >= 3 and row[0] and row[1] and row[2]):
                continue
            source = row[0]
            if source in mappings:
                logger.warning(
                    "The ontology graph holds more than one mapping for %r; the first was "
                    "read and the rest ignored. Registering the mapping again collapses them.",
                    source,
                )
                continue
            links = links_by_source.get(source, {})
            try:
                mappings[source] = TableMapping(
                    source=source,
                    label=row[1],
                    key=row[2],
                    name=row[3] if len(row) > 3 else None,
                    properties=dict(columns_by_source.get(source, {})),
                    links=[links[identity] for identity in sorted(links)],
                    standalone=bool(row[4]) if len(row) > 4 else False,
                    derived=bool(row[5]) if len(row) > 5 else False,
                    description=row[6] if len(row) > 6 else None,
                    stored_as=dict(stored_as_by_source.get(source, {})),
                )
            except ValueError as exc:  # MappingError included
                logger.warning(
                    "The stored mapping for %r could not be read and was left out of the "
                    "ontology (entities and relations are unaffected): %s. Registering it "
                    "again replaces what is stored.",
                    source,
                    exc,
                )
        return [mappings[source] for source in sorted(mappings)]

    @staticmethod
    def _load_relationship_tables_sync(
        table_rows: list[Any], column_rows: list[Any]
    ) -> list[RelationshipMapping]:
        columns_by_source: dict[str, dict[str, Column]] = {}
        for row in column_rows:
            if not (isinstance(row, list) and len(row) >= 4 and row[0] and row[1] and row[2]):
                continue
            columns_by_source.setdefault(row[0], {})[row[1]] = Column(
                name=row[2],
                type=row[3] or "STRING",
                description=row[4] if len(row) > 4 else None,
            )

        mappings: dict[str, RelationshipMapping] = {}
        for row in table_rows:
            if not (
                isinstance(row, list)
                and len(row) >= 13
                and all(row[index] for index in (0, 1, 2, 3, 4, 5, 6))
            ):
                continue
            source = row[0]
            if source in mappings:
                logger.warning(
                    "The ontology graph holds more than one relationship mapping for %r; "
                    "the first was read and the rest ignored.",
                    source,
                )
                continue
            try:
                mappings[source] = RelationshipMapping(
                    source=source,
                    start=EndpointMapping(entity=row[1], key=row[2], column=row[3]),
                    end=EndpointMapping(entity=row[4], key=row[5], column=row[6]),
                    type=row[7] or None,
                    type_column=row[8] or None,
                    allowed_types=list(row[9] or []),
                    properties=dict(columns_by_source.get(source, {})),
                    direction=row[10] or "OUTGOING",
                    missing_endpoint=row[11] or "error",
                    ambiguous_endpoint=row[12] or "error",
                    description=row[13] if len(row) > 13 else None,
                )
            except ValueError as exc:
                logger.warning(
                    "The stored relationship mapping for %r could not be read and was "
                    "left out of the ontology: %s",
                    source,
                    exc,
                )
        return [mappings[source] for source in sorted(mappings)]

    async def _upsert_relationship_mapping(self, mapping: RelationshipMapping) -> None:
        await self._query(
            "MERGE (t:RelationshipMapping {source: $source}) "
            "SET t.start_entity = $start_entity, t.start_key = $start_key, "
            "t.start_column = $start_column, t.end_entity = $end_entity, "
            "t.end_key = $end_key, t.end_column = $end_column, t.type = $type, "
            "t.type_column = $type_column, t.allowed_types = $allowed_types, "
            "t.direction = $direction, t.missing_endpoint = $missing_endpoint, "
            "t.ambiguous_endpoint = $ambiguous_endpoint, t.description = $description",
            {
                "source": mapping.source,
                "start_entity": mapping.start.entity,
                "start_key": mapping.start.key,
                "start_column": mapping.start.column,
                "end_entity": mapping.end.entity,
                "end_key": mapping.end.key,
                "end_column": mapping.end.column,
                "type": mapping.type,
                "type_column": mapping.type_column,
                "allowed_types": list(mapping.allowed_types),
                "direction": mapping.direction,
                "missing_endpoint": mapping.missing_endpoint,
                "ambiguous_endpoint": mapping.ambiguous_endpoint,
                "description": mapping.description,
            },
        )
        await self._query(
            "MATCH (t:RelationshipMapping {source: $source}) "
            "WITH t ORDER BY ID(t) WITH collect(t) AS all WHERE size(all) > 1 "
            "UNWIND all[1..] AS dup "
            "OPTIONAL MATCH (dup)-[:MAPS_COLUMN]->(c:MappedRelationshipColumn) "
            "DETACH DELETE c, dup",
            {"source": mapping.source},
        )
        await self._query(
            "MATCH (t:RelationshipMapping {source: $source})"
            "-[:MAPS_COLUMN]->(c:MappedRelationshipColumn) DETACH DELETE c",
            {"source": mapping.source},
        )
        for prop_name, column in mapping.typed_properties.items():
            await self._query(
                "MATCH (t:RelationshipMapping {source: $source}) "
                "MERGE (t)-[:MAPS_COLUMN]->(c:MappedRelationshipColumn {property: $prop}) "
                "SET c.column = $column, c.type = $type, c.description = $description",
                {
                    "source": mapping.source,
                    "prop": prop_name,
                    "column": column.name,
                    "type": column.type,
                    "description": column.description,
                },
            )

    async def _upsert_table_mapping(self, mapping: TableMapping) -> None:
        """Upsert a ``:TableMapping`` node and replace its children.

        A mapping cannot be one node: FalkorDB rejects a dict or a list-of-dicts
        as a property value (*"Property values can only be of primitive types or
        arrays of primitive types"*), so the declared columns and links are their
        own nodes — the same shape ``:Entity``/``:Property`` already uses.

        The children are **replaced, not merged**. A mapping is authoritative
        about its own shape, so a re-declaration that drops a column must drop it
        here too; otherwise the stored mapping and the user's code disagree and
        the diff that reports a change can never come out clean.

        ``:MappedColumn`` / ``:MappedLink`` rather than reusing ``:Property``,
        which belongs to entity and relation types. Distinct labels mean no
        existing query can pick these up by accident.
        """
        await self._query(
            "MERGE (t:TableMapping {source: $source}) "
            "SET t.label = $label, t.key = $key, t.name = $name, "
            "t.standalone = $standalone, t.derived = $derived, "
            "t.description = coalesce($description, t.description)",
            {
                "source": mapping.source,
                "label": mapping.label,
                "key": mapping.key,
                "name": mapping.name,
                "standalone": bool(mapping.standalone),
                "derived": bool(mapping.derived),
                "description": mapping.description,
            },
        )
        # MERGE is not atomic across concurrent writers: two processes that first
        # touch one graph together — two CI jobs, two workers — each miss the
        # other's node and create their own, and every later load() then reads
        # each child twice and refuses the mapping as self-contradictory. The
        # oldest node stays; the others go, children and all, before this
        # mapping's children are written under the one that remains.
        await self._query(
            "MATCH (t:TableMapping {source: $source}) "
            "WITH t ORDER BY ID(t) "
            "WITH collect(t) AS all "
            "WHERE size(all) > 1 "
            "UNWIND all[1..] AS dup "
            "OPTIONAL MATCH (dup)-[:MAPS_COLUMN|MAPS_LINK|MAPS_LINK_COLUMN]->(c) "
            "DETACH DELETE c, dup",
            {"source": mapping.source},
        )
        for child in ("MAPS_COLUMN", "MAPS_LINK", "MAPS_LINK_COLUMN"):
            await self._query(
                f"MATCH (t:TableMapping {{source: $source}})-[:{child}]->(c) DETACH DELETE c",
                {"source": mapping.source},
            )
        for prop_name, column in mapping.typed_properties.items():
            await self._query(
                "MATCH (t:TableMapping {source: $source}) "
                "MERGE (t)-[:MAPS_COLUMN]->(c:MappedColumn {property: $prop}) "
                "SET c.column = $column, c.type = $type, c.description = $description, "
                "c.stored_as = $stored_as",
                {
                    "source": mapping.source,
                    "stored_as": mapping.stored_as.get(prop_name),
                    "prop": prop_name,
                    "column": column.name,
                    "type": column.type,
                    "description": column.description,
                },
            )
        for link in mapping.links:
            # ``to`` is part of the identity. Two links by one column to two
            # labels are a legal declaration, and merging on type and column
            # alone stored only the second.
            await self._query(
                "MATCH (t:TableMapping {source: $source}) "
                "MERGE (t)-[:MAPS_LINK]->(l:MappedLink {type: $type, to: $to, by: $by}) "
                "SET l.name = $name, l.description = $description",
                {
                    "source": mapping.source,
                    "type": link.type,
                    "by": link.by,
                    "to": link.to,
                    "name": link.name,
                    "description": link.description,
                },
            )
            # A link's columns are hung off the TableMapping rather than off the
            # MappedLink, so the replace sweep above reaches them in one pass and
            # cannot orphan them. Keyed by the link they belong to, because one
            # table may declare several.
            for prop_name, column in link.typed_properties.items():
                await self._query(
                    "MATCH (t:TableMapping {source: $source}) "
                    "MERGE (t)-[:MAPS_LINK_COLUMN]->(c:MappedLinkColumn "
                    "{link_type: $link_type, link_to: $link_to, link_by: $link_by, "
                    "property: $prop}) "
                    "SET c.column = $column, c.type = $type, c.description = $description",
                    {
                        "source": mapping.source,
                        "link_type": link.type,
                        "link_to": link.to,
                        "link_by": link.by,
                        "prop": prop_name,
                        "column": column.name,
                        "type": column.type,
                        "description": column.description,
                    },
                )

    async def replace_table_mapping(self, mapping: TableMapping) -> None:
        """Overwrite the stored mapping for ``mapping.source``."""
        await self._upsert_table_mapping(mapping)

    async def drop_table_mapping(self, source: str) -> None:
        """Remove a stored table mapping and its column and link children.

        The mapping only; the entity and relation types it contributed stay,
        because another source or a document may be using them. The caller
        decides what to do about the properties the table wrote.
        """
        await self._query(
            "MATCH (t:TableMapping {source: $source}) "
            "OPTIONAL MATCH (t)-[:MAPS_COLUMN|MAPS_LINK|MAPS_LINK_COLUMN]->(c) "
            "DETACH DELETE c, t",
            {"source": source},
        )

    async def drop_relationship_mapping(self, source: str) -> None:
        """Remove a stored relationship-only mapping and its property children."""
        await self._query(
            "MATCH (t:RelationshipMapping {source: $source}) "
            "OPTIONAL MATCH (t)-[:MAPS_COLUMN]->(c:MappedRelationshipColumn) "
            "DETACH DELETE c, t",
            {"source": source},
        )

    async def _upsert_relation_type(self, rt: Relation) -> None:
        """Upsert one ``:Relation`` node per declared pattern.

        Each pattern materialises as a distinct ``:Relation`` node with
        ``SOURCE``/``TARGET`` edges to the relevant ``:Entity`` nodes. Each
        ``:Relation`` node carries its own ``HAS_PROPERTY`` edges to its
        ``:Property`` children — a small amount of duplication, but it keeps
        every pattern self-contained and the load query simple.

        An open-mode relation (no patterns) materialises as a single
        ``:Relation`` node with no ``SOURCE``/``TARGET`` edges.
        """
        if rt.patterns:
            for src, tgt in rt.patterns:
                await self._query(
                    "MERGE (s:Entity {label: $src}) "
                    "MERGE (t:Entity {label: $tgt}) "
                    "MERGE (s)<-[:SOURCE]-(r:Relation {label: $rel_label})-[:TARGET]->(t) "
                    f"{_STAMP_NEW_RELATION} "
                    "SET r.description = coalesce($description, r.description)",
                    {
                        "src": src,
                        "tgt": tgt,
                        "rel_label": rt.label,
                        "description": rt.description,
                    },
                )
                for prop in rt.properties:
                    await self._upsert_relation_property(rt.label, src, tgt, prop)
        else:
            await self._query(
                "MERGE (r:Relation {label: $rel_label}) "
                f"{_STAMP_NEW_RELATION} "
                "SET r.description = coalesce($description, r.description)",
                {"rel_label": rt.label, "description": rt.description},
            )
            for prop in rt.properties:
                await self._upsert_open_relation_property(rt.label, prop)

    async def _extend_relation_type(self, rt: Relation, prior: Relation) -> None:
        """Write a declaration of a relation the store already holds.

        Every ``:Relation`` node of the label ends up with every property the
        relation has, stored or declared now (``add_relation_property``, the
        step the evolution API uses), not only the patterns this declaration
        happens to name. Written per declared pattern instead, a property sat
        on some patterns only, and dropping one of those patterns later
        dropped it from the relation. Putting the stored properties back on
        every pattern also repairs a registration that failed half-way: its
        new pattern is already stored, so it no longer counts as new.
        A declaration without patterns means "the stored relation".
        """
        if rt.patterns:
            if rt.description is None and prior.description is not None:
                # load() reads a relation's description from its patterns
                # first, so a first pattern written without one would hide
                # the description an open-mode relation already has.
                rt = rt.model_copy(update={"description": prior.description})
            # MERGEs the declared patterns, their endpoint entities and the
            # declared properties on them, as for a new relation.
            await self._upsert_relation_type(rt)
        elif rt.description is not None:
            await self.set_description("relation", rt.label, rt.description)
        properties = {p.name: p for p in prior.properties}
        properties.update({p.name: p for p in rt.properties})
        for prop in properties.values():
            await self.add_relation_property(rt.label, prop)

    async def _upsert_relation_property(
        self, rel_label: str, src: str, tgt: str, prop: Attribute
    ) -> None:
        await self._query(
            "MATCH (s:Entity {label: $src})<-[:SOURCE]-(r:Relation {label: $rel_label})"
            "-[:TARGET]->(t:Entity {label: $tgt}) "
            "MERGE (r)-[:HAS_PROPERTY]->(p:Property {label: $name}) "
            "SET p.type = $type, "
            "p.description = coalesce($description, p.description), "
            # Sticky, as for entity properties: a link column a table signs
            # stays out of the extraction prompt after a reload.
            "p.structured = (coalesce(p.structured, false) OR $structured)",
            {
                "rel_label": rel_label,
                "src": src,
                "tgt": tgt,
                "name": prop.name,
                "type": prop.type,
                "description": prop.description,
                "structured": bool(prop.structured),
            },
        )

    async def _upsert_open_relation_property(self, rel_label: str, prop: Attribute) -> None:
        """Attach a Property to an open-mode Relation node (no SOURCE/TARGET)."""
        await self._query(
            "MATCH (r:Relation {label: $rel_label}) "
            "WHERE NOT (r)-[:SOURCE]->() "
            "MERGE (r)-[:HAS_PROPERTY]->(p:Property {label: $name}) "
            "SET p.type = $type, "
            "p.description = coalesce($description, p.description), "
            "p.structured = (coalesce(p.structured, false) OR $structured)",
            {
                "rel_label": rel_label,
                "name": prop.name,
                "type": prop.type,
                "description": prop.description,
                "structured": bool(prop.structured),
            },
        )

    # ── Evolution primitives (bypass register() strictness) ──────
    #
    # These lower-level methods are called by ``GraphRAG`` ontology-evolution
    # APIs (``rename_entity``, ``add_attribute``, ``drop_relation``, …). They
    # deliberately mutate already-registered labels in ways ``register()``
    # rejects, because the public ``GraphRAG`` methods are responsible for
    # keeping the data graph in lockstep (or for explicitly running a backfill
    # to populate new structure on existing data).

    async def _check_no_property_retype(
        self,
        owner_kind: OwnerKind,
        owner_label: str,
        attribute: Attribute,
    ) -> None:
        """Refuse to silently change the declared type of an existing property.

        Raised pre-write so a stray ``add_entity_property(... type="STRING")``
        on an existing INTEGER property doesn't silently retype the schema
        (and leave the data graph mistyped). To deliberately change a
        property's type, callers must go through
        ``GraphRAG.drop_attribute`` + ``GraphRAG.add_attribute`` with the
        new type — the LLM re-derives values from chunks, keeping the
        data and ontology aligned.
        """
        owner_lbl = "Entity" if owner_kind == "entity" else "Relation"
        result = await self._query(
            f"MATCH (o:{owner_lbl} {{label: $owner}})-[:HAS_PROPERTY]->"
            "(p:Property {label: $name}) "
            "RETURN p.type AS type LIMIT 1",
            {"owner": owner_label, "name": attribute.name},
        )
        rows = getattr(result, "result_set", None) or []
        if rows and rows[0] and rows[0][0] and rows[0][0] != attribute.type:
            raise OntologyContradictionError(
                f"Property '{owner_label}.{attribute.name}' is already registered "
                f"as {rows[0][0]}; refusing to redefine as {attribute.type}. "
                f"To change the type, call drop_attribute() then add_attribute() "
                f"with the new type — the LLM will re-derive values."
            )

    async def add_entity_property(self, entity_label: str, attribute: Attribute) -> None:
        """Attach a new ``Property`` node to an existing ``Entity``.

        Idempotent on identical re-declarations. Raises
        :py:class:`OntologyContradictionError` if the same property name
        already exists with a different type — the caller must explicitly
        ``GraphRAG.drop_attribute`` + ``GraphRAG.add_attribute`` with the
        new type to change a type. Description is coalesced (existing
        wins unless the caller supplies a non-null one).
        """
        await self._check_no_property_retype("entity", entity_label, attribute)
        await self._upsert_entity_property(entity_label, attribute)

    async def add_relation_property(self, rel_label: str, attribute: Attribute) -> None:
        """Attach a new ``Property`` node to every ``Relation`` node carrying
        ``rel_label`` — i.e. every pattern of that relation, plus the
        open-mode node if any.

        Mirrors how :py:meth:`_upsert_relation_type` lays out properties
        per-pattern, so the property appears uniformly across all patterns
        of the relation. Raises :py:class:`OntologyContradictionError` on
        type re-declaration (same semantics as
        :py:meth:`add_entity_property`).
        """
        await self._check_no_property_retype("relation", rel_label, attribute)
        await self._query(
            "MATCH (r:Relation {label: $rel_label}) "
            "MERGE (r)-[:HAS_PROPERTY]->(p:Property {label: $name}) "
            "ON CREATE SET p.type = $type "
            "SET p.description = coalesce($description, p.description), "
            "p.structured = (coalesce(p.structured, false) OR $structured)",
            {
                "rel_label": rel_label,
                "name": attribute.name,
                "type": attribute.type,
                "description": attribute.description,
                "structured": bool(attribute.structured),
            },
        )

    async def add_relation_pattern_node(
        self, rel_label: str, src: str, tgt: str, *, description: str | None = None
    ) -> None:
        """Add a new ``(src, tgt)`` pattern to an existing relation label.

        The source and target Entity nodes MUST already exist on the
        ontology graph — this method MATCHes them rather than MERGEing
        so a stray call with unknown labels is a silent no-op instead of
        creating phantom Entity nodes. The public facade
        (``GraphRAG.add_relation_pattern``) validates the endpoint
        labels before calling this primitive, so the no-op is unreachable
        from normal use.

        After the pattern node is created, copies properties from any
        existing sibling pattern node of the same relation label so the
        new pattern lines up with its siblings.
        """
        await self._query(
            "MATCH (s:Entity {label: $src}) "
            "MATCH (t:Entity {label: $tgt}) "
            "MERGE (s)<-[:SOURCE]-(r:Relation {label: $rel_label})-[:TARGET]->(t) "
            f"{_STAMP_NEW_RELATION} "
            "SET r.description = coalesce($description, r.description)",
            {"src": src, "tgt": tgt, "rel_label": rel_label, "description": description},
        )
        # Copy properties from any sibling pattern node, if one exists.
        # The MERGE above may have created a fresh Relation node; ensure
        # any properties declared on the original carry over to the new
        # pattern so retrieval-time prompts surface identical attrs.
        await self._query(
            "MATCH (existing:Relation {label: $rel_label})-[:HAS_PROPERTY]->(p:Property) "
            "MATCH (new:Relation {label: $rel_label})-[:SOURCE]->(s:Entity {label: $src}) "
            "MATCH (new)-[:TARGET]->(t:Entity {label: $tgt}) "
            "WHERE existing <> new "
            # One row per property name, taken from the oldest sibling: with a
            # row per sibling the last SET won, and which sibling came last was
            # the engine's row order.
            "WITH new, p ORDER BY coalesce(existing.created_at, 0), id(existing), id(p) "
            "WITH new, p.label AS name, collect(p) AS props "
            "WITH new, name, props[0] AS p, "
            "any(x IN props WHERE coalesce(x.structured, false)) AS structured "
            "MERGE (new)-[:HAS_PROPERTY]->(p2:Property {label: name}) "
            "SET p2.type = p.type, p2.description = p.description, "
            "p2.structured = (coalesce(p2.structured, false) OR structured)",
            {"rel_label": rel_label, "src": src, "tgt": tgt},
        )

    async def rename_entity_label(self, old: str, new: str) -> None:
        """Rename the ``:Entity`` label on the ontology graph.

        Only updates the ``label`` property on the ontology graph's
        ``:Entity`` node — the underlying data-graph rename is the
        caller's responsibility (handled by ``GraphRAG.rename_entity``).

        The table mappings that name the label follow it: a ``:TableMapping``
        whose rows are ``old`` and a ``:MappedLink`` pointing at ``old``. Left
        behind, the stored ontology would say ``entities=[new]`` and
        ``tables=[... -> old]``, which the validator refuses — and it refuses
        on every later ``load()``, so a rename that forgot them locked every
        entry point until ``delete_all()``.
        """
        await self._query(
            "MATCH (e:Entity {label: $old}) SET e.label = $new",
            {"old": old, "new": new},
        )
        await self._query(
            "MATCH (t:TableMapping {label: $old}) SET t.label = $new",
            {"old": old, "new": new},
        )
        await self._query(
            "MATCH (:TableMapping)-[:MAPS_LINK]->(l:MappedLink {to: $old}) SET l.to = $new",
            {"old": old, "new": new},
        )
        await self._query(
            "MATCH (:TableMapping)-[:MAPS_LINK_COLUMN]->(c:MappedLinkColumn {link_to: $old}) "
            "SET c.link_to = $new",
            {"old": old, "new": new},
        )
        await self._query(
            "MATCH (t:RelationshipMapping {start_entity: $old}) SET t.start_entity = $new",
            {"old": old, "new": new},
        )
        await self._query(
            "MATCH (t:RelationshipMapping {end_entity: $old}) SET t.end_entity = $new",
            {"old": old, "new": new},
        )

    async def rename_relation_label(self, old: str, new: str) -> None:
        """Rename the ``:Relation`` label on the ontology graph.

        Updates every ``:Relation`` node carrying this label (i.e. all
        declared patterns of the relation, plus the open-mode node if any).
        """
        await self._query(
            "MATCH (r:Relation {label: $old}) SET r.label = $new",
            {"old": old, "new": new},
        )

    async def rename_property_label(
        self,
        owner_kind: OwnerKind,
        owner_label: str,
        old_name: str,
        new_name: str,
    ) -> None:
        """Rename a property hanging off an Entity or every Relation node
        with the given label.

        Properties are scoped per-owner in the schema graph (one ``:Property``
        node per owner via the ``HAS_PROPERTY`` edge), so the MATCH pattern
        ensures we only touch the right node and never collide with
        same-named properties on a different owner.
        """
        owner_label_cypher = "Entity" if owner_kind == "entity" else "Relation"
        await self._query(
            f"MATCH (o:{owner_label_cypher} {{label: $owner}})-[:HAS_PROPERTY]->"
            "(p:Property {label: $old_name}) "
            "SET p.label = $new_name",
            {"owner": owner_label, "old_name": old_name, "new_name": new_name},
        )

    async def set_description(
        self,
        kind: DescriptionKind,
        label: str,
        description: str | None,
        *,
        owner_label: str | None = None,
    ) -> None:
        """Update the ``description`` on an Entity, Relation, or Property node.

        For ``kind in {"entity", "relation"}``, ``label`` identifies the
        node directly. For ``kind in {"entity_property", "relation_property"}``,
        ``label`` is the property name and ``owner_label`` MUST be passed —
        property nodes are scoped per owner so we always disambiguate.
        Setting ``description=None`` clears the description.
        """
        if kind == "entity":
            await self._query(
                "MATCH (e:Entity {label: $label}) SET e.description = $description",
                {"label": label, "description": description},
            )
        elif kind == "relation":
            await self._query(
                "MATCH (r:Relation {label: $label}) SET r.description = $description",
                {"label": label, "description": description},
            )
        elif kind in ("entity_property", "relation_property"):
            if owner_label is None:
                raise ValueError(f"set_description(kind='{kind}', ...) requires owner_label")
            owner_lbl = "Entity" if kind == "entity_property" else "Relation"
            await self._query(
                f"MATCH (o:{owner_lbl} {{label: $owner}})-[:HAS_PROPERTY]->"
                "(p:Property {label: $name}) "
                "SET p.description = $description",
                {"owner": owner_label, "name": label, "description": description},
            )
        else:
            raise ValueError(f"Unknown description kind: {kind}")

    async def drop_entity_property(self, entity_label: str, prop_name: str) -> None:
        """Remove a property declaration from an Entity in the ontology graph.

        DETACH DELETEs the ``:Property`` node scoped to this entity. Properties
        are owner-scoped so a same-named property on another entity is
        untouched.
        """
        await self._query(
            "MATCH (e:Entity {label: $owner})-[:HAS_PROPERTY]->(p:Property {label: $name}) "
            "DETACH DELETE p",
            {"owner": entity_label, "name": prop_name},
        )

    async def drop_relation_property(self, rel_label: str, prop_name: str) -> None:
        """Remove a property declaration from every Relation node with this label."""
        await self._query(
            "MATCH (r:Relation {label: $owner})-[:HAS_PROPERTY]->(p:Property {label: $name}) "
            "DETACH DELETE p",
            {"owner": rel_label, "name": prop_name},
        )

    async def drop_entity_label(self, label: str) -> None:
        """Remove an entity from the ontology graph entirely.

        Cascades:
        - Property nodes attached to this Entity → deleted.
        - Relation pattern nodes that referenced this Entity as SOURCE or
          TARGET → deleted along with their property children (the pattern is
          no longer expressible without one of its endpoints).
        """
        # Drop property children first (they're owner-scoped).
        await self._query(
            "MATCH (e:Entity {label: $label})-[:HAS_PROPERTY]->(p:Property) DETACH DELETE p",
            {"label": label},
        )
        # Drop Relation pattern nodes that pointed at this entity, and their
        # property children.  Two passes because the property children hang
        # off the Relation node, not the Entity.
        await self._query(
            "MATCH (r:Relation)-[:SOURCE|TARGET]->(e:Entity {label: $label}) "
            "OPTIONAL MATCH (r)-[:HAS_PROPERTY]->(p:Property) "
            "DETACH DELETE r, p",
            {"label": label},
        )
        await self._query(
            "MATCH (e:Entity {label: $label}) DETACH DELETE e",
            {"label": label},
        )

    async def drop_relation_label(self, label: str) -> None:
        """Remove a relation from the ontology graph entirely.

        Cascades all Relation pattern nodes carrying this label plus their
        property children.
        """
        await self._query(
            "MATCH (r:Relation {label: $label}) "
            "OPTIONAL MATCH (r)-[:HAS_PROPERTY]->(p:Property) "
            "DETACH DELETE r, p",
            {"label": label},
        )

    async def drop_relation_pattern_node(self, rel_label: str, src: str, tgt: str) -> None:
        """Remove a single ``(src, tgt)`` pattern of a relation.

        Other patterns of the same relation label are untouched.
        """
        await self._query(
            "MATCH (s:Entity {label: $src})<-[:SOURCE]-(r:Relation {label: $rel_label})"
            "-[:TARGET]->(t:Entity {label: $tgt}) "
            "OPTIONAL MATCH (r)-[:HAS_PROPERTY]->(p:Property) "
            "DETACH DELETE r, p",
            {"rel_label": rel_label, "src": src, "tgt": tgt},
        )

    # ── Clear ────────────────────────────────────────────────────

    async def clear(self) -> None:
        """Drop the ontology graph (``GRAPH.DELETE``). Idempotent.

        Called from ``GraphRAG.delete_all()`` so the ontology graph never
        outlives the data graph.
        """
        self._conn._ensure_client()
        from redis.asyncio import Redis

        redis: Redis = Redis(connection_pool=self._conn._pool)
        try:
            await redis.execute_command("GRAPH.DELETE", self._graph_name)
        except Exception as exc:
            msg = str(exc).lower()
            if "empty" in msg or "invalid" in msg or "key" in msg:
                logger.debug("Ontology graph '%s' already empty", self._graph_name)
            else:
                raise
        self._graph = None


# ── Deprecation aliases ──────────────────────────────────────────


def __getattr__(name: str):  # PEP 562
    if name == "SchemaModificationNotAllowedError":
        import warnings

        warnings.warn(
            "`SchemaModificationNotAllowedError` has been renamed to "
            "`OntologyModificationNotAllowedError` (graphrag_sdk v1.2+). "
            "Update your imports — the alias will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return OntologyModificationNotAllowedError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
