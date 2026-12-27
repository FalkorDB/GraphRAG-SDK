# GraphRAG SDK — Tools: graph queries behind the toolkit
# Parameterized Cypher only: caller values are never put into query text.
# Every query runs read-only (GRAPH.RO_QUERY) with a database timeout.

from __future__ import annotations

import logging
from typing import Any

from graphrag_sdk.core.connection import is_database_fault, is_missing_graph_error
from graphrag_sdk.core.exceptions import DatabaseError
from graphrag_sdk.storage import system_store
from graphrag_sdk.storage.graph_store import GraphStore
from graphrag_sdk.utils.cypher import cosine_distance, not_a_vector

logger = logging.getLogger(__name__)

#: Properties never returned to a caller: vectors and bulky bookkeeping —
#: among it the description's piece count, an earlier version's
#: ``descriptions`` list, the same text as the ``description`` every card
#: already shows, and a relationship's record of what each document said.
_BULKY_PROPS = frozenset(
    {
        "source_chunk_ids",
        "spans",
        "descriptions",
        "description_piece_count",
        "said_chunk_ids",
        "said_facts",
        "said_descriptions",
        "said_description_piece_counts",
    }
)
#: An entity card's properties also leave out what the card already shows or
#: what only the SDK reads: the bulky properties above, description, dedup
#: and table bookkeeping, and the extracted ``type`` (the card's label).
#: ``aliases`` stay: a question may use them.
_CARD_HIDDEN_PROPS = _BULKY_PROPS | frozenset(
    {
        "description_summarised",
        "merged_labels",
        "is_stub",
        "entity_key",
        "type",
        "mention_edge_count",
    }
)
_DROPPED_SUFFIX = "__dropped"
#: Longest entity description on a card; retrieval's entity section uses the same.
_MAX_CARD_DESCRIPTION_CHARS = 400
#: Keys of the SDK's ``__GraphRAGConfig__`` node (never shown).
_CONFIG_KEYS = frozenset({"sdk_version", "embedding_dimension"})
#: ``kind`` values of the SDK's ``__GraphRAGProcessing__`` records.
_PROCESSING_KINDS = frozenset(
    {
        system_store.RUN,
        system_store.PENDING,
        system_store.UNRESOLVED,
        system_store.DELETED,
        system_store.PLAN_HEADER,
        system_store.PLAN,
        system_store.PLAN_IDS,
    }
)
#: A list of at least this many numbers is treated as a vector and omitted.
VECTOR_MIN_LENGTH = 64
#: Longest string returned in one cell.
MAX_CELL_CHARS = 2000


class NoGraph:
    """The result of reading a graph that does not exist yet: no rows."""

    header: list[Any] = []
    result_set: list[Any] = []


async def graph_exists(store: Any) -> bool | None:
    """Whether the graph key exists: ``False`` only when FalkorDB says it was
    never written, ``None`` when another error leaves it unknown. Read-only,
    so asking never creates the graph."""
    try:
        await store.query_raw("RETURN 1", {}, read_only=True)
    except Exception as exc:
        return False if is_missing_graph_error(exc) else None
    return True


async def _read(store: Any, cypher: str, params: dict[str, Any] | None = None) -> Any:
    try:
        return await store.query_raw(cypher, params or {}, read_only=True)
    except Exception as exc:
        if is_missing_graph_error(exc):
            return NoGraph()
        raise


def _rows(result: Any) -> list[Any]:
    return list(getattr(result, "result_set", None) or [])


# ── Values ───────────────────────────────────────────────────────


def _is_vector(value: Any) -> bool:
    return (
        isinstance(value, list | tuple)
        and len(value) >= VECTOR_MIN_LENGTH
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
    )


def _is_system_map(value: dict) -> bool:
    """Whether a property map (``properties(n)``, ``n {.*}``) is a system node's.

    The guard rejects system labels named in the query, but a label built at
    run time slips past it, so their maps are recognised by shape: no entity
    ``name``, and the config node's keys or a processing record's ``kind``.
    """
    if "name" in value:
        return False
    if _CONFIG_KEYS & set(value):
        return True
    kind = value.get("kind")
    return isinstance(kind, str) and kind in _PROCESSING_KINDS


def _public_labels(labels: Any) -> list[str]:
    return [str(lbl) for lbl in labels or [] if not str(lbl).startswith("__")]


def _path_text(path: Any, max_chars: int) -> str:
    """A path as ``(Alice)-[WORKS_AT]->(Acme)``: node names and relation
    types, each edge drawn in its stored direction, no properties."""
    nodes, edges = list(path.nodes()), list(path.edges())

    def name(node: Any) -> str:
        labels = getattr(node, "labels", None) or []
        if any(system_store.is_system_label(lbl) for lbl in labels):
            return "internal node"
        props = getattr(node, "properties", None) or {}
        label = (_public_labels(labels) or [""])[0]
        return str(props.get("name") or props.get("id") or label or "?")

    def node_id(end: Any) -> Any:
        return getattr(end, "id", end)

    text = f"({name(nodes[0])})" if nodes else ""
    for i, edge in enumerate(edges):
        rel = (getattr(edge, "properties", None) or {}).get("rel_type") or edge.relation
        here = nodes[i] if i < len(nodes) else None
        nxt = nodes[i + 1] if i + 1 < len(nodes) else None
        forward = here is None or node_id(edge.src_node) == node_id(here)
        arrow = f"-[{rel}]->" if forward else f"<-[{rel}]-"
        text += arrow + (f"({name(nxt)})" if nxt is not None else "()")
    return to_jsonable(text, max_chars=max_chars)


def _edge_value_text(value: Any, max_chars: int = 300) -> str:
    """A relationship table's column value as text, ``""`` when there is
    nothing to show. A list reads as its items, joined, and stops once past
    ``max_chars``; a vector is omitted, as in ``to_jsonable``."""
    if isinstance(value, list | tuple) and not _is_vector(value):
        text = ""
        for v in value:
            if item := _edge_value_text(v, max_chars):
                text = f"{text}, {item}" if text else item
                if len(text) > max_chars:
                    break
        value = text
    if isinstance(value, str | int | float | bool):
        return str(to_jsonable(value, max_chars=max_chars))
    return ""


def to_jsonable(value: Any, *, max_chars: int = MAX_CELL_CHARS) -> Any:
    """Convert a FalkorDB result value to JSON-safe data a model may read.

    Nodes and edges become property maps (with labels / type). Embedding
    vectors, bulky bookkeeping properties and the SDK's internal config node
    are never returned, however they were reached; long strings are cut.
    """
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        text = GraphStore._sanitize_string(value)
        return text if len(text) <= max_chars else text[:max_chars] + "…[truncated]"
    if _is_vector(value):
        return f"[vector of {len(value)} numbers omitted]"
    if isinstance(value, list | tuple):
        return [to_jsonable(v, max_chars=max_chars) for v in value]
    if callable(getattr(value, "nodes", None)) and callable(getattr(value, "edges", None)):
        return _path_text(value, max_chars)
    if isinstance(value, dict):
        if _is_system_map(value):
            return "[internal node omitted]"
        return {
            str(k): to_jsonable(v, max_chars=max_chars)
            for k, v in value.items()
            if "embedding" not in str(k).lower() and k not in _BULKY_PROPS
        }
    props = getattr(value, "properties", None)
    if isinstance(props, dict):
        labels = getattr(value, "labels", None)
        if labels is not None and any(system_store.is_system_label(lbl) for lbl in labels):
            return "[internal node omitted]"
        clean = {
            k: to_jsonable(v, max_chars=max_chars)
            for k, v in props.items()
            if "embedding" not in k.lower() and k not in _BULKY_PROPS and not _is_vector(v)
        }
        if labels is not None:
            return {"labels": _public_labels(labels), **clean}
        relation = getattr(value, "relation", None)
        if relation is not None:
            return {"type": str(relation), **clean}
        return clean
    return GraphStore._sanitize_string(str(value))


# ── Status / ontology ────────────────────────────────────────────


async def schema_counts(store: Any) -> tuple[dict[str, int], dict[str, int]]:
    """(entity label -> count, RELATES rel_type -> count) from the live graph."""
    labels = await _read(
        store,
        "MATCH (n:__Entity__) UNWIND labels(n) AS l "
        "WITH l, count(*) AS c WHERE NOT l STARTS WITH '__' "
        "RETURN l, c ORDER BY l",
    )
    rels = await _read(
        store,
        "MATCH (:__Entity__)-[r:RELATES]->(:__Entity__) "
        "WITH r.rel_type AS t, count(*) AS c WHERE t IS NOT NULL "
        "RETURN t, c ORDER BY t",
    )
    return (
        {str(row[0]): int(row[1]) for row in _rows(labels)},
        {str(row[0]): int(row[1]) for row in _rows(rels)},
    )


async def graph_counts(store: Any) -> dict[str, int]:
    """Entity, relation, document and chunk counts."""
    out: dict[str, int] = {}
    for key, cypher in (
        ("entities", "MATCH (n:__Entity__) RETURN count(n)"),
        ("relations", "MATCH (:__Entity__)-[r:RELATES]->(:__Entity__) RETURN count(r)"),
        ("documents", "MATCH (d:Document) RETURN count(d)"),
        ("chunks", "MATCH (c:Chunk) RETURN count(c)"),
    ):
        rows = _rows(await _read(store, cypher))
        out[key] = int(rows[0][0]) if rows and rows[0] and rows[0][0] is not None else 0
    return out


# ── Retrieval enrichment ─────────────────────────────────────────


async def enrich_entities(store: Any, entity_ids: list[str]) -> dict[str, dict[str, Any]]:
    """id -> ``{id, name, label, description, properties}`` (no vectors)."""
    if not entity_ids:
        return {}
    result = await _read(
        store,
        "UNWIND $ids AS eid MATCH (e:__Entity__ {id: eid}) "
        "RETURN e.id, e.name, e.description, labels(e), properties(e)",
        {"ids": entity_ids},
    )
    cards: dict[str, dict[str, Any]] = {}
    for row in _rows(result):
        eid, name, desc, labels, props = (list(row) + [None] * 5)[:5]
        clean = to_jsonable(props or {}, max_chars=300)
        if isinstance(clean, dict):
            clean = {
                k: v
                for k, v in clean.items()
                if k not in ("id", "name", "description")
                and k not in _CARD_HIDDEN_PROPS
                and not k.endswith(_DROPPED_SUFFIX)
            }
        desc = str(desc).strip() if desc else ""
        if len(desc) > _MAX_CARD_DESCRIPTION_CHARS:
            cut = desc[:_MAX_CARD_DESCRIPTION_CHARS].rsplit(" ", 1)[0]
            desc = (cut or desc[:_MAX_CARD_DESCRIPTION_CHARS]) + " …"
        cards[str(eid)] = {
            "id": str(eid),
            "name": str(name or ""),
            "label": ", ".join(_public_labels(labels)),
            "description": desc or None,
            "properties": clean if isinstance(clean, dict) else {},
        }
    return cards


def fact_body(fact: str, rel_type: str) -> str:
    """``fact`` without the ``(source, TYPE, target): `` prefix extraction adds.

    The caller already shows source, type and target, so the prefix only
    repeats them. A fact that is nothing but the triple becomes ``""``.
    """
    fact = str(fact or "").strip()
    if not fact.startswith("(") or not rel_type:
        return fact
    at = fact.find(f", {rel_type}, ")
    if at < 0:
        return fact
    end = fact.find("): ", at)
    if end >= 0:
        return fact[end + 3 :].strip()
    if fact.endswith(")") and fact.find(")", at) == len(fact) - 1:
        return ""
    return fact


#: Distance of an edge without an embedding, or with one that is not a vector:
#: after every cosine distance (at most 2.0).
_UNEMBEDDED_DISTANCE = 3.0


def _triples_query(distance: str, where: str = "") -> str:
    """One hop of :func:`expand_triples`, closest ``$limit`` edges first."""
    extra = f"AND {where} " if where else ""
    return (
        "MATCH (a:__Entity__)-[r:RELATES]-(b:__Entity__) "
        "WHERE a.id IN $ids AND NOT ID(r) IN $seen_edges "
        "AND (NOT b.id IN $ids OR a.id <= b.id) "
        f"{extra}"
        "WITH r, b, coalesce(startNode(r).name, r.src_name, startNode(r).id) AS src, "
        "coalesce(endNode(r).name, r.tgt_name, endNode(r).id) AS tgt, "
        f"{distance} AS dist "
        # The edge's evidence, else its fact (whose "(src, TYPE, tgt): "
        # prefix fact_body drops: it repeats extraction-time names).
        "RETURN src, r.rel_type, tgt, "
        "CASE WHEN trim(coalesce(r.description, '')) <> '' THEN r.description "
        "ELSE coalesce(r.fact, '') END, b.id, ID(r), "
        "[k IN keys(r) WHERE k CONTAINS '__' AND NOT k ENDS WITH '__dropped' | [k, r[k]]] "
        "ORDER BY dist, src, r.rel_type, tgt, b.id, ID(r) "
        "LIMIT $limit"
    )


async def expand_triples(
    store: Any,
    seed_ids: list[str],
    *,
    hops: int,
    cap: int = 60,
    per_hop_limit: int | None = None,
    query_vector: list[float] | None = None,
) -> list[dict[str, str]]:
    """``{source, type, target, fact}`` RELATES edges around ``seed_ids``, hop by hop.

    Never builds a variable-length pattern from caller input. Direction and
    names come from the edge's endpoints as they are now: a dedup merge moves
    an edge onto the surviving entity but leaves the extraction-time
    ``src_name`` / ``tgt_name`` on it, so those are only the fallback for an
    endpoint with no name. One undirected query per hop is enough. Edges an
    earlier hop returned are excluded before the ``LIMIT``, so walking back
    along them cannot use up a hop's budget, and an edge
    between two frontier entities is matched once, not twice.

    Each hop gets an even share of what is left of ``cap`` (at least one
    row), so the first hop cannot use up the whole cap and every requested
    hop gets to run; whatever a hop does not use rolls forward to the next.
    ``per_hop_limit`` caps a hop further. An endpoint with no ``name`` is
    shown by its stored id.

    With ``query_vector`` each hop keeps the edges closest to the question
    (by the edge embedding ``finalize()`` writes; an edge without one comes
    after every embedded edge), so the cap keeps what is relevant rather
    than what sorts first. A relationship table's own edges have no
    embedding, so a hop of 5 rows or more keeps up to a fifth of its rows
    for those edges. A relationship table's own values (its signed
    columns) are shown in ``fact``; its stored fact is only a template.
    An edge whose embedding is not a vector (a list a client wrote back)
    counts as one without an embedding. If FalkorDB still rejects the
    ranked query (an edge embedding of another dimension than the
    question's), the walk starts again unranked instead of failing.
    """
    if query_vector is not None:
        try:
            return await _walk_triples(store, seed_ids, hops, cap, per_hop_limit, query_vector)
        except DatabaseError as exc:
            if is_database_fault(exc):
                raise
            logger.warning(
                "The relation walk could not rank edges by the question, so it walks "
                "them unranked: %s. An edge embedding of another dimension than the "
                "question's (another embedding model) does this; embed the graph's "
                "edges again with the current model.",
                exc,
            )
    return await _walk_triples(store, seed_ids, hops, cap, per_hop_limit, None)


async def _walk_triples(
    store: Any,
    seed_ids: list[str],
    hops: int,
    cap: int,
    per_hop_limit: int | None,
    query_vector: list[float] | None,
) -> list[dict[str, str]]:
    """The walk :func:`expand_triples` describes."""
    triples: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    seen_edges: list[int] = []
    visited = set(seed_ids)
    frontier = list(seed_ids)
    hops = max(1, hops)
    for hop in range(hops):
        left = cap - len(triples)
        if not frontier or left <= 0:
            break
        limit = max(1, left // (hops - hop))
        if per_hop_limit is not None:
            limit = min(limit, per_hop_limit)
        params: dict[str, Any] = {"ids": frontier, "seen_edges": list(seen_edges)}
        if query_vector is not None:
            distance = cosine_distance("r.embedding", "qv", _UNEMBEDDED_DISTANCE)
            params["qv"] = query_vector
        else:
            distance = "0.0"
        rows = _rows(await _read(store, _triples_query(distance), {**params, "limit": limit}))
        if query_vector is not None and limit >= 5:
            # finalize() never embeds a relationship table's own edges, so the
            # ranked query puts them last; up to a fifth of the hop's rows
            # are kept for them, so document edges cannot hide table values.
            got = {row[5] for row in rows if len(row) > 5}
            extra = [
                row
                for row in _rows(
                    await _read(
                        store,
                        _triples_query(str(_UNEMBEDDED_DISTANCE), not_a_vector("r.embedding")),
                        {**params, "limit": limit // 5},
                    )
                )
                if len(row) > 5 and row[5] not in got
            ]
            if extra:
                rows = rows[: max(0, limit - len(extra))] + extra
        next_frontier: list[str] = []
        for row in rows:
            src, rel_type, tgt = row[0] or "", row[1] or "", row[2] or ""
            fact = row[3] if len(row) > 3 else ""
            other = row[4] if len(row) > 4 else ""
            if len(row) > 5 and isinstance(row[5], int):
                seen_edges.append(row[5])
            values = "; ".join(
                f"{k}: {text}"
                for k, v in sorted(row[6] if len(row) > 6 and row[6] else [])
                if (text := _edge_value_text(v))
            )
            shown_fact = "; ".join(
                p for p in (fact_body(str(fact or ""), str(rel_type)), values) if p
            )
            # By what the line says: two same-name entities' edges with
            # different evidence or values both stay.
            key = (str(src).lower(), str(rel_type), str(tgt).lower(), shown_fact)
            if src and rel_type and tgt and key not in seen:
                seen.add(key)
                triples.append(
                    {
                        "source": str(src),
                        "type": str(rel_type),
                        "target": str(tgt),
                        "fact": shown_fact,
                    }
                )
            if other and other not in visited:
                visited.add(other)
                next_frontier.append(other)
        frontier = next_frontier
    return triples[:cap]


async def chunk_documents(store: Any, chunk_ids: list[str]) -> dict[str, tuple[str, str]]:
    """chunk_id -> (document_id, document_path) via PART_OF."""
    if not chunk_ids:
        return {}
    result = await _read(
        store,
        "UNWIND $ids AS cid MATCH (d:Document)-[:PART_OF]->(c:Chunk {id: cid}) "
        "RETURN c.id, d.id, d.path",
        {"ids": chunk_ids},
    )
    return {str(row[0]): (str(row[1] or ""), str(row[2] or "")) for row in _rows(result) if row[0]}
