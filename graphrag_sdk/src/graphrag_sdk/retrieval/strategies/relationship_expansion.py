# GraphRAG SDK — Retrieval: Relationship Expansion
# Relevance-guided walk over RELATES edges from the top entities.

from __future__ import annotations

import logging
from typing import Any

from graphrag_sdk.core.connection import is_database_fault
from graphrag_sdk.core.context import Context
from graphrag_sdk.core.exceptions import DatabaseError, LatencyBudgetExceededError
from graphrag_sdk.retrieval.strategies.result_assembly import (
    format_relation_line,
    shown_attributes,
)
from graphrag_sdk.utils.cypher import cosine_distance, not_a_vector

logger = logging.getLogger(__name__)

# (entities expanded, edges kept per entity) for each round of the walk.
# Round 0 starts from the discovered entities; each later round expands the
# far ends of the closest edges found so far, so a chain question ("their
# student, then that student's child, then ...") is followed one link per
# round. The per-entity cap bounds what a hub entity with thousands of edges
# can return; the walk issues one query per round.
_ROUNDS: tuple[tuple[int, int], ...] = ((15, 10), (8, 5), (5, 5))

# Distance given to an edge with no embedding (written by finalize()), or one
# whose embedding is not a vector (a list a client wrote back), so it ranks
# after every embedded edge instead of being dropped. Above 2.0, the largest
# cosine distance, so it never ties an embedded edge.
_UNEMBEDDED_DISTANCE = 3.0

# finalize() never embeds an edge only a relationship table owns, so with a
# question vector such an edge would always rank last and lose to the
# entity's document edges. With a vector, each entity keeps this many of its
# unembedded edges beside its closest ones, and the returned lines keep up to
# a fifth of their room for them (the chunk path reserves room for unembedded
# table-row chunks the same way).
_UNEMBEDDED_PER_ENTITY = 2

# Columns of one relation row, given the edge as ``r``. Direction and names
# come from the edge's endpoints: the walk matches edges in either direction,
# and a dedup merge leaves the stored src_name/tgt_name behind. An endpoint
# with no name (a table row without a name column) is shown by its id.
_RELATION_COLUMNS = (
    "coalesce(startNode(r).name, startNode(r).id) AS src, r.rel_type AS rel, "
    "coalesce(endNode(r).name, endNode(r).id) AS tgt, "
    "r.description AS description, r.fact AS fact"
)

# The edge's own values: the signed columns a relationship table writes
# (``consumed_batch__consumed_on``); its ``fact`` is only the mapping's template.
_EDGE_VALUES = "[k IN keys(r) WHERE k CONTAINS '__' AND NOT k ENDS WITH '__dropped' | [k, r[k]]]"


def _distance_expr(edge: str, has_vector: bool) -> str:
    if not has_vector:
        return "0.0"
    return cosine_distance(f"{edge}.embedding", "qv", _UNEMBEDDED_DISTANCE)


def _split_by_link(lines: list[tuple[float, int, str, int]], room: int) -> list:
    """``room`` of ``lines``, the ones beyond the first link keeping up to a third."""
    first = [s for s in lines if s[3] == 0]
    deeper = [s for s in lines if s[3] > 0]
    keep_deep = min(len(deeper), max(room // 3, room - len(first)))
    return first[: room - keep_deep] + deeper[:keep_deep]


def _round_query(distance: str, per_entity: int, where: str = "") -> str:
    """One round of the walk: each entity's ``per_entity`` closest edges."""
    extra = f" AND {where}" if where else ""
    return (
        "UNWIND $eids AS eid "
        "CALL { "
        "  WITH eid "
        "  MATCH (a:__Entity__ {id: eid})-[r:RELATES]-(b:__Entity__) "
        f"  WHERE NOT ID(r) IN $seen_edges{extra} "
        f"  WITH r, b, {distance} AS dist "
        "  RETURN r, b.id AS other, dist "
        "  ORDER BY dist ASC, other ASC, r.rel_type ASC, ID(r) ASC "
        f"  LIMIT {per_entity} "
        "} "
        f"RETURN {_RELATION_COLUMNS}, dist, other, {_EDGE_VALUES} AS edge_values, "
        "ID(r) AS rid"
    )


async def expand_relationships(
    graph_store: Any,
    entity_list: list[tuple[str, dict]],
    max_relationships: int = 20,
    ctx: Context | None = None,
    query_vector: list[float] | None = None,
    exclude: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    """Relationship expansion from the top entities, up to three links deep.

    Uses the single ``RELATES`` edge type. The ``rel_type`` property
    stores the original relationship type, and ``description`` the
    evidence. Edges are matched in both directions: an entity that is only
    ever the object of a relation ("X founded <entity>") has no outgoing
    edges at all.

    With ``query_vector``, edges are ranked by the cosine distance between
    the question and the edge embedding (written by ``finalize()``): each
    round keeps the closest edges per entity, the next round expands the far
    ends of the closest edges, and the closest edges overall are returned.
    Without it, each entity's edges are ordered by neighbour id and
    relationship type, and the lines are returned in the order reached.

    When there are more lines than ``max_relationships``, the lines found
    beyond the first link keep up to a third of the room, so the first-link
    lines cannot crowd them all out; room they do not use goes back to
    first-link lines. With ``query_vector``, edges without an embedding (a
    relationship table's own edges) are also fetched apart, a few per
    entity, and keep up to a fifth of the room, so a busy entity's document
    edges cannot hide its table values. An edge whose embedding is not a
    vector (a list a client wrote back) counts as one without an embedding.
    If FalkorDB still rejects the ranked query (an edge embedding of another
    dimension than the question's), the walk starts again unranked, so the
    entities keep their relationships.

    ``exclude`` holds lines already shown elsewhere (the facts section); they
    are left out before the cap is split between links. An edge returned by
    one round is not matched again by a later one, so a back-edge does not
    take a slot of its far end.

    Returns:
        List of formatted relationship strings, closest first.
    """
    if query_vector is not None:
        lines = await _walk(graph_store, entity_list, max_relationships, ctx, query_vector, exclude)
        if lines is not None:
            return lines
    return await _walk(graph_store, entity_list, max_relationships, ctx, None, exclude) or []


async def _walk(
    graph_store: Any,
    entity_list: list[tuple[str, dict]],
    max_relationships: int,
    ctx: Context | None,
    query_vector: list[float] | None,
    exclude: frozenset[str] | set[str],
) -> list[str] | None:
    """The walk :func:`expand_relationships` describes; ``None`` when
    FalkorDB rejected ranking by ``query_vector``."""
    has_vector = query_vector is not None
    params_base: dict[str, Any] = {"qv": query_vector} if has_vector else {}
    scored: list[tuple[float, int, str, int]] = []  # (distance, order reached, line, round)
    seen: set[str] = set()
    seen_edges: set[int] = set()
    expanded: set[str] = set()
    frontier = [eid for eid, _ in entity_list]

    for round_no, (n_entities, per_entity) in enumerate(_ROUNDS):
        eids: list[str] = []
        for eid in frontier:
            if eid and eid not in expanded and eid not in eids:
                eids.append(eid)
            if len(eids) == n_entities:
                break
        if not eids:
            break
        expanded.update(eids)
        params = {"eids": eids, "seen_edges": sorted(seen_edges), **params_base}
        try:
            if ctx is not None:
                ctx.ensure_budget("relationship expansion")
            result = await graph_store.query_raw(
                _round_query(_distance_expr("r", has_vector), per_entity), params
            )
        except LatencyBudgetExceededError:
            raise
        except Exception as exc:
            # Only FalkorDB rejecting the query (GraphStore raises it as
            # DatabaseError) is the vector's fault; any other failure ends
            # the walk as before rather than pass for a ranking problem.
            if has_vector and isinstance(exc, DatabaseError) and not is_database_fault(exc):
                logger.warning(
                    "Relationship expansion could not rank edges by the question, so it "
                    "walks them unranked: %s. An edge embedding of another dimension than "
                    "the question's (another embedding model) does this; embed the "
                    "graph's edges again with the current model.",
                    exc,
                )
                return None
            logger.debug("Relationship expansion round %d failed: %s", round_no, exc)
            break
        rows = list(result.result_set)
        if has_vector:
            # The entity's unembedded (table-owned) edges, which the ranked
            # query above puts after every embedded edge.
            try:
                if ctx is not None:
                    ctx.ensure_budget("relationship expansion")
                extra = await graph_store.query_raw(
                    _round_query(
                        str(_UNEMBEDDED_DISTANCE),
                        _UNEMBEDDED_PER_ENTITY,
                        where=not_a_vector("r.embedding"),
                    ),
                    params,
                )
                rows += list(extra.result_set)
            except LatencyBudgetExceededError:
                raise
            except Exception as exc:
                logger.debug("Unembedded relationship round %d failed: %s", round_no, exc)

        reached: list[tuple[float, str]] = []
        for row in rows:
            src = row[0] or ""
            rel_type = row[1] if len(row) > 1 and row[1] else ""
            tgt = row[2] if len(row) > 2 and row[2] else ""
            description = row[3] if len(row) > 3 and row[3] else ""
            fact = row[4] if len(row) > 4 and row[4] else ""
            dist = float(row[5]) if len(row) > 5 and row[5] is not None else _UNEMBEDDED_DISTANCE
            other = row[6] if len(row) > 6 and row[6] else ""
            edge_values = {str(k): v for k, v in (row[7] if len(row) > 7 and row[7] else [])}
            if len(row) > 8 and isinstance(row[8], int):
                if row[8] in seen_edges:
                    continue  # returned by both of this round's queries
                seen_edges.add(row[8])
            if other:
                reached.append((dist, other))
            if not (src and rel_type and tgt):
                continue
            line = format_relation_line(
                src, rel_type, tgt, description, fact, shown_attributes(edge_values)
            )
            # By what the line says: the same edge reached again collapses,
            # while two edges between same-name entities with different
            # evidence or values both stay.
            if line not in seen and line not in exclude:
                seen.add(line)
                scored.append((dist, len(scored), line, round_no))
        # Next round: the far ends of this round's closest edges.
        reached.sort()  # by distance, then id: ties break the same way every run
        frontier = [other for _, other in reached]

    if has_vector:
        # Equal distances break on the line itself: the order rows arrive in
        # is not guaranteed by the query.
        scored.sort(key=lambda s: (s[0], s[2]))
    cap = max(0, max_relationships)
    if len(scored) > cap:
        # Unembedded edges only exist apart with a vector (without one every
        # distance is 0.0); they keep up to a fifth of the room, or what the
        # embedded edges leave.
        unembedded = [s for s in scored if s[0] >= _UNEMBEDDED_DISTANCE]
        embedded = [s for s in scored if s[0] < _UNEMBEDDED_DISTANCE]
        keep_unembedded = min(len(unembedded), max(cap // 5, cap - len(embedded)))
        kept = {
            s[1]
            for s in _split_by_link(embedded, cap - keep_unembedded)
            + _split_by_link(unembedded, keep_unembedded)
        }
        scored = [s for s in scored if s[1] in kept]
    return [line for _, _, line, _ in scored]
