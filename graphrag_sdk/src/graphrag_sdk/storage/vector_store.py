# GraphRAG SDK — Storage: Vector Store
# Native vector index management + search for FalkorDB.
# Pattern: Repository — abstracts all vector operations.

from __future__ import annotations

import asyncio
import logging
from typing import Any

from graphrag_sdk.core.connection import FalkorDBConnection, is_database_fault
from graphrag_sdk.core.exceptions import DatabaseUnavailableError
from graphrag_sdk.core.models import TextChunks

logger = logging.getLogger(__name__)

_MAX_EMBEDDING_DIMENSION = 8192

# How long ensure_indices() waits for FalkorDB to finish building indexes over
# existing data before it gives up with a warning. 10,000 chunks at 1536
# dimensions take about a minute on FalkorDB 4.x.
_INDEX_BUILD_WAIT_S = 600.0

# Pagination safety net for IS-NULL streaming loops. At batch_size=500
# this covers 5M items — large enough for any realistic graph. Trips
# only on a pathological condition where mutations don't reduce the
# IS-NULL filter (e.g. server bug, persistent embedding failures).
_MAX_PAGINATION_ITERATIONS = 10_000

# A RELATES edge ``embed_relationships`` embeds, given it has no vector yet:
# a non-empty fact (an empty one, filtered after the LIMIT, filled whole pages
# and stopped the pass). Not an edge only relationship tables own: each
# carries its mapping's one template fact and no endpoint names, so it took
# relationship-search slots retrieval then threw away. An edge a document
# also supports is embedded as before.
_REL_EMBEDDABLE = (
    "r.fact IS NOT NULL AND r.fact <> '' "
    "AND (size(coalesce(r.structured_sources, [])) = 0 "
    "OR size(coalesce(r.source_chunk_ids, [])) > 0)"
)

# Substrings FalkorDB returns when an index already exists. Mirrors
# ``FalkorDBConnection._NON_TRANSIENT_MARKERS`` for the index-creation
# subset — both markers indicate the operation is already done, so we
# treat them as idempotent success rather than a creation failure.
_INDEX_EXISTS_MARKERS = ("already indexed", "already exists")

# How FalkorDB 4.x answers a vector query on a label or relationship type with
# no vector index (or, on an empty graph, no such attribute). The caller falls
# back to a scan, so these are expected rather than errors worth logging.
_MISSING_VECTOR_INDEX_MARKERS = (
    "invalid arguments for procedure",
    "attempted to access undefined attribute",
)

# Characters that RediSearch treats as syntax in fulltext queries or splits
# indexed text on. '?' and '`' are separators too, though not query syntax.
_REDISEARCH_SPECIAL = set(r""",./<>{}[]\"':;!@#$%^&*()-+=~|?`""")


# Upper bound on how many neighbours a vector search asks the index for while
# widening to take in a whole tie at its cutoff (see _nearest_rows).
_MAX_TIE_FETCH = 1024


def _escape_fulltext_query(text: str) -> str:
    """Turn free text into a RediSearch fulltext query of plain terms.

    The index splits indexed text on these characters, so ``AT&T`` is stored
    as the terms ``at`` and ``t``. Escaping them instead would search for the
    single term ``at&t``, which the index never holds. Replacing each with a
    space splits the query the same way and drops any operator meaning.
    """
    return " ".join("".join(" " if ch in _REDISEARCH_SPECIAL else ch for ch in text).split())


# Columns of a RELATES search hit, given the edge as ``r`` and its endpoints
# as ``a`` and ``b``. Names come from the endpoints, falling back to the names
# stored on the edge, which predate any dedup merge that moved it.
_RELATES_HIT_COLUMNS = (
    "COALESCE(a.name, r.src_name) AS src, r.rel_type AS type, "
    "COALESCE(b.name, r.tgt_name) AS tgt, r.fact AS fact, "
    "r.description AS description, a.id AS src_id, b.id AS tgt_id, "
    "a.description AS src_description, b.description AS tgt_description"
)
# The edge's own values (a relationship table's signed columns), after the score.
_RELATES_HIT_VALUES = (
    "[k IN keys(r) WHERE k CONTAINS '__' AND NOT k ENDS WITH '__dropped' | [k, r[k]]] "
    "AS edge_values"
)


def _relates_hit(row: list[Any]) -> dict[str, Any]:
    """One row of ``_RELATES_HIT_COLUMNS`` plus the trailing score and
    ``edge_values`` columns, as a dict."""

    def col(i: int) -> Any:
        return row[i] if len(row) > i and row[i] is not None else ""

    return {
        "src_name": col(0),
        "type": col(1),
        "tgt_name": col(2),
        "fact": col(3),
        "description": col(4),
        "src_id": col(5),
        "tgt_id": col(6),
        "src_description": col(7),
        "tgt_description": col(8),
        "score": row[9] if len(row) > 9 else 0.0,
        "edge_values": list(row[10]) if len(row) > 10 and row[10] else [],
    }


class VectorStore:
    """Vector index management and search for FalkorDB.

    Provides:
    - Vector index creation/deletion
    - Fulltext index creation/deletion
    - Chunk embedding + indexing
    - Vector similarity search

    Args:
        connection: FalkorDB connection instance.
        embedder: Embedder for generating vectors (optional — required for indexing).
        embedding_dimension: Dimension of embedding vectors (1..8192).

    Example::

        store = VectorStore(connection, embedder=my_embedder, embedding_dimension=256)
        await store.ensure_indices()
        await store.index_chunks(chunks)
        results = await store.search_chunks(query_vector, top_k=5)
    """

    def __init__(
        self,
        connection: FalkorDBConnection,
        embedder: Any | None = None,
        embedding_dimension: int = 256,
    ) -> None:
        if not 1 <= embedding_dimension <= _MAX_EMBEDDING_DIMENSION:
            raise ValueError(
                f"embedding_dimension must be between 1 and {_MAX_EMBEDDING_DIMENSION}, "
                f"got {embedding_dimension}"
            )
        self._conn = connection
        self._embedder = embedder
        self.embedding_dimension = embedding_dimension
        self._indices_ensured: bool = False
        self._id_indices_ensured: bool = False
        self._warned_relates_scan: bool = False

    # ── Index Management ─────────────────────────────────────────
    #
    # Index identifiers (labels, properties, similarity function) are
    # hardcoded in every Cypher statement below. No user-supplied string
    # is interpolated into a query — only ``embedding_dimension``, an int
    # bound-checked at construction.

    async def _try_create_index(self, query: str, descriptor: str, kind: str) -> bool:
        """Run a CREATE INDEX query idempotently.

        Returns ``True`` if the index now exists (created or already existed),
        ``False`` if creation failed for any other reason. The bool flows up
        to ``ensure_indices()`` so the result map honestly reflects whether
        each index is in place — failures are not papered over as success.
        """
        try:
            # The connection cannot know this CREATE INDEX is idempotent; tell
            # it, so the expected "already indexed" reply is not logged as an
            # ERROR on every finalize() while any other failure still is.
            await self._conn.query(query, expected_errors=_INDEX_EXISTS_MARKERS)
            if kind == "vector":
                logger.info(
                    f"Created vector index on {descriptor} (dim={self.embedding_dimension})"
                )
            else:
                logger.info(f"Created {kind} index on {descriptor}")
            return True
        except Exception as exc:
            msg = str(exc).lower()
            if any(marker in msg for marker in _INDEX_EXISTS_MARKERS):
                logger.debug(f"{kind.capitalize()} index on {descriptor} already exists")
                return True
            logger.warning(f"Could not create {kind} index on {descriptor}: {exc}")
            return False

    async def create_chunk_vector_index(self) -> bool:
        """Create the vector index on ``Chunk.embedding``."""
        query = (
            f"CREATE VECTOR INDEX FOR (n:Chunk) ON (n.embedding) "
            f"OPTIONS {{dimension:{self.embedding_dimension}, similarityFunction:'cosine'}}"
        )
        return await self._try_create_index(query, "Chunk.embedding", "vector")

    async def create_entity_vector_index(self) -> bool:
        """Create the vector index on ``__Entity__.embedding``."""
        query = (
            f"CREATE VECTOR INDEX FOR (n:__Entity__) ON (n.embedding) "
            f"OPTIONS {{dimension:{self.embedding_dimension}, similarityFunction:'cosine'}}"
        )
        return await self._try_create_index(query, "__Entity__.embedding", "vector")

    async def create_relates_vector_index(self) -> bool:
        """Create the vector index on ``RELATES.embedding`` edges."""
        query = (
            f"CREATE VECTOR INDEX FOR ()-[e:RELATES]->() ON (e.embedding) "
            f"OPTIONS {{dimension:{self.embedding_dimension}, similarityFunction:'cosine'}}"
        )
        return await self._try_create_index(query, "[RELATES].embedding", "vector")

    # Fulltext indexes use the DDL form. FalkorDB 6.0.x rejects
    # ``db.idx.fulltext.createNodeIndex(label, field, ...)`` with any second
    # argument, a single field included ("expected at most 1" argument); the
    # DDL works on 4.x and 6.x alike and answers an
    # existing index — including one the procedure created — with "already
    # indexed".

    async def create_chunk_fulltext_index(self) -> bool:
        """Create the fulltext index on ``Chunk.text``."""
        return await self._try_create_index(
            "CREATE FULLTEXT INDEX FOR (n:Chunk) ON (n.text)",
            "Chunk(text)",
            "fulltext",
        )

    async def create_entity_fulltext_index(self) -> bool:
        """Create the fulltext index on ``__Entity__(name, description)``.

        One statement per field: a single ``ON (n.name, n.description)`` fails
        as a whole with "already indexed" when ``name`` is indexed on its own,
        which reads as success while ``description`` never gets indexed.
        """
        created = [
            await self._try_create_index(
                f"CREATE FULLTEXT INDEX FOR (n:__Entity__) ON (n.{field})",
                f"__Entity__({field})",
                "fulltext",
            )
            for field in ("name", "description")
        ]
        return all(created)

    # There is no ``db.idx.vector.drop`` procedure on any FalkorDB version; the
    # DDL is the only way to drop a vector index. It leaves a fulltext index on
    # the same label in place.

    async def _drop_vector_index(self, query: str, descriptor: str) -> None:
        try:
            await self._conn.query(query)
            logger.info(f"Dropped vector index on {descriptor}")
            # ensure_indices() would otherwise skip recreating it on this store.
            self._indices_ensured = False
        except Exception as exc:
            logger.warning(f"Could not drop vector index on {descriptor}: {exc}")

    async def drop_chunk_vector_index(self) -> None:
        """Drop the ``Chunk`` vector index."""
        await self._drop_vector_index("DROP VECTOR INDEX FOR (n:Chunk) ON (n.embedding)", "Chunk")

    async def drop_entity_vector_index(self) -> None:
        """Drop the ``__Entity__`` vector index."""
        await self._drop_vector_index(
            "DROP VECTOR INDEX FOR (n:__Entity__) ON (n.embedding)", "__Entity__"
        )

    async def drop_relates_vector_index(self) -> None:
        """Drop the ``RELATES`` edge vector index."""
        await self._drop_vector_index(
            "DROP VECTOR INDEX FOR ()-[e:RELATES]->() ON (e.embedding)", "RELATES"
        )

    # ── Indexing ─────────────────────────────────────────────────

    async def index_chunks(self, chunks: TextChunks) -> int | None:
        """Embed and store vectors for all chunks.

        Uses batch embedding (``aembed_documents``) for efficiency,
        then stores each vector on the corresponding Chunk node.

        Args:
            chunks: TextChunks collection to embed and index.

        Returns:
            Number of chunks indexed, or ``None`` when no embedder is
            configured and indexing was not attempted. ``0`` means every
            embedding was attempted and failed; the ingestion pipeline
            treats that as an incomplete write and withholds the
            Document's ``content_hash``, whereas ``None`` (nothing to do)
            leaves the run complete.
        """
        if not self._embedder:
            logger.warning("No embedder configured — skipping chunk indexing")
            return None

        if not chunks.chunks:
            return 0

        # Batch embed all chunk texts in one API call
        texts = [chunk.text for chunk in chunks.chunks]
        try:
            vectors = await self._embedder.aembed_documents(texts)
        except Exception as exc:
            logger.warning(f"Batch embedding failed, falling back to sequential: {exc}")
            vectors = []
            for chunk in chunks.chunks:
                try:
                    vec = await self._embedder.aembed_query(chunk.text)
                    vectors.append(vec)
                except Exception:
                    logger.debug("Single chunk embedding failed", exc_info=True)
                    vectors.append([])

        # Build batch data for UNWIND write
        batch_data = []
        for chunk, vector in zip(chunks.chunks, vectors):
            if not vector:
                continue
            batch_data.append({"chunk_id": chunk.uid, "vector": vector})

        if not batch_data:
            return 0

        # Batch write using UNWIND (500 per batch)
        batch_size = 500
        count = 0
        query = (
            "UNWIND $batch AS item "
            "MATCH (c:Chunk {id: item.chunk_id}) "
            "SET c.embedding = vecf32(item.vector)"
        )
        for start in range(0, len(batch_data), batch_size):
            batch = batch_data[start : start + batch_size]
            try:
                await self._conn.query(query, {"batch": batch})
                count += len(batch)
            except Exception as exc:
                logger.warning(
                    f"Batch chunk index failed ({len(batch)} chunks), "
                    f"falling back to individual: {exc}"
                )
                for item in batch:
                    try:
                        await self._conn.query(
                            "MATCH (c:Chunk {id: $chunk_id}) SET c.embedding = vecf32($vector)",
                            item,
                        )
                        count += 1
                    except Exception as inner_exc:
                        logger.warning(f"Failed to index chunk {item['chunk_id']}: {inner_exc}")

        logger.debug(f"Indexed {count}/{len(chunks.chunks)} chunks")
        return count

    async def embed_relationships(self, batch_size: int = 500) -> int:
        """Batch-embed all RELATES edges that are missing embeddings.

        Queries RELATES edges where ``embedding IS NULL``, batch-embeds
        the ``fact`` property text, and writes the embedding vectors
        directly onto the edges.

        Args:
            batch_size: Number of edges per batch (default: 500).

        Returns:
            Number of edges embedded.
        """
        if not self._embedder:
            logger.warning("No embedder configured — skipping relationship embedding")
            return 0

        total_embedded = 0

        for _ in range(_MAX_PAGINATION_ITERATIONS):
            try:
                # No SKIP — embedded edges drop out of the IS NULL filter,
                # so each query naturally returns the next un-embedded batch.
                result = await self._conn.query(
                    "MATCH (a:__Entity__)-[r:RELATES]->(b:__Entity__) "
                    f"WHERE r.embedding IS NULL AND {_REL_EMBEDDABLE} "
                    "RETURN id(a) AS aid, id(b) AS bid, id(r) AS rid, r.fact AS fact "
                    "LIMIT $limit",
                    {"limit": batch_size},
                )
            except Exception as exc:
                logger.warning(f"RELATES edge query failed: {exc}")
                break

            if not result.result_set:
                break

            edge_ids: list[int] = []
            texts: list[str] = []
            for row in result.result_set:
                rid = row[2]
                fact = row[3] if len(row) > 3 and row[3] else ""
                if fact:
                    edge_ids.append(rid)
                    texts.append(fact)

            if not texts:
                break

            try:
                vectors = await self._embedder.aembed_documents(texts)
            except Exception as exc:
                logger.warning(f"Batch embedding failed: {exc}")
                break

            # Write embeddings back to edges using internal edge IDs
            embed_data = [
                {"rid": rid, "fact": fact, "vector": vector}
                for rid, fact, vector in zip(edge_ids, texts, vectors)
                if vector
            ]
            if not embed_data:
                logger.warning("All vectors in batch were empty — stopping to avoid infinite loop")
                break

            for item in embed_data:
                try:
                    # Only onto the edge still waiting for this fact: a write
                    # during the embedding call may have changed the fact (which
                    # dropped no vector, as there was none yet), and a deleted
                    # edge's id can be reused by another edge. Matching this
                    # same vector too counts a write the connection retried
                    # after its response was lost.
                    written = await self._conn.query(
                        "MATCH ()-[r:RELATES]->() "
                        f"WHERE id(r) = $rid AND r.fact = $fact AND {_REL_EMBEDDABLE} "
                        "AND (r.embedding IS NULL OR r.embedding = vecf32($vector)) "
                        "SET r.embedding = vecf32($vector) "
                        "RETURN count(r)",
                        item,
                    )
                    if written.result_set and written.result_set[0][0]:
                        total_embedded += 1
                except Exception as inner_exc:
                    logger.warning(f"Failed to embed edge {item['rid']}: {inner_exc}")
        else:
            logger.error(
                "Pagination exceeded %d iterations in embed_relationships — aborting",
                _MAX_PAGINATION_ITERATIONS,
            )

        logger.info(f"Embedded {total_embedded} RELATES edges")
        return total_embedded

    # ── Search ───────────────────────────────────────────────────

    async def _nearest_rows(
        self, query: str, vector: list[float], top_k: int, *, score_col: int
    ) -> list[list[Any]]:
        """The ``top_k`` rows of a ``$fetch_k`` vector query, cut by score then id.

        The index decides which of several equally close nodes make its top
        ``k``, and FalkorDB 4.x and 6.0.x decide differently. So ask for more
        than ``top_k`` and, while the score at the cutoff is still the score of
        the last row fetched — the tie may continue past it — ask for twice as
        many, up to ``_MAX_TIE_FETCH``. ``query`` must return rows ordered by
        score descending, then id.
        """
        if top_k <= 0:
            return []
        fetch_k = top_k * 2
        while True:
            result = await self._conn.query(query, {"fetch_k": fetch_k, "vector": vector})
            rows = list(result.result_set or [])
            if (
                len(rows) <= top_k
                or len(rows) < fetch_k
                or fetch_k >= _MAX_TIE_FETCH
                or rows[top_k - 1][score_col] != rows[-1][score_col]
            ):
                return rows[:top_k]
            fetch_k = min(fetch_k * 2, _MAX_TIE_FETCH)

    async def search_chunks(
        self,
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Vector similarity search on ``Chunk`` nodes.

        Args:
            query_vector: The query embedding vector.
            top_k: Number of results to return.

        Returns:
            List of dicts with id, text, and similarity score (higher is closer).
            A chunk ContextualChunking wrote also carries ``original_chunk``:
            the document's own text, without the model-written context.
        """
        query = (
            "CALL db.idx.vector.queryNodes('Chunk', 'embedding', $fetch_k, vecf32($vector)) "
            "YIELD node, score "
            "RETURN node.id AS id, node.text AS text, (1-score) AS score, "
            "node.original_chunk AS original_chunk "
            "ORDER BY score DESC, id"
        )
        try:
            results: list[dict[str, Any]] = []
            for row in await self._nearest_rows(query, query_vector, top_k, score_col=2):
                hit = {
                    "id": row[0],
                    "text": row[1] if len(row) > 1 else "",
                    "score": row[2] if len(row) > 2 else 0.0,
                }
                original = row[3] if len(row) > 3 else None
                if isinstance(original, str) and original.strip():
                    hit["original_chunk"] = original
                results.append(hit)
            return results
        except Exception as exc:
            logger.warning(f"Vector search failed: {exc}")
            return []

    async def search_entities(
        self,
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Vector similarity search on ``__Entity__`` nodes.

        Returned scores are similarities, so higher values indicate closer matches.
        """
        query = (
            "CALL db.idx.vector.queryNodes('__Entity__', 'embedding', $fetch_k, vecf32($vector)) "
            "YIELD node, score "
            "RETURN node.id AS id, node.name AS name, node.description AS description, "
            "(1-score) AS score "
            "ORDER BY score DESC, id"
        )
        try:
            results: list[dict[str, Any]] = []
            for row in await self._nearest_rows(query, query_vector, top_k, score_col=3):
                results.append(
                    {
                        "id": row[0],
                        "name": row[1] if len(row) > 1 else "",
                        "description": row[2] if len(row) > 2 else "",
                        "score": row[3] if len(row) > 3 else 0.0,
                    }
                )
            return results
        except Exception as exc:
            logger.warning(f"Entity vector search failed: {exc}")
            return []

    async def search_relationships(
        self,
        query_vector: list[float],
        top_k: int = 15,
    ) -> list[dict[str, Any]]:
        """Vector similarity search on RELATES edges.

        Queries the RELATES edge vector index first. Falls back to a Cypher
        cosine-distance scan over every embedded RELATES edge when that query
        fails (FalkorDB 4.x raises for a missing index), or when it returns no
        rows and ``db.indexes()`` does not show a vector index on
        ``RELATES.embedding`` (FalkorDB 6.0.x answers a missing index with no
        rows). With the index in place an empty answer is returned as is.
        The scan reads every embedded edge; ``ensure_indices()`` creates the
        index.

        Args:
            query_vector: The query embedding vector.
            top_k: Number of results to return.

        Returns:
            List of dicts with src_name, type, tgt_name, fact, and similarity
            score (higher is closer), plus the endpoints as they are now:
            src_id / tgt_id, src_description / tgt_description, and the
            edge's own ``description``. ``src_name`` / ``tgt_name`` are the
            endpoints' current names: a dedup merge moves an edge onto the
            survivor but leaves the extraction-time names stored on the edge.
            ``edge_values`` is a list of ``[key, value]`` pairs: the edge's
            signed values (a relationship table's columns).
        """
        # Try edge vector index query first (FalkorDB >= 4.2)
        query = (
            "CALL db.idx.vector.queryRelationships("
            "'RELATES', 'embedding', $top_k, vecf32($vector)) "
            "YIELD relationship AS r, score "
            "WITH r, score, startNode(r) AS a, endNode(r) AS b "
            f"RETURN {_RELATES_HIT_COLUMNS}, (1-score) AS score, {_RELATES_HIT_VALUES} "
            "ORDER BY score DESC, src_id, tgt_id, type, description, fact"
        )
        if top_k <= 0:
            return []
        try:
            # The index decides which of several equally close edges make its
            # top k, so ask for more and widen while the cutoff is still a tie
            # (as _nearest_rows does for nodes); the ORDER BY then picks the
            # same edges on every run.
            fetch_k = top_k * 2
            while True:
                result = await self._conn.query(
                    query,
                    {
                        "top_k": fetch_k,
                        "vector": query_vector,
                    },
                    expected_errors=_MISSING_VECTOR_INDEX_MARKERS,
                )
                rows = [_relates_hit(row) for row in result.result_set]
                if (
                    len(rows) <= top_k
                    or len(rows) < fetch_k
                    or fetch_k >= _MAX_TIE_FETCH
                    or rows[top_k - 1]["score"] != rows[-1]["score"]
                ):
                    rows = rows[:top_k]
                    break
                fetch_k = min(fetch_k * 2, _MAX_TIE_FETCH)
            if rows:
                return rows
            # With the index in place an empty answer is genuine: nothing to
            # scan for. Asked of the graph, not taken from _indices_ensured,
            # which only says what this store did — another store or process
            # may have dropped the index since.
            if await self._relates_vector_index_exists():
                return rows
            # FalkorDB 4.x raises when the RELATES vector index is missing;
            # 6.0.x answers with no rows. Either way the scan below is the only
            # way to reach edges that carry an embedding but no index.
            logger.debug("Edge vector query returned nothing, falling back to Cypher scan")
        except Exception as exc:
            # Unreachable, breaker open, or the index query ran out of time: a
            # scan of every edge would fail the same way or take longer still,
            # and the index is not to blame.
            if isinstance(exc, DatabaseUnavailableError) or "query timed out" in str(exc).lower():
                logger.warning(f"Relationship vector search failed: {exc}")
                return []
            logger.debug(f"Edge vector query not available, falling back to Cypher scan: {exc}")

        # The index may have been dropped after this store ensured it; forget
        # that, so the ensure_indices() the warning asks for recreates it.
        self._indices_ensured = False
        # The scan reads every embedded edge, so on a large graph each search
        # costs far more than the index. Say so once, where it can be seen.
        if not self._warned_relates_scan:
            self._warned_relates_scan = True
            logger.warning(
                "RELATES vector index missing, still building, or rejecting the query: "
                "relationship search scans every embedded edge instead. If it is "
                "missing, ensure_indices() creates it."
            )

        # Fallback: Cypher-based cosine distance scan. Only vectors: an
        # embedding a client wrote back as a list would fail the whole scan.
        fallback_query = (
            "MATCH (a:__Entity__)-[r:RELATES]->(b:__Entity__) "
            "WHERE typeOf(r.embedding) = 'Vectorf32' "
            "WITH a, r, b, vec.cosineDistance(r.embedding, vecf32($vector)) AS dist "
            f"RETURN {_RELATES_HIT_COLUMNS}, (1-dist) AS score, {_RELATES_HIT_VALUES} "
            "ORDER BY dist ASC, src_id, tgt_id, type, description, fact LIMIT $top_k"
        )
        try:
            result = await self._conn.query(
                fallback_query,
                {
                    "top_k": top_k,
                    "vector": query_vector,
                },
            )
            return [_relates_hit(row) for row in result.result_set]
        except Exception as exc:
            if is_database_fault(exc):
                logger.warning(f"Relationship vector search failed: {exc}")
            else:
                # Cypher cannot read a vector's dimension, so one edge
                # embedded by another model fails the whole scan. The index
                # leaves such an edge out, so creating it is the fix.
                logger.warning(
                    "Relationship vector search failed: %s. An edge embedding of another "
                    "dimension than the question's (another embedding model) does this; "
                    "ensure_indices() creates the RELATES vector index, which leaves such "
                    "edges out.",
                    exc,
                )
            return []

    async def _relates_vector_index_exists(self) -> bool:
        """Whether the graph has a vector index on ``RELATES.embedding`` edges.

        False when it cannot tell (including a graph that does not exist yet),
        so the caller keeps its scan fallback. A node label named ``RELATES``
        with its own vector index does not count, nor does an index still
        being built (FalkorDB 6.0.x answers a query on it with no rows).
        """
        try:
            result = await self._conn.query(
                "CALL db.indexes() YIELD label, types, entitytype, status "
                "WHERE label = 'RELATES' AND entitytype = 'RELATIONSHIP' "
                "AND status = 'OPERATIONAL' RETURN types",
                expected_errors=("empty key",),
            )
        except Exception:
            return False
        return any(
            "VECTOR" in ((row[0] or {}).get("embedding") or [])
            for row in result.result_set or []
            if row and isinstance(row[0], dict)
        )

    async def fulltext_search_chunks(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Fulltext search on ``Chunk`` nodes.

        Args:
            query_text: Text to search for.
            top_k: Number of results.

        Returns:
            List of dicts with id, text, score.
        """
        escaped_text = _escape_fulltext_query(query_text)
        if not escaped_text:
            return []
        query = (
            "CALL db.idx.fulltext.queryNodes('Chunk', $query_text) "
            "YIELD node, score "
            "RETURN node.id AS id, node.text AS text, score "
            # The id breaks score ties; without it which chunks survive the
            # LIMIT depends on the engine's row order.
            "ORDER BY score DESC, id LIMIT $top_k"
        )
        try:
            result = await self._conn.query(
                query,
                {
                    "query_text": escaped_text,
                    "top_k": top_k,
                },
            )
            results: list[dict[str, Any]] = []
            for row in result.result_set:
                results.append(
                    {
                        "id": row[0],
                        "text": row[1] if len(row) > 1 else "",
                        "score": row[2] if len(row) > 2 else 0.0,
                    }
                )
            return results
        except Exception as exc:
            logger.warning(f"Fulltext search failed: {exc}")
            return []

    async def fulltext_search_entities(
        self,
        query_text: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Fulltext search on ``__Entity__`` nodes.

        Args:
            query_text: Text to search for.
            top_k: Number of results.

        Returns:
            List of dicts with id, text (name), score.
        """
        escaped_text = _escape_fulltext_query(query_text)
        if not escaped_text:
            return []
        # The index covers name and description alike, so an entity named by the
        # query scores no higher than every entity whose description mentions
        # it — and a term most descriptions contain scores 0 for all of them.
        # Ranking by score alone then returned whichever rows the engine listed
        # first: "Northwind Robotics" found three dates whose descriptions name
        # the company, and not the company. An exact name match ranks first, a
        # name containing the query next; the score and then the id order the
        # rest, so the result no longer depends on engine row order.
        query = (
            "CALL db.idx.fulltext.queryNodes('__Entity__', $query_text) "
            "YIELD node, score "
            # toString() rejects a list or map name, and the C engine type-checks
            # every CASE branch, so non-scalar names become null first.
            "WITH node, score, CASE WHEN typeOf(node.name) IN "
            "['String', 'Integer', 'Float', 'Boolean'] THEN node.name END AS raw "
            # Both sides are trimmed and lowercased here, by the same engine:
            # Python's lower() differs from toLower() on letters such as 'İ'.
            "WITH node, score, toLower(trim(coalesce(toString(raw), ''))) AS name, "
            "toLower(trim($name)) AS wanted "
            "WITH node, score, "
            "CASE WHEN name = wanted THEN 0 WHEN name CONTAINS wanted THEN 1 ELSE 2 END "
            "AS name_rank "
            "ORDER BY name_rank, score DESC, node.id LIMIT $top_k "
            "RETURN node.id AS id, node.name AS text, score"
        )
        try:
            result = await self._conn.query(
                query,
                {
                    "query_text": escaped_text,
                    "name": query_text,
                    "top_k": top_k,
                },
            )
            results: list[dict[str, Any]] = []
            for row in result.result_set:
                results.append(
                    {
                        "id": row[0],
                        "text": row[1] if len(row) > 1 else "",
                        "score": row[2] if len(row) > 2 else 0.0,
                    }
                )
            return results
        except Exception as exc:
            logger.warning(f"Fulltext search failed: {exc}")
            return []

    # ── Batch Operations ──────────────────────────────────────────

    # Every write in the SDK is a MERGE on `id`: Document, Chunk and every
    # entity. Without a range index each of those is a full label scan, so a
    # single source's writes cost O(n^2) in the number of nodes it creates.
    # Measured on a structured ingest before these existed: 500 rows in 0.36s,
    # 1k in 1.13s, 2k in 3.98s, 4k in 15.21s — time quadrupling as rows doubled,
    # which extrapolates to hours for a table of any real size. Prose never
    # showed it because a document contributes few nodes per ingest.
    _ID_INDEX_LABELS = ("Document", "Chunk", "__Entity__")

    async def create_id_range_indices(self) -> bool:
        """Range-index the ``id`` property on the labels the write path MERGEs.

        Cheap and idempotent, but only attempted once per instance: re-running it
        logs three "already indexed" failures per ingest, and these need to be in
        place *before* a large write rather than after it.
        """
        if self._id_indices_ensured:
            return True
        ok = True
        for label in self._ID_INDEX_LABELS:
            ok = (
                await self._try_create_index(
                    f"CREATE INDEX FOR (n:`{label}`) ON (n.id)",
                    f"{label}.id",
                    "range",
                )
                and ok
            )
        self._id_indices_ensured = ok
        return ok

    async def _wait_for_index_builds(self, deadline: float | None = None) -> bool:
        """Wait until FalkorDB reports every index in the graph built.

        ``CREATE ... INDEX`` returns while the index is still being built over
        the existing data. Until the build ends, FalkorDB 4.x answers a vector
        query on that label with an error and 6.0.x with no or partial rows, so
        a search right after ``ensure_indices()`` found nothing on a large
        graph. ``db.indexes()`` reports progress without waiting for it.

        Returns ``True`` once nothing is being built; ``False`` when
        ``deadline`` (a ``loop.time()`` value, default ``_INDEX_BUILD_WAIT_S``
        from now) passed first or the status could not be read.
        """
        loop = asyncio.get_running_loop()
        if deadline is None:
            deadline = loop.time() + _INDEX_BUILD_WAIT_S
        next_log = loop.time() + 10.0
        delay = 0.05
        while True:
            try:
                result = await self._conn.query(
                    "CALL db.indexes() YIELD label, status RETURN label, status",
                    expected_errors=("empty key",),
                )
            except Exception:
                return False  # cannot tell; do not hold up the caller
            # 4.x and 6.0.x both report "[Indexing] x/y: UNDER CONSTRUCTION"
            # during a build and "OPERATIONAL" after it.
            building = [
                f"{row[0]} {row[1]}"
                for row in result.result_set or []
                if len(row) > 1 and "UNDER CONSTRUCTION" in str(row[1])
            ]
            if not building:
                return True
            now = loop.time()
            if now >= deadline:
                logger.warning(
                    "Indexes still building after the %.0fs wait; searches on them "
                    "may return nothing until they finish: %s",
                    _INDEX_BUILD_WAIT_S,
                    "; ".join(building),
                )
                return False
            if now >= next_log:
                logger.info("Waiting for index builds: %s", "; ".join(building))
                next_log = now + 10.0
            await asyncio.sleep(delay)
            delay = min(delay * 2, 1.0)

    async def ensure_indices(self) -> dict[str, bool]:
        """Create all standard vector and fulltext indices (idempotent).

        Creates:
        - Chunk vector index (embedding)
        - __Entity__ vector index (embedding)
        - RELATES edge vector index (embedding)
        - Chunk fulltext index (text)
        - __Entity__ fulltext index (name, description)

        Returns:
            Dict mapping each index name to whether creation succeeded
            **on this call**. If a previous call already established all
            indices (``self._indices_ensured`` is ``True``), this method
            short-circuits and returns ``{}`` to signal "no work was
            performed" — not "no indexes exist". Callers that need a
            point-in-time view of index health should reset the cache
            (see ``GraphRAG.delete_all``) or call ``ensure_indices()``
            on a fresh ``VectorStore`` instance.
        """
        if self._indices_ensured:
            return {}

        results: dict[str, bool] = {}

        creators: list[tuple[str, Any]] = [
            ("range_ids", self.create_id_range_indices),
            ("vector_Chunk", self.create_chunk_vector_index),
            ("vector_Entity", self.create_entity_vector_index),
            ("vector_RELATES", self.create_relates_vector_index),
            ("fulltext_Chunk", self.create_chunk_fulltext_index),
            ("fulltext_Entity", self.create_entity_fulltext_index),
        ]
        # One deadline for the whole call, not one per statement.
        deadline = asyncio.get_running_loop().time() + _INDEX_BUILD_WAIT_S
        builds_done = True
        for key, fn in creators:
            try:
                results[key] = await fn()
            except Exception:
                logger.debug("Index creation failed for %s", key, exc_info=True)
                results[key] = False
            # Before the next statement: it would wait for this build on the
            # server, past the client's socket timeout on a large graph.
            if builds_done:
                builds_done = await self._wait_for_index_builds(deadline)

        # Only mark indices as ensured if everything actually succeeded and
        # finished building — otherwise the next call to ensure_indices()
        # would skip retrying transient failures, or waiting for the build.
        if all(results.values()) and builds_done:
            self._indices_ensured = True
        logger.info(f"ensure_indices complete: {results}")
        return results

    async def backfill_entity_embeddings(self, batch_size: int = 500) -> int:
        """Embed ``__Entity__`` nodes that are missing embeddings.

        Queries entities where ``embedding IS NULL``, batch-embeds each
        entity's ``name`` (its id when it has none), and stores the vectors.
        Safe for incremental runs — only processes nodes without embeddings.

        Not a dedup step. A named entity without a vector is pending dedup,
        and one with a vector and no pending record counts as checked, so a
        vector written here skips that entity's check. (A nameless entity is
        never judged: dedup embeds it by its id and lists it nowhere.) ``finalize()`` does not call
        this — its dedup embeds every entity, listing it first; after calling
        it directly, run ``finalize(dedup_all=True)`` once.

        Args:
            batch_size: Number of entities per batch (default: 500).

        Returns:
            Number of entities backfilled.
        """
        if not self._embedder:
            logger.warning("No embedder configured — skipping entity backfill")
            return 0

        total_backfilled = 0

        for _ in range(_MAX_PAGINATION_ITERATIONS):
            try:
                # No SKIP — embedded entities drop out of the IS NULL filter,
                # so each query naturally returns the next un-embedded batch.
                result = await self._conn.query(
                    "MATCH (e:__Entity__) WHERE e.embedding IS NULL "
                    "RETURN e.id AS id, e.name AS name "
                    "LIMIT $limit",
                    {"limit": batch_size},
                )
            except Exception as exc:
                logger.warning(f"Entity query failed: {exc}")
                break

            if not result.result_set:
                break

            ids: list[str] = []
            texts: list[str] = []
            for row in result.result_set:
                eid = row[0]
                name = row[1] if len(row) > 1 and row[1] else str(eid)
                ids.append(eid)
                texts.append(str(name))

            try:
                vectors = await self._embedder.aembed_documents(texts)
            except Exception as exc:
                logger.warning(f"Batch embedding failed: {exc}")
                break

            # Batch write using UNWIND
            backfill_data = [
                {"eid": eid, "vector": vector} for eid, vector in zip(ids, vectors) if vector
            ]
            if not backfill_data:
                logger.warning("All vectors in batch were empty — stopping to avoid infinite loop")
                break

            try:
                await self._conn.query(
                    "UNWIND $batch AS item "
                    "MATCH (e:__Entity__ {id: item.eid}) "
                    "SET e.embedding = vecf32(item.vector)",
                    {"batch": backfill_data},
                )
                total_backfilled += len(backfill_data)
            except Exception as batch_exc:
                logger.warning(
                    f"Batch entity backfill failed ({len(backfill_data)} entities), "
                    f"falling back to individual: {batch_exc}"
                )
                for item in backfill_data:
                    try:
                        await self._conn.query(
                            "MATCH (e:__Entity__ {id: $eid}) SET e.embedding = vecf32($vector)",
                            item,
                        )
                        total_backfilled += 1
                    except Exception:
                        logger.debug(
                            "Single entity backfill failed for %s", item.get("eid"), exc_info=True
                        )
        else:
            logger.error(
                "Pagination exceeded %d iterations in backfill_entity_embeddings — aborting",
                _MAX_PAGINATION_ITERATIONS,
            )

        logger.info(f"Backfilled {total_backfilled} entity embeddings")
        return total_backfilled
