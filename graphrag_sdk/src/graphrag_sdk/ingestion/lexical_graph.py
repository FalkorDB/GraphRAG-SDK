# GraphRAG SDK — Ingestion: Lexical Graph Writer
# The provenance chain, shared by every ingest path.
#
# Extracted from IngestionPipeline so a structured pipeline can reuse it without
# subclassing: IngestionPipeline.__init__ requires a chunker and an LLM
# extractor, and a structured source has neither. Sharing a base keeps both
# paths writing byte-identical Document, Chunk and MENTIONED_IN shapes, which is
# what lets one retrieval path serve both.

from __future__ import annotations

import inspect
from typing import Any

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.descriptions import set_description
from graphrag_sdk.core.models import (
    MENTION_ATTRIBUTES_KEY,
    MENTION_ATTRIBUTES_RECORDED_KEY,
    DocumentInfo,
    EntityMention,
    GraphData,
    GraphNode,
    GraphRelationship,
    TextChunks,
    merge_mention_attributes,
)


def merge_mentions(mentions: list[EntityMention]) -> list[EntityMention]:
    """One mention per (entity, chunk). Two that land on one — two names with
    one entity id, or a remap onto a survivor — become one holding both
    mentions' spans, descriptions and attribute values, each once, in order:
    its MENTIONED_IN edge is the only record of them."""
    spans: dict[tuple[str, str], list[tuple[int, int]]] = {}
    said: dict[tuple[str, str], list[str]] = {}
    attributes: dict[tuple[str, str], list[tuple[str, Any]]] = {}
    recorded: dict[tuple[str, str], bool] = {}
    for m in mentions:
        key = (m.entity_id, m.chunk_id)
        pairs = spans.setdefault(key, [])
        for pair in zip(m.spans[0::2], m.spans[1::2]):
            if pair not in pairs:
                pairs.append(pair)
        held = said.setdefault(key, [])
        for d in m.descriptions:
            if d not in held:
                held.append(d)
        attributes.setdefault(key, []).extend(m.attributes)
        recorded[key] = recorded.get(key, True) and m.attributes_recorded
    return [
        EntityMention(
            entity_id=entity_id,
            chunk_id=chunk_id,
            spans=[x for pair in pairs for x in pair],
            descriptions=said[(entity_id, chunk_id)],
            attributes=merge_mention_attributes(attributes[(entity_id, chunk_id)]),
            attributes_recorded=recorded[(entity_id, chunk_id)],
        )
        for (entity_id, chunk_id), pairs in spans.items()
    ]


def _reported_short(reported: Any, expected: int) -> bool:
    """True when a store reported writing fewer items than it was handed.

    ``GraphStore.upsert_relationships`` and ``VectorStore.index_chunks`` do
    not raise on per-item failures — they log, skip and return a count — so
    the count is the only signal that a relationship or an embedding is
    missing. Stores that return nothing (``None``, a mock) are taken at their
    word: ``index_chunks`` returns ``None`` when no embedder is configured
    (nothing was attempted, so nothing is missing), and the pipeline cannot
    tell and must not refuse to ever mark a run complete against a
    duck-typed store.
    """
    return isinstance(reported, int) and not isinstance(reported, bool) and reported < expected


def _node_properties(metadata: dict[str, Any], **own: Any) -> dict[str, Any]:
    """Node properties from caller metadata plus the node's own fields.

    The node's own fields win over same-named metadata, and an ``id`` key is
    dropped: it would re-key the node its edges are matched on.
    """
    properties = {**metadata, **own}
    properties.pop("id", None)
    return properties


class LexicalGraphWriter:
    """Writes the Document to Chunk provenance chain, and entity mentions.

    Depends on nothing but ``self.graph_store``, so any pipeline can mix it in.

    This is NON-OPTIONAL for every ingest path. The Zero-Loss Data principle
    requires that every piece of source material is traceable in the graph, and
    ``update()`` and ``delete_document()`` are both defined over this chain: a
    record that is not a chunk is a record that leaks on update.
    """

    graph_store: Any

    async def _build_lexical_graph(
        self,
        doc_info: DocumentInfo,
        chunks: TextChunks,
        ctx: Context,
        *,
        link_sequential: bool = True,
    ) -> str | None:
        """Build the mandatory provenance chain.

        Creates:
        - A Document node
        - A Chunk node for each text chunk
        - Document -[PART_OF]-> Chunk relationships
        - Chunk -[NEXT_CHUNK]-> Chunk sequential relationships

        This is NON-OPTIONAL. The Zero-Loss Data principle requires
        that every piece of source material is traceable in the graph.

        ``link_sequential`` chains NEXT_CHUNK between consecutive chunks. True
        for prose, where the chunks are consecutive passages of one text. False
        for records, which have no reading order: ``cypher_generation`` tells the
        model NEXT_CHUNK means "the next sequential Chunk", so chaining unrelated
        rows would assert a sequence that does not exist.

        The Document is written without its ``content_hash``. Both pipelines
        record the hash last, through :meth:`_mark_content_hash`, once every
        write has been reported complete: written here, it certified a
        Document whose entities or edges then failed to write, and the next
        ingest of the same content skipped it as unchanged.

        Returns ``None`` when every edge was reported written, else a short
        description of the shortfall for the caller to record.
        """
        # Document node
        doc_properties = _node_properties(doc_info.metadata, path=doc_info.path or "")
        # Only _mark_content_hash may record this, once the run is complete.
        doc_properties.pop("content_hash", None)
        doc_node = GraphNode(id=doc_info.uid, label="Document", properties=doc_properties)
        await self.graph_store.upsert_nodes([doc_node])
        # ``upsert_nodes`` merges, so a hash from an earlier run would survive
        # and certify the chunks written below even if this run is incomplete.
        # A store without the method (``graph_store`` is duck-typed) keeps the
        # previous behaviour.
        clear_hash = getattr(self.graph_store, "clear_document_content_hash", None)
        if clear_hash is not None:
            cleared = clear_hash(doc_info.uid)
            if inspect.isawaitable(cleared):
                await cleared

        # Chunk nodes + PART_OF relationships
        chunk_nodes: list[GraphNode] = []
        part_of_rels: list[GraphRelationship] = []
        next_chunk_rels: list[GraphRelationship] = []

        prev_chunk_id: str | None = None

        for chunk in chunks.chunks:
            properties = _node_properties(chunk.metadata, text=chunk.text, index=chunk.index)
            chunk_node = GraphNode(id=chunk.uid, label="Chunk", properties=properties)
            chunk_nodes.append(chunk_node)

            # Document -[PART_OF]-> Chunk
            part_of_rels.append(
                GraphRelationship(
                    start_node_id=doc_info.uid,
                    end_node_id=chunk.uid,
                    type="PART_OF",
                    properties={"index": chunk.index},
                )
            )

            # Previous Chunk -[NEXT_CHUNK]-> Current Chunk
            if link_sequential and prev_chunk_id is not None:
                next_chunk_rels.append(
                    GraphRelationship(
                        start_node_id=prev_chunk_id,
                        end_node_id=chunk.uid,
                        type="NEXT_CHUNK",
                    )
                )
            prev_chunk_id = chunk.uid

        await self.graph_store.upsert_nodes(chunk_nodes)
        lexical_rels = part_of_rels + next_chunk_rels
        written = await self.graph_store.upsert_relationships(lexical_rels)

        ctx.log(
            f"Lexical graph: 1 Document, {len(chunk_nodes)} Chunks, "
            f"{len(part_of_rels)} PART_OF, {len(next_chunk_rels)} NEXT_CHUNK"
        )
        if _reported_short(written, len(lexical_rels)):
            return f"lexical edges {written}/{len(lexical_rels)}"
        return None

    async def _mark_content_hash(self, doc_uid: str, content_hash: str) -> None:
        """Record ``content_hash`` on an existing Document node.

        The last step of a run whose every write was reported complete, and
        what a later ``ingest()`` of the same content short-circuits on.
        ``upsert_nodes`` merges on id, so this only adds the property; the
        Document node and its ``path`` / metadata were written by
        :meth:`_build_lexical_graph`.
        """
        await self.graph_store.upsert_nodes(
            [GraphNode(id=doc_uid, label="Document", properties={"content_hash": content_hash})]
        )

    async def _write_entities(
        self, nodes: list[GraphNode], mentions: list[GraphRelationship]
    ) -> list[GraphRelationship]:
        """Write entities, each in one query with its MENTIONED_IN edges.

        Between an entity's write and its first edge, another client's orphan
        cleanup (``update()``, ``delete_document()``, a crash recovery) sees an
        entity no chunk mentions and deletes it, and no lock of this process
        stops that. Written together, there is no such moment.

        Returns the mentions left for :meth:`_write_mentions`: all of them when
        the store (duck-typed) cannot write the two together.
        """
        together = getattr(self.graph_store, "upsert_nodes_with_mentions", None)
        if together is None or not mentions:
            await self.graph_store.upsert_nodes(nodes)
            return mentions
        left: list[GraphRelationship] = await together(nodes, mentions)
        return left

    async def _write_mentions(
        self,
        graph_data: GraphData,
        ctx: Context,
        *,
        left: list[GraphRelationship] | None = None,
    ) -> tuple[int, str | None]:
        """Write MENTIONED_IN edges linking entities to their source chunks.

        ``left`` are those :meth:`_write_entities` did not write; without it,
        all are written here. The counts are of all of them.

        Every entity connects to every chunk it was extracted from (uncapped).
        With global dedup controlling entity cardinality, uncapped mentions
        provide richer entity-chunk connectivity for retrieval.

        Returns ``(edges written, shortfall)`` where ``edges written`` is the
        count the store reported (the number attempted when it reports
        nothing, as ``_reported_short`` does), and ``shortfall`` is ``None``
        when the store reported every edge written.
        """
        attempted = len(merge_mentions(graph_data.mentions or []))
        if not attempted:
            return 0, None
        if left is None:
            left = self._mention_relationships(graph_data)
        written = await self.graph_store.upsert_relationships(left) if left else 0
        ctx.log(f"Wrote {attempted} MENTIONED_IN edges (uncapped)")
        # Count what the store reported, as step 7 does for entity
        # relationships: a store that drops a mention edge returns a short
        # count, and the shortfall is already recorded in
        # ``incomplete_writes``. Reporting the attempted count here made the
        # run's relationship total disagree with its own shortfall.
        if not isinstance(written, int) or isinstance(written, bool):
            written = len(left)
        written += attempted - len(left)
        if written < attempted:
            return written, f"mentions {written}/{attempted}"
        return written, None

    @staticmethod
    def _mention_relationships(graph_data: GraphData) -> list[GraphRelationship]:
        """The MENTIONED_IN edges of ``graph_data``'s mentions."""
        mentions: list[EntityMention] = graph_data.mentions or []
        mention_rels: list[GraphRelationship] = []
        for m in merge_mentions(mentions):
            props: dict = {}
            if m.spans:
                props["spans"] = list(m.spans)
            if m.descriptions:
                # As on a node: the pieces in one string with their count,
                # each taken off on its own. Each text is one piece (a "|" in
                # it made " ¦ ", as a node reads a custom extractor's text
                # that has no count), so the edge's pieces match the node's.
                set_description(props, m.descriptions)
            if m.attributes:
                props[MENTION_ATTRIBUTES_KEY] = m.attributes
            if m.attributes_recorded:
                props[MENTION_ATTRIBUTES_RECORDED_KEY] = True
            mention_rels.append(
                GraphRelationship(
                    start_node_id=m.entity_id,
                    end_node_id=m.chunk_id,
                    type="MENTIONED_IN",
                    properties=props,
                )
            )
        return mention_rels
