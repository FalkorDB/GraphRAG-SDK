"""Chunker metadata must not replace the Chunk node's own fields (#462)."""

from __future__ import annotations

from graphrag_sdk.core.models import DocumentInfo, TextChunk, TextChunks
from graphrag_sdk.ingestion.lexical_graph import LexicalGraphWriter


async def test_chunk_metadata_does_not_overwrite_chunk_fields(ctx, mock_graph_store):
    writer = LexicalGraphWriter()
    writer.graph_store = mock_graph_store
    chunk = TextChunk(
        uid="chunk-0",
        text="Original passage.",
        index=0,
        metadata={"id": "other-id", "text": "Other metadata.", "index": 99, "page": 3},
    )

    await writer._build_lexical_graph(DocumentInfo(uid="doc"), TextChunks(chunks=[chunk]), ctx)

    (node,) = [
        n
        for call in mock_graph_store.upsert_nodes.call_args_list
        for n in call[0][0]
        if n.label == "Chunk"
    ]
    assert node.id == "chunk-0"
    assert node.properties == {"text": "Original passage.", "index": 0, "page": 3}
