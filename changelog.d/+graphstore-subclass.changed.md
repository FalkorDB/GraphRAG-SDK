**If you subclass `GraphStore`, override the new write methods too**
([#595](https://github.com/FalkorDB/GraphRAG-SDK/pull/595)). Ingest and
`backfill_entity()` now write entities and their mention edges together, with
`upsert_nodes_with_mentions()` and `upsert_reference_nodes_with_mentions()`.
A subclass that overrides `upsert_nodes()`, `upsert_reference_nodes()` or
`upsert_relationships()`, and not the matching new method, is still called as
before, but without the protection from another client's cleanup.
