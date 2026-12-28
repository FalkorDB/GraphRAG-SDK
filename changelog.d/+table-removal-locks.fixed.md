**Removing a table no longer deletes an entity a running `ingest()` still
needs** (follow-up to [#502](https://github.com/FalkorDB/GraphRAG-SDK/pull/502)).
Removing a table deletes the entities only its rows mentioned, which is also
how an entity looks between being written by an ingest and being linked to
its document. `drop_table()` now waits for the ingests running on the same
`GraphRAG`, and later ingests wait for it, as with `delete_document()`. So
does declaring a file as a `RelationshipMapping` after the SDK proposed a node
table for it, because that removes the node table. Other `set_ontology()`
calls and first table ingests run beside other ingests as before.
