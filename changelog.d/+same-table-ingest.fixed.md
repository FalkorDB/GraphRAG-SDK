**Two concurrent first ingests of one table no longer mix their rows.** Both
found no stored document and wrote their rows under it, so the graph held rows
of both files under the content hash of one. On one `GraphRAG`, ingests of the
same table now run one at a time, as ingests of the same document do, and the
second re-syncs the table.
