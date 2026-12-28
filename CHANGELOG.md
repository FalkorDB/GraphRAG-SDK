# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Unreleased changes are kept as fragments in [`changelog.d/`](changelog.d/README.md)
and collected here at release time. Don't edit this file in a pull request.

## [Unreleased]

## [1.10.0]

This release fixes about 50 problems in ingestion, updates, tables,
extraction, deduplication and retrieval, many of them silent losses of data.
It is a minor release because three behaviours change. Ingesting changed
content under an existing `document_id` now replaces the document, and raises
instead of replacing it when extraction fails (#541). Updates on one
`GraphRAG` instance run one at a time (#541). A table row identified only by
a key with capitals or spaces no longer joins a document's entity unless the
mapping sets `name=` (#543).

### Changed

- **Updates on one `GraphRAG` instance run one at a time**
  ([#541](https://github.com/FalkorDB/GraphRAG-SDK/pull/541)), and wait for
  running ingests, so a cleanup never removes what a concurrent ingest is still
  writing. Concurrent `update()` calls, and `apply_changes()` with
  `update_concurrency` above 1, take longer as a result. Ingests of different
  new documents still run in parallel.

### Fixed

- **Table relationship facts name the row's entities**
  ([#397](https://github.com/FalkorDB/GraphRAG-SDK/pull/397), fixes
  [#369](https://github.com/FalkorDB/GraphRAG-SDK/issues/369)). A link's `fact`
  now reads `(Alice Smith, WORKS_AT, Acme Corp)` instead of
  `(Person, WORKS_AT, Organization)` for every row, so relationship search can
  tell rows apart. An entity with no name is called by its key, and entities that
  share a name are told apart by key or label. The first `update()` or re-ingest
  of each existing table after upgrading rewrites it once, and the next
  `finalize()` embeds its relationships again.
- **`LiteLLMEmbedder` and `OpenRouterEmbedder` reject an incomplete embedding
  batch** ([#463](https://github.com/FalkorDB/GraphRAG-SDK/issues/463)). A
  response missing an index shortened the vector list, so a vector could be
  stored on a different text. The batch is now split and retried, and a text
  that still gets no vector is left without one.
  A vector returned as `null`, or an item with a `null` index, is rejected the
  same way instead of being stored or failing with `TypeError` (from
  [#538](https://github.com/FalkorDB/GraphRAG-SDK/pull/538) by @TheCaptainUniverse).
  With a LiteLLM cache enabled, the batch is first requested once more without
  reading the cache, and `CosineReranker` ranks candidates without a vector last.
  A single-text call (`embed_query`, `aembed_query`) that does not get exactly
  one item back raises `EmbeddingError` instead of `IndexError`; the index of
  that one item is not checked.
  **Compatibility:** batch responses must use 0-based `index` values, as in
  the OpenAI API. A backend that returns 1-based or null indices now gets empty
  vectors, and one that returns `0` for every item is retried down to one
  request per text.
- **Rows of a table no longer share a chunk when a key contains `::`**
  ([#485](https://github.com/FalkorDB/GraphRAG-SDK/pull/485), fixes
  [#423](https://github.com/FalkorDB/GraphRAG-SDK/issues/423)). The second row
  keyed `A` and a row keyed `A::1` got one chunk id, so one row's text was lost.
  Rows a graph written by 1.9.0 or earlier already lost come back the first time
  the table is updated or ingested again after upgrading, even if it has not
  changed.
- **Integers outside the signed 64-bit range are rejected before any write**
  ([#486](https://github.com/FalkorDB/GraphRAG-SDK/pull/486), fixes
  [#428](https://github.com/FalkorDB/GraphRAG-SDK/issues/428)). A declared
  `INTEGER` column holding such a value raised a `DatabaseError` after the
  document and chunks were stored; it now raises a `MappingError` and nothing is
  written. An undeclared column holding such an integer is inferred as `STRING`
  (previously `INTEGER`), so every digit is kept. Values written as floats, such
  as `5.972e24`, are still inferred as `FLOAT`.
- **Extraction reports a `null` or non-array `entities`/`relationships` field
  as a failed chunk** ([#489](https://github.com/FalkorDB/GraphRAG-SDK/pull/489),
  fixes [#422](https://github.com/FalkorDB/GraphRAG-SDK/issues/422)) instead of
  aborting the ingest with a `TypeError` or reading a string as an empty result.
  Valid records in the other field are kept, the content hash is withheld, and
  `update()` raises `ExtractionError` before the cutover so the live document
  stays intact. `update(cache_unchanged_chunks=True)` on a document with no
  stored content hash now re-extracts every chunk rather than reusing them.
- **A tab-separated file with a short row is read as tab-separated**
  ([#491](https://github.com/FalkorDB/GraphRAG-SDK/pull/491), fixes
  [#443](https://github.com/FalkorDB/GraphRAG-SDK/issues/443)). When the delimiter
  could not be guessed, `CsvRecordLoader` fell back to comma and read the whole
  header as one column. It now picks tab when the header splits on tab and not on
  comma.
- **A passage whose embedding failed no longer outranks valid passages in
  chunk reranking** ([#451](https://github.com/FalkorDB/GraphRAG-SDK/issues/451)).
  When no candidate had a stored vector, a failed embedding (`[]`) scored 0,
  above every passage with a negative cosine similarity. It now ranks last,
  also below one that scores exactly -1.0.
- **`abatch_invoke(max_concurrency=0)` now raises `ValueError`**
  ([#472](https://github.com/FalkorDB/GraphRAG-SDK/issues/472), item 17).
  Zero fell back to the instance default, so calls ran concurrently; a zero or
  negative override is now rejected like it is in the constructor.
  `GraphExtraction(max_concurrency=...)`, `LLMJudge(max_concurrency=...)` and
  `LLMVerifiedResolution(max_llm_concurrency=...)` reject a value below 1 when
  they are constructed, so invalid config fails before ingestion starts instead
  of failing at resolution or making dedup merge nothing.
- **`probable_duplicates` reports an initial only where it can be a person's**
  ([#515](https://github.com/FalkorDB/GraphRAG-SDK/pull/515)). The "one given
  name written as an initial" rule no longer pairs dates (`10 September 1950` ~
  `1 November 1950`), names under the SDK's default non-person types
  (`J Records` ~ `Jive Records` as an Organization), or a short form that adds
  more than one word (`C. K. Schoonmaker Stone House` ~ `Custom House`). People
  still match, with one extra middle name allowed (`F. Scott Fitzgerald` ~
  `Francis Fitzgerald`); custom labels keep the rule.
- **MCP: a tool that fails because of the model provider, the database or a
  timeout says so, even when another error wraps it**
  ([#517](https://github.com/FalkorDB/GraphRAG-SDK/pull/517)). A `retrieve`
  whose embedding call was refused for a wrong API key failed with "Retry with
  fewer paths", because the hint came from the `RetrieverError` around the
  provider's `AuthenticationError`. The server now also looks at what an error
  was raised from (`raise ... from err`), so that failure points at the server's
  LLM or embedding setup, and an `ingest` that fails because the extraction
  model can't load gets the install hint instead of "internal error". An
  embedding call that times out (`EmbeddingTimeoutError`) gets the timeout hint,
  as an LLM call that times out already did, not the API-key one; an `ingest`
  that runs out of time is told to ingest less at a time, not to narrow
  `top_k`. A `DatabaseError` that only says a query failed, such as "Node upsert
  failed" while FalkorDB is down, gets the advice of the outage or timeout it
  was raised from ("check that FalkorDB is running"), not "retry once"; one
  raised from the server's own reply is still a rejected query. A built-in
  `ConnectionError` under any other error is reported as a failed network
  connection, not as the database being down.
- **The toolkit's and MCP server's `ingest` no longer report a document as
  ingested when its model calls failed**
  ([#518](https://github.com/FalkorDB/GraphRAG-SDK/pull/518)). With a key the model provider
  rejected, the local entity step still wrote entities, every LLM and
  embedding call failed, and the pipeline withheld the content hash and logged
  "left incomplete writes", yet `ingest` replied `"status": "ingested"` with
  `"failed": 0`. A document stored with writes missing now has the status
  `incomplete` (for text, and per file in `documents`) and an `incomplete`
  field: the chunks whose entity extraction failed (`extraction_failed`),
  whose relation extraction failed (`relations_failed`, excluding chunks
  counted in `extraction_failed`), that were skipped by the extraction
  latency budget (`chunks_skipped`), and that this run did not embed
  (`not_embedded`), along with each reported shortfall (`reported`). The hint
  distinguishes possible local extractor, provider, and database causes
  without diagnosing them from the counts. Retrying reprocesses the input;
  allow more time if extraction hit the latency budget. For a batch, the
  hint names only the incomplete files to retry. The
  call still succeeds rather than returning an error, since the document's
  other writes were made. For a new document, `GraphRAG.ingest()` still returns
  without raising; replacing a stored one raises `ExtractionError` when
  extraction fails, and keeps the stored version
  ([#541](https://github.com/FalkorDB/GraphRAG-SDK/pull/541)). The result gains
  `metadata["chunks_embedded"]`, the chunks this run
  embedded, beside `chunks_indexed`, which counts the chunks written to the
  graph. The key is absent when the document was skipped as unchanged, when
  the chunker produced no chunks, or when there is no embedder; read it with
  `.get()`.
- **`Tracer` keeps each span's parent within its own thread or asyncio task**
  ([#519](https://github.com/FalkorDB/GraphRAG-SDK/pull/519)) instead of nesting
  spans from concurrent threads or tasks under each other. A span closed in a
  different task than it was opened in is still recorded. Spans opened in worker
  threads without a copied context (`ThreadPoolExecutor`, `run_in_executor`) are
  now separate root spans; use `asyncio.to_thread` to nest them under the caller.
- **Grounded discovery bounds catalog lookups by `concurrency`**
  ([#524](https://github.com/FalkorDB/GraphRAG-SDK/pull/524)): with
  `concurrency=1`, catalog lookups now run one at a time instead of all at once.
- Fixed `SentenceTokenCapChunking` checking the token cap against the sentences
  added up instead of the chunk as it is stored, which split chunks that fit.
  Chunk boundaries therefore shift slightly for text whose sentences do not cost
  a whole extra token when joined: on a 512 KB document at the default cap of
  384, 290 chunks become 267.
- **`HeuristicPathRouter` recognizes non-ASCII entity names**
  ([#532](https://github.com/FalkorDB/GraphRAG-SDK/pull/532)). Names are now
  detected by Unicode case instead of an ASCII-only pattern, so questions about
  José, Łódź, Straße or Москва keep the entity lookup paths.
- **A failing chunk source no longer leaves backfill workers running**
  ([#450](https://github.com/FalkorDB/GraphRAG-SDK/issues/450)). If reading
  chunks raises, or the run is cancelled, the workers are now cancelled and
  awaited before the error is raised.
- **`ConnectionConfig` rejects a `retry_count` below 1**
  ([#536](https://github.com/FalkorDB/GraphRAG-SDK/pull/536)) with a `ValueError`.
  Zero skipped every database call and reported a failure that never happened.
- **`CallableChunking` accepts any async callable**
  ([#537](https://github.com/FalkorDB/GraphRAG-SDK/pull/537), fixes
  [#441](https://github.com/FalkorDB/GraphRAG-SDK/issues/441)). An object with an
  async `__call__` failed with `TypeError: 'coroutine' object is not iterable`.
- **A relationship reply that is cut off or not JSON is a failed chunk**
  ([#541](https://github.com/FalkorDB/GraphRAG-SDK/pull/541)). It was read as
  "no relationships" and the document was marked complete, so the lost
  relationships were never retried. The chunk is now listed in
  `relation_failed_chunks` and the content hash is withheld; `update()` raises
  `ExtractionError` and keeps the stored version.
- **Re-ingesting changed content under an existing `document_id` replaces the
  document** ([#541](https://github.com/FalkorDB/GraphRAG-SDK/pull/541), fixes
  [#370](https://github.com/FalkorDB/GraphRAG-SDK/issues/370)). `ingest()` now
  routes it through `update()`, so the old chunks and the facts only they
  supported are removed rather than kept beside the new version, and the call
  returns an `UpdateResult`. If a chunk fails extraction, `ExtractionError` is
  raised and the stored version stays as it was; empty content raises
  `ValueError`. A document stored without a content hash is replaced the same
  way. A document an earlier version left with old and new chunks side by side
  is cleaned up by its next changed ingest, or by `update(..., force=True)`.
- **Fulltext search finds names and text containing punctuation**
  ([#542](https://github.com/FalkorDB/GraphRAG-SDK/pull/542)). Queries such
  as `AT&T`, `e-mail` or `Node.js` are split on punctuation the same way the
  index splits text, instead of being escaped into a term the index never
  holds. A query with nothing searchable left returns no results without a
  server call.
- **Distinct structured table keys stay distinct entities**
  ([#420](https://github.com/FalkorDB/GraphRAG-SDK/issues/420)). Keys that
  differ only in case or in a space versus an underscore (`AB-1` and `ab-1`,
  `x y` and `x_y`) no longer collapse onto one node and overwrite each other's
  properties. A key-derived id that normalisation would change now carries a
  digest of the exact key, as does a key whose plain id another key's node
  already holds. Existing nodes move to it on the next re-sync that
  writes, which includes the first one after upgrading from 1.9.0 or earlier;
  another table's row with exactly that key joins the old node. In a graph where two such keys already collapsed into
  one node, also re-sync the tables linking to them with `force=True`, so their
  links move to the exact key. A row identified only by a key with capitals or
  spaces (`Acme Corp`, in a mapping without `name=`) no longer joins the entity
  a document mentions under that name; set `name=` to the key column to keep
  them joined.
- **Deduplication keeps distinct numeric versions and dates apart**
  ([#544](https://github.com/FalkorDB/GraphRAG-SDK/pull/544)). A dot between
  two digits is no longer removed as an abbreviation mark, so `Model 1.5` and
  `Model 15`, or `1.12.2020` and `11.2.2020`, no longer share a canonical name
  and merge without the judge.
- **A malformed `LLMExtractor` reply is a failed chunk, not an empty one**
  ([#425](https://github.com/FalkorDB/GraphRAG-SDK/issues/425)). A step-1
  NER reply that is not valid JSON, is cut off, is not an array, or is an
  array with no named entity object (`["Alice"]`, `[{}]`) is listed in
  `failed_chunks`, so
  the document's content hash is withheld and the next `ingest()` retries it
  instead of skipping it as unchanged. An empty reply, a sentence (a quote
  inside it is just text), or a complete empty result with text around it
  (`[]` then a sentence) still means the chunk has no entities, and the NER prompt now
  asks for `[]` in that case. `LLMExtractor.extract_entities` raises
  `ExtractionError` for an unusable reply. `update(cache_unchanged_chunks=True)`
  no longer reuses the chunks of a document stored without a content hash, so
  it retries the failed chunk instead of copying its empty extraction. An
  ingest that writes changed text onto a stored document first removes the
  document's previous content hash, so an incomplete run no longer keeps a
  hash for chunks it did not write.
- **Contextual chunking no longer rewrites literal prompt placeholders in
  source text** ([#429](https://github.com/FalkorDB/GraphRAG-SDK/issues/429)).
  A document or chunk containing `{chunk_text}` or `{full_document}` now
  reaches the LLM unchanged.
- **`CsvRecordLoader` refuses malformed quoting**
  ([#430](https://github.com/FalkorDB/GraphRAG-SDK/issues/430)). An unclosed
  quote no longer folds every later row into one cell while the load reports
  success, and text after a closing quote is no longer glued onto the cell.
  Both now raise `ValueError` naming the line the record starts on.
- **A Markdown table row without a leading pipe keeps its header in mention evidence**
  ([#550](https://github.com/FalkorDB/GraphRAG-SDK/pull/550)). The header is the
  line above the row's nearest separator, so a caption with a pipe above a table,
  a list item or heading after it, an indented or aligned separator, or a second
  table right below the first no longer give a row the wrong header or none.
- **The toolkit's `retrieve` keeps a fact whose evidence differs from a walked
  relation** ([#551](https://github.com/FalkorDB/GraphRAG-SDK/pull/551),
  [#458](https://github.com/FalkorDB/GraphRAG-SDK/issues/458)). A fact about the
  same pair that says something else (for example "CEO since 2023" next to
  "Engineer since 2020") is no longer dropped, identical facts are shown once,
  and an edge with table values found by both the walk and vector search is
  still shown once.
- **A changed relationship fact is re-embedded**
  ([#431](https://github.com/FalkorDB/GraphRAG-SDK/issues/431)).
  `GraphStore.upsert_relationships()` clears a `RELATES` edge's embedding
  when it changes the edge's `fact`, so the next `finalize()` embeds the
  current fact instead of leaving the vector of the old one (raw Cypher
  that sets `r.fact` does not clear it). `finalize()` embeds only eligible,
  non-empty facts: empty facts and edges only relationship tables support
  are skipped, so they no longer fill an embedding page and end the pass
  early. A vector is stored only if the edge still holds the fact it was
  computed from.
- **Deleting or updating a document takes its text off a relationship another
  document still supports**
  ([#432](https://github.com/FalkorDB/GraphRAG-SDK/issues/432)). A `RELATES`
  edge kept the `fact` and `description` of whichever document wrote it last,
  so after that document was removed, retrieval still returned its text. Each
  write is now recorded on the edge, cleanup restores the latest remaining
  write's text (or the bare `(source, TYPE, target)` when only a table still
  owns the edge), and the stale embedding is cleared so `finalize()` re-embeds
  it. An edge written before this version keeps its text until it is written
  again. Deleting that later document then restores the older text when one
  chunk had said it, and otherwise leaves the bare form, since the older
  version did not record whose text it was.
- **Structured `update()` detects typed value changes**
  ([#433](https://github.com/FalkorDB/GraphRAG-SDK/issues/433)). The record
  content hash now includes each value's type and structure, so a value such
  as the list `["red", "blue"]` changing to the text `"['red', 'blue']"` is no
  longer reported as `no_op`. Because the hash encoding changed, the first
  `update()` or re-ingest of each existing structured source after upgrading
  rewrites it once.
- **The agent toolkit's `expand_triples` shows `LIST` columns of relationship tables**
  ([#555](https://github.com/FalkorDB/GraphRAG-SDK/pull/555)), with the items joined by commas.
- **Evidence checking compares the sign of a figure and the order of a
  date** ([#556](https://github.com/FalkorDB/GraphRAG-SDK/pull/556)), so `-5` no longer
  matches `5`, and `2024-02-01` no longer matches `2024-01-02`. A sign the text leaves
  open (`minus 5`, `+/-5`, `- 5`, `(5)`, an em dash) matches either sign.
- **Extraction keeps large `INTEGER` attributes exact**
  ([#557](https://github.com/FalkorDB/GraphRAG-SDK/pull/557)). Integers and integer
  strings above 2^53 are no longer rounded, and those outside the signed 64-bit range are
  dropped. Decimal strings are still converted through `float` before the range check.
- **Structural chunking groups elements by the fallback chunker's token cap**
  ([#558](https://github.com/FalkorDB/GraphRAG-SDK/pull/558)) and encoding, when the
  fallback has them, instead of always using 384 tokens.
- **`GraphStore.upsert_relationships` counts only the relationships it wrote**
  ([#560](https://github.com/FalkorDB/GraphRAG-SDK/pull/560)). One whose start or end node is
  missing was counted, although nothing was written. A shortfall is logged; a
  relationship-table ingest then skips its stale-relationship cleanup for that run.
- **Markdown link reference definitions are kept**
  ([#561](https://github.com/FalkorDB/GraphRAG-SDK/pull/561)). The URL in `[docs]: https://...`
  was missing from the structural chunks.
- `LiteLLM` and `OpenRouterLLM` no longer fail on models that answer HTTP 400
  "`temperature` is deprecated for this model" (newer Claude models)
  ([#564](https://github.com/FalkorDB/GraphRAG-SDK/pull/564)): the request is
  sent again without a temperature, as for other rejected parameters.
- **Mention evidence finds names whose case fold changes length**
  ([#565](https://github.com/FalkorDB/GraphRAG-SDK/pull/565), fixes
  [#440](https://github.com/FalkorDB/GraphRAG-SDK/issues/440)), so `Weißenburg` is
  found where the text says `WEISSENBURG`.
- **Embedding batches refused for their length are split again**
  ([#566](https://github.com/FalkorDB/GraphRAG-SDK/pull/566)) instead of being
  raised as an auth failure when the token count contains `401` or `403`. The
  HTTP status the error carries is read first, so a real 401/403 still raises,
  while a 400 that mentions "forbidden" content still splits.
- **A per-call `max_completion_tokens` is the only cap sent**
  ([#567](https://github.com/FalkorDB/GraphRAG-SDK/pull/567)). The instance's
  default `max_tokens` was sent beside it, leaving the provider to choose.
- **Renamed or dropped table attributes stay that way**
  ([#434](https://github.com/FalkorDB/GraphRAG-SDK/issues/434)).
  `rename_attribute()` and `drop_attribute()` now update the stored table
  mapping, so a re-ingest or a new instance no longer restores the old name. A
  rename is recorded in the new `TableMapping.stored_as` field. Both calls now
  raise `ValueError` for a property that holds a table's row key or link key.
  A table declared with `ontology=` keeps a stored rename; remove a dropped
  property from the declaration too. `TableMapping` refuses a `stored_as` name
  that would overwrite the key or another property, or uses another table's
  prefix.
- **`**/` in file globs and plan rules now also matches no folder**
  ([#569](https://github.com/FalkorDB/GraphRAG-SDK/pull/569)): `docs/**/*.md`
  matches `docs/a.md` as well as `docs/x/a.md` in `ingest(files=...)`,
  `preview_files` and `RuleBasedIngestionPlanner` rules.
- **A failed DBpedia lookup is no longer cached as "no types"**
  ([#570](https://github.com/FalkorDB/GraphRAG-SDK/pull/570)). After a timeout or
  an outage, the next `DBpediaCatalog.link_entity()` call for that name asks
  again.
- **Text and Markdown files that start with a byte-order mark load cleanly**
  ([#571](https://github.com/FalkorDB/GraphRAG-SDK/pull/571)). `TextLoader`,
  `MarkdownLoader` and the file tools now drop a leading UTF-8 BOM, so it no
  longer ends up in the first chunk or hides a Markdown file's first heading.
  Such files hash differently than before, so they are re-processed once on
  their next `ingest()` or `update()`. `update()` to a file that is empty once
  read (0 bytes, or only a BOM) now replaces the document with an empty one
  instead of failing with `DatabaseError`.
- **Phone numbers and codes stay text in tables without a mapping**
  ([#572](https://github.com/FalkorDB/GraphRAG-SDK/pull/572)). Values such as
  `+44 20 7946 0958`, `212 555 1234` or `2024_01` were stored as integers. Digits
  grouped in thousands (`1 234 567`) are still read as numbers.
- **`FixedSizeChunking` no longer ends with a chunk of only overlap**
  ([#573](https://github.com/FalkorDB/GraphRAG-SDK/pull/573)). The last chunk could
  repeat text the previous one already held.
- **Names that differ only in a kana or vowel mark are no longer merged**
  ([#574](https://github.com/FalkorDB/GraphRAG-SDK/pull/574)). The name rule
  in `finalize()` keeps combining marks outside Latin, Greek, Cyrillic, Arabic
  and Hebrew, so "パリ" (Paris) and "バリ" (Bali), or "कमल" and "कमला", get
  different keys instead of one node deleting the other. A symbol glued after
  such a mark still counts, so "ド#" and "ド" stay apart.
- **Grounded discovery uses the Schema.org types DBpedia gives an entity**
  ([#576](https://github.com/FalkorDB/GraphRAG-SDK/pull/576)), so classes the two
  vocabularies spell differently, such as `Organization`, `Movie` and
  `MusicAlbum`, are found.
- **Concurrent startup config validation is coalesced**
  ([#330](https://github.com/FalkorDB/GraphRAG-SDK/issues/330)).
  `GraphRAG._validate_graph_config()` now shares a single loop-aware
  in-flight validation task across concurrent callers on a fresh instance,
  avoiding duplicate config queries and embedder probes. The shared probe
  runs unbudgeted so a short-budget caller cannot cause waiters to skip
  dimension validation, and the in-flight slot is cleared and cancelled if
  the last waiter leaves.

## [1.9.0]

This release restores the default GLiNER extractor on fresh installs with
`torch<2.16`, and includes fixes for ingestion, extraction, retrieval,
document loading, and security. It is a minor release because the security
hardening (#522) adds new public options (PDF, Markdown and MCP limits and
`max_rows=`). 1.8.1 was never released.

### Fixed

- **An empty structured `LIST` cell clears the previous property value**
  ([#526](https://github.com/FalkorDB/GraphRAG-SDK/pull/526)). Lists with
  no supported items are also treated as empty.
- **Answer cleanup preserves ordinary text**
  ([#527](https://github.com/FalkorDB/GraphRAG-SDK/pull/527)). It no longer
  strips partial words such as `documentation` or phrases such as
  `(Sourced from Brazil)` as preambles or source citations.
- **Extraction drops non-finite numeric attributes**
  ([#488](https://github.com/FalkorDB/GraphRAG-SDK/pull/488)). `INTEGER`
  and `FLOAT` fields containing NaN or infinity are omitted without
  discarding the rest of the entity.
- **Extraction treats `null` text fields as absent**
  ([#523](https://github.com/FalkorDB/GraphRAG-SDK/pull/523)) rather than
  turning them into the string `"None"`.
- **Contextual chunking preserves whole characters when truncating the
  document reference** ([#520](https://github.com/FalkorDB/GraphRAG-SDK/pull/520))
  instead of inserting a replacement character at the token boundary.
- **Ingestion reports the number of relationships the store wrote**
  ([#529](https://github.com/FalkorDB/GraphRAG-SDK/pull/529)) when the store
  reports a count; otherwise it falls back to the attempted count.
- **Evidence checking recognizes a thousands separator next to a unit**
  ([#531](https://github.com/FalkorDB/GraphRAG-SDK/pull/531)), so `10,000km`
  is compared the same way as `10,000 km`.
- **`SentenceTokenCapChunking` and `StructuralChunking` count a literal
  special-token string in the source as ordinary text** ([#435](https://github.com/FalkorDB/GraphRAG-SDK/issues/435))
  instead of raising `ValueError` on text such as `<|endoftext|>`, as
  `ContextualChunking` already does. The same holds where entity and schema
  text is token-counted: `LLMVerifiedResolution` batching and the LLM dedup
  judge's prompt packing.
- **A citation inside a code fence longer than three backticks (or three
  tildes) is no longer counted as a citation** ([#452](https://github.com/FalkorDB/GraphRAG-SDK/issues/452)).
  A fence now closes only on a line holding just a run of the same character
  at least as long as the one that opened it, so a ```` block may hold ```
  lines and a run in the middle of a line does not end it.
- **A failed coreference model load no longer leaves `transformers` patched**
  ([#461](https://github.com/FalkorDB/GraphRAG-SDK/issues/461)). The temporary
  `LongformerModel._sdpa_can_dispatch` override is now removed when the load
  raises, including before the fallback load. Concurrent loads run one at a time,
  so they no longer undo or keep each other's override.
- **`MarkdownLoader` keeps HTML blocks**
  ([#426](https://github.com/FalkorDB/GraphRAG-SDK/issues/426)). The loader
  emitted no element for an HTML block, so text such as
  `<div>Alice Smith is the CTO of Initech.</div>` never reached structural
  chunks. It is now emitted as an `html` element with its source lines.
- Incremental deduplication applies the near-miss limit after filtering for changed entities.
- **Prose extraction drops a numeric BOOLEAN value other than 0 or 1**
  ([#455](https://github.com/FalkorDB/GraphRAG-SDK/issues/455)). A number
  returned for a BOOLEAN attribute went through `bool()`, so `2`, `-1` or
  `0.5` was stored as `true`. Now only `0` and `1` (including `0.0` and
  `1.0`) become `false` and `true`, like the strings `"0"` and `"1"`. Any
  other number is dropped like any value that cannot be coerced: the property
  is left out of the write, so a new entity has no value for it and an
  existing entity keeps the value it already has.
- Grounded discovery skips the relation lookup when no entity type is detected.
- **`LiteLLMEmbedder` and `OpenRouterEmbedder` reject a `batch_size` below 1**
  ([#472](https://github.com/FalkorDB/GraphRAG-SDK/issues/472), item 18).
  A negative size made batch embedding return `[]` without calling the
  provider, and zero raised a `range()` error on the first batch call. Both now
  raise `ValueError` when constructed.
- **Changing a list from `DBpediaCatalog.link_entity()` no longer changes its
  cached result** ([#472](https://github.com/FalkorDB/GraphRAG-SDK/issues/472),
  item 14). The caller and the cache shared one list; each call now returns a copy.
- **An uppercase planner correction now wins over the draft before it**
  ([#472](https://github.com/FalkorDB/GraphRAG-SDK/issues/472), item 5). With
  `{"chunker": "sentence"}` then `{"chunker": "FIXED"}`, the planner picked
  `sentence`, because the object was chosen before its values were lowercased.
- **`CsvRecordLoader.load_records()` no longer blocks the event loop**
  ([#469](https://github.com/FalkorDB/GraphRAG-SDK/issues/469)). The pass that
  reads and checks the whole file now runs in a thread, as the text, Markdown
  and PDF loaders already do, so other coroutines keep running meanwhile.
- The cosine reranker rejects a negative `top_k` instead of silently slicing results.
- Graph statistics count a node once under each label it carries.
- DBpedia label lookups escape control characters in SPARQL string literals.
- Coreference no longer rewrites object `her` as a possessive pronoun.
- **A `.markdown` file is parsed as Markdown, like `.md`**
  ([#459](https://github.com/FalkorDB/GraphRAG-SDK/issues/459)). The default
  loaders for ingestion and ontology discovery and the files tool only checked
  `.md`, so a `.markdown` file was read as plain text with no headers or
  sections. As with `.md`, loading a `.markdown` file now needs the optional
  `markdown-it-py` parser (`pip install graphrag-sdk[markdown]`); without it,
  the load fails instead of falling back to plain text.
- **`backfill_relation_pattern()` no longer marks a chunk done when its edge writes fail.** The chunk is listed in `failed_chunks` and a later run retries it.
- **`ingest(files=...)` takes a file path as given**
  ([#465](https://github.com/FalkorDB/GraphRAG-SDK/issues/465)). Leading and
  trailing spaces were stripped, so the listed ` report.txt` read its sibling
  `report.txt`. A path with extra spaces that names no file is now an error.
  Globs keep their spaces too; `PlanRule.from_dict` still trims a rule's
  `match`.
- **A `datetime` in a `DATE` column is stored as the day**, not with its time of
  day ([#466](https://github.com/FalkorDB/GraphRAG-SDK/issues/466)), the same
  as a date written as text.
  Values already stored keep their timestamp strings: refresh a node table with
  `update(..., force=True)` and its original record loader, and ingest a
  relationship table's source again.
- **The default GLiNER entity extractor loads again on a fresh install.**
  torch 2.16.0 (17 Dec 2026) removed `torch.jit.script`, and gliner holds
  transformers below 5.23, whose DeBERTa module uses it at import, so
  `GLiNER.from_pretrained()` raised `ModelLoadError` (`module 'torch.jit' has
  no attribute 'script'`) and ingestion with the default extractor failed. The
  SDK now requires `torch<2.16`. On 1.8.0 or earlier, install
  `"torch<2.16"` to work around it.

### Security

- **A tenant ID can't name another graph's ontology graph.**
  `GraphRAGToolkit.for_tenant()` names a tenant's graph `<base>__<tenant_id>`,
  and a graph's ontology lives in `<graph>__ontology`. So tenant
  `acme__ontology` was given tenant `acme`'s ontology graph, and tenant
  `ontology` the base graph's, and could read, change or delete it. A tenant ID
  of `ontology`, or one ending in `__ontology`, is now refused with a
  `ValueError`. **Breaking** only for a tenant that already has such an ID,
  which was sharing that graph.
- **Text-to-Cypher bounds the work of a generated query.** A `LIMIT 25` was
  added only when no `LIMIT` appeared anywhere, so an explicit `LIMIT 1000000`,
  a `LIMIT` on an inner `WITH`, or an alias named `` `LIMIT` `` let a query
  return every row, and an unbounded path (`-[*]-`) could walk the whole graph.
  Now the final `LIMIT` above 25 is lowered to 25 (or to `max_cypher_out`, if
  that is larger), and a query without one gets `LIMIT 25`. A `LIMIT` that
  isn't a whole number, a variable-length path without an upper bound of at
  most 5 hops (in decimal digits), or a `UNION` (whose final `LIMIT` bounds
  only its last part) is refused, so the model is asked again; the generation
  prompt states these rules, so the model need not learn them from a refusal.
  A property,
  label or map key spelled `limit` is not taken for a `LIMIT`. A generated
  query runs for at most 10 seconds, also when the connection's
  `query_timeout_ms` is longer or sets none (`None` or `0`); with none, a
  server whose `TIMEOUT_MAX` is lower runs it under that instead of refusing
  it. New
  constants: `MAX_GENERATED_ROWS`, `MAX_GENERATED_HOPS`,
  `MAX_GENERATED_QUERY_MS`; `generate_cypher()` and
  `execute_cypher_retrieval()` take `max_rows=`.
- **An ingest call walks the files root once, however many globs it has.**
  `ingest(files=[...])` takes up to 200 paths or globs, and each glob walked the
  whole files root (up to 100,000 entries) before duplicates were dropped:
  200 copies of one glob over 20,000 files took 80 s; now 0.4 s. A repeated
  entry is read once (globs compare case-insensitively), and one call's globs
  times the files under the root may make at most 2,000,000 comparisons
  (`MAX_GLOB_CHECKS`, 20 globs over 100,000 files), or the call is refused.
- **Markdown is parsed for its structure only within a budget.** The Markdown
  parser made about 600 MiB of state per MiB of headings or short paragraphs
  (gigabytes for one file under the 50 MiB file limit), and a table's rows
  multiply by its columns (1 MiB of wide tables ran for over nine minutes).
  `MarkdownLoader` (and `ingest(files=...)`) now reads a file of over
  1,000,000 lines, or one that would make over 200,000 parser tokens, as plain
  text, without its structure; a table is given only the lines its tokens
  allow, so it stops before it passes the budget. The largest of 420,882 real
  Markdown files measured makes 164,119 tokens. Each limit is a
  `MarkdownLoader(max_lines=, max_tokens=)` argument (`None` lifts it). The
  parser's inline pass is off (only the block structure was read), and a
  heading over 200 characters is cut to 200 in the breadcrumbs below it: the
  structural chunker starts every element's text with them, so six 16 KiB
  headings over 1,600 short paragraphs made 150 MiB of chunk text from a 100
  KiB file.
- **PDFs from the files root are read in a child process with limits.**
  A PDF's text is read a whole page at a time, so a small page could make the
  parser use any amount of memory and time before the character limit
  counted it: a 1,715-byte PDF of nested forms kept PyMuPDF busy for over
  five minutes in the toolkit's own process. `preview_files` and
  `ingest(files=...)` now read every PDF through `read_pdf_isolated()`, a
  child process that is stopped after 10 minutes of wall time (1 minute for a
  preview sample), after as much CPU time where the OS limits it, and, on
  Linux, past 2 GiB of address space: that PDF now fails in 10 s with "needs
  more than 2,048 MiB of memory" while the server stays under 90 MiB. Page
  and character limits and their errors are unchanged, and a normal PDF reads
  to the same text. `PdfLoader(isolated=True)` does the same for `rag.ingest()`
  (default `False`), with the reader opening the file itself. The reader
  keeps any stricter limit it inherits. A preview sample is read through
  `sample_pdf_isolated()`, which cuts each page to the sample's size in the
  child, so the server receives less than twice the sample's characters
  however much a page expands; on POSIX the child reads the file the preview
  opened and checked, so the server never holds its bytes (a 30 MB PDF peaked
  at 60 MB in the server when they were sent, 0.1 MB now). At most 4 readers
  run at once, previews and ingestion together (`PDF_MAX_READERS`; the others
  wait). The limits are `pdf_loader.PDF_PARSE_SECONDS`,
  `PDF_SAMPLE_SECONDS` and `PDF_PARSE_MEMORY_BYTES` (`None` reads without the
  memory limit; on Linux a reader that cannot set it reads nothing). The
  reader runs as `sys.executable -I`, so the server must run on a Python
  interpreter that can import the PDF library: a frozen app (PyInstaller) has
  none and is refused with a `LoaderError`, and a host that embeds Python
  under its own executable (uWSGI) cannot read PDFs this way.
- **The SSE server bounds message POSTs before MCP reads them.**
  `max_concurrent_calls` counts a tool call only once MCP has parsed its
  message, so a client holding the token could keep any number of large or
  slow message bodies in memory first; only `mcp` 2.1+ caps a body (at 4 MiB),
  and `mcp>=2` allows 2.0. An SDK middleware in front of `/messages/`, after
  the token check and the transport's own Host, Origin and Content-Type
  check (any other method than POST is answered `405` with `Allow: POST`
  first, as the transport answers it), now reads at most 64 message POSTs at once
  (`max_pending_messages`, else `503` with `Retry-After`), at most 4 MiB of
  body each (`max_message_bytes`, else `413`, from `Content-Length` or as the
  body arrives), and each body whole within 30 s (`MESSAGE_READ_SECONDS`,
  else `408`). Both limits are `GraphRAGMCPServer` arguments and
  `--max-message-bytes` / `--max-pending-messages` flags (with
  `GRAPHRAG_MCP_MAX_MESSAGE_BYTES` / `GRAPHRAG_MCP_MAX_PENDING_MESSAGES`);
  `None` or `0` lifts one. The transport's own body cap (`mcp` 2.3+) is set
  to `max_message_bytes`, so it does not refuse what that allows.

## [1.8.0] - 2026-12-16

Security fixes from a review of the SDK: text-to-Cypher runs its query
read-only, a PDF is limited to 10,000 pages and 50,000,000 characters of
text, the MCP server can serve HTTPS and limits the tool calls it runs at
once (16) and its SSE connections (32), and on Windows a file reached through
a link swapped into `files_root` is refused. Three changes can break a setup
that worked before: a PDF over either limit is refused,
`ConnectionConfig.from_url()` decodes percent-encoded credentials, and an MCP
client that runs more than 16 tool calls at once gets busy errors for the
extra ones. `update()` no longer loses facts when two chunks of a document
repeat their text or when extraction is incomplete, a chunker's or document's
metadata no longer overwrites their own fields, and `ContextualChunking`
counts tokens with its base chunker's tokenizer.

### Security

- **Text-to-Cypher runs the generated query read-only.** With
  `enable_cypher=True`, a question could steer the model into a write that
  passed validation: a comment between a keyword and what follows it
  (`SET/**/n.name`), or `//` inside a string, hid the write from the text
  check, and the query ran as an ordinary write, changing or deleting every
  node it matched. The query now runs with `GRAPH.RO_QUERY`, so FalkorDB
  refuses any write. The validator also reads strings and comments as
  FalkorDB does, so it rejects these forms and the model is asked again.
- **A PDF is limited to 10,000 pages and 50,000,000 characters of text**, in
  `PdfLoader` and in the toolkit's `ingest(files=...)`. A small PDF whose
  pages all draw one shared content stream extracts to hundreds of times its
  size (a 79 KB file to 30 million characters), all of it held in memory
  before any limit applied; `max_file_bytes` bounds only the file. A PDF over
  a limit now raises `LoaderError`: the page count is checked before any page
  is read, and reading stops at the page that passes the text limit.
  `PdfLoader(max_pages=..., max_chars=...)` sets the limits, and `None` lifts
  one. **Breaking:** a PDF over either limit, which loaded before, is now
  refused.
- **The MCP server can serve HTTPS, and warns when it serves plain HTTP off
  localhost.** Off localhost the bearer token is the only credential, and
  the SSE server only spoke plain HTTP, so anyone on the network path could
  read the token and replay it, with every tool served (the write tools
  unless `--read-only`). `--ssl-certfile` / `--ssl-keyfile` (or
  `GRAPHRAG_MCP_SSL_CERTFILE` / `GRAPHRAG_MCP_SSL_KEYFILE`, or `ssl_certfile=`
  / `ssl_keyfile=` to `run("sse", ...)`) now serve HTTPS. Serving plain HTTP
  off localhost still works, for a TLS-terminating proxy in front, but logs
  a warning. A key file without a certificate, or a path that is not a
  file, stops the server before it starts.
- **On Windows, a file reached through a junction swapped in while it was
  opened is refused.** Without `dir_fd`, the toolkit checks a file's path is
  under `files_root` and then opens it by name, which follows a symlink or
  junction swapped in between, so a file outside the root could be
  previewed or ingested, or a hidden one inside it. The open file's own
  path, from `GetFinalPathNameByHandleW`, must now be the path that was
  validated, so a file reached through any link is refused. POSIX already
  opened each folder without following links and is unchanged.

- **The MCP server limits the tool calls it runs at once and its SSE
  connections.** Every connection and call ran as soon as it came, so one
  client holding the token, or any local one, could keep the database, the
  model provider (and its bill) and the server busy for everyone. At most 16
  tool calls now run at once across all clients; a call past that comes back
  at once as a "busy" error the agent can retry; a cancelled call keeps its
  place until the file work it started in worker threads ends, as a thread
  cannot be stopped. At most 32 SSE connections
  are served at once; one more is answered `503` with `Retry-After`. Set
  them with `GraphRAGMCPServer(max_concurrent_calls=..., max_connections=...)`
  (`None` lifts one), `--max-concurrent-calls` / `--max-connections` or
  `GRAPHRAG_MCP_MAX_CONCURRENT_CALLS` / `GRAPHRAG_MCP_MAX_CONNECTIONS` (`0`
  lifts one). A client that ran more calls at once than that now gets busy
  errors for the extra ones.

### Fixed

- **Text-to-Cypher keeps a generated query's string values and `path`
  properties.** The fixes applied before a generated query runs also
  rewrote text inside strings: `'shortestPath(x)'` was searched for as
  `'(x)'`, and `'path = joy'` as `'joy'`. A property named `path` lost its
  name (`d.path = 'a.md'` became `d.'a.md'`, which fails), and a `LIMIT` in
  a string or comment kept the default `LIMIT 25` from being added. Strings,
  backticked names and comments are now kept as written. A query ending in
  `;` and a comment (`RETURN n; // done`) got `LIMIT 25` after the `;`, a
  second statement that fails; the `;` is now dropped first.
- **`update()` no longer drops entities or relationships when two chunks of a
  document have identical text** ([#470](https://github.com/FalkorDB/GraphRAG-SDK/issues/470)).
  The chunk cache rebuilt both from one of them, so what only the other had
  extracted was lost. Such chunks are now extracted again.
- **`update()` keeps the previous version when extraction is incomplete.** A
  failed or skipped chunk used to be reported while the update still cut over,
  deleting facts only the old chunks held. It now raises `ExtractionError`
  before writing any entity or relationship.
- **Chunker metadata no longer overwrites a Chunk's own fields**
  ([#462](https://github.com/FalkorDB/GraphRAG-SDK/issues/462)). A custom
  chunker returning `text`, `index` or `id` in `TextChunk.metadata` replaced the
  stored passage, position or node id. The chunk's values are now kept.
  The same applies to `DocumentInfo.metadata`: `id`, `path` and `content_hash`
  no longer replace the Document's own values.
- **`FixedSizeChunking` and `SentenceTokenCapChunking` reject a negative
  overlap** (`chunk_overlap`, `overlap_sentences`) with a `ValueError` instead
  of accepting it and silently dropping text between chunks.
- **`MarkdownLoader` raises `LoaderError` on a file that is not valid in the
  configured encoding** instead of a bare `UnicodeDecodeError`, matching
  `TextLoader`.
- **`ContextualChunking` counts tokens with its base chunker's tokenizer**
  ([#445](https://github.com/FalkorDB/GraphRAG-SDK/issues/445)). With a
  custom `base_chunker`, the `max_document_tokens` cut and the `token_count`
  metadata always used `cl100k_base`, so a chunker on another encoding
  (`SentenceTokenCapChunking(encoding_name="o200k_base")`) was measured in
  the wrong tokens. The base chunker's `encoding_name` is now used, with
  `cl100k_base` for a chunker that has none, and an `encoding_name` given
  next to `base_chunker` is accepted as an override instead of refused.
- **`ConnectionConfig.from_url()` decodes percent-encoded credentials**
  ([#468](https://github.com/FalkorDB/GraphRAG-SDK/issues/468)). A user or
  password with a reserved character has to be percent-encoded in a URL, and
  it was passed on still encoded:
  `from_url("redis://user%40example.com:p%3Ass@db.example:6380")` gave the
  user `user%40example.com` and the password `p%3Ass`, not the credentials
  the URL stands for. Both are now decoded once, as redis-py's own
  `from_url()` does: the user is `user@example.com` and the password `p:ss`.
  A `+` stays a `+`, and a `%` that does not start an escape is kept.
  **Breaking:** a user or password that holds a literal `%` followed by two
  hex digits must now be written with `%25` in the URL, or passed as the
  `username` or `password` keyword argument, which is never decoded.

## [1.7.1] - 2026-12-02

### Fixed

- **One edge whose embedding is not a vector no longer empties the relation
  walk** ([#413](https://github.com/FalkorDB/GraphRAG-SDK/issues/413),
  regression in 1.7.0). Since 1.7.0 the walk ranks edges by their embedding's
  cosine distance to the question, in one query for all the top entities. An
  embedding stored as a list (a client that reads `properties(r)` gets the
  vector back as a list and writes the list back) or a string failed that
  query, so retrieval returned no relationships at all, and the agent's
  `retrieve` tool failed. Such an edge now ranks with the edges that have no
  embedding. A vector of another dimension (another embedding model) cannot
  be checked inside a query; when FalkorDB rejects the ranking, the walk runs
  again unranked and logs a warning. The relationship vector search's scan,
  used when the RELATES vector index is missing, skips non-vector embeddings
  too.
- **Text-to-Cypher no longer steers rows to the entity description**
  ([#414](https://github.com/FalkorDB/GraphRAG-SDK/issues/414), regression in
  1.7.0). A rule added in 1.7.0 named `e.description` as the property to
  return, so lookups came back with each entity's description, a summary of
  every passage that mentions it, which could bury the answer. The prompt now
  asks for `name` and the schema's properties that answer the question, and
  for the description only when the question asks what the entity is; its
  examples no longer return it.
- **Text-to-Cypher knows which labels a relation connects**
  ([#412](https://github.com/FalkorDB/GraphRAG-SDK/issues/412)). Every edge is
  `RELATES`, and the prompt listed only the relation types, so the model
  guessed the far label; a wrong guess ran, returned no rows, and the question
  was answered from unrelated passages. The prompt now shows each relation's
  declared patterns, source first (`HAS_ROLE: (:Person)->(:Department)`), with
  one example query. Relations without patterns are listed as before.
- **`update(cache_unchanged_chunks=True)` loads the model before writing,
  too.** 1.7.0 loads a GLiNER or spaCy model before a document's chunks are
  written. On this path the extractor is wrapped in `CachedChunkExtraction`,
  which did not pass `prepare()` on, so the model first loaded during
  extraction, after the pending chunks were written; `update()` then removed
  them, and the live document was not touched. The wrapper now prepares the
  strategy it wraps, so a model that cannot load fails before any write, and
  no chunks are left behind if that cleanup fails or when
  `CachedChunkExtraction` is used with `IngestionPipeline` directly. An
  update that gets past the content-hash check (the document changed, or
  `force=True`) now loads the model even when every chunk is unchanged and
  nothing is extracted, since `prepare()` runs before the chunk cache is
  checked: such an update fails with `ModelLoadError` where the model cannot
  load (offline, not downloaded), and the first one in a process pays for
  the load. An unchanged document with `force=False` still returns
  `no_op=True` without touching the model.
- **MCP redaction stops an unterminated quoted secret at a carriage return.**
  Quoted secrets are masked in error text, but an unterminated value could
  consume text after a `\r`. The mask now stops at either `\r` or `\n`,
  including when a backslash precedes the line break. A quoted value that
  closes is still masked whole, across a `\r` inside it.
- **Dedup keeps both edges' text when a merge collapses two relationships**
  ([#371](https://github.com/FalkorDB/GraphRAG-SDK/issues/371)). When two
  merged entities each had a `RELATES` edge of the same type to the same
  entity, the edges became one and the duplicate's `description` and `fact`
  replaced the survivor's, so one side's evidence was lost, from relationship
  search too (an edge's embedding is built from its `fact`). The collapsed
  edge now keeps both descriptions, each once, joined with ` | `, and its
  `fact` is rebuilt from them; `finalize()` embeds it again when it changed.
- **The SDK imports on Python 3.10 under macOS 27.** scipy 1.15 is the last
  series for Python 3.10, and its macOS wheels include gfortran-built modules
  (PROPACK, three ODE solvers and COBYLA) that the macOS 27 loader refuses: "section
  '__DATA/__thread_bss' has a zero-fill section type, but offset field is not
  zero". `import graphrag_sdk` reaches one of them through
  `scipy.cluster.hierarchy`, and so does the default GLiNER model's load, so
  both failed. On Python 3.10 under macOS, scipy is now held below 1.15
  (1.14.1 loads). Other platforms and Python 3.11+ keep `scipy>=1.11,<2`.
  Earlier SDK versions were affected too; on one of them, installing
  `scipy<1.15` fixes it.

## [1.7.0] - 2026-11-23

Retrieval context reads the same in every strategy, one edge per relation
line, with a few more passages by default; prompts or token budgets tuned to
the old output may need a look. Any reasoning model works without a setting,
and `graphrag-mcp` defaults to `gpt-6-luna` before gpt-4o-mini leaves OpenAI's
API. An entity's description is stored once: the `descriptions` list is no
longer written, and a count of the pieces stands in for the second copy.
Graphs written by earlier versions read as before. `finalize()` gives chunks a
readable name. GLiNER fails loudly when its model cannot load, ontology
discovery survives a temporary model error, a new graph accepts its first
declared ontology, the dedup judge's one-member groups no longer leave
entities pending, and the agent asks before adding types to an ontology the
user supplied.

### Changed

- **Retrieval context is a little larger and reads the same everywhere.**
  `MultiPathRetrieval`'s `chunk_top_k` default goes from 15 to 20, and the
  passages shown follow it. Every relation line is now one edge,
  `src —[TYPE]→ tgt: description [key: value]` (the edge's description first,
  its `fact` only when it has none), in place of the old two-hop chain lines.
  `LocalRetrieval`'s related entities read `name (Type): description [key:
  value]` instead of a raw dict. Entity lines carry their table values, cut
  near 200 characters even when one value alone is longer, and two entities
  that share a name but hold different values stay two lines. Relation lines
  from vector search carry a relationship table's values too, the walk does
  not return an edge twice, and two edges between same-name entities with
  different evidence both stay. `LocalRetrieval` leaves out chunks of a
  document mid-update, and text-to-Cypher rows that return lists, maps or
  whole chunks read as text. A relationship table's edges have no embedding,
  so the question-ranked walk keeps a share of its room for them, and an
  `aliases` value stored as a single string counts as one alias instead of
  failing name search. `LocalRetrieval`, like `MultiPathRetrieval`, shows a
  contextual chunk's own text without the model-written context, and
  reranking embeds only the candidates without a stored vector however many
  there are, instead of re-embedding them all when more than a tenth lack one.
  Prompts or token budgets tuned to the old output may need a look.
- **Any reasoning model works without a setting.** `LiteLLM` and
  `OpenRouterLLM` decided how to send `temperature` and the token cap by the
  model's name, and knew only names starting `o1`, `o3` and `gpt-5`. A model
  outside that list, such as `gpt-6-luna` (OpenAI's suggested replacement for
  gpt-4.1 and gpt-4o-mini, which leave its API on 14 January 2027), `o4-mini`,
  or any model behind an Azure deployment name, got `temperature=0.0` and
  `max_tokens`, and a model that rejects them failed every call. The name is now
  only a first guess (`o4` and `gpt-6` added): when a model rejects
  `temperature` or `max_tokens`, the request is sent again at once without the
  temperature, or with `max_completion_tokens`, and the LLM keeps that for its
  later requests. These re-sends do not count against `max_retries` and wait
  for no backoff. LiteLLM raises the rejection itself, before any network call,
  for the models it knows, so they cost nothing; any other model costs at most
  one rejected request per parameter. With `reasoning_effort="none"`, on the
  LLM or on a call, the temperature is sent, since a gpt-5.x model with
  reasoning off takes one; a temperature rejected at one `reasoning_effort` is
  dropped at that effort only. A re-sent request gets its own `timeout`.
  LiteLLM's own `supports_reasoning` flag was not used: it is also true for
  Claude and Gemini, which take a temperature.
- A call's `max_tokens=None` now means no output limit on every model; on a
  reasoning model it used to fall back to the LLM's own `max_tokens`. The
  LLM's `max_tokens` no longer overwrites a `max_completion_tokens` passed
  with a call.
- **`graphrag-mcp` defaults to `openai/gpt-6-luna`.** Without
  `GRAPHRAG_MODEL`, the MCP server used `gpt-4o-mini`, which leaves OpenAI's
  API on 14 January 2027. It now uses `openai/gpt-6-luna` with reasoning off
  (`reasoning_effort="none"`). A model set in `GRAPHRAG_MODEL`, including an
  Azure deployment, is used as before.
- **An entity's description is stored once.** A description of more than one
  piece (what several chunks said, or a merge) was stored twice: as the
  `descriptions` list and as `description`, the same text joined with `" | "`.
  Search, prompts, the dedup judge and the tools only ever read `description`,
  so the list is no longer written, on entities or on `MENTIONED_IN` edges.
  In its place, a description of two or more pieces carries
  `description_piece_count`, the number of pieces: an integer, not a second
  copy of the text. A `|` inside one piece is stored as `" ¦ "`, so a
  description with a count splits back into its pieces exactly at `|`; one
  without a count is read whole. The limits are unchanged: a write adds at most
  20 pieces and `finalize()` summarises an entity holding more than 5 (found by
  the count, without reading the text). Graphs written by earlier versions keep
  working: their text has no count, so it is read as it was written, each list
  item one piece and a description without a list one piece, `|` and all (a
  table row's evidence stays one piece). The next write of a description stores
  it with a count and drops the list. A custom extractor's description is one
  piece too, and so is a `description` written straight to the graph on an
  entity without a count; one written straight over a description that has a
  count must also remove `description_piece_count`, or it is split at `|`.
- **An ontology attribute named `description` no longer replaces the
  extracted description.** What the chunks said wins; the attribute's value
  stands in only where they said nothing.

### Added

- **`finalize()` gives chunks a readable name.** A `Chunk` written without a
  `name` is shown by its UUID in a graph browser; `finalize()` now sets it to
  `"<document id> · chunk <index>"`. A chunk that already has a name is left
  alone, so a repeat call names only chunks that are still unnamed, a chunk that
  is a table row is left alone (its cells are its properties, and a column called
  `name` is `Chunk.name`), and a document that `update()` is still
  replacing is skipped. `finalize(name_chunks=False)` leaves chunks as written,
  and `FinalizeResult.chunks_named` counts what was named (#226).

### Fixed

- **`ConnectionConfig.from_url()` keyword arguments override the URL.** Only
  `ssl` could be overridden: passing `host`, `port`, `username` or `password`
  raised `TypeError: got multiple values for keyword argument`, as in
  `from_url("rediss://user:pw@host:6380", port=7000)`. Every keyword argument
  now wins over the value parsed from the URL, and an explicit `None` clears
  one, such as the URL's credentials (#405).

- **GLiNER no longer fails silently on a clean install.** The default GLiNER
  model needs `protobuf` to load its tokenizer, and a clean install did not
  include it. The load failed with "Error parsing line ... spm.model", every
  chunk logged "Step 1 NER failed", and extraction quietly continued with the
  LLM only. `protobuf` is now a dependency. If a GLiNER model still cannot load,
  ingestion fails once with a clear `ModelLoadError` (an `ExtractionError`)
  naming the model and, when `protobuf` is missing, the package to install. The
  failure is remembered for 60 seconds rather than retried for every chunk, then
  a later ingest tries the load again. A missing or broken package raises
  `ModelImportError`, which is also an `ImportError`, so `except ImportError`
  still catches a missing `gliner` as before. A plain `ExtractionError` from a
  custom extractor still fails only its own chunk.
  - The model loads before a document's chunks are written (a new
    `ExtractionStrategy.prepare()` and `EntityExtractor.ensure_ready()`, both
    no-ops by default), so a broken model leaves no half-written document.
  - `SpacyExtractor` raises `ModelLoadError` for a missing package or model
    (still an `ImportError` / `OSError`) or any other load or import failure,
    such as a missing pipeline plugin or a numpy version mismatch (the hint says
    to install the extra only when spaCy itself is missing), and, like GLiNER, tries the load
    again after 60 s, so a model downloaded later is picked up without a
    restart. Grounded discovery stops on a `ModelLoadError` instead of
    returning an empty ontology.
  - `CompositeExtractor` lets every member finish the chunk before raising, so
    a member in a worker thread (GLiNER, spaCy) is not abandoned mid-inference
    and its load error is the one reported. A `TimeoutError` or
    `ConnectionError` now fails only its member, on every Python version. A
    member without `ensure_ready()` counts as ready.

- **The dedup judge accepts a one-member group.** The model sometimes answered
  a set with a group of one entity carrying a name (`SET 1 GROUP: 5 | NAME:
  ...`). The run rejected the whole set, asked again, got the same answer all
  three times, and left the set's entities pending, so they were never
  deduplicated. A one-member group now means that entity has no duplicate: it
  stands alone and the name or `KEEP` on it is not used; the set's other groups
  are kept. Two exceptions still ask the set again, since the judge meant a
  merge it did not write: two one-member groups with the same name, and a
  one-member group named as another member. A member number written twice
  (`GROUP: 1, 2, 2`) is still read once.

- **The agent asks before adding types to the user's ontology.** When
  ingestion drops types the ontology lacks, the MCP guide and the ingest hint
  told the agent to add them with `set_ontology` on its own, even when the user
  had supplied the ontology. Now, unless the agent designed the ontology in the
  same conversation (a user's, the operator's, or one already in the graph),
  it shows the user what was dropped and adds only what they approve; the rest
  stays out of the graph. An ontology the agent designed itself is still
  extended by the agent, which tells the user what it added. The approval
  hint now comes before the ready-made `set_ontology` call, and when a toolkit
  does not serve `set_ontology`, the hint no longer suggests it and says only
  the server operator can add types.

- **One temporary model error no longer fails ontology discovery.**
  `extract_with_retry` turns off the SDK provider's retry loop so its attempt
  count stays exact, and it retried only responses that failed to parse or
  failed semantic validation. A call that failed outright (an HTTP 500 from
  Azure, a 429, a dropped connection) was retried only by the HTTP client's
  own two retries, normally a couple of seconds, so one such error that
  outlasted them among the ~20 calls of a discovery run failed the whole run.
  Those are now retried up to twice more with a backoff, apart from the parse
  budget. A request that timed out at the provider (HTTP 408, or the OpenAI
  client's timeout error) counts as temporary too; other 4xx errors (400, 401,
  a content filter) still fail at once. `is_transient_llm_error()` in
  `core/providers/_retry.py` decides which is which: the HTTP status for
  provider responses (5xx, 408, 409, 429), or a connection error when there is
  no status (the built-in `ConnectionError`, the OpenAI client's
  `APIConnectionError` that OpenRouter raises, or an httpx, aiohttp or
  requests connection error from a custom provider, also when it is the cause
  of the error the provider raises). The retry warning logs the exception type
  and HTTP status only.
- **Missing ontology attributes no longer erase extracted values.**
  Values absent from a chunk no longer overwrite values from other chunks or
  system properties such as `description`; resolution merges also fill
  `None` properties from duplicates and preserve every description during
  cross-label merges (#362).
- **`update()` with `cache_unchanged_chunks` kept one fact per entity pair.**
  `CachedChunkExtraction` keyed `RELATES` edges on the pair (rebuilding from
  the cache) or on `(start, "RELATES", end)` (merging), never on `rel_type`, so
  `Alice WORKS_AT Acme` and `Alice FOUNDED Acme` collapsed into one edge. The
  cached path dropped the second fact and the stale-edge sweep then deleted it
  from the graph; the merge path, which every extracted part goes through even
  with no cache hits, overwrote the first fact's `rel_type`, `fact` and
  `description`. Both now key on `rel_type` the way `upsert_relationships()`
  does (#361).
- **Mentions of entities the quality filter or ontology pruning dropped are
  no longer written.** Their `MENTIONED_IN` edges failed, so `ingest()`
  reported a false `mentions X/Y` in `incomplete_writes` and did not record
  the document's `content_hash`, and every later ingest processed the
  document again; when a dropped id matched another document's entity, the
  edge went to that unrelated entity. The quality filter also drops a node
  whose id or label is empty or only whitespace (#365).
- **The default extractor uses the stored ontology's entity types.** A
  `GraphRAG` created without an ontology, on a graph that already stores one,
  built its default extractor with `DEFAULT_ENTITY_TYPES`. The extraction
  prompt already listed the stored labels, so only the extractor's own
  `entity_types` was wrong (#363).
- **`finalize()` no longer fails on a pending dedup record whose lists lost
  entries.** A record read back with fewer `attempts` or `reasons` than `ids`
  (seen on FalkorDB 4.22.2) raised `IndexError` in every later `finalize()`.
  Such a list is now reset: counts read 0 and reasons read empty, so those
  entities are judged again. The reset record is written back while the
  dedup lock is held, so the warning is logged once (#380).
- **The missing-`finalize()` reminder counts only what was written.**
  `retrieve()` and `completion()` warn when documents were ingested and no
  deduplication ran since. Ingesting or re-syncing a table never armed that
  warning, so a session that loaded only tables was never told to run
  `finalize()`; re-ingesting unchanged text armed it although nothing was
  written. Table writes now count; unchanged text, unchanged tables and
  relationship-only tables do not (#364, #384).
- **A first ontology can give a default label its attributes.** Reading an
  empty ontology store seeds the eleven default labels with no attributes, and
  `register()` refused any new attribute or pattern on an existing label. So a
  new graph, read once, refused its first declared ontology: "Refusing to add
  new attribute(s) ['event_type', 'timestamp'] to existing label 'Event'". The
  refusal now applies only to a label that holds data (a node of that label,
  or an edge of that relation type, in the data graph). A label with none,
  including on a data graph that does not exist yet, may gain attributes and
  patterns. Type changes are still refused, and when a declaration adds to a
  stored label but the data graph cannot be read (a timeout, an unreachable
  server), `register()` fails with that error and writes nothing. A pattern or
  attribute added to a stored relation is written the way
  `add_relation_pattern` and relation attributes are, so every pattern of the
  relation keeps the same properties. The data check ignores the SDK's own
  structure edges (`PART_OF`, `NEXT_CHUNK`, `MENTIONED_IN`) and reads the data
  graph the store belongs to. The message for a label that holds data says to
  declare it without the additions and add them with `add_attribute` /
  `add_relation_pattern`, instead of "not yet supported" (#395).

## [1.6.0] - 2026-11-02

Agents can work with the graph. `GraphRAGToolkit` gives an agent you already
run read-only graph tools, `graphrag-mcp` serves them over MCP, and with a
files root the agent can also design the ontology and ingest a folder.
`ingest(auto=True)` lets a planner choose how each document is chunked,
extracted and resolved, within cheap limits by default. Structured ingestion
reads relationship-only tables: files whose rows are edges between entities
that already exist. An entity no longer grows with every mention: what each
chunk says about it moves onto its `MENTIONED_IN` edges, and `finalize()`
summarises an entity that holds more than 5 descriptions.

### Added

#### Agentic ingestion: an agent builds the graph from a folder (#275)

- **`GraphRAGToolkit(rag, files_root=...)` lets an agent ingest files.**
  `preview_files` returns one sample from the middle of each file, paged, so the
  agent can design one ontology for the whole corpus; `set_ontology` declares
  or extends it (adds only); `ingest(files=[...], plan=[rules])` ingests up to
  50 files per call, each with the chunker, extractor and resolver of the
  first rule matching its path. Paths stay inside the root and are read under
  their real on-disk spelling (symlinks resolved), so two spellings of one
  file, or a link and its target, ingest as one document; a file's document id
  is `file:` and that path relative to the root (`file:reports/q1.pdf`). On
  POSIX each file is opened folder by folder without following symlinks
  (`O_NOFOLLOW`, and `O_NONBLOCK` so a FIFO cannot block), from a root checked
  to be the folder recorded at start, checked with `fstat` to be a regular
  file, and read from that open handle, so a symlink swapped in after the
  check cannot read outside the root. On Windows the path is checked under the
  root and then reopened by name, so this guarantee is POSIX-only.
  `preview_files` reads only a window around the middle of each file (a few
  pages of a PDF), marks estimated lengths (`chars_estimated`) and shortens a
  page to fit the result size, with `next_offset` naming the first file left
  out; `ingest` refuses files over `max_file_bytes` (default 50 MiB). The
  `files` and `plan` arguments are offered only when a files root is set, and
  each `files` entry is capped at 1,024 characters.
- **Agent plans stay cheap.** Plan choices are limited by `plan_limits`
  (default `CHEAP_PLAN_LIMITS`: sentence, fixed or structural chunking, GLiNER
  extraction, exact resolution, and at most 1,000 chunks per file); anything
  else is replaced and the plan's `reason` says so. The `ingest` tool
  description and the server's guide tell the agent what each allowed option
  costs (`contextual`: +1 LLM call per chunk, each sending the whole document;
  `llm` extractor: +1 LLM call per chunk; `llm_verified`: up to `max_llm_pairs`
  LLM pair checks per document, a second ask for each confirmed cross-type
  match, one check per name shared across types and description summaries),
  so it chooses per file within the limits.
- **`GraphRAG.ingest(auto=True)` is cheap by default.** Without `plan_limits`,
  the default `LLMIngestionPlanner` may pick only `CHEAP_PLAN_LIMITS`, with
  `max_chunks=1000`; pass `plan_limits={...}` (which turns `auto` on) to allow
  contextual chunking, the `llm` extractor or `llm_verified` resolution. It is
  merged over `CHEAP_PLAN_LIMITS` (in `GraphRAGToolkit(plan_limits=...)` too): a
  key left out keeps its cheap value.
  `plan_limits` and `planner` together raise `ValueError`. The planner prompt
  quotes the document sample in a `<document>` block marked as data, whose
  instructions are to be ignored. `CHEAP_PLAN_LIMITS` (read-only) and
  `ChunkBudgetExceededError` are exported from `graphrag_sdk`.
- **`max_chunks` caps the chunks per document.** `LLMIngestionPlanner`
  and `RuleBasedIngestionPlanner` take `max_chunks=`: a document that splits
  into more chunks is refused with `ChunkBudgetExceededError` before anything
  of it is written or extracted. It is a chunk limit, not a request ceiling:
  `max_chunks=N` allows `N` extraction requests with `gliner` and about `2N`
  with the `llm` backend, before retries. For `contextual` chunking the base
  chunks are counted before the per-chunk context calls. The default `None`
  sets no limit. `max_llm_pairs` caps `llm_verified` pairs per document
  (cross-type rechecks, same-name cross-type checks and summary calls come on top), defaults to 500 for both
  planners, and is now kept with `tune_params=False` too. A tuned
  sentence-based window repeats at most half its tokens, so it advances by at
  least half.
- **Each ingest says what the ontology misses.** `IngestionResult.metadata
  ["pruned"]` and the tool's `pruned` count dropped entity and relation types,
  undeclared relation patterns, dangling relations and entities stored as
  `Unknown`. Relations dropped because an end is `Unknown` are counted in
  `unknown_endpoints`, with a hint to declare the missing entity type, not in
  `pattern_mismatches`. `ingest(files=..., reextract=true)` extracts those
  files again after the ontology is extended, planned and chunked like a first
  ingest (`ingest(text=..., document_id=..., reextract=true)` for text). The
  plan a file was last ingested with is remembered in memory only; after a
  restart the plan's `reason` says none was remembered. A file already in the
  graph whose content changed goes through `update()` (`status: "updated"`)
  instead of adding new chunks beside the old ones. Across every session of a
  toolkit, ingests run together but an update or re-extraction runs alone: it
  waits for the ingests already running, and ingests that come after it wait
  for it, since its orphan cleanup could delete an entity an ingest has
  written but not linked yet. Text ingest and re-extraction refuse a document
  read from a file, so text cannot overwrite or extend it: a text's
  `document_id` cannot start with `file:`, even without a files root, nor be
  the id of a stored document that carries a file loader's metadata
  (`loader`), stores a path other than its id, is a table, or names a file
  under the files root (`GraphRAG.ingest("notes/a.md")` stores the id
  `notes/a.md`).
- **`set_ontology` is atomic across sessions**: its load, merge and write run
  under one lock, an ontology given to `GraphRAG(...)` and not registered yet
  is registered first, and the extractor's ontology is refreshed from the
  store afterwards.
- **`set_ontology` is annotated destructive over MCP** and refuses labels with
  `:`, line breaks or other control characters, `__X__` names, and the SDK's
  own `Chunk`, `Document` and `Unknown`, each with a hint.
- **`finalize_policy="on_write"` skips finalize when nothing changed** (every
  document unchanged, or refused before writing). A finalize that fails after
  documents were written keeps the ingest result and says so in its `hint`.
- **Planner arguments are checked.** A `planner` that is not an instance with
  an async `plan()` raises `TypeError`; the planner call gets what is left of
  `ctx`'s latency budget and raises `LatencyBudgetExceededError` when it runs
  out. A document that cannot be loaded raises `LoaderError`. `update()` says
  in `metadata["plan_note"]` which strategies it defaulted (it does not
  re-plan), and logs it at WARNING after a planned ingest. A reply naming a
  strategy twice keeps the last; params are kept only with a valid id of
  their own, and replies are read up to 20,000 characters.
- **`RuleBasedIngestionPlanner`** maps glob rules to strategies with no LLM
  call, for `rag.ingest(paths, planner=...)` too.
- **`graphrag-mcp --files-root`** (or `GRAPHRAG_MCP_FILES_ROOT`) serves the
  file tools; without it no files are read. The filesystem root and the home
  folder are refused. The server's guide tells the agent to ask the user for
  their ontology first, and names `set_ontology` and `finalize` only when they
  are served.

#### Graph tools for your own agent, and an MCP server (#274)

- **`GraphRAGToolkit` gives an agent you already run read-only tools on the
  graph**: `status`, `get_ontology`, `retrieve` and
  `check_citations`, plus `ingest` and
  `finalize` for agents allowed to write: wrap a `GraphRAG` in
  `GraphRAGToolkit(rag)`.
  The SDK runs no agent loop: your agent plans, calls the tools and writes
  the answer. Every tool validates its input with a strict schema, caps its
  result size (its database queries use the configured per-query timeout), and
  returns a typed result
  whose `to_llm_text()` stays under a fixed size (8,000 characters by
  default), shared across its sections so a long relation list cannot push
  out the passages (which get twice the share, up to about 1,200 characters
  each); a cut section says how many items it omitted.
- **Every piece of evidence is numbered.** Entities, relations, facts and passages,
  and each `status` / `get_ontology` result, carry an `[n]` from a per-session ledger
  (`toolkit.new_session()`), and `check_citations(answer)` reports which `[n]`
  in a draft answer are real and whether the answer cites anything at all.
- **`retrieve` runs every search path unless the agent names a few.**
  `paths` picks from `facts`, `exact_names`, `fuzzy_names`, `links` and
  `passages`, so a question that only needs the source text skips the entity
  searches and the relation expansion. Leave it out to run them all; when the chosen
  paths find nothing, the result says to run again without them. With
  `expand_hops` 2–5 every hop gets a share of the relation cap, so the first
  hop cannot fill it and starve the deeper ones.
- **`graphrag-mcp` serves the same tools over MCP** (`pip install
  "graphrag-sdk[mcp]"`) to Claude Code, Cursor and any other MCP client, on
  stdio or SSE with a bearer token. `--read-only` (or
  `GRAPHRAG_MCP_READ_ONLY=1`) hides the write tools. The server sends a usage
  guide as its instructions and keeps one evidence ledger per client
  connection, including stateless SSE clients (the `mcp.Client` default), so
  one client can never cite another's evidence. Requires `mcp` 2.x; on stdio
  LiteLLM's debug output is silenced so stdout carries only the protocol.
- **Tool results never include internal nodes or embedding vectors**, and
  the read tools never write: the toolkit's own graph queries run as
  `GRAPH.RO_QUERY`, so the database refuses writes. `retrieve`'s search
  paths run the SDK's standard retrieval queries, which only read.
- **Read tools on a graph that does not exist** (never written, or deleted
  since) raise an error naming it and create nothing; the read-only check
  runs on every call. When the graph store cannot be reached they raise
  "Could not reach the graph store" instead of reporting an empty graph.
- **`check_citations`** accepts `[1, 2]` and `[1-3]`, and matches names as
  whole words, case-insensitively: every word of a multi-word name must be
  in the cited evidence, and a sentence's first word is checked when it is
  part of a name. Figures ignore trailing zeros (`2.80` = `2.8`). A sentence
  that says the graph lacks something needs no citation.
- **`MultiPathRetrieval(router=...)` runs only the paths a question needs.**
  `HeuristicPathRouter()` picks them from the question with no model call;
  `LLMPathRouter(llm)` asks the model once. Plans name ids from
  `RETRIEVAL_PATHS` (`relates`, `entity_cypher`, `entity_fulltext`,
  `expansion`, `chunks`), MultiPath's internal paths; the `retrieve` tool's
  agent-facing `paths` are `graphrag_sdk.tools.specs.RETRIEVE_PATHS`. An
  empty plan or a failing router runs every path, unless the latency budget
  is exhausted. `enable_cypher` still runs its path whatever the plan.
- **`ingest` and `finalize` are marked destructive** in their MCP
  annotations, so clients ask before running them. The MCP server keeps
  every reply valid JSON within its size limit (evidence cut or shortened
  to fit cannot be cited), and reports unexpected
  errors with a next step and with API keys and tokens masked.
- `pip install "graphrag-sdk[all]"` includes the MCP server.
- New example `graphrag_sdk/examples/12_agent_toolkit.py` and docs page
  *Agentic Retrieval*.

#### Structured ingestion: relationship-only tables (#337)

- **`Ontology(relationship_tables=[RelationshipMapping(...)])` reads a file
  whose every row is an edge between entities that already exist** —
  `consumed_batch.csv` joining a `Unit` to a `Batch` — and
  `ingest("consumed_batch.csv")` writes those edges and nothing else: no
  entity, event, `Document` or `Chunk`. `EndpointMapping(entity=, key=,
  column=)` finds each side by an exact label and a declared `STRING` key
  property, normally the signed key a `TableMapping` stores (`units__unit_id`),
  never the shared `entity_key` or a prose name. A fixed `type=` or an
  allow-listed `type_column=` gives the relationship type, and
  `direction="INCOMING"` swaps the ends. Typed edge properties, direction and
  the `missing_endpoint`/`ambiguous_endpoint` policies (`"error"` by default,
  or `"skip"`) are persisted with the ontology and round-trip through JSON. The
  whole file is validated and every endpoint resolved before the first write,
  each distinct key looked up once; under `"error"` a key that matches no node,
  or several, raises `RelationshipResolutionError` with the counts and up to
  100 samples, and nothing is written. Exact duplicate rows collapse; two rows
  for one edge with different properties are refused, unless a skip policy
  drops them anyway; a bad value in a row a skip policy drops does not fail
  the file either. Writes go in batches of 500, a blank cell (or a `LIST`
  cell with no items) clears the edge's value, and `RelationshipIngestionResult`
  reports the counts. Relationship (vector) search does not return these edges
  — every edge of one mapping carries the same template `fact` and no endpoint
  names — so `finalize()` does not embed an edge only relationship tables own,
  and they are found by graph queries, or from an entity found by name. On an
  edge a document also supports, the document's `fact` and embedding are kept.

- **A relationship table is a snapshot of its source, and an edge is shared,
  not owned.** The table's properties are signed (`consumed_batch__consumed_on`)
  and each edge lists the tables that wrote it in `structured_sources`. A
  re-ingest takes this source's contribution off the edges its file no longer
  has, a row a skip policy drops included, and deletes an edge only when no
  other relationship table and no document chunk supports it. Deleting a
  document keeps an edge a table still lists, and merging two nodes keeps every
  table on the merged edge. Each run is numbered from the database clock and
  its cleanup removes only what older runs left, which keeps most edges when
  two workers ingest one file at once; the runs are not serialized, so ingest
  one relationship file at a time. Cleanup waits until every batch is
  written, so after a short write (`incomplete_writes`) or an exception a plain
  retry converges. It reads only the table's own edges, through one range index
  on `RELATES.structured_sources` that the first relationship-table ingest on a
  graph creates (FalkorDB rebuilds the `RELATES` index once for it), and
  changes at most 10,000 edges per write.

- **Relationship tables in the rest of the API.** `drop_table(source)` removes
  the mapping, its contribution to every edge (deleting the edges nothing else
  supports) and its edge-property declarations, matching the exact stored path
  before the basename. `apply_changes()` takes relationship tables in `added`
  and `modified` and runs them after every other entry, so endpoints written in
  the same batch exist whatever order a git diff lists them in.
  `deleted=[path]` deletes a `Document` with that id when one exists, and
  otherwise removes the table's edges and keeps its mapping, as it does for a
  node table. `update()` refuses a relationship table, and so does
  `ingest(document_id=...)` unless the id names the table's source, which is
  how a renamed export finds its table. `rename_relation()` /
  `drop_relation()` refuse a type a relationship table writes, naming it. Declaring a file the SDK
  already proposed as a node table as a `RelationshipMapping` replaces the
  proposal; a declared `TableMapping` is never replaced, and a relationship
  table cannot share a property signature with any other table. While a
  relationship table resolves an endpoint by a key, `drop_table()` of the node
  table that signs it, `drop_attribute()` and `rename_attribute()` of it,
  redeclaring that table with another key column (unless the same declaration
  moves the endpoint to the new key), and declaring a proposal whose key it uses
  as a relationship table raise `ValueError` naming the relationship table. A
  declaration is checked as a whole at startup -- property types, endpoint
  keys, keys a table stops signing, signatures -- before any of it is written,
  so a failure changes nothing. A stored mapping whose key is already gone is
  skipped with a warning when the ontology loads, so the graph still opens.

### Changed

- **`SentenceTokenCapChunking` records the overlap each chunk has.** A chunk's
  `overlap_sentences` metadata is now the number of its sentences the next
  chunk repeats (0 on the last chunk), not the configured `overlap_sentences`,
  so new Chunk nodes differ from older ones in that property; chunk text, ids
  and cache hashes are unchanged. The new `max_overlap_fraction` option caps
  the share of a chunk's tokens the next chunk may repeat (#275).
- **An entity stays the same size however often it is mentioned.** Its node
  held a `source_chunk_ids` list and a `spans` JSON that grew with every
  mention and were rewritten on every write, and a merge appended every
  member's description to `descriptions`, without limit. Now which chunks
  mention an entity, where (`spans`) and what each says it is (`description`,
  and `descriptions` when there is more than one, each kept whole) are on its
  `MENTIONED_IN` edges, one per chunk, written once and deleted with the
  chunk; the node holds no chunk list. Ingest-time remaps and dedup merges
  carry both onto the surviving entity's edge, combining them when two land on
  one chunk, and a second write of an edge (`backfill_entity()` finding an
  entity extraction already found there) adds to it instead of replacing it. A second document that mentions an entity adds its description
  instead of replacing the first's (`SET n += props` kept only the last). A
  write adds descriptions up to 20 per node (it never cuts what a node already
  holds), and `finalize()`, after dedup, replaces those of every entity holding
  more than 5 with one LLM summary, marked `description_summarised`; a failed
  summary leaves the descriptions as they are and is listed in the new
  `FinalizeResult.description_summary_failures` (`descriptions_summarised`
  counts the rest), and dedup's work stays in place.
  `delete_document()` and `update()` record what the removed chunks' mention
  edges said, with their crash-safe cleanup state, and the cleanup takes
  exactly that text off the entities' descriptions (no LLM call), keeping what
  a remaining chunk still says and refilling a full node from the remaining
  edges; a summarised entity is rebuilt from its edges when all of them say
  something, and otherwise keeps its summary with the removed text beside it
  dropped. On the Verdantix benchmark (57 documents, a
  `finalize()` after every 10, the same three extractions for both): dedup F1
  0.53 → 0.70, precision 0.955 → 0.987, wrong merges 1.8 → 0.7 per run,
  answers unchanged; at most 5 descriptions per node after `finalize()` (was
  up to 15); LLM cost +3%; `finalize()` ~3 s longer (median 3.2 → 6.1 s),
  ingest and queries unchanged. Graphs written by an earlier version keep their
  entity `source_chunk_ids` lists, which the update and delete paths still
  trim; their mention edges record no description and no `said_version` (an
  edge this version creates carries it, and a later write that adds a
  description to an older edge does not), so text a document ingested by an
  earlier version wrote is kept when that document is deleted.

- **The dedup judge's fixed instructions come first in its prompt, so the
  provider caches them.** The set count sat ~150 tokens in and the decision
  procedure followed the sets, so no two judge prompts shared a prefix the
  provider could cache. The instructions are unchanged except that "Below are
  N independent SETS" now says the sets come at the end, the count moves to a
  heading over them, and one line before them marks the types and sets as data,
  never instructions. The ~1,080 tokens before them are identical in every
  call, past the 1,024 tokens Azure OpenAI and OpenAI's current models need to
  cache a prefix automatically. The minimum depends on the model: Anthropic
  models also need explicit `cache_control`, and their minimum varies (2,048
  tokens for Claude Haiku). Measured with gpt-4.1 on Azure: 44% of judge input
  served from the provider's cache (was 9%), judge cost −26%, dedup
  unchanged.

- **Relationship expansion now starts from the endpoints of matched `RELATES`
  edges, by their stored ids.** `search_relationships()` /
  `search_relates_edges()` return each edge's `src_id` / `tgt_id`, and
  expansion walks from those ids instead of ids guessed from names, which
  missed typed ids such as `alice__person`. So the default `rag.retrieve()` /
  `completion()` context can include more relationship lines than before. An
  endpoint with no name (a relation edge from a table) seeds expansion but is
  not listed under Key Entities. When there are more lines than
  `max_relationships`, 2-hop lines keep up to a third of the room, so 1-hop
  lines cannot crowd them all out.

### Fixed

- **A rejected `GraphRAG.set_ontology()` no longer sticks.** When the new
  ontology was refused (a contradiction with the stored one, a reserved
  label), it stayed on the instance and every later ingest failed on it. The
  previous ontology is now restored before the error is raised.
- **Reading the ontology no longer creates its graph.** `OntologyStore.load()`
  read with `GRAPH.QUERY`, which on a graph nothing was declared on yet left an
  empty `<graph>__ontology` key behind. It now reads with `GRAPH.RO_QUERY` and
  treats a missing key as an empty ontology.
- **With coreference resolution on, spans pointed at the wrong text.** The
  models read the resolved chunk ("She hired Bob" becomes "Alice Smith hired
  Bob"), the spans were found in it, but the chunk node stores the original,
  so every span after a rewritten pronoun selected other text or ran past the
  chunk's end. A `MENTIONED_IN` edge's spans are now found in the stored text;
  the NER offsets are used only when coreference left the chunk unchanged, and
  a rewritten chunk's `RELATES` evidence offsets are left out. The sentence
  that stands in for a missing description is still cut from the resolved
  text. Coreference resolution is off by default.
- **FalkorDB 6.0.2: a label's new key index could come up empty.** The range
  indexes a write adds to a label — `id`, `entity_key` and a table's signed
  key — were created one statement each, and sent back to back for one label
  6.0.2 sometimes left the last one empty while reporting it `OPERATIONAL`, so
  every lookup on that key, and any `MATCH` filtering on it, found nothing (8
  of 450 fresh 10,000-node graphs). A label's missing fields now go in one
  `CREATE INDEX`. The write that creates the index also waits for the build,
  up to 60 s and then warns and continues: FalkorDB plans without an index
  until it is built, and a 500-key lookup sent right after the `CREATE` on a
  1M-node label scanned the label once per key and timed out.
- **The relationship-extraction prompt shows the model valid JSON.** Its
  example was written with doubled braces (`{{ }}`), which `str.format()`
  inserts unchanged, so every relationship-extraction call asked for valid
  JSON while showing an example that does not parse (#376).

## [1.5.0] - 2026-10-22

Structured ingestion: tables are declared on the ontology, and a row and a
prose mention of the same thing become one node. `finalize()` deduplicates
incrementally: it checks only new entities against the whole graph, a judge
(an LLM by default) decides which are the same, and a run that is interrupted
is finished by the next one. Extraction is more complete: a default relation
vocabulary, GLiNER reading whole chunks, and a 384-token chunk default.
Re-ingesting an unchanged document is a no-op. FalkorDB 6.0.x is supported
and CI tests both engines.

**Upgrading from 1.4.0:**

- Upgrade the FalkorDB server to 4.20 or later first. This release refuses
  an older server with `FalkorDBVersionError` before anything is written; that
  includes `v4.18.0`, which 1.4.0's `docker-compose.yml` used.
- `finalize()` and `deduplicate_entities()` call the LLM (the dedup judge);
  in 1.4.0 they made no model call. `judge=False` raises `TypeError`; to keep
  deduplication LLM-free, pass a `DedupJudge` of your own.
- Entities in a graph built by 1.4.0 count as already checked. Run
  `finalize(dedup_all=True)` once to check every entity.
- `deduplicate_entities(fuzzy=True)` raises `ValueError`: the fuzzy phase is
  removed. `fuzzy=False` and `similarity_threshold=` are still accepted for
  this release, ignored, with a `DeprecationWarning`.
- A `.csv`, `.tsv`, `.psv` or `.tab` file is read as table records, not prose;
  `ingest(path, loader=TextLoader())` keeps the old behaviour.
- `SemanticResolution` and `DescriptionMergeResolution` are removed (see
  **Removed**).

### Added

#### Structured ingestion — tables declared on the ontology, one node for a row and its mention

- **`Ontology(tables=[TableMapping(...)])`** declares what a table's columns mean,
  next to the entity types, and `ingest("employees.csv")` reads the file as
  records instead of prose. No model is involved: identity comes from a declared
  key and every property type is declared rather than inferred, so the same file
  always produces the same graph. Run a CSV through the prose path and `age`
  becomes the string `"34"` if it survives at all; nothing can be averaged,
  filtered numerically or joined on a key. A `.csv`, `.tsv`, `.psv` or `.tab`
  takes the record path on its extension and its mapping is found by filename —
  there is no `mapping=` argument, so the call for a table is the call for a
  document and the two cannot disagree about how a file is read. A file that
  really is prose living in columns opts out with
  `ingest(path, loader=TextLoader())`. A table inside a batch list is refused:
  each table is written on its own, so one bad row cannot fail the batch.
  `ingest_sync()` mirrors the call.

- **`TableMapping`, `Column` and `Link` are the whole declaration surface.** A
  table describes one entity per record: `key=` identifies the row, `name=` is
  its display name, `properties={"age": Column("age", "INTEGER")}` types the
  columns (`STRING`, `INTEGER`, `FLOAT`, `BOOLEAN`, `DATE`, `LIST`) and
  `links=[Link("WORKS_AT", to="Organization", by="org_id")]` turns a column that
  holds another entity's key into an edge, with `properties=` on the link for
  edge attributes. The mapping is validated against the file's real header and
  every cell against its declared type before anything is written, so one that
  does not fit raises `MappingError` and leaves the graph untouched. `FLOAT`
  reads both `1,234.56` and `1.234,56` and refuses `nan` and `inf`; `INTEGER`
  reads `1,000` and `1,234,567` as whole numbers and refuses a fraction; `LIST`
  is parsed as a CSV row. Also exported: `CsvRecordLoader` (sniffs
  comma, semicolon, tab and pipe), `RecordLoaderStrategy` and `RecordBatch` for
  other formats, and `TextLoader`.

- **A row and a prose mention of the same thing are one node from the first
  write.** An entity's id is derived from its name for a table row exactly as
  for a mention in a document, so the two halves of a graph land on one node
  with no merge step, in whichever order the sources arrive. The row's key is
  carried unsigned as `entity_key`, and is what links and re-sync resolve
  through: a foreign key to a table that has not loaded yet creates a placeholder
  (`is_stub: true`) that is renamed in place — edges intact — when the owning
  source arrives, and a row whose name changes between exports keeps its node
  and its prose description. Two rows sharing a name fall back to their key and
  are reported, because a prose mention of that name is ambiguous and should
  join neither. A link's target is keyed, never named: a pointer creates a
  missing target and adds only its key to one that already exists — another
  table's row or an entity a document mentioned — so it can never overwrite what
  the owning source wrote.

- **Every structured property is signed with its source.** `age` declared by
  `employees.csv` is stored as `employees__age`, and the signed columns reach
  the ontology as `Attribute(structured=True)`. Two tables therefore cannot
  overwrite each other, an extracted property (always unsigned) cannot collide
  with a declared one, and a signed property is left out of the extraction
  prompt so a document cannot write under a table's name. Where two sources
  supply one property both values are kept, and `finalize().property_conflicts`
  reports the overlap with how many entities hold differing values — never
  resolved for you. A header that is not an identifier (`id`,
  `hq country`) is stored under a `col_` name; property names and relationship
  types must be identifiers because generated Cypher writes them bare, and a
  label the sanitiser would rewrite is refused rather than silently changed.

- **A record is a Chunk** (`kind: "record"`) carrying its cells beside the
  rendered text, under a `Document` whose id is the table's name — the basename
  of the mapping's `source`. A row is retrievable and traceable to its source
  exactly as a paragraph is, and
  `ingest("employees_2026Q3.csv", document_id="employees.csv")` names which
  table a differently-named export is. Records are not chained with
  `NEXT_CHUNK`; rows have no reading order. `update()`, `delete_document()` and
  `drop_table()` take the same handle, and a Document records how it was written,
  so `update()` cannot re-read a table as prose or a document as records.

- **Re-ingesting a table re-syncs it.** A table is a snapshot, not an addition:
  a row deleted from the export is removed, a cell blanked between exports loses
  its column, a foreign key that moved leaves its old target, and a node another
  source still mentions survives with the table's signed columns and identity
  retracted from it. The re-sync runs through the existing crash-safe cutover,
  and the content hash covers the mapping as well as the rows, so re-declaring a
  column's type rewrites the source instead of no-opping on unchanged content.
  `StructuredIngestionResult` reports `records`, `entities`, `references`,
  `edges`, `rows_skipped`, `rows_in_source`, `chunks_deleted` and
  `entities_deleted`. Rows whose key cell is blank are skipped and named in a
  warning; a key that repeats is logged with the column and the values, since it
  usually means the wrong column was declared.

- **A table with no declared mapping gets one proposed.** One model call for the
  whole table — never one per row — shown the measured columns, the first rows
  and the ontology as it stands, and held to the data: the key must be unique,
  the columns must exist, a link must point at a known label, and a type the file
  cannot hold is widened to the measured one. The proposal is stored in the
  ontology as `derived`, reused by every later load and reported by
  `finalize().proposed_mappings`. Declaring a `TableMapping` for the source
  replaces it; **`drop_table(source)`** removes it with its rows, its values and
  the identity it gave — the signed key column leaves the graph and the
  ontology on every label the table wrote, and `entity_key`/`is_stub` are
  released unless another table still keys the node. Without a model the file is
  read as-is: types measured over the whole file, the label from the filename,
  the leftmost unique-and-complete column as key and no name column, so it joins
  nothing; a file with no such column is refused rather than keyed on the row
  ordinal, which would rebind every row the moment the export was re-sorted.

- **Ontology registration is additive.** A mapping's declared types reach the
  ontology, which is what lets text-to-Cypher see that `age` is an `INTEGER`.
  A label that already exists is extended through the ontology-evolution
  primitives rather than redeclared, its description is kept, and a type
  contradiction still raises. Because the mapping lives in the ontology passed to
  `GraphRAG(ontology=...)`, its labels exist before any document is extracted,
  so the extractor uses the real labels instead of guessing from a built-in list
  — which is what makes the order sources arrive in stop mattering.

- **`finalize()` reports what it found.** A declared type beats a guessed one,
  so a `Concept` the extractor guessed is absorbed by the `MitigationPractice` a
  mapping declared, while two declared labels sharing a name stay apart.
  Everything else found is on `FinalizeResult` — `probable_duplicates`,
  `unmerged_name_collisions`, `property_conflicts`, `unresolved_references`,
  `entities_without_a_name`, `proposed_mappings`, `mapping_changed`,
  `stale_signed_properties` — and reported at WARNING, since nothing is resolved
  for you.

- **`GraphRAG(enable_cypher=True)`** turns on text-to-Cypher retrieval, which
  answers the questions no passage contains — counts, averages, "how many of
  these" — and is what makes a declared column type worth declaring. Off by
  default: it costs an extra LLM call per question. **`GraphRAG.query(cypher,
  params)`** reads your own graph, for checking what an ingest wrote.
  **`RetrievalStrategy.set_ontology()`** is the hook the facade calls whenever
  the working ontology changes, so generated Cypher sees a column the moment a
  table declares it; a no-op by default, overridden by `MultiPathRetrieval`.

- See `examples/11_structured_ingestion.py` and the
  [Structured Ingestion](https://docs.falkordb.com/graphrag/structured-ingestion)
  docs page.

#### Other additions

- New documentation page **Reducing LLM Hallucinations**
  (`docs/reducing-llm-hallucinations.mdx`) — the guide to grounded retrieval,
  `MENTIONED_IN` source provenance, inspecting the evidence trail with
  `return_context=True`, and defining an explicit abstention path.
  Cross-linked from the index, architecture, retrieval and benchmark pages.
- New documentation page **Reliability and Grounding**
  (`docs/reliability-and-grounding.mdx`), the API-level reference behind that
  guide: it maps grounded retrieval, source provenance, evidence trails,
  relationship-aware retrieval, metadata filtering, confidence thresholds,
  abstention behavior, unsupported claims, retrieval validation and factual
  accuracy to the SDK APIs that implement them.
- New example `graphrag_sdk/examples/grounded_answers_with_abstention.py`
  showing a retrieval gate that returns an explicit evidence-insufficient
  response — before the generation call — plus the citations
  behind a grounded answer. Covered by
  `graphrag_sdk/tests/test_grounded_abstention.py`.

- **`SpacyExtractor` and `CompositeExtractor`**, opt-in NER backends.
  `SpacyExtractor` uses spaCy's NER (`graphrag-sdk[spacy]` plus a spaCy
  model). `CompositeExtractor` chains extractors: the first one's entities
  win where spans overlap and later ones fill the gaps, for example GLiNER
  first and spaCy after it. One exception: a later span that contains an
  earlier one and adds a word replaces it, so `Paris Observatory` from the
  second extractor replaces `Paris` from the first. Both are importable from
  `graphrag_sdk`; nothing changes unless you construct them.
- **`ingest()` reports chunks whose extraction failed.** A chunk whose model
  call failed used to add nothing while `ingest()` still reported success.
  `IngestionResult.metadata["extraction"]` now carries `chunks_attempted`,
  `chunks_skipped`, `failed_chunks` and `relation_failed_chunks`, and a
  document with failed chunks is not marked unchanged, so the next ingest
  retries it.

### Changed

- **`finalize()` deduplicates incrementally, with one judge pass, and
  survives a crash.** `finalize()` checks only the entities whose check is
  pending — against the whole graph, through the `__Entity__` vector index,
  never by reading every entity. Nothing is written on an entity to mark it:
  ingest writes entities without a name vector, and a run lists them in a
  `pending` system record *before* it embeds them, so no crash can leave an
  unchecked entity looking checked. A `finalize()` with nothing pending does no
  dedup work. Measured: +1,000 new entities on a ~39k-entity graph finalize in
  4.5 s (fake LLM), where the previous flow spent about 256 s of dedup and
  5,982 LLM calls on every call; on a labeled set of 277 entities (138 true
  pairs, gpt-4.1, 3 runs) precision rose from 0.81 to 0.92–0.93 and F1 from
  0.71–0.73 to 0.83–0.84, with 5 LLM calls instead of 14.
  - Candidates come from each pending entity's nearest names in the vector
    index, searched from the vector stored on it (one name embedding per
    entity, also used by search); descriptions are no longer embedded, but the
    judge still reads them.
  - The judge runs **once** per set and names each merged group (the survivor
    takes that name and its vector; its old name moves to `aliases`; a table
    row keeps its declared name). It also sees each entity's existing aliases.
    The answer lists only groups of two or more, or `SET n NONE` (a member no
    line lists stands alone), which cut answer tokens by about two thirds,
    and ends with `END`. Only a clean answer is a verdict — a member number
    the set lacks, overlapping groups, or a merged name on a one-member group
    is no answer — and a set without one is asked again on its own, up to 2
    more times. An answer that stops after a group line, before `END`, leaves
    that set unanswered: the groups it did not reach would otherwise read as
    "different". An output limit below 4,096 tokens set on the LLM is raised
    to 4,096 for judge calls (`LLMJudge(min_output_tokens=)`; `None` keeps the
    LLM's own limit, for a small-context server); the judge never sets one
    itself. Agreed pairs
    chain across sets, but never into a group holding a pair the judge kept
    apart.
  - **Every merge is decided before any is written.** The run's merges, from
    both phases, are written as a merge plan, sealed, and applied one atomic
    query per merge that moves every relationship of every type (the old remap
    moved only `RELATES` and `MENTIONED_IN`), folds the properties, deletes the
    duplicate and ticks the plan. An interrupted `finalize()` is finished by
    the next one, from the ticks; nothing is merged twice or half. One dedup
    run per graph at a time: a second — from another process, or a second
    `finalize()` on the same `GraphRAG` — raises `DedupRunActiveError` and
    leaves the running one untouched, and a run that stalls past its
    10-minute heartbeat is taken over and writes nothing more.
  - `update()`, `delete_document()` and table re-syncs never wait for a running
    `finalize()`: each SDK delete or re-key leaves a `deleted` record in the
    same query, and a merge that would touch the entity is skipped and decided
    again next run (`FinalizeResult.dedup_merges_changed`). A table re-key into
    a taken id is one query that moves every edge type and, like a merge,
    writes nothing if either node changed since it was read — a property, or
    a label (`rename_entity()`).
  - Extracted mentions with the same spelling are judged rather than merged on
    the name alone (Paris, France and Paris, Texas); a table row still absorbs
    a same-named mention by rule — unless two rows share the name (also for a
    declared label adopting a guessed one), or the mention's nearest-name
    search did not finish, which go to the report or the judge instead.
  - A "different" answer writes nothing to the graph; the pair is judged
    again only if a later pending entity brings it into a set. An entity whose
    check did not complete — a failed lookup or judge call, an answer that was
    not a clean partition, a group held because one of its sets got no verdict,
    a merge an update changed — stays pending (`FinalizeResult.dedup_pending`).
    After 3 judged runs without a usable verdict it is unresolved
    (`FinalizeResult.dedup_unresolved`): reported, left out of every set and
    never merged automatically; `finalize(dedup_all=True)` retries it. When all
    of a pending entity's 10 nearest names are exact-phase matches, the lookup
    widens (up to 1,000) to find matches beyond the tenth. A table re-sync that
    renames a row drops its vector, so it is checked under its new name.
  - **The judge sees your ontology's attributes.** Each entity shows the values
    of the attributes its types declare (`born: 1960; role: "CEO"`), under a
    header listing those types and attributes — only the types in that prompt.
    Two different values of a fact that does not change mean different entities;
    on a small labelled set (gpt-4.1) namesakes told apart only by a birth year or
    birthplace were merged every time without the values and kept apart every
    time with them. Where a merged group's members disagree, the judge picks
    whose value stays (`KEEP: born=1`); the other value is kept on the merged
    entity in `<property>__dropped` (a list), and `FinalizeResult.dedup_collisions`
    names each. A merge by rule (a table row absorbing a mention) keeps the
    survivor's value the same way.
  - **The judge is a pluggable component, and every run has one.**
    `finalize(judge=...)` and `deduplicate_entities(judge=...)` take any
    `DedupJudge`; the default is `LLMJudge` with the instance's `llm`, and
    `LLMJudge(other_llm)` picks another model. A judge is given each candidate
    set as a `JudgeSet` (each member's name, labels, aliases, description and
    declared attribute values, with its types' declared attributes) and returns
    a `SetVerdict` per set (groups of member positions, the merged entity's
    name, `keep` picks), or `None` for a set it could not decide. The run
    checks every judge's answer with the rules above and asks a set without
    a usable one again (`retry=True`); the merge stays the run's. A judge may
    report what it spent through `usage()`; `judge_stats` gets the run's
    share (`LLMJudge`: `llm_calls`, `llm_failed`). There is no
    run without a judge: `judge=False` raises `TypeError`, so no entity waits
    for a judged run that may never come.
  - The bookkeeping lives in SDK system nodes in the data graph, beside the
    existing `__GraphRAGConfig__`: `__GraphRAGProcessing__` records (the lock,
    pending, unresolved and deleted records, the plan), with no edges and no
    vector; `get_statistics()` does not count them.
  - **Requires FalkorDB 4.20 or later.** Earlier versions left a stale
    vector-index entry on every write to an embedded node, so search and dedup
    missed entities. Each connection asks the server its version once, before
    its first query, and refuses an older one with `FalkorDBVersionError` (a
    `DatabaseError`): `ingest()`, `query()`, `finalize()` and the rest fail
    before anything is written. A server that refuses to report its version
    (an ACL, a disabled `MODULE LIST`) is let through with a warning; any other
    error reply is retried like a query, and `close()` makes the next query ask
    again. CI tests `v4.22.2` and the Rust engine's 6.0.2 (which reports 6.0.2
    and passes); `docker-compose.yml`, the docs' `docker run` lines and the
    examples use `v4.22.2`.
  - `finalize()` no longer calls `backfill_entity_embeddings()`: dedup writes
    every entity's name vector, listing the entity first, and a backfill after
    it would embed entities ingested meanwhile without a check.
  - **Deprecated:** the fuzzy name-embedding phase is removed. For one
    release `deduplicate_entities()` still accepts `fuzzy=False` and
    `similarity_threshold=` (ignored, with a `DeprecationWarning`);
    `fuzzy=True` raises `ValueError`. Finalize dedup is the exact phase plus
    the judge. Ingest-time resolvers
    (`ingest(resolver=...)`) are unchanged.
  - **Upgrading:** upgrade the FalkorDB server to 4.20 or later first — 1.4.0
    ran on older servers, this release refuses them. `finalize()` and
    `deduplicate_entities()` now call the LLM (the judge), where 1.4.0's made
    no LLM call; to keep dedup LLM-free, pass a `DedupJudge` of your own, such
    as one that groups by spelling (see Strategies). Entities a graph built by
    an earlier release already holds vectors for count as checked; the new ones
    are checked by the next `finalize()`. To check every entity once, run
    `finalize(dedup_all=True)`.
- **Entity fulltext search returns name matches first.** The `__Entity__`
  index covers `name` and `description` alike, so for a common term every hit
  scored the same and `LIMIT` kept arbitrary rows: "Northwind Robotics" returned
  dates whose descriptions mention it, not the company. Results are now ordered
  by exact name match, then name containing the query (both case-insensitive,
  ignoring surrounding spaces), then score, then id.
- **A relation keeps its first (declared) description.** When a relation's
  patterns carry different descriptions, `OntologyStore.load()` now reports the
  oldest one instead of whichever row the engine listed last, so a description
  derived from a table no longer replaces the one the user declared. A new
  pattern copies properties from its oldest sibling. Relation nodes get a
  creation stamp, since FalkorDB reuses the ids of deleted nodes.
- **A query the server rejects, or one the server stops with "Query timed
  out", raises `DatabaseError` on its first attempt, not
  `DatabaseUnavailableError` after the retries.** Everything that is not a
  server reply is still retried, as before: a lost connection, a client-side
  socket timeout (no reply in time), `LOADING`, an error raised in the driver.
  Of the server's replies only the temporary ones are: a full query queue,
  `BUSY`, `NOREPLICAS`, `MISCONF`, cluster redirect/failover, a read-only
  replica, out of memory. A rejection counts as a healthy answer for the circuit
  breaker: it resets the failure count and closes a half-open breaker. The
  server's "Query timed out" reply is not tried again, since each attempt costs
  the full timeout, and two of them opened the breaker for every caller.
  If you catch `DatabaseUnavailableError` to detect an outage, these errors no
  longer reach that handler; catch `DatabaseError` for them.
  `update(cache_unchanged_chunks=True)` now falls back to extraction on such an
  error instead of stopping. On FalkorDB 4.x, a chunk or entity vector search
  sent while its index is still being built in another process now returns no
  hits at once; the old retries (about 1.5–4.5 s) could outlast a short build,
  but counted each attempt against the breaker. In the process that builds the
  index, `ensure_indices()` now waits for the build (see **Fixed**).
- **On a server that accepts connections but never answers, a query takes
  longer to raise `DatabaseUnavailableError`: about 47 s at the defaults, was
  about 18 s.** Each of the `retry_count` attempts waits `query_timeout_ms` +
  5 s for a reply, plus the backoff between them; that is the price of waiting
  long enough for a slow query to finish. Lower `query_timeout_ms` or `retry_count` to fail
  sooner. `ping()` still answers within 5 s.
- **CI runs the FalkorDB-backed tests.** The integration job used to run one
  file (`tests/test_integration.py`); the whole suite now runs with
  `RUN_INTEGRATION=1`, so every test that needs a live graph is exercised on
  every push rather than skipped.
- **The integration tests refuse port 6379 unless asked.** They create and drop
  `test_*` graphs, and a plain `RUN_INTEGRATION=1 pytest` ran them on
  `localhost:6379`, where a local FalkorDB with real data usually listens. With
  `RUN_INTEGRATION` set and `FALKOR_PORT` unset or 6379, the run now stops
  before anything connects: point `FALKOR_PORT` at a disposable server, or set
  `FALKOR_TEST_ALLOW_6379=1` if the one on 6379 is disposable. CI sets the
  opt-in for its service container.
- **A label a `Link` points at has one key column.** Two tables may both
  describe `Person` under their own keys and a person in both is one node
  holding both; but a link to `Person` cannot tell which id space its column
  means, so the declaration completing that shape — the second key, or the
  link — is refused by `OntologyStore` naming all three, and a mapping proposal
  that would complete it is sent back to the model.
- **`drop_entity()` refuses a label a table maps rows to or links to**, naming
  the table and pointing at `drop_table()`: the mapping would re-register the
  label on the next load, so the drop could only be undone.
- **`finalize()` now also runs a judged cross-document dedup phase**
  (`storage/judge_dedup.py`; the judge is a `DedupJudge`, `LLMJudge` by default) after the
  exact-name phase; see the incremental-dedup entry under Changed for how it
  picks candidates. Ingest keeps `ExactMatchResolution` as its default: a
  resolver at ingest only ever sees one document, so the cross-document
  duplicates that matter (`Airbus` in one file, `Airbus SE` in another) are
  unreachable there by construction. Agreed pairs are **merged** through the
  same absorb path as the exact phase — survivor by the same rank (a table's
  row over a mention), every member's description kept in `descriptions` and
  joined with `" | "`, other names kept in `aliases`, provenance and missing
  properties carried, every edge moved in the query that deletes the loser — and the
  survivor additionally gains every member's label, recorded in
  `merged_labels` as well as set as Cypher labels. Two keyed rows and a
  mention two rows could own are never put to the judge. `FinalizeResult`
  gains `judge_calls` and `judge_stats`. Give the default `LLMJudge` a
  gpt-4.1-class model (`finalize(judge=LLMJudge(gpt41))`; it defaults to the
  instance's `llm`): on the benchmark corpus it made 9 wrong merges where
  gpt-4o-mini made 51. The entity text in the
  judge prompt is flattened, quoted and declared untrusted. A label holding
  `|` — the separator of the `merged_labels` record — is refused by a mapping
  and by a merge. An adoption into a declared label drops the labels the
  adopted guess had itself absorbed, not only its primary.

- `GraphExtraction`'s verification prompt now tells the model that entity
  descriptions are later used to decide whether two entities from different
  documents are the same: use only facts the text states about *this*
  entity, include the fact that tells similarly named entities apart, and
  describe only the referent this entity denotes when a name is shared.

- **A `.csv` is no longer read as prose.** `ingest()` sent every file through
  the text loader, so a table became one chunk with its commas intact and no
  column kept its type. A `.csv`, `.tsv`, `.psv` or `.tab` now takes the record
  path; with no mapping declared it is proposed one (with a model) or read as-is
  (without), and a warning says so. `ingest(path, loader=TextLoader())` keeps
  the old behaviour for a file that really is prose in columns.

- **`finalize()`'s exact-name phase groups by canonical form.** Two entities
  used to be merged without a model only when their lower-cased names were
  identical. They now merge when they reduce to the same canonical key: case,
  punctuation, apostrophes and `&`, `Surname, Given` inversion, common
  abbreviations (`Corp.` → `corporation`) and one trailing legal form
  (`Ltd`, `Inc`, `GmbH`) are normalised, word order is not — `Morgan Stanley`
  and `Stanley Morgan` stay apart. A group holding a table row merges by rule;
  a group of extracted mentions only goes to the judge.
  Spellings the rule deliberately declines to join (`M. Ellison` / `Maya
  Ellison`, a pure reordering) are never merged by the rule; the judge may
  merge them, and a pair it leaves apart is listed in
  `FinalizeResult.probable_duplicates` with the reason.

- **`ingest()` of a tabular file returns a `StructuredIngestionResult`.** It
  is not an `IngestionResult`: a row is not a chunk, so it reports `records`,
  `rows_skipped`, `entities_created` and the like instead of chunk counts. Code
  that reads `result.chunks_created` off a `.csv` ingest has to look at
  `result.records`. The `ingest_sync` overloads say so.

- **A merge's survivor is chosen by identity and connectivity before
  description length.** The survivor of a deduplication was the node with the
  longest description. The rank is now: a node keyed on a declared column, then
  a real node over a placeholder, then the long form over an acronym, then
  degree (`RELATES` in either direction plus `MENTIONED_IN`), then description
  length, then name length, then id — so the hub five rows point at is not
  renamed after a one-mention citation, and a tie settles the same way on every
  run. For a corpus with no structured sources only the degree and tie-break
  steps are new.

- `GraphExtraction` now ships a default relation vocabulary,
  `DEFAULT_RELATION_TYPES` (31 UPPER_SNAKE_CASE labels: `LOCATED_IN`,
  `PART_OF`, `EMPLOYED_AT`, `AUTHORED`, ...), the counterpart of
  `DEFAULT_ENTITY_TYPES`, exposed as a new `relation_types=` kwarg. Without a
  declared ontology the step-2 prompt now lists these as *Preferred
  Relationships* and asks the LLM to prefer one, falling back to a descriptive
  `UPPER_SNAKE_CASE` label when none fits; nothing prunes off-list edges. This
  changes the default extraction output for every user without an ontology:
  on the benchmark corpus the label vocabulary shrank from 447 distinct
  `rel_type` strings to ~100 and exact triple F1 doubled. Pass
  `relation_types=[]` to restore the previous open-vocabulary behaviour. A
  declared `Ontology.relations` still overrides it and is still enforced
  (*Allowed Relationships*, MUST, pruned). Blank relation labels are rejected.
- The relation extraction prompt no longer stops early: it now states that the
  task is exhaustive and not a summary, that there is no maximum, and that a
  dense paragraph often yields 20 or more relationships. Measured: +15 %
  relations for +4 % ingest time. The endpoint instruction also names the
  *verified* entity list the model returns rather than the pre-extracted
  input, so relationships are not anchored to entities that step 1 removed.
- Default chunk size lowered from 512 to 384 tokens in
  `SentenceTokenCapChunking`, `StructuralChunking`, `ContextualChunking` and
  the documented `CallableChunking` example. Measured on the benchmark corpus:
  entity F1 0.574 vs 0.563 and relation F1 0.237 vs 0.223 against 768; with
  the current extraction prompt, exact relation F1 2.2× and answer accuracy
  27 → 32 % for the full stack. **Cost:** more extraction LLM calls per
  ingest — 103 → 157 (+52 %) on the 11-document benchmark corpus, +35 % on a
  53k-token corpus — and ~19 % more input tokens, since the per-call
  instructions are re-sent once per chunk. Pass
  `max_tokens=512` to keep the old size.
- Documentation migrated from MkDocs to [Mintlify](https://mintlify.com) and
  published at <https://docs.falkordb.com/graphrag>, where GraphRAG SDK now
  appears as a product in the FalkorDB docs product switcher. Pages moved from
  `docs/*.md` to `docs/*.mdx`, navigation is declared in `docs/docs.json`, and
  `mkdocs.yml` plus the GitHub Pages deploy workflow were removed in favour of
  MDX/link validation in CI.
- GraphRAG SDK now depends on `falkordb[hiredis]>=1.8.0`, which installs the
  `hiredis` C reply parser. Retrieval reads each chunk's embedding back to
  rerank, and parsing those replies in pure Python was most of the client's
  CPU per question: about 48 ms down to 11 ms in our tests, so one process
  serves more concurrent questions.
- **GLiNER loads one model per process and no longer serialises inference.**
  Each document being ingested used to load its own copy of the model (six
  documents, six copies), and a lock ran the chunks of a document one at a
  time. The model is now cached by name and shared, and the lock is gone.
- **GLiNER reads the whole chunk.** Text longer than the model's input
  window used to be cut off without a warning; it is now read as overlapping
  windows (`window_tokens`, `window_overlap=48`) and the results merged. The
  confidence threshold is per model: `threshold=None` looks it up in
  `GLiNERExtractor.DEFAULT_THRESHOLDS`, and an unknown model falls back to 0.5
  with a warning. Spans just below the threshold (from `candidate_threshold`,
  by default 25 % below it) reach the LLM step labelled `Unknown`, which types
  or drops them; `candidate_threshold=None` turns this off.
- **Ingest resolves duplicates by exact name only, with no model calls.**
  The default `ingest()` resolver is
  `ExactMatchResolution(llm=None, cross_label_merge=False)`: same normalised
  name and same label within the document. `ExactMatchResolution` now matches
  on `name` by default (it was `id`) and gains `llm`, `cross_label_merge` and
  `force_summary_threshold`. Every merge keeps every description, as a
  `descriptions` list and as `description` joined with `" | "`. `retrieve()`
  and `completion()` warn once when documents were ingested and no
  deduplication pass ran since.
- **`LLMVerifiedResolution` finds more duplicates and makes fewer wrong
  merges.** It runs only when passed as `resolver=` to `ingest()`, `update()`
  or `apply_changes()`. Candidates are nominated in one stage by the similarity of `"name: description"`, whatever
  their labels (`unified_threshold=0.65`). Pairs are checked five per model call
  (`verification_max_pairs_per_call`). Pairs whose labels belong to different
  families (a person and a place) are dropped before the model sees them
  (`label_family_gate`), and a cross-label merge needs a second agreeing vote
  with the pair swapped (`cross_label_vote`).
- Higher minimum dependency versions, to versions with security fixes:
  `python-dotenv>=1.2.2`, `pypdf>=6.15.0` (`pdf` extra) and
  `litellm>=1.84.0` (`litellm` extra).

### Fixed

- **A write batch holding the same entity or relationship twice lost a write.**
  In one `UNWIND ... MERGE` call FalkorDB 4.x kept the first row's values and
  6.0.x the last, and on both only one row's `source_chunk_ids` survived, so an
  entity seen in two chunks stayed linked to one. `upsert_nodes()` and
  `upsert_relationships()` now merge writes that share a key before sending
  the batch, as if they were written one at a time: later properties win, and
  for entities and `RELATES` edges the chunk lists are combined (other labels
  and edge types keep the last write's list, as before). On 4.x a repeated key
  now keeps its last values instead of its first.
- **Entity resolution dropped a merged fact's sources.** Merging `acme_corp`
  into `acme` turns `Alice WORKS_AT Acme Corp` (chunk 1) and `Alice WORKS_AT
  Acme` (chunk 2) into one edge; `remap_relationships()` kept the first edge
  and its `source_chunk_ids` only, so the graph forgot chunk 2, and deleting
  chunk 1's document deleted the fact. The kept edge now also gets the
  dropped duplicates' chunks; its other properties are still the first edge's.
- **Results cut by a `LIMIT` or a cap depended on the engine's row order.**
  FalkorDB 4.x and 6.0.x list unordered rows differently, so these returned
  different data after an upgrade, and now order before cutting:
  `get_connected_entities()` (which 50 entities it returns; only with
  `max_hops=1`, since beyond one hop an order would need every path first, so
  the engine's order stays),
  `list_chunks_for_relation_pattern_backfill()` (which pairs the cap shows the
  LLM), `search_chunks()` / `search_entities()` (which of equally close nodes:
  ties are cut by id, fetching 2×`top_k` and more while the cut is still a tie),
  `GraphVisualizer.sample_nodes()` and `add_relation_pattern_node()`.
- **FalkorDB 6.0.x: fulltext indexes were never created.** 6.0.x rejects the
  multi-argument `db.idx.fulltext.createNodeIndex(label, field, ...)` procedure,
  so `ensure_indices()` left `Chunk(text)` and `__Entity__(name, description)`
  unindexed and fulltext search returned nothing. Each failing statement was
  also retried and counted against the circuit breaker, which then opened and
  refused every query for the recovery timeout. Fulltext indexes are now created
  with `CREATE FULLTEXT INDEX`, which works on 4.x and 6.0.x, one field per
  statement so an existing index on `name` cannot leave `description` unindexed.
- **A query the server rejects is no longer retried.** Only replies matching a
  short list were treated as permanent; anything else — division by zero, an
  unknown variable, a `MERGE` on a null key, a missing index, a procedure called
  with the wrong arity — was tried three times and counted against the circuit
  breaker, so two such statements in a row opened it and refused every caller
  for the recovery timeout, on 4.x as well as 6.0.x. See **Changed** for the
  error type it now raises.
- **Queries slower than 5 seconds always failed.** redis-py stops waiting for a
  reply after 5 s unless told otherwise, and the SDK never told it, so a query
  needing 5–10 s failed on the client before the server's 10 s
  `query_timeout_ms` could answer. Each attempt was retried, counted against
  the circuit breaker and left running on the server: a 7 s query failed after
  16–20 s, and two of them opened the breaker. The client now waits
  `query_timeout_ms` plus 5 s for a reply (no limit when `query_timeout_ms` is
  `None`). Opening a connection, `ping()` and the driver's first probe of the
  server still give up after 5 s.
- **A search right after `ensure_indices()` on a large graph found nothing.**
  `CREATE ... INDEX` returns while FalkorDB is still building the index over
  existing data; until it finishes, 4.x rejects a vector search and 6.0.x
  answers with no rows. With 20,000 chunks, `ensure_indices()` (and so
  `ingest()`) returned with the chunk index half built and the entity index not
  started, and chunk and entity search came back empty. Each index statement
  also waited on the server for the previous build, past the client's socket
  timeout, and was re-sent. `ensure_indices()` now waits until `db.indexes()`
  reports every index built (up to 10 minutes, logging progress every 10 s).
- `drop_chunk_vector_index()`, `drop_entity_vector_index()` and
  `drop_relates_vector_index()` called `db.idx.vector.drop`, which exists on no
  FalkorDB version, so nothing was dropped. They now use `DROP VECTOR INDEX`, and
  a later `ensure_indices()` on the same store recreates the index.
- **FalkorDB 6.0.x: relationship search returned nothing without a `RELATES`
  vector index.** The cosine-scan fallback only ran when the index query raised;
  4.x raises for a missing index, 6.0.x answers with no rows. An empty answer now
  falls back too, unless `db.indexes()` shows the `RELATES` vector index in
  place, in which case the empty answer stands. The scan reads every embedded
  edge, so the first fallback per store logs a warning.
- `delete_all()` forgot to reset the memo for the per-label `id` range
  indexes. The graph drop took the indexes with it, but in the same process
  `create_id_range_indices()` believed they still existed, so the next ingest
  MERGEd every node into an unindexed graph — the quadratic write cost the
  indexes exist to prevent, back silently. Both index memos now reset.
- A relation property a table declared could read back as unstructured. Each
  `(src, tgt)` pattern has its own `Property` node, `add_relation_pattern_node()`
  copied `type` and `description` to the new one but not `structured`, and the
  loader kept whichever row FalkorDB returned first. The flag is now copied
  along with the rest and OR-ed across pattern nodes on load.
- A structured load that failed part-way was certified complete. The
  Document's `content_hash` was written with the Document, before the rows,
  references and edges; a Person write that raised, or a `RELATES` batch the
  store logged and skipped, left a hash saying "all here", and the retry of
  the identical file was a `no_op` against the missing data. The hash is now
  the last write and is withheld when any edge write came up short, exactly
  as the prose pipeline does; the shortfall is reported as
  `incomplete_writes` on the result, the re-sync cutover honours it, and an
  ordinary retry repairs the table.
- `rename_entity()` on a label a table maps rows to left the stored ontology
  reading `entities=[Human]`, `tables=[hr.csv -> Person]` — a shape the
  validator refuses on every later `load()`, from every entry point, in every
  process, until `delete_all()`. The rename now follows through to the stored
  `TableMapping`, its links and link columns, and the next export re-syncs its
  rows under the new label.
- Two first touches of one graph at once (`asyncio.gather(ingest(hr),
  ingest(orgs))`, or two workers) both initialised the ontology and left one
  source with two `:TableMapping` nodes, after which every load raised.
  Initialisation and registration are serialised per event loop; the store
  collapses a duplicated mapping node on the next registration and reads such
  a graph once per source meanwhile, and a malformed stored mapping is skipped
  with a warning instead of raising out of `load()`.
- A second *proposed* mapping whose file reduced to an already-proposed
  signature (`HR.csv` after `hr.csv`) retired the first as if it were a
  declaration, took over its `hr__*` columns, and its re-sync stripped the
  first table's rows to their ids. Only a declaration retires a proposal; the
  second proposal is refused by the signature check like any other table.
- Two links from one table by the same column to two labels collapsed to one
  on reload (`to` was not part of a stored link's identity), reporting
  `mapping_changed` forever; and link order read back from the graph was
  nondeterministic, so an unchanged export re-synced in about half of fresh
  processes. Links are keyed by `(type, to, by)` and read in sorted order.
- `finalize()` compared every pair of same-label names to find probable
  duplicates: 12 s at 1k entities under one label, skipped outright at 5k.
  Names are now blocked by their comparable tokens and only names sharing a
  block are compared — the same pairs, under a second at 5k.
- A merge kept the survivor's description even when the deleted node's was
  the longer one (the paragraph from the PDF, lost to the row's template
  line). Both descriptions are kept.
- Re-ingesting the same file no longer duplicates its chunks. Chunk ids are
  now derived from document id + position + text instead of a fresh
  `uuid4()`, so `MERGE` finds the existing node (17 → 17 → 17 chunks across
  three ingests, previously 17 → 34 → 51). `ContextualChunking` hashes the
  original chunk text, not the LLM-enriched one. Applies to
  `IngestionPipeline.run()` directly as well as through `GraphRAG.ingest()`:
  when no `document_info` is supplied the pipeline now derives a stable
  Document id from the source (normalised filesystem path; URIs kept
  verbatim), and in text mode from a hash
  of the text. `GraphRAG.ingest(text=...)` without `document_id` uses the
  same text hash (previously a fresh `text-<uuid>` per call), so ingesting
  identical text twice is now one document and a no-op the second time; pass
  `document_id` to store identical text as distinct documents.
  **Breaking:** code that called `ingest(text=...)` once per record and
  relied on every call creating its own Document now gets one Document per
  distinct text and a zero-result `skipped_unchanged` no-op for each
  duplicate — pass a `document_id` per record to keep the old behaviour.
  A caller-supplied `document_info` is merged field by field using
  `model_fields_set`, so `DocumentInfo(path=...)` without an explicit `uid`
  takes the derived id instead of the model's random default. Ids the
  pipeline derives from a source path are checked for the reserved
  `__pending__` marker (`ValueError`), the same rule `GraphRAG` applies to
  explicit ids.
  **Upgrade note:** graphs built before this change hold random chunk
  ids; the first re-ingest of an existing document adds one more copy of its
  chunk layer (matching nothing), and is stable from the second re-ingest on.
  Because position is part of the id, inserting a paragraph into an edited
  document re-ids every later chunk; only byte-identical files are a no-op.
  Chunks written by `update()` are keyed on its transient pending id (the
  pending and live documents must not share chunk nodes during the
  cutover); the `content_hash` the cutover records is what keeps a later
  `ingest()` of that content a no-op.
- Re-ingesting an unchanged document is now a true no-op. The pipeline hashes
  the loaded text and, if the stored Document carries the same
  `content_hash`, returns before chunking with
  `IngestionResult.metadata["skipped_unchanged"] = True` and
  `chunks_indexed = 0` — no chunker, NER, LLM or graph calls (measured: 33
  provider calls and ~30 s → 0 and 0.01 s). The hash is written only after a
  run completes with every write reported in full: a failed extraction, a
  `RELATES`/`MENTIONED_IN` edge the graph store dropped after a transient
  error, or a chunk left without an embedding by a rate-limited embedder all
  withhold the hash (`IngestionResult.metadata["incomplete_writes"]` lists
  the shortfalls), so the next ingest repairs the document instead of
  skipping it. `update()` applies the same gate: its cutover promotes the
  pending Document without a hash when the pipeline reported a shortfall
  (and crash recovery of such a pending rolls forward uncertified rather
  than refusing). Deployments without an embedder are not penalised —
  `VectorStore.index_chunks` now returns `None` (nothing attempted) instead
  of `0` (every embedding failed) when no embedder is configured, so
  graph-only ingests still record the hash. Graph-store adapters without
  `get_document_record` keep working — the pipeline skips the check instead
  of raising.
- `GraphRAG.update(..., force=True)` re-extracts a document whose content
  hash is unchanged. With `ingest()` now skipping unchanged documents, this
  is the supported way to re-chunk or re-extract existing text after
  changing the ontology, chunker, extractor or model (for example to adopt
  the new 384-token default below); `update_sync()` takes the same flag.

- **`redis` 8.1 broke the first query on every fresh install** —
  `falkordb`'s cluster probe forwarded async-pool kwargs to the sync
  `redis.Redis()` constructor, which rejects them. Fixed upstream in
  `falkordb` 1.7.0, so the floor moves to `falkordb>=1.7` — the old
  `>=1.0` still allowed 1.6.x to resolve against the broken redis.
- Fixed vector-search ordering so chunk, entity, and relationship searches use
  similarity scores, with higher values indicating closer matches.
- Finalize-time entity deduplication no longer creates empty ghost `__Entity__`
  nodes when remapping edges (the survivor is `MATCH`ed before every `MERGE`),
  unions `source_chunk_ids` provenance on remapped RELATES edges and on the
  survivor node, and preserves what the duplicate carried: its description is
  appended with `" | "` and its name recorded in the survivor's `aliases`.
  Survivor update and duplicate deletion are one atomic statement; a survivor
  that vanished mid-pass leaves the duplicate in place instead of destroying
  its edges.
- Name grouping folds accents, punctuation, inner dots (`A.I.` = `AI`) and a
  leading English article, keeps non-Latin letters (so `Отдел 5` and
  `Кабинет 5` stay distinct), and folds an acronym of 3-6 letters into its
  unique same-label long form.
- "Already indexed" replies to idempotent `CREATE INDEX` calls are logged at
  DEBUG instead of ERROR; the call site declares them expected via
  `FalkorDBConnection.query(expected_errors=...)`.

- **A table re-sync keeps only what it may.** From review of the structured
  ingestion (#328): a renamed row is claimed by the value of the key **as this
  table signs it**, or by a placeholder carrying it — never by the shared
  `entity_key` slot, which let `hr.csv` row 2 take a node `crm.csv` had written
  (and moved Alice's CRM email onto Bob). The move drops the old name's
  `embedding`, so vector search stops finding the row under a name it no longer
  has. `update()` and `apply_changes()` follow the moves in their cleanup
  bookkeeping (`StructuredIngestionResult.identity_moved`), so the stale edges
  between renamed rows go with the export that dropped them.

- **Two rows with one name stay two rows, and a mention of that name joins
  neither.** The check for a name shared by two rows now counts distinct keys
  across rows *and* foreign-key references, per `(label, name)`, so
  `Alice Smith` in the rows and `Alice Smith` as a manager reference no longer
  fall back to key-derived ids and split. When two keyed rows do share a name, a
  prose mention of it is left unmerged by `finalize()` and reported in
  `probable_duplicates` rather than handed to whichever row was listed first,
  and the judge never merges such a pair either.

- **A name collision is looked for on the id the rows would get.** Node ids
  lower-case the name *and* turn spaces into underscores, but the collision
  check only lower-cased, so `John Smith` and `John_Smith` in one table were
  written to a single node and the second row overwrote the first. Rows that
  would collide on the derived id now fall back to their key-derived ids.

- **A property cannot be named into the key's slot.** A key column `id` is
  stored as `col_id`; `properties={"col_id": ...}` was accepted and written
  after the key, replacing the row's identity with another column's value so a
  later re-sync could not find its rows. `TableMapping` and `NodeMapping` now
  refuse it at declaration, `natural_mapping` and the LLM proposal keep the
  slot spoken for (a colliding column is stored as `col_id_2`, or sent back to
  the model when it named the collision itself).

- **Two headers that sanitise to one name both reach the record chunk.**
  `HQ Country` and `HQ-Country` were already kept apart as typed properties,
  but the raw cells on the row's chunk both wrote `col_hq_country` and the
  second silently won. Chunk cells now use the same suffix scheme
  (`col_hq_country_2`), allocated over every header so a blank cell does not
  shift the next header's name between rows.

- **A foreign key two nodes answer to is given to neither.** `entity_key` is one
  unsigned slot, so two tables numbering `Person` from 1 leave two nodes with
  `entity_key = "1"`; a third table's link `1` used to attach to whichever the
  graph listed last. It now stays on a placeholder carrying the key and is
  reported in `StructuredIngestionResult.references_ambiguous`; a later
  re-sync of either table leaves that placeholder alone rather than claiming
  it. Two rows that swap names between exports are moved as a pair, so neither
  is folded into the other on the way.

- **A contradicting declaration changes nothing.** `TableMapping` registration
  checked a retyped property only after it had already stored the new mapping
  and dropped superseded proposals; the check now runs before any write.

- **A table loaded under its own `document_id` is still cleaned up as a table.**
  The Document is stamped with its table's signature, so the re-sync retraction
  and `drop_table()` find it by that rather than by basename.

- **`apply_changes(added=[...])` accepts tables.** Each table in `added` is
  written on its own through the structured path; prose files are batched as
  before.

- **Property names cannot contain `__`.** The signed-property prefix is
  `<signature>__`, so `employee__id` under `hr` was indistinguishable from
  `employee` under `hr__id`. Identifiers with a double underscore are refused,
  and runs of underscores in signatures and sanitized headers collapse to one.

- **A cell holding `0` is a key.** Every place that read a key or display name
  used `str(value or "")`, which turned an integer zero into a blank and skipped
  the row. Cells are read None-safe (`cell_text`).

- **Symbols glued to a word are kept apart from it:** `C` ≠ `C#` ≠ `C++`,
  `F` ≠ `F#`, `A` ≠ `A+`, while `C#` still equals `C Sharp`.

- **Two headers that sanitize to one property name are both kept** in the
  read-as-is mapping (`col_hq_country`, `col_hq_country_2`) rather than one
  silently overwriting the other.

- **A CSV row with more fields than the header is refused** with its row number.
  `csv.DictReader` discards the surplus, so an unquoted comma in a cell loaded
  every field after it under the wrong header.

- **`INTEGER` rejects a fractional number.** `int(3.7)` truncated to `3` for a
  JSON export's float cell; anything that does not round-trip is a
  `MappingError`.

- **A partial `:Link` row on reload is skipped, not raised**, as the docstring
  promised; the `by` column is part of the guard.

- **`find_near_misses` logs a label it skipped** for exceeding the per-label
  bound, so an empty report reads as "not checked" rather than "clean".

- **A link column's ownership survives a reload.** `OntologyStore` stored
  `structured` for entity properties only, so a column a `Link` signs onto the
  edge (`employees__since`) came back extractable after reopening the graph and
  was offered to the model as something to read from prose. Relation
  properties now carry the flag the same sticky way.

- **`property_conflicts` measures the disagreement it names.** Each entry for
  a property two tables both supply now says how many entities hold a value
  from more than one of them and on how many the values differ
  (`Person.grade — supplied by finance.csv, hr.csv; 1 of 2 entities hold
  different values`); before, it listed the declared overlap only.

- **A merge no longer discards the duplicate's properties.** The deduplicator
  remapped edges only, so `DETACH DELETE` took the duplicate's properties with
  it — its description and every value only it knew. Properties are now carried onto the survivor in the same statement
  that deletes the duplicate: a value only the duplicate holds is copied, and
  where both hold different values the judge's pick (`KEEP`) or else the
  survivor's stays and the other goes to `<property>__dropped`; the two
  descriptions are joined with `" | "` and the duplicate's name is recorded in
  the survivor's `aliases`. When a renamed table row is folded into a node
  that already holds its new id, that node's own values stay.

- **Edge identity includes `rel_type`.** Every data edge is `RELATES` with its
  semantic type in `rel_type`, but the deduplicator's remap and the writers that
  decide whether an edge already exists compared endpoints only, so a merge kept
  one edge per entity pair and dropped every other fact between the two. The
  remap also left the survivor unbound in its `MERGE`, which could fork it into a
  second node that took the remapped edges.

- **An entity's `source_chunk_ids` is a union, not the last writer.** The
  entity-level list was overwritten by each ingest and by each merge, so an
  entity mentioned in two documents remembered only the second while its
  `MENTIONED_IN` edges were right. Each write now appends the chunks it does not
  have, a merge keeps both nodes' chunks, and `update()` or `delete_document()`
  removes the chunks it deleted from every entity the document had touched.

- **Names that differ only in digits are never merged.** Codes, versions and
  periods embed almost identically, so `GPT-3` / `GPT-4`, `Q1 2024` / `Q2 2024`
  and `P-011` / `P-021` scored above the hard-merge threshold, and a model asked
  about them was not consistent. `LLMVerifiedResolution` now leaves any pair
  apart whose names are equal once digits are removed and different with them,
  without asking.

- **Writes are indexed, so a large ingest is not quadratic.** Every write is
  `MERGE (n:Label {id: ...})`, and a `MERGE` can only use an index on the label
  in its own pattern; nothing indexed `id` on the data labels, so writing *n*
  nodes cost O(n²) — 4,000 rows took 15.2 s and now take 1.9 s. Range indices on
  `id` are created for `Document`, `Chunk` and every label the write path
  touches, before the write. Prose ingestion benefits too.

- **Two tables keyed on one label cannot rename each other's rows.** A
  table's re-ingest reconciles a row whose name changed by finding the node
  that holds the same key; the lookup used to match on the bare `entity_key`,
  so `hr.csv` row `7` claimed `payroll.csv` row `7` when both wrote `Person`.
  It now matches only a placeholder or a node carrying the table's *own* signed
  key, and `finalize()`'s judge leaves two keyed rows apart without asking the
  model — the keys already say they are different people.

- **A row the export dropped, but still points at, becomes a placeholder.** A
  manager whose own row left `staff.csv` while a report still named her stayed
  a row: the re-sync kept every node the new export mentioned, and her node was
  mentioned — through the reference. Her typed columns and her key are now taken
  back and she is marked a placeholder, keeping only what the link says.

- **A table declaration that drops a link takes the link's key with it.** A
  redeclaration removed the typed columns it no longer named, but not the
  signed key a link had put on its target label, so the property stayed on the
  nodes and in the ontology. The full set a table signs — columns, its own key,
  each link's key — is diffed, and a label the table no longer keys gives back
  `entity_key` and `is_stub` as `drop_table()` would.

- **An export with no rows left is a state the graph can reach.** Re-syncing a
  table to an empty file failed its cutover with a database error because no
  `Document` was written for it; the deletes are now applied and the document
  stays, empty. A fresh `GraphRAG` instance also reads the ontology before
  `delete_document()` on a table, so the columns come off in a new process too,
  and a re-ingest that finds a prior interrupted operation recovers it first.

- **Reopening a graph no longer logs an error per label.** The write path
  created its `id` indexes with no memory of which existed, so every new
  process hit "Attribute 'id' is already indexed" for each label — surfaced as
  an `ERROR` by the connection. Existing indexes are read once and only the
  missing ones are created; `entity_key` is indexed alongside `id`, which is
  what a table's lookup by key uses.

- **Text-to-Cypher rows carry their column names.** Results reached the
  answering model as bare values, so `RETURN avg(p.age) AS average_age` arrived
  as the single token `"39.5"` and was reported as missing context. Each value
  is labelled with its column, and the section names the question the query was
  generated from.

- **The retrieval strategy no longer holds a stale ontology.** It was built at
  construction time and refreshed only on the ontology's first load, so every
  later change — an evolution call, a table's new typed columns — was invisible
  to generated Cypher. The working ontology is republished to the strategy on
  every change.

- **Entity names are checked in code, not only by the prompt.** Specific
  dates (`1896`, `14 January 1904`) are not entities when the ontology has no
  `Date` type, while periods (`1820s`) are kept. `US`, `UN` and `EU` are no
  longer dropped as the pronoun `us`. Operators and shell tokens (`+=`, `->`,
  `cd`) are rejected even when the model returns them. `Document` and `Chunk`
  are refused as entity types, since the store uses those labels for its own
  nodes; an entity typed `Document` used to be stored as a file.
- **`update(force=True)` keeps a document's structure.** It passed only the
  file's plain text into the pipeline, so `StructuralChunking` fell back to
  sentence chunking on a forced update of a Markdown file. The loaded
  document, with its structural elements, now reaches the chunker.

### Removed

- **BREAKING** `SemanticResolution` and `DescriptionMergeResolution` have been
  removed, along with their exports from `graphrag_sdk` and
  `graphrag_sdk.ingestion.resolution_strategies`. Neither was constructed
  anywhere in the SDK and both were strictly weaker than what remains:
  `SemanticResolution` never merged across labels, and
  `DescriptionMergeResolution` duplicated the same-label half of exact match.
  Replace `DescriptionMergeResolution` with `LLMVerifiedResolution` (it runs
  the same exact-match pass first, then an embedding + LLM tier on top), or
  with `ExactMatchResolution` — still the `ingest()` default — if you only
  relied on name-exact merging.

## [1.4.0] - 2026-08-10

Chunk-level extraction cache for `update()` (#288): re-ingesting a
document whose text is mostly unchanged now rebuilds the untouched
chunks from the live graph instead of re-extracting them, so editing one
paragraph of a 50-chunk document costs roughly one LLM extraction rather
than fifty. Opt-in via `cache_unchanged_chunks=True` — the default is
`False` and existing ingest paths are unaffected.

The database layer gained a matching error contract: driver-level
failures now surface as `DatabaseError`, with a new
`DatabaseUnavailableError` separating "the server never answered" from
"the server answered and rejected the query". That split is what lets
the cache decide when falling open is safe. See **Changed** for the
migration note if you were catching `redis.exceptions.*` directly.

### Added

#### Chunk-level extraction cache for `update()` (`cache_unchanged_chunks`)

- **`GraphRAG.update(..., cache_unchanged_chunks=True)`** — opt-in
  chunk-level extraction cache. New chunks whose text is byte-identical
  to an existing chunk of the same document skip LLM extraction
  entirely: their entities, relationships, and mentions are rebuilt
  from the live graph and remapped onto the new chunk uids. Only
  genuinely new/changed chunks are sent to the extractor. Editing one
  paragraph of a 50-chunk document now costs ~1 extraction instead
  of 50. Cache effectiveness is reported in
  `UpdateResult.metadata["cache_stats"]`
  (`cached_chunks` / `extracted_chunks`). Also available on
  `update_sync()`, `apply_changes()` (applies to the `modified` list),
  and `apply_changes_sync()`. Default `False` — existing behavior is
  unchanged.
- **`CachedChunkExtraction(inner, graph_store, document_id)`** — the
  underlying decorator `ExtractionStrategy`, exported at top level for
  advanced pipelines. Fail-open: a cache lookup or rebuild failure
  falls back to extraction (worst case is paying for skippable
  LLM calls, never data loss). Fallback is scoped per chunk — a single
  chunk the cache cannot rebuild is re-extracted on its own, and any
  chunk transitively depending on it, rather than voiding the whole
  document's cache. An unreachable graph
  (`DatabaseUnavailableError`) and an exhausted latency budget are the
  exceptions and propagate — extraction only needs the LLM, so it would
  bill in full and then fail at the write phase regardless. A query the
  server *rejects* (`DatabaseError`) still falls open, because the
  server answered and the write phase will work. Caveats: the graph is the
  cache, so manually deleted entities are not resurrected from
  unchanged chunks, and ontology/prompt/model changes do not
  re-extract unchanged chunks — pass `cache_unchanged_chunks=False`
  (the default) to force a full rebuild.
- **`GraphStore.get_document_chunk_texts()`**,
  **`get_entities_mentioned_in_chunks()`**,
  **`get_relationships_for_chunks()`** — new schema-owning read
  accessors backing the cache (with `ChunkEntityRow` /
  `ChunkRelationshipRow` typed rows in `core.models`).

### Changed

- **`FalkorDBConnection.query()` now raises `DatabaseError` for every
  driver-level failure** — unreachable server, open circuit breaker,
  exhausted retries, or a permanent error. Previously the raw
  `redis.exceptions.*` exception escaped, which callers could only
  catch as a generic `Exception`; telling an infrastructure failure
  apart from an application error is what lets the chunk cache stop
  instead of paying for an LLM run it could not store. The originating
  exception is preserved as `__cause__` and its text is kept in the
  message, so message-based handling (such as tolerating "index
  already exists") is unaffected. Catch `DatabaseError` instead of
  `redis.exceptions.ConnectionError` if you were relying on the
  driver's own types.

- **`FalkorDBConnection.ping()` returns `False` when the server is
  unreachable** instead of raising. Reporting "not alive" is the point
  of the call. A missing `falkordb` package still raises `ImportError`
  — a broken install is a packaging bug, not a down server, and
  reporting it as one sends operators to the wrong place.
- **New `DatabaseUnavailableError(DatabaseError)`** distinguishes "the
  server never answered" (unreachable, open circuit breaker, exhausted
  retries) from "the server answered and rejected the query" (plain
  `DatabaseError`). Existing `except DatabaseError` handlers are
  unaffected. The chunk cache uses the split to decide whether falling
  open is safe. `query()`'s permanent-error short-circuit now also
  recognizes syntax errors, invalid input, unknown functions, type
  mismatches, and missing procedures, so a rejected query fails fast
  instead of burning the full retry budget first.

### Fixed

- **`graphrag_sdk.__version__` reported `1.2.0` on the 1.3.0 release** —
  the constant was not bumped alongside `pyproject.toml`, so the value
  returned by `__version__` and by the API's `/version` endpoint was one
  minor version stale. Both now report `1.4.0`.

## [1.3.0] - 2026-06-04

Ontology discovery (#271): bootstrap an ontology straight from a
corpus instead of hand-writing one, and propose additive schema
extensions against a live graph as new sources arrive. Two discovery
modes ship — LLM-driven (the default) and **grounded**, which anchors
discovered types to an external vocabulary catalog (Schema.org types,
DBpedia entity linking).

No breaking changes. All existing ingest paths are unaffected; the new
API is purely additive, and the invariant from 1.2.0 still holds — a
discovered attribute is only declared when the corpus supports it.

### Added

#### Corpus-driven ontology discovery (#271)

- **`Ontology.from_sources(sources, llm=None, *, method="llm",
  boundaries=None, existing=None, catalog=None, sample_chunks_per_doc=3,
  max_retries=3, concurrency=4, seed=None, ...)`** — build an
  `Ontology` from a document corpus. `method="llm"` (default) derives
  entities, relations, and attributes from sampled chunks via the LLM;
  `method="grounded"` resolves entity mentions against a `Catalog` and
  pulls typed schema from the external vocabulary. `boundaries` scopes
  the domain, `existing` seeds discovery from a prior ontology, and
  `seed` makes sampling deterministic.

- **`GraphRAG.suggest_schema_extensions(sources, *, boundaries=None,
  sample_chunks_per_doc=3, max_retries=3, concurrency=4, seed=None,
  ...)`** — scan new sources against the currently committed ontology
  and return an additive `SchemaExtensionProposal` (new entities,
  relations, patterns, attributes). Read-only: proposes, never mutates
  — apply the pieces you want via the 1.2.0 evolution API.

- **`SchemaExtensionProposal`** — additions-only result carrying
  `new_entities`, `new_relations`, `new_patterns`,
  `new_attributes`, and `sources_scanned`, plus an `is_empty` property
  and a `summary()` helper.

**Grounded discovery — vocabulary catalogs:**

- **`Catalog`** — ABC for grounding discovery in an external
  vocabulary: `link_entity(name)`, `lookup(type_name)`, and
  `relations_among(type_names)`.

- **`DBpediaCatalog(sparql_endpoint=None, schema_org_url=None,
  cache_path=None, cache_ttl_days=30)`** — built-in catalog that
  resolves entity mentions to types via the DBpedia SPARQL endpoint and
  pulls type schema from Schema.org's JSON-LD vocabulary. Schema.org is
  disk-cached (default `~/.cache/graphrag-sdk/schema_org.json`, 30-day
  TTL); `DBpediaFetchError` is raised when a service is unreachable and
  no usable cache exists. **Note:** grounded discovery makes live
  network calls to DBpedia and Schema.org.

**Lower-level pipeline (`graphrag_sdk.discovery`):**

- **`discover_ontology(...)`**, **`discover_grounded(...)`**, and
  **`suggest_extensions(...)`** — the functions backing
  `from_sources(method="llm")`, `from_sources(method="grounded")`, and
  `suggest_schema_extensions` respectively, exposed for callers that
  want to drive the pipeline directly.
- **`OntologyDiscoveryError`** — raised when an LLM extraction call
  exhausts `max_retries`; carries `chunk_id`, `attempts`, and
  `last_error`.

- **`docs/ontology-discovery.md`** — end-to-end guide covering both
  discovery modes and the extension-proposal workflow.

Two large, related additions: a persistent ontology graph with
schema-driven typed attributes (#256), and a mutating evolution API
that lets you safely change the ontology after first ingest (#268).
Both ship under a strict alignment invariant: **a declared attribute
is queryable on every instance of its owner entity type** — the SDK
exposes no API that can declare schema your data doesn't match.

No breaking changes. The vocabulary rename (`GraphSchema` →
`Ontology`, `EntityType` → `Entity`, `RelationType` → `Relation`,
`PropertyType` → `Attribute`) ships with backwards-compatible aliases
that emit `DeprecationWarning` on each access.

### Added

#### Persistent ontology graph + typed attributes (#256)

- **Three-node schema graph** lives in a paired
  `<data_graph>__ontology` graph: `:Entity`, `:Relation`, and
  `:Property` nodes, connected by `HAS_PROPERTY` / `SOURCE` / `TARGET`
  edges. One `:Relation` node per declared `(label, src, tgt)` triple;
  open-mode relations are a single node without `SOURCE`/`TARGET`.
  Always-on per `GraphRAG` instance; created lazily on first use,
  dropped on `delete_all()`.

- **`Attribute(name, type, description)`** Pydantic model with typed
  values (`STRING`, `INTEGER`, `FLOAT`, `BOOLEAN`, `DATE`, `LIST`).
  Declared per `Entity` / `Relation` via `properties=[...]`; the
  extractor surfaces declared attributes in the LLM prompt, parses
  typed values out of the response, and stores them on the data
  graph with type coercion at write time.

- **`GraphRAG.get_ontology()` / `refresh_ontology()` /
  `set_ontology(ontology)` / `save_ontology(path)`** — facade for
  reading and exporting the persisted ontology. `set_ontology()` is
  the public seam for swapping the working ontology between ingest
  passes (additive only — modification rules below).

- **`OntologyStore.register(ontology)`** enforces strict ingest
  semantics: new labels are accepted, re-declarations of existing
  labels must be a strict subset of the persisted definition, and
  any attempt to add properties / patterns to an existing label
  raises `OntologyModificationNotAllowedError`. Type contradictions
  raise `OntologyContradictionError`. Both are raised before any
  partial state persists.

- **`examples/08_ontology_lifecycle.py`** — runnable walkthrough of
  declaring typed attributes, round-tripping the ontology through a
  JSON file (`Ontology.save_to_file` / `from_file`), and the additive
  evolution rules.

#### Mutating evolution API (#268)

15 new public methods on `GraphRAG`, grouped by what they touch.

**Group 1 — pure declarations (cheap, no LLM)** — return `Ontology`:
- `set_entity_description(label, description)`
- `set_relation_description(label, description)`
- `set_attribute_description(owner_label, attribute_name, description)`
- `add_entity(entity)` (declaration only)
- `add_relation_pattern(rel_label, source, target)` (declaration only)

**Group 2 — mechanical data migration (Cypher, no LLM)** — return
`Ontology`. Data migration runs first; ontology graph is updated
second. Idempotent on crash.
- `rename_entity(old, new)`
- `rename_attribute(owner_label, old_name, new_name)`
- `rename_relation(old, new)` (recreate-and-delete via UNWIND;
  warns at >10k edges)
- `drop_entity(label)` (cascades to relation patterns referencing it)
- `drop_relation(label)`
- `drop_relation_pattern(rel_label, source, target)`

**Group 3 — atomic attribute evolution (LLM, invariant-enforcing)** —
return `EvolutionResult`:
- `add_attribute(owner_label, attribute, *, concurrency=4, dry_run=False)`
  — declare + LLM backfill across chunks mentioning the owner +
  ontology commit, atomically. The ontology graph write is the
  commit point (last). Entity owners only.
- `drop_attribute(owner_label, name)` — REMOVE on every instance +
  ontology delete. Entity owners only.

Type changes deliberately go through `drop_attribute` + `add_attribute`
(the LLM re-derives values from chunks). There is no `retype_attribute`.

**Group 4 — opportunistic discovery (opt-in, not invariant-enforcing)**
— return `BackfillResult`:
- `backfill_entity(label, *, scope, concurrency=4, dry_run=False)` —
  re-scan chunks for any entities of this type you might have missed.
- `backfill_relation_pattern(rel_label, source, target, *, dry_run=False)`
  — re-scan candidate co-mention chunks for any edges of this pattern.

**Supporting types:**
- **`EvolutionResult`** — return of `add_attribute`. Carries the
  refreshed ontology plus observability counters (`chunks_in_scope`,
  `chunks_scanned`, `chunks_skipped`, `llm_calls`, `values_filled`,
  `values_skipped`, `elapsed_s`).
- **`OntologyEvolutionError`** — raised by `add_attribute` when one
  or more chunks hard-fail. The ontology graph is NOT updated when
  raised. Carries `failed_chunks: list[str]` and `chunks_scanned`.
- **`BackfillResult`** — return of Group 4. Carries `chunks_in_scope`,
  `chunks_scanned`, `chunks_skipped`, `llm_calls`, `values_filled`,
  `failed_chunks: list[str]`, etc. `failed_chunks` here is collected,
  not raised on — opportunistic discovery isn't invariant-enforcing.
- **`BackfillExecutor`** — worker-pool executor backing all Group 3/4
  methods. Live `asyncio.Task` count stays O(concurrency) regardless
  of corpus size (workers consume `ChunkContext` items from a bounded
  `asyncio.Queue`).
- **`ChunkContext`**, **`BackfillMergeStats`** — handed to the
  per-operation prompt/parse/merge callbacks.

All exported from the top-level package.

- **`examples/09_ontology_evolution.py`** — runnable walkthrough of
  the full evolution API.

- **`docs/ontology-evolution.md`** — design doc: the invariant, all
  four groups, atomicity model, failure & retry, type-change pattern,
  concurrency rule, cost preview (`dry_run`), end-to-end example,
  reference tables, and what's not in the API and why.

### Changed

- **Vocabulary rename** (non-breaking via aliases): `GraphSchema` →
  `Ontology`, `EntityType` → `Entity`, `RelationType` → `Relation`,
  `PropertyType` → `Attribute`,
  `SchemaModificationNotAllowedError` →
  `OntologyModificationNotAllowedError`, and the `schema=` keyword on
  `GraphRAG(...)` / `OntologyStore.register()` / `IngestionPipeline(...)`
  / retrieval strategy constructors → `ontology=`. The old names
  remain importable and the old keywords still accepted, each emitting
  a `DeprecationWarning` pointing at the new name. Will be removed
  in a future release.

- **`set_ontology()` and `get_ontology()` propagate to retrieval.**
  Updating the working ontology (via `set_ontology`, `get_ontology`,
  or any Group 1–3 evolution method) reassigns
  `_retrieval_strategy._ontology` in lockstep with `_global_ontology`
  and `self.ontology`. Concurrent retrieval calls always see the
  same ontology snapshot as the most recent evolution write.

### Deprecated

- **Legacy ontology vocabulary.** Importing `GraphSchema`,
  `EntityType`, `RelationType`, `PropertyType`,
  `SchemaModificationNotAllowedError` from `graphrag_sdk` or
  `graphrag_sdk.core.models` emits `DeprecationWarning`. Passing
  `schema=` to `GraphRAG(...)` or `OntologyStore.register()` also
  emits one. Old names continue to work; replace at your convenience.

### Notes

- **Alignment invariant.** Group 3 (`add_attribute`,
  `drop_attribute`) is the only invariant-enforcing tier:
  `add_attribute` runs the LLM backfill **before** committing the
  ontology graph, so the schema never claims a property that the
  data graph hasn't been asked to populate. Entities for which the
  LLM returned `null` (or which weren't mentioned in any chunk) read
  as `null` — Cypher treats absent and explicit-null identically
  under `WHERE n.attr IS NULL`, so callers get a consistent view
  regardless of which underlies a given entity.

- **Concurrency rule.** Evolution calls are not safe to run
  concurrently with `ingest()` or with each other on the same graph.
  The extractor reads the persisted ontology to decide what to
  extract; Group 2/4 calls internally use a count-then-mutate
  pattern across two Cypher statements. Gate evolution behind an
  application-level lock in multi-process deployments. Treat
  evolution as a maintenance operation: pause ingest, run the
  evolution, resume.

- **Cost preview.** `add_attribute`, `backfill_entity`, and
  `backfill_relation_pattern` accept `dry_run=True` to run the scope
  query and return `chunks_in_scope` (the count this run *would*
  scan) without invoking the LLM or committing anything. The count
  reflects work that remains for this run — chunks already marked
  from a prior partial run are filtered out — so the preview is
  honest about the actual remaining cost.

- **Idempotent retries.** Both atomic evolution and opportunistic
  discovery use per-chunk `extracted_ops` markers on `:Chunk` nodes.
  `op_id` is deterministic from the operation signature
  (`f"add_attribute:{owner_label}:{attribute.name}:{attribute.type}"`)
  including the type — so `drop_attribute` + `add_attribute` with a
  new type triggers a fresh rescan rather than being filtered out
  by stale markers from the previous type's run.

- **Relation-attribute evolution is not implemented in 1.2.0.**
  `add_attribute` / `drop_attribute` / `rename_attribute` on a
  relation owner raise `NotImplementedError` — the workaround is
  `delete_all()` + re-ingest with the updated ontology. Tracked
  in #269 along with other deferred follow-ups (richer
  `OntologyEvolutionError` payload, token-cost preview, provenance
  on backfilled non-RELATES edges).

## [1.1.1] - 2026-05-13

Closes a usability gap in v1.1.0's `apply_changes` convenience wrapper:
per-call strategy overrides (`loader` / `chunker` / `extractor` /
`resolver`) now reach the inner `ingest()` and `update()` dispatches.
Previously callers who passed strategies to `apply_changes` got SDK
defaults silently — the only escape was to bypass the wrapper and loop
over the primitives directly. Default behaviour is unchanged.

### Added

- **`GraphRAG.apply_changes(*, loader=, chunker=, extractor=, resolver=, ...)`**
  and `apply_changes_sync()` — strategy overrides are now forwarded to
  the inner `ingest()` (for `added`) and `update()` (for `modified`)
  calls. `delete_document` does not take strategies and is unaffected.
  All four kwargs default to `None`, preserving v1.1.0 behaviour for
  callers that don't pass them.

## [1.1.0] - 2026-05-05

Adds incremental ingestion primitives and a CI-friendly batch wrapper.
Built around a crash-safe state-machine cutover (idempotent rollforward
keyed off a `ready_to_commit` marker on the pending Document node) so
mid-flight failures recover correctly on retry. Documents the cost
model so consumers can pick a sensible `finalize()` cadence. Closes a
pre-existing silent-correctness bug in fuzzy resolvers (`MENTIONED_IN`
edges were dropped for any merged entity). No breaking changes; one
previously-rejected argument shape (`document_id` in file mode) is now
accepted.

### Added

- **`GraphRAG.update(source=..., text=..., document_id=..., if_missing=...)`**
  and `update_sync()` — re-sync a previously-ingested document
  without rebuilding the rest of the graph. SHA-256 content-hash
  short-circuits no-op updates: a touch-only PR (CRLF, formatter-only
  changes) costs roughly one Cypher lookup.

  Cutover is a documented state machine
  (`EMPTY → WRITING → WRITTEN → COMMITTED → FINAL`) with a single
  load-bearing transition: setting `ready_to_commit = true` on the
  pending Document node. That is the commit point — it is one Cypher
  statement (atomic at the per-statement level FalkorDB does
  guarantee), and it must complete before any destructive op touches
  the live document. Once committed, recovery on crash is rollforward
  (each post-commit op is idempotent) rather than rollback. The
  practical effect: an `update()` interrupted by a transient failure
  retries cleanly instead of raising `DocumentNotFoundError` against
  a half-deleted document.

  Cleans up entities orphaned by the change (zero remaining
  `MENTIONED_IN`, scoped to entities the prior version of the document
  referenced) along with their incident `RELATES` edges; entities
  still referenced by other documents are preserved.

- **`GraphRAG.delete_document(document_id)`** and
  `delete_document_sync()` — remove one document's chunks and the
  Document node, plus orphaned entities scoped to that document. Other
  documents' data is untouched.

- **`GraphRAG.apply_changes(added=..., modified=..., deleted=...,
  max_concurrency=3, update_concurrency=1)`** and
  `apply_changes_sync()` — convenience batch dispatcher for CI-driven
  incremental ingestion. Routes each list to the right primitive
  (`ingest` for added, `update(if_missing="ingest")` for modified,
  `delete_document` for deleted). Per-file failures are collected,
  not raised — matching `ingest()`'s batch contract. Does **not**
  call `finalize()`; that stays the caller's responsibility so a
  50-file batch pays one finalize cost, not 50.

  `update_concurrency` defaults to 1 — forced by the orphan-cleanup
  invariant (concurrent updates A and B sharing entity `e1` are
  race-free only because `pipeline.run()` writes the new
  `MENTIONED_IN` edges before returning, and therefore before any
  cutover begins). The integration test
  `test_concurrent_updates_preserve_shared_entity` is the tripwire
  that protects this default. `max_concurrency` continues to control
  the `added` list and matches `ingest()`'s existing knob.

- **`UpdateResult`** (extends `IngestionResult` with `chunks_deleted`,
  `entities_deleted`, `no_op`, `replaced_existing`),
  **`DeleteDocumentResult`** (`document_uid`, `chunks_deleted`,
  `entities_deleted`), **`BatchEntry[T]`** (typed `result | error |
  error_type` wrapper with `is_success`), and **`ApplyChangesResult`**
  (`added: list[BatchEntry[IngestionResult]]`, `modified:
  list[BatchEntry[UpdateResult]]`, `deleted:
  list[BatchEntry[DeleteDocumentResult]]`) Pydantic models. All
  exported from the top-level package. The document id is consistently
  exposed via `DocumentInfo.uid` / `DeleteDocumentResult.document_uid`
  across all result types.

- **`DocumentNotFoundError`** — raised by `update()` (when
  `if_missing="error"`, the default) and `delete_document()` when the
  given id is unknown. `update()` accepts `if_missing="ingest"` for
  upsert semantics.

- **`Document.content_hash` and `Document.ready_to_commit`** —
  additive properties written by the ingestion pipeline /
  state-machine. Pre-existing graphs are unaffected; documents
  ingested before this release simply lack `content_hash` and
  `update()` always runs the full path for them (fail-safe).

- **Parametrized real-FalkorDB integration suite** —
  `tests/test_integration.py::TestIncrementalUpdateInvariants` covers
  four cases (shared-entity preservation, orphan-by-delete,
  orphan-by-update, concurrent-updates tripwire) across both
  `ExactMatchResolution` and `SemanticResolution`. Env-gated
  (`RUN_INTEGRATION=1`) and exercised by a new `integration` job in
  CI that boots a real FalkorDB service container.

### Changed

- **`document_id` accepted in file-mode `ingest()`.** Previously
  rejected with `ValueError`; now optional in both modes. When
  supplied, anchors the Document node's stable id — the handle
  callers pass to `update()` or `delete_document()`. When omitted
  in file mode, defaults to `os.path.normpath(source)` so
  `update(path)` matches the corresponding `ingest(path)` call
  with no extra plumbing. In text mode, `ingest()` auto-generates
  a `text-<hex>` id when omitted; supplying one is recommended for
  stability across runs and is required by `update()` /
  `delete_document()` since there's no path to derive an id from.

- **Path-conflict guard** replaces the v1.0.2 blanket rejection:
  ingesting/updating with a `document_id` already bound to a
  *different* path raises `ValueError`. This catches accidental
  aliasing across files; legitimate rebinds should go through
  `update()`.

- **`IngestionPipeline.run(..., document_info=...)`** now honors the
  caller-supplied uid in file mode (loader output is overlaid, not
  the other way around). Required for stable-id ingest; existing
  callers that didn't supply `document_info` are unaffected.

### Fixed

- **`MENTIONED_IN` edges silently dropped for entities merged by fuzzy
  resolvers.** `pipeline._write_mentions` consumed
  `graph_data.mentions` (pre-resolution entity ids) without rewriting
  them through the resolver's merge decisions. With default
  `ExactMatchResolution` this was harmless because exact-match groups
  by `(label, id)` and never merges across distinct ids, but
  `SemanticResolution` and `LLMVerifiedResolution` merge by embedding
  similarity / LLM judgment, so the post-resolution
  `upsert_relationships` `MATCH (a)` against the merged-away id
  silently failed and the mention edge was lost. v1.1.0's orphan
  cleanup would have inherited that breakage. The pipeline now
  rewrites mentions through `ResolutionResult.remap` between resolve
  and write; all bundled resolvers populate `remap`. Default-resolver
  users see no change.

### Hardening (post-review)

These changes landed after the initial PR commit, addressing review
findings that were discovered while walking the diff file-by-file.
None changes the high-level behavior of the v1.1.0 primitives; all
either close a latent bug or harden a contract.

- **`pipeline._remap_mentions` follows transitive remap chains.** The
  initial fix only handled single-hop remaps. Two-stage resolvers
  (`SemanticResolution`, `LLMVerifiedResolution`) merge per-phase
  remap dicts without flattening, so the combined dict could carry
  chains like `{a: b, b: c}` where `b` was itself merged away. A
  single-hop lookup pointed mentions at the now-orphan intermediate;
  the MENTIONED_IN write then silently MATCH-failed on `b`. Now
  follows each chain to its terminal survivor with a visited-set
  guard against cyclic remaps.

- **`GraphStore.find_pending` queries COMMITTED state explicitly first.**
  The initial implementation used `ORDER BY p.id LIMIT 1` across the
  pending prefix. Lexicographic order on the random pending suffix
  meant that under compounded crashes — when the graph briefly held
  both a WRITTEN and a COMMITTED pending — a WRITTEN one could sort
  first, causing the caller to take the rollback path and the
  COMMITTED pending to silently replay over freshly-written live
  data on the next cycle. Now issues two queries: COMMITTED first
  (which MUST be rolled forward), WRITTEN as fallback.

- **`GraphStore.rollforward_cutover` precondition checks pending
  exists.** Previously, calling rollforward with a stale `pending_id`
  would delete the live document (steps 1-2) and then silently no-op
  the rename (step 3 MATCH finds nothing), leaving the graph empty.
  Now refuses to proceed unless the pending node is present.

- **`GraphRAG.update` asserts `mark_pending_committed` returned exactly
  1.** A return of 0 means the pending vanished mid-flow — the
  rollforward queries are idempotent so they would silently no-op,
  losing the new data while reporting success to the caller. Now
  raises `DatabaseError` before Phase 5.

- **`GraphRAG.update` Phase 0 raises on corrupt committed pending.**
  Previously, a COMMITTED pending without persisted path metadata
  was silently defaulted (`path = resolved_id`, `hash = ""`). The
  empty hash broke future no-op short-circuits forever for that doc.
  Now raises `DatabaseError` — corruption surface, not a default-and-
  continue case.

- **Reserved-substring guard on `document_id`.** A new
  `_check_no_pending_marker` helper rejects ids containing the
  literal `__pending__` separator at the public API boundary (in
  `update`, `delete_document`, and `ingest`). Without this guard, a
  Document with id `foo__pending__bar.txt` would be matched by
  `find_pending("foo")`'s prefix scan and incorrectly treated as a
  leftover pending of `foo`.

- **`apply_changes` rejects overlapping ids across input lists.**
  If the same id appears in two of `{added, modified, deleted}`
  (typically a broken git-diff parser), the dispatch order would
  silently apply both operations against the same doc. Now raises
  `ValueError` at the input boundary listing the offending ids.

- **`delete_document` gains `if_missing="ignore"`.** Closes the
  asymmetry with `update`'s `if_missing` parameter. Useful for CI
  cleanup of files removed in a PR when the caller doesn't track
  which were ever ingested. Returns an empty `DeleteDocumentResult`
  instead of raising `DocumentNotFoundError`.

- **`delete_document` runs orphan cleanup as best-effort.** A
  try/finally ensures the orphan sweep still runs even if the
  chunk-and-node deletion raises mid-flight (network blip, transient
  Cypher error). Process death between the two remains unrecoverable
  here (no persistent recovery handle for delete); a full
  state-machine for delete is left as a future enhancement.

- **Result types tightened.** `UpdateResult.previous_document_uid` was
  misleading (always equal to the current uid on both no-op and
  success paths) — replaced with `replaced_existing: bool`. The
  document id is uniformly available via `document_info.uid`
  (matching `IngestionResult`) or `DeleteDocumentResult.document_uid`
  (matching `DocumentInfo.uid` naming).

- **`ApplyChangesResult` uses typed `BatchEntry[T]` wrappers.** Was
  `list[Result | Exception]` with `arbitrary_types_allowed=True`
  (which disabled Pydantic validation for entries). Now
  `list[BatchEntry[T]]` where `BatchEntry` carries `result | error |
  error_type` with an `is_success` property. JSON-serialisable; full
  validation re-enabled. Callers branch on `entry.is_success` instead
  of `isinstance(entry, Exception)`.

- **`text-mode` document_id collision space bumped to 64 bits.**
  Was `f"text-{uuid4().hex[:8]}"` (32 bits, ~12% birthday-collision
  at 10K text-mode ingests). Now `[:16]` (64 bits, ~2 in 10^11 for
  the same volume).

- **Crash-recovery integration test added.** End-to-end test that
  manually creates a COMMITTED pending via direct Cypher, drops the
  GraphRAG (simulating process death), opens a fresh instance against
  the same graph_name, and verifies Phase 0 rolls forward. The only
  test that verifies the "FalkorDB persists `ready_to_commit` across
  a connection drop" claim against a real database.

### Notes

- **`finalize()` cost model.** Step 1 (NULL-name stub cleanup) and
  step 2 (`deduplicate_entities`) scan the full entity table; steps
  3–4 (`backfill_entity_embeddings`, `embed_relationships`) only
  touch nodes/edges missing embeddings. Net: O(graph size) for dedup,
  O(change size) for embedding backfill. For CI use cases, batch
  all PR changes via `apply_changes` and call `finalize` once at
  the end of the run, not once per file.

- **Pipeline step-8 ordering is load-bearing.** The `asyncio.gather`
  that writes `MENTIONED_IN` edges in `pipeline.run()` must complete
  before the function returns; deferring it to a background task or
  batching it across pipelines silently re-introduces a concurrent-
  update race even with `update_concurrency=1`. Marked with a
  load-bearing comment in `pipeline.py` plus the
  `test_concurrent_updates_preserve_shared_entity` integration
  tripwire.

- **Renames** (git's `R old.md -> new.md`) are out of scope for
  v1.1.0 — treat as delete + add. The `apply_changes` signature
  reserves room for a future `renamed=` keyword so consumers don't
  need to refactor when that lands.

- **Concurrent updates to the same `document_id`** are unsupported.
  Each call uses a unique pending-uid so the temp graphs don't
  collide, but the cutover races; callers must serialize updates
  to the same id.

## [1.0.2] - 2026-05-04

Patch release. One retrieval correctness fix and one default-value
change carried over from the post-1.0.1 README onboarding work.

### Fixed

- **Chunk citations preserve the full `Document.path`.** The chunk
  retrieval strategy was reducing the path returned from the graph
  to a basename via `path.rsplit("/", 1)[-1]` before handing it off
  to the citation pipeline. That dropped real information: files
  sharing a basename across directories — e.g. `operations/index.md`
  vs `commands/index.md` — collapsed to the same identifier
  downstream, and consumers building source links from the citation
  could no longer reconstruct the original location. `Document.path`
  already stored the full path passed to `rag.ingest()`, so this is
  a read-side fix only; existing graphs start emitting full paths in
  the next query with no migration required.

### Changed

- **Default `embedding_dimension` lowered from 1536 to 256.** Aligns
  the out-of-the-box default with the `text-embedding-3-large`
  Matryoshka 256-dim configuration used in the benchmark (overall
  ACC 69.73). Affects `GraphRAG(...)` and `VectorStore(...)` when
  `embedding_dimension` is left unset; existing graphs created
  with the prior default continue to work because the dimension
  is stored in the FalkorDB vector index. To preserve the old
  behavior on new graphs, pass `embedding_dimension=1536`
  explicitly. README, getting-started, api-reference, storage,
  graph-schema docs, and the custom-provider example updated to
  match.

## [1.0.1] - 2026-04-28

Security and API hygiene release addressing findings from a full
audit of v1.0.0. Includes one outright security fix (Cypher injection
surface), two correctness improvements (per-source error handling,
embedder/dim validation), and several public-API changes that move
the SDK to a more honest type contract.

This release contains breaking changes; see "Migration" below.

### Security

- **Cypher injection surface eliminated in `VectorStore`.** Replaced
  the parameterized `create_vector_index(label, property)` /
  `create_fulltext_index(label, *properties)` / `drop_vector_index(label)`
  with named methods (`create_chunk_vector_index`,
  `create_entity_vector_index`, `create_relates_vector_index`, etc.).
  Every Cypher query now uses literal identifiers — no user-supplied
  string is f-string-interpolated into a query. `embedding_dimension`
  is bound-checked (1..8192) at construction; `similarity_function`
  parameter dropped (was always `cosine`). Search/fulltext-search
  methods (`search`, `fulltext_search`) split into per-target
  variants (`search_chunks`, `fulltext_search_chunks`,
  `fulltext_search_entities`) for the same reason.
- **TLS support for FalkorDB connections.** Added `ssl`, `ssl_cert_reqs`,
  `ssl_ca_certs`, `ssl_certfile`, `ssl_keyfile`, `ssl_check_hostname` to
  `ConnectionConfig`. `from_url("rediss://...")` now auto-enables TLS;
  unknown URL schemes raise `ValueError` (closes a silent-downgrade
  footgun where `rediss://` previously got plaintext).
- **Prompt injection hardening on `completion()`.** When the default
  prompt template is in use, retrieved context is wrapped in
  `<context>...</context>` tags, the system prompt instructs the model
  to treat that block as untrusted reference data, and any `</context>`
  inside an item's content is neutralized so a malicious chunk cannot
  forge the closing tag and escape into instruction territory.
- **Provider exception logs sanitized.** The 5 retry sites in
  `LLMInterface.ainvoke`, `LiteLLM.ainvoke`/`ainvoke_messages`, and
  `OpenRouterLLM.ainvoke`/`ainvoke_messages` now log only a
  bounded one-line summary at WARNING (`type(exc).__name__: <first
  line, truncated to 200 chars>`); full exception with traceback
  goes to DEBUG via `exc_info=`. Prevents accidental leakage of
  request payloads, response bodies, or proxy URLs into shared logs.
- **Pagination loops capped.** Four `while True:` loops in
  `EntityDeduplicator` and `VectorStore` now use `for-else` over
  `_MAX_PAGINATION_ITERATIONS = 10_000`. Trips with a clear ERROR log
  if a server bug or driver issue ever causes a stall.
- **Tighter version pins.** `tiktoken<1.0`, `openai<2.0`,
  `anthropic<1.0`, `litellm<2.0`. Stable libs (`python-dotenv`,
  `hnswlib`) left unconstrained.

### Added

- **`GraphRAG.get_statistics()` / `GraphRAG.delete_all()`** — facade
  methods that replace the old pattern of reaching into
  `rag.graph_store` directly.
- **`FinalizeResult`** Pydantic model — typed return for `finalize()`
  / `finalize_sync()`. Exported from the top-level package.
- **`document_id` parameter on `ingest()`** — explicit identifier for
  text-mode ingestion. Auto-generated as `text-<8hex>` if omitted.
- **`RelationType.patterns` directionality diagnostics** — when
  schema pruning drops relationships because `(src, tgt)` doesn't
  match a declared pattern, a structured WARNING per relation type
  names the offending pairs (sampled to 3) and the declared patterns
  with a hint to check direction. `GraphSchema` also warns at
  construction when patterns reference undeclared entity labels.
- **Embedder dimension probe** — `_validate_graph_config()` invokes
  the embedder once and verifies the produced vector matches
  `embedding_dimension`, raising `ConfigError` on mismatch. Probe
  failures (network, auth) are logged at DEBUG and skipped.
- **`_validate_graph_config()` runs on `ingest()`** — cross-session
  embedder/dimension mismatches now surface before any extraction
  work, not just on first `retrieve()`.

### Changed

#### Breaking

- **Storage layer privatized.** `rag.graph_store` and `rag.vector_store`
  are now `_graph_store` / `_vector_store`. Replace
  `rag.graph_store.get_statistics()` with `rag.get_statistics()` and
  `rag.graph_store.delete_all()` with `rag.delete_all()`. The
  `GraphStore` and `VectorStore` classes remain publicly importable.
- **`ingest(max_concurrent=N)` renamed to `ingest(max_concurrency=N)`**
  for consistency with `LLMInterface.max_concurrency` (and the rest of
  the codebase). Old keyword raises `TypeError`.
- **`ingest()` source/text overload split.** `source` and `text` are now
  mutually exclusive. In text mode, pass an explicit `document_id` (or
  let it auto-generate). `text + loader` is rejected (loader was
  silently ignored before). `text` with a `list[str]` source is rejected.
- **Batch `ingest(list_of_sources)` returns `list[IngestionResult | Exception]`**
  instead of raising on first failure. Per-source errors are captured in
  the result list and logged at WARNING; the rest of the batch continues.
  Callers must inspect each entry; for fail-fast semantics, raise on the
  first `Exception` in the list.
- **`finalize()` / `finalize_sync()` return `FinalizeResult`** (typed
  Pydantic model) instead of `dict[str, Any]`. Replace
  `result["entities_deduplicated"]` with `result.entities_deduplicated`.

#### Non-breaking

- `_RAG_PROMPT` and the default system prompt updated for prompt
  injection hardening (see Security above).
- Sync wrappers (`retrieve_sync`, `completion_sync`, `ingest_sync`)
  re-declared with explicit kwargs mirroring their async counterparts;
  `**kwargs: Any` removed. IDE autocomplete and mypy strict mode now
  enforce kwarg names.
- `FixedSizeChunking` docstring surfaces the GraphRAG-Bench
  `chunk_size=1500, chunk_overlap=200` configuration as a documented
  trade-off; default remains 1000.
- `GraphRAG.__aenter__` / `__aexit__` documented as single-entry
  (non-reentrant). `__aexit__` close-error log message clarifies that
  the inner exception still propagates.
- `_rewrite_question_with_history` now logs a WARNING with full
  traceback when rewrite fails, so unexpected errors surface in
  operator logs while the function's "never raises" contract holds.

### Removed

- **`GraphRAG.query()` and `GraphRAG.query_sync()`** — deprecated in
  v1.0.0, removed entirely. Use `completion()` / `completion_sync()`
  for full RAG or `retrieve()` / `retrieve_sync()` for retrieval-only.

### Fixed

- `examples/02_pdf_with_schema.py` now calls `await rag.finalize()`
  after ingestion, matching the other examples.
- `examples/04_custom_provider.py` — the stub `MyCustomEmbedder.embed_query`
  body now raises `NotImplementedError` instead of returning a zero
  vector, with a prominent docstring warning. Users copying the
  example as a template now get a clear error instead of a silently
  broken graph.
- README quickstart updated for the `ingest()` API change and to use
  `openai/gpt-4o` instead of the non-existent `openai/gpt-5.4`.

### Migration

```python
# Storage access
rag.graph_store.get_statistics()  →  rag.get_statistics()
rag.graph_store.delete_all()      →  rag.delete_all()

# Batch ingest concurrency
await rag.ingest(sources, max_concurrent=5)
  →  await rag.ingest(sources, max_concurrency=5)

# Text-mode ingest
await rag.ingest("doc-id", text="...")
  →  await rag.ingest(text="...", document_id="doc-id")

# Batch result handling
results = await rag.ingest(["a.txt", "b.txt"])
for r in results:
    # r is now IngestionResult or Exception
    if isinstance(r, Exception):
        ...  # handle failure
    else:
        ...  # use r.nodes_created, etc.

# finalize() return access
result["entities_deduplicated"]  →  result.entities_deduplicated

# Removed methods
await rag.query(q)         →  await rag.completion(q)  # or rag.retrieve(q)
rag.query_sync(q)          →  rag.completion_sync(q)   # or rag.retrieve_sync(q)
```

For deployments using `rediss://` URLs: TLS now actually engages
(previously silently downgraded to plaintext). Verify your
FalkorDB/Redis endpoint accepts TLS before upgrading.

### Internal

- 33 new tests covering each new validation path, helper, and
  contract. Total unit test count: 615 (was 582 in v1.0.0).
- New helper `summarize_exception()` in
  `graphrag_sdk.core.providers._retry`.
- New `_neutralize_context_close_tag()` in `graphrag_sdk.api.main`.

## [1.0.0] - 2026-04-21

First stable release of the v1.0 rewrite. `pip install graphrag-sdk` now resolves
to this version by default. Legacy v0.x users can pin `graphrag-sdk==0.8.2`.

### Added

- **9-step ingestion pipeline**: Load, Chunk, Lexical Graph, Extract, Prune, Resolve, Write, Mentions (parallel), Index Chunks (parallel).
- **Multi-path retrieval**: Entity discovery via vector + fulltext search, relationship expansion, chunk retrieval, cosine reranking, and LLM-based answer generation.
- **Strategy pattern**: Swappable algorithms for every pipeline concern — chunking, extraction, resolution, retrieval, and reranking — each behind an abstract base class.
- **GraphExtraction strategy**: Two-step extraction using GLiNER2 for entity recognition (step 1) and LLM for relationship extraction and verification (step 2).
- **Resolution strategies**: ExactMatchResolution, DescriptionMergeResolution (LLM-assisted), SemanticResolution (embedding-based), and LLMVerifiedResolution.
- **LiteLLM provider**: Supports Azure OpenAI, OpenAI, Anthropic, Cohere, and 100+ LLM providers.
- **OpenRouter provider**: Alternative LLM/embedder provider via OpenRouter API.
- **PDF ingestion**: `PdfLoader` for processing PDF documents.
- **Entity deduplication**: `finalize()` post-ingestion step for dedup, embedding backfill, and index creation.
- **Circuit breaker**: Resilient FalkorDB connection with automatic failure detection and recovery.
- **Multi-tenant support**: `Context` with tenant isolation, distributed tracing, and latency budgeting.
- **Parallel multi-source ingestion**: `ingest()` accepts `str | list[str]` with `max_concurrent` parameter for bounded parallel ingestion.
- **Retrieve/completion split**: `retrieve()` for retrieval-only (no LLM call); `completion()` for full RAG pipeline with conversation history support.
- **Native multi-turn conversations**: `completion(history=[...])` passes messages natively to the LLM provider's chat API (not string-stuffed into a single prompt). History accepts `ChatMessage` objects or `{"role": ..., "content": ...}` dicts with validated roles (`system`, `user`, `assistant`).
- **`ChatMessage` model**: Pydantic-validated message type with `role: Literal["system", "user", "assistant"]` and `content: str`. Exported from the top-level package.
- **`LLMInterface.ainvoke_messages()`**: New method for multi-turn message-based LLM calls. Default implementation falls back to `ainvoke()` (string concatenation), so custom providers work without changes. `LiteLLM` and `OpenRouterLLM` override with native implementations.
- **Graph config node**: `__GraphRAGConfig__` singleton stores the embedding model and dimension used to build the graph; mismatches are caught on retrieval.
- **Embedder.model_name**: Abstract property on the `Embedder` ABC for identifying the embedding model.
- **556 tests**: Comprehensive unit and integration test suite with mock providers.
- **Full documentation**: Architecture, strategies, configuration, providers, benchmark, and API reference.
- **4 examples**: Quickstart, PDF with schema, custom strategies, and custom provider.

### Changed

- `query()` is deprecated — use `retrieve()` for retrieval-only or `completion()` for full RAG.
- `query_sync()` is deprecated — use `retrieve_sync()` or `completion_sync()`.
- `ConnectionConfig.password` field is hidden from `repr()` output.
- Dependency version bounds tightened: `numpy<3`, `scipy<2`, `falkordb<2`, `gliner<1`.
- `pypdf` minimum bumped to `>=6.9.2` (CVE fixes).
- Development status classifier changed from Alpha to Production/Stable.

### Fixed

- `hnswlib` import guard in SemanticResolution and LLMVerifiedResolution — raises clear `ImportError` instead of `AttributeError` when hnswlib is not installed.
- 14 ruff lint errors (import sorting, line length) resolved; CI no longer ignores lint rules.
