# Contributing to GraphRAG SDK

Thank you for your interest in contributing to GraphRAG SDK. This guide covers setup, testing, code conventions, and how to extend the SDK with custom strategies.

---

## 1. Development Setup

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/FalkorDB/GraphRAG-SDK.git
cd GraphRAG-SDK
python -m venv .venv
source .venv/bin/activate
```

Install the SDK in editable mode with development dependencies:

```bash
pip install -e "graphrag_sdk[dev]"
```

You will need a running FalkorDB instance for integration work. The easiest way is via Docker:

```bash
docker compose up -d falkordb
```

This exposes FalkorDB on the default Redis port (6379) and the browser UI on port 3000. The integration tests refuse that port unless asked; see [Running Tests](#2-running-tests).

---

## 2. Running Tests

Run the full test suite with:

```bash
python -m pytest graphrag_sdk/tests/ -q
```

There are over 3,000 tests covering the ingestion pipeline, the GraphRAG facade, extraction strategies, resolution strategies, retrieval strategies, storage layers, and utilities. All tests use mock providers, so no live LLM or database connection is needed to run them.

The real-FalkorDB integration tests create and drop `test_*` graphs, so run them against a disposable server. Start one on a free port and point the tests at it with `FALKOR_PORT` (and `FALKOR_HOST`, `FALKOR_USERNAME` and `FALKOR_PASSWORD` if needed):

```bash
docker run -d --rm --name falkordb-test -p 6380:6379 falkordb/falkordb:v4.22.2
RUN_INTEGRATION=1 FALKOR_PORT=6380 python -m pytest graphrag_sdk/tests/ -q
docker stop falkordb-test
```

With `RUN_INTEGRATION` set, the tests stop before connecting if the port is 6379, the default when `FALKOR_PORT` is unset: that is where a local FalkorDB with real data usually listens, including the one `docker compose` starts. If the server on 6379 is disposable, opt in with `FALKOR_TEST_ALLOW_6379=1`.

These tests use scripted local providers, not live LLM APIs.

---

## 3. Code Style

- **Python 3.10+** is the minimum supported version.
- **Pydantic v2** is used throughout. The core `DataModel` uses `extra="allow"` so that dynamic attributes (such as mention metadata) can be attached at runtime.
- **Async-first design**: all public methods are implemented as `async` coroutines, with thin synchronous wrappers provided for convenience. When contributing new functionality, implement the async version first and add a sync wrapper if needed.
- **Type hints everywhere**: every function signature, return type, and class attribute should be fully annotated. Avoid `Any` unless strictly necessary.

---

## 4. Project Structure

```
graphrag_sdk/
  src/graphrag_sdk/          -- SDK source code
    api/                     -- GraphRAG facade (main.py)
    core/                    -- connection, models, providers, context, exceptions
    ingestion/               -- pipeline, loaders, chunking, extraction strategies, resolution strategies
    retrieval/               -- retrieval and reranking strategies
    storage/                 -- graph, vector, ontology and system stores; deduplication and dedup judges
    discovery/               -- ontology discovery
    tools/                   -- agent toolkit (retrieve, ingest, finalize tools)
    mcp/                     -- MCP server over the toolkit
    telemetry/               -- telemetry
    utils/                   -- utilities (Cypher helpers, graph visualization, etc.)
  tests/                     -- all tests (mock-based, no external services required)
docs/                        -- documentation
```

Key entry points:

- `graphrag_sdk/src/graphrag_sdk/api/main.py` -- the `GraphRAG` class that serves as the primary facade for ingestion and querying.
- `graphrag_sdk/src/graphrag_sdk/ingestion/pipeline.py` -- the 9-step ingestion pipeline (Load, Chunk, Lexical Graph, Extract, Prune, Resolve, Write, Mentions, Index Chunks).
- `graphrag_sdk/src/graphrag_sdk/retrieval/` -- retrieval strategies including multi-path retrieval.
- `graphrag_sdk/src/graphrag_sdk/storage/` -- graph store (FalkorDB) and vector store abstractions.

---

## 5. Commit Rules

- **All code changes must achieve greater than 85% benchmark accuracy before they can be committed.** The benchmark is a 100-question evaluation over a 20-document novel corpus. Run it and verify your score before proposing a commit.
- **Always ask before committing.** Do not create commits autonomously. Confirm with the project maintainer that the changes are ready and that benchmark results meet the threshold.
- Write clear, descriptive commit messages that explain *why* the change was made, not just *what* changed.
- **Don't edit `CHANGELOG.md` in a pull request.** For a user-facing change, add a changelog fragment named `changelog.d/<PR number>.<type>.md`, where the type is `added`, `changed`, `deprecated`, `removed`, `fixed` or `security`. The file holds the entry exactly as it should appear in the changelog, without the leading `- `. See [changelog.d/README.md](changelog.d/README.md).
- **Releases** build the changelog with towncrier: from `graphrag_sdk/`, run `towncrier build --version X.Y.Z`. It adds the `## [X.Y.Z]` section below `## [Unreleased]` and deletes the used fragments.

---

## 6. Adding Strategies

The SDK is designed to be extended via an Abstract Base Class (ABC) pattern. The main extension points are loaders and chunking, extraction, resolution, retrieval, reranking and dedup-judge strategies.

### General Pattern

1. Identify the relevant ABC for the kind of strategy you want to add (extraction, resolution, or retrieval).
2. Create a new class that subclasses the ABC.
3. Implement all required abstract methods.
4. Pass your custom strategy to `ingest()` (for extraction/resolution) or to the `GraphRAG` constructor (for retrieval).

### Example: Custom Extraction Strategy

```python
from graphrag_sdk import ExtractionStrategy, GraphData, Ontology, TextChunks, Context


class MyCustomExtraction(ExtractionStrategy):
    """A custom extraction strategy that implements domain-specific entity/relation extraction."""

    async def extract(self, chunks: TextChunks, ontology: Ontology, ctx: Context) -> GraphData:
        # Your extraction logic here.
        # Process the input chunks and return a GraphData containing
        # GraphNode and GraphRelationship objects.
        ...
```

Then use it during ingestion:

```python
from graphrag_sdk import GraphRAG, ConnectionConfig, LiteLLM, LiteLLMEmbedder

rag = GraphRAG(
    connection=ConnectionConfig(host="localhost", graph_name="my_graph"),
    llm=LiteLLM(model="azure/gpt-4.1"),
    embedder=LiteLLMEmbedder(model="azure/text-embedding-3-large", dimensions=256),
)
await rag.ingest("document.txt", extractor=MyCustomExtraction())
```

The same pattern applies to resolution strategies (subclass `ResolutionStrategy`) and retrieval strategies (subclass `RetrievalStrategy` and pass it to the `GraphRAG` constructor or query method).

---

## 7. Community

- [GitHub Discussions](https://github.com/FalkorDB/GraphRAG-SDK/discussions) -- Questions, ideas, and general conversation
- [Issues](https://github.com/FalkorDB/GraphRAG-SDK/issues) -- Bug reports and feature requests
<!-- - [Discord](https://discord.gg/INVITE_CODE) -- Real-time chat with the team -->

Please read our [Code of Conduct](https://github.com/FalkorDB/.github/blob/main/CODE_OF_CONDUCT.md) before participating.

If you have questions or run into issues, open an issue in the repository or reach out to the maintainers.
