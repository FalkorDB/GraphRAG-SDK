# GraphRAG SDK

**The most accurate Graph RAG framework. Built on [FalkorDB](https://www.falkordb.com/).**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/LICENSE)
[![Version: 1.10.0](https://img.shields.io/badge/version-1.10.0-blue.svg)](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/graphrag_sdk/pyproject.toml)
[![Tests: 3000+](https://img.shields.io/badge/tests-3000%2B-brightgreen.svg)](https://github.com/FalkorDB/GraphRAG-SDK/tree/main/graphrag_sdk/tests/)

GraphRAG SDK builds knowledge graphs from documents and answers questions over them using retrieval-augmented generation. Every algorithmic concern (chunking, extraction, resolution, retrieval, reranking) is a swappable strategy behind an abstract interface. The default pipeline scores **~85% accuracy** on a 100-question benchmark using GPT-4.1.

It is designed to **reduce LLM hallucinations**: answers are grounded in context retrieved from the knowledge graph and remain traceable to their source chunks via `MENTIONED_IN` provenance edges, and your application can abstain when the graph holds no supporting evidence. See the [Reducing LLM Hallucinations guide](https://docs.falkordb.com/graphrag/reducing-llm-hallucinations).

## Quick Start

```python
import asyncio
from graphrag_sdk import GraphRAG, ConnectionConfig, LiteLLM, LiteLLMEmbedder

async def main():
    async with GraphRAG(
        connection=ConnectionConfig(host="localhost", graph_name="my_graph"),
        llm=LiteLLM(model="openai/gpt-4o"),
        embedder=LiteLLMEmbedder(model="openai/text-embedding-3-small", dimensions=256),
    ) as rag:
        result = await rag.ingest("my_document.txt")
        print(f"Created {result.nodes_created} nodes, {result.relationships_created} edges")
        await rag.finalize()  # dedup, embeddings and indexes, before querying

        answer = await rag.completion("What is the main theme?")
        print(answer.answer)

asyncio.run(main())
```

## Installation

### Prerequisites

- **Python** >= 3.10
- **C++11 or newer compiler** to build `hnswlib` when pip cannot find a wheel. Install it in the Python build environment (for example, `g++` on Debian).
- **FalkorDB server 4.20 or later**: `docker run -p 6379:6379 falkordb/falkordb:v4.22.2` (an older server is refused with `FalkorDBVersionError`)
- An **LLM API key** (OpenAI, Azure OpenAI, OpenRouter, etc.)

### Choose your extras

```bash
pip install "graphrag-sdk[litellm]"       # OpenAI, Azure, Anthropic, 100+ models
pip install "graphrag-sdk[openrouter]"    # OpenRouter models
pip install "graphrag-sdk[pdf]"           # PDF ingestion
pip install "graphrag-sdk[all]"           # Common providers, PDF and the MCP server
```

## Usage

### Ingest & Query

```python
import asyncio
from graphrag_sdk import GraphRAG, ConnectionConfig, LiteLLM, LiteLLMEmbedder

async def main():
    async with GraphRAG(
        connection=ConnectionConfig(host="localhost", graph_name="my_graph"),
        llm=LiteLLM(model="openai/gpt-4o"),
        embedder=LiteLLMEmbedder(model="openai/text-embedding-3-small", dimensions=256),
    ) as rag:
        await rag.ingest("report.pdf")                              # PDF
        await rag.ingest(text="Alice works at Acme.", document_id="source_id")  # Raw text
        await rag.finalize()                                         # Dedup + index

        # Retrieve context only
        context = await rag.retrieve("Where does Alice work?")

        # Full RAG: retrieve + generate answer
        result = await rag.completion("Where does Alice work?")
        print(result.answer)

asyncio.run(main())
```

### Multi-Turn Conversations

`completion()` supports multi-turn conversations. With the built-in providers (`LiteLLM`, `OpenRouterLLM`), messages are passed natively to the LLM's chat API. Custom providers that only implement `invoke()` get automatic fallback via message concatenation.

```python
from graphrag_sdk import ChatMessage

answer = await rag.completion(
    "What happened next?",
    history=[
        ChatMessage(role="user", content="Who is Alice?"),
        ChatMessage(role="assistant", content="Alice is an engineer at Acme Corp."),
    ],
)
```

Supported roles: `"system"`, `"user"`, `"assistant"`. Invalid roles raise `ValueError`.

### Ontology Definition

```python
from graphrag_sdk import ConnectionConfig, GraphRAG, LiteLLM, LiteLLMEmbedder, Ontology, Entity, Relation

ontology = Ontology(
    entities=[
        Entity(label="Person", description="A human being"),
        Entity(label="Organization", description="A company or institution"),
    ],
    relations=[
        Relation(
            label="WORKS_AT",
            description="Is employed by",
            patterns=[("Person", "Organization")],
        ),
    ],
)

conn = ConnectionConfig(host="localhost", graph_name="my_graph")
llm = LiteLLM(model="openai/gpt-4o")
embedder = LiteLLMEmbedder(model="openai/text-embedding-3-small", dimensions=256)
rag = GraphRAG(connection=conn, llm=llm, embedder=embedder, ontology=ontology)
```

### Strategy Customization

Override any pipeline step by passing a strategy:

```python
from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking
from graphrag_sdk import GraphExtraction, LLMExtractor

# Custom chunking
await rag.ingest("doc.txt", chunker=FixedSizeChunking(chunk_size=1500, chunk_overlap=200))

# LLM-based entity extraction instead of GLiNER
await rag.ingest("doc.txt", extractor=GraphExtraction(llm=llm, entity_extractor=LLMExtractor(llm)))
```

## Strategy Reference

Every algorithmic concern is a swappable strategy behind an abstract base class:

| Concern | ABC | Built-in Options | Default |
|---------|-----|-----------------|---------|
| **Loading** | `LoaderStrategy` | `TextLoader`, `PdfLoader`, `MarkdownLoader` | Auto-detect by extension |
| **Chunking** | `ChunkingStrategy` | `FixedSizeChunking`, `SentenceTokenCapChunking`, `ContextualChunking`, `CallableChunking` | `SentenceTokenCapChunking` (384 tokens) |
| **Extraction** | `ExtractionStrategy` | `GraphExtraction` (GLiNER + LLM) | `GraphExtraction` |
| **Resolution** | `ResolutionStrategy` | `ExactMatchResolution`, `LLMVerifiedResolution` | `ExactMatch` at ingest; incremental judged cross-document dedup in `finalize()` (`LLMVerifiedResolution` opt-in) |
| **Retrieval** | `RetrievalStrategy` | `LocalRetrieval`, `MultiPathRetrieval` | `MultiPath` (5-path) |
| **Reranking** | `RerankingStrategy` | `CosineReranker` | Cosine |
| **Dedup judging** | `DedupJudge` | `LLMJudge` | `LLMJudge` with the GraphRAG LLM, in `finalize()` |

### LLM & Embedding Providers

| Provider | LLM Class | Embedder Class | Models |
|----------|-----------|---------------|--------|
| **LiteLLM** | `LiteLLM` | `LiteLLMEmbedder` | OpenAI, Azure, Anthropic, Cohere, 100+ |
| **OpenRouter** | `OpenRouterLLM` | `OpenRouterEmbedder` | All OpenRouter models |
| **Custom** | Subclass `LLMInterface` | Subclass `Embedder` | Anything |

## Benchmark

**#1 on [GraphRAG-Bench](https://graphrag-bench.github.io) Novel** — 66.09 ACC, ahead of AutoPrunedRetriever (63.72), MS-GraphRAG (50.93) and LightRAG (45.09).

| Metric | Value |
|--------|-------|
| **Novel ACC** | 66.09 (#1) |
| **Fact retrieval** | 65.49 |
| **Complex reasoning** | 59.26 |
| **Contextual summarization** | 75.42 |
| **Creative generation** | 64.21 |
| **Questions** | 2,010 across 20 novels |
| **Medical ACC** | 76.87 (#1) |

See the [benchmark page](https://docs.falkordb.com/graphrag/benchmark) for methodology and reproduction.

## Examples

| # | Example | Description |
|---|---------|-------------|
| 1 | [`01_quickstart.py`](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/graphrag_sdk/examples/01_quickstart.py) | Minimal ingest & query |
| 2 | [`02_pdf_with_schema.py`](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/graphrag_sdk/examples/02_pdf_with_schema.py) | PDF with custom schema |
| 3 | [`03_custom_strategies.py`](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/graphrag_sdk/examples/03_custom_strategies.py) | Composing ingestion strategies explicitly |
| 4 | [`04_custom_provider.py`](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/graphrag_sdk/examples/04_custom_provider.py) | Custom LLM/Embedder |
| 5 | [`05_notebook_demo.ipynb`](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/graphrag_sdk/examples/05_notebook_demo.ipynb) | Interactive notebook walkthrough |
| ★ | [`grounded_answers_with_abstention.py`](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/graphrag_sdk/examples/grounded_answers_with_abstention.py) | Cited answers, and abstention when evidence is insufficient |

## Documentation

Full documentation: **<https://docs.falkordb.com/graphrag>**

- [Getting Started](https://docs.falkordb.com/graphrag/getting-started) -- Install to first query
- [Architecture](https://docs.falkordb.com/graphrag/architecture) -- Pipeline design and graph schema
- [Reducing LLM Hallucinations](https://docs.falkordb.com/graphrag/reducing-llm-hallucinations) -- Grounded retrieval, provenance, and abstention
- [Configuration](https://docs.falkordb.com/graphrag/configuration) -- Connection and provider reference
- [Strategies](https://docs.falkordb.com/graphrag/strategies) -- All ABCs and built-in implementations
- [Providers](https://docs.falkordb.com/graphrag/providers) -- LLM & embedder configuration
- [Reliability and Grounding](https://docs.falkordb.com/graphrag/reliability-and-grounding) -- Grounding and abstention mapped to the APIs that implement them
- [Benchmark](https://docs.falkordb.com/graphrag/benchmark) -- Methodology and reproduction
- [Accuracy Benchmark: FalkorDB vs Vector RAG](https://docs.falkordb.com/graphrag/graphrag-accuracy-benchmark) -- 71.48 vs 55.39, limitations, how to cite
- [API Reference](https://docs.falkordb.com/graphrag/api-reference) -- Full API documentation

## License

[Apache License 2.0](https://github.com/FalkorDB/GraphRAG-SDK/blob/main/LICENSE)
