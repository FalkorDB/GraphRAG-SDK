"""Real-FalkorDB integration tests for graphrag_sdk.tools and the MCP server.

Every tool runs against a live graph built by scripted extraction (no LLM
key needed). Gated on RUN_INTEGRATION=1; run against both FalkorDB engines.
"""

from __future__ import annotations

import json
import os
from uuid import uuid4

import pytest

from graphrag_sdk.core.exceptions import DatabaseError, ReadOnlyViolation
from graphrag_sdk.tools import GraphRAGToolkit, ToolError

# Both markers are load-bearing: `-m integration` selects the file in the CI
# integration job; the skipif keeps it out of the plain unit run.
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_INTEGRATION") != "1",
        reason="Set RUN_INTEGRATION=1 to run real-FalkorDB tests",
    ),
]


def _step2(entities, relationships=()):
    """One scripted GraphExtraction step-2 response (entities + relationships)."""
    return json.dumps(
        {
            "entities": [{"name": n, "type": t, "description": d} for n, t, d in entities],
            "relationships": [
                {
                    "source": s,
                    "target": o,
                    "type": r,
                    "description": d,
                    "keywords": "",
                    "weight": 0.9,
                }
                for s, r, o, d in relationships
            ],
        }
    )


DOCS = [
    ("doc-alice", "Alice is a software engineer at Acme Corp."),
    ("doc-bob", "Bob leads the data team at Acme Corp."),
    ("doc-hq", "Acme Corp is headquartered in Berlin."),
]


def _scripted_llm():
    from .conftest import MockLLM

    return MockLLM(
        responses=[
            _step2(
                [
                    ("Alice", "Person", "Engineer at Acme"),
                    ("Acme Corp", "Organization", "A tech company"),
                ],
                [("Alice", "WORKS_AT", "Acme Corp", "Alice is employed at Acme")],
            ),
            _step2(
                [
                    ("Bob", "Person", "Data lead at Acme"),
                    ("Acme Corp", "Organization", "A tech company"),
                ],
                [("Bob", "WORKS_AT", "Acme Corp", "Bob works at Acme")],
            ),
            _step2(
                [
                    ("Acme Corp", "Organization", "A tech company"),
                    ("Berlin", "Location", "Capital of Germany"),
                ],
                [("Acme Corp", "HEADQUARTERED_IN", "Berlin", "Acme HQ is in Berlin")],
            ),
            _step2(
                [("Carol", "Person", "CFO of Acme"), ("Acme Corp", "Organization", "A company")],
                [("Carol", "WORKS_AT", "Acme Corp", "Carol is the CFO of Acme")],
            ),
            "Alice, Acme Corp",  # keyword extraction during retrieve (clamped)
        ]
    )


@pytest.fixture
async def toolkit(real_falkordb_rag_factory):
    """A toolkit over a live graph: Alice and Bob work at Acme Corp, which is
    headquartered in Berlin; Carol is added through the ingest tool."""
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    resolver = ExactMatchResolution()
    rag = real_falkordb_rag_factory(llm=_scripted_llm(), resolver=resolver)
    for doc_id, text in DOCS:
        await rag.ingest(text=text, document_id=doc_id, resolver=resolver)
    tk = GraphRAGToolkit(rag)
    ingested = await tk.call(
        "ingest", {"text": "Carol is the CFO of Acme Corp.", "document_id": "doc-carol"}
    )
    assert ingested.document_id == "doc-carol" and not ingested.finalized
    report = await tk.call("finalize", {})
    assert report.finalized
    return tk


async def test_status_and_ontology(toolkit: GraphRAGToolkit):
    status = await toolkit.call("status", {})
    assert status.entities >= 5 and status.relations >= 4
    assert status.documents == 4 and status.chunks >= 4
    labels = {t.label: t.count for t in status.entity_types}
    assert labels.get("Person") == 3 and labels.get("Organization") == 1
    relations = {t.label: t.count for t in status.relation_types}
    assert relations.get("WORKS_AT") == 3 and relations.get("HEADQUARTERED_IN") == 1
    assert status.hint is None

    onto = await toolkit.call("get_ontology", {})
    assert {"Person", "Organization", "Location"} <= {t.label for t in onto.entity_types}
    assert "WORKS_AT" in {t.label for t in onto.relation_types}


async def test_the_database_refuses_writes_too(toolkit: GraphRAGToolkit):
    """The store's read_only queries run as GRAPH.RO_QUERY, so the database refuses writes."""
    before = (await toolkit.call("status", {})).entities
    with pytest.raises(DatabaseError):
        await toolkit._store.query_raw("CREATE (n:Hack) RETURN n", read_only=True)
    assert (await toolkit.call("status", {})).entities == before


async def test_retrieve(toolkit: GraphRAGToolkit):
    result = await toolkit.call("retrieve", {"question": "Who works at Acme Corp?", "top_k": 8})
    assert result.entities or result.chunks
    numbers = [x.n for x in [*result.entities, *result.relations, *result.facts, *result.chunks]]
    assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)
    assert all(c.document_id for c in result.chunks)
    assert "embedding" not in json.dumps(result.model_dump())


async def test_retrieve_on_chosen_paths(toolkit: GraphRAGToolkit):
    passages = await toolkit.call(
        "retrieve", {"question": "Who works at Acme Corp?", "paths": ["passages"]}
    )
    assert passages.chunks and not passages.relations
    names = await toolkit.call(
        "retrieve", {"question": "Who works at Acme Corp?", "paths": ["exact_names", "links"]}
    )
    assert names.entities and names.relations and not names.chunks
    assert any(r.type == "WORKS_AT" for r in names.relations)


async def test_links_walk_from_the_entities_facts_find(toolkit: GraphRAGToolkit):
    # facts names its entities by their stored (typed) ids, so links can walk
    # from them without a name search.
    found = await toolkit.call(
        "retrieve", {"question": "Who works at Acme Corp?", "paths": ["facts", "links"]}
    )
    assert found.entities and found.relations and not found.chunks
    assert any(r.type == "WORKS_AT" for r in found.relations)


async def test_multipath_expands_from_relates_seeds(toolkit: GraphRAGToolkit):
    from graphrag_sdk.retrieval.strategies.multi_path import MultiPathRetrieval

    class Plan:
        async def plan(self, query, ctx):
            return {"relates", "expansion"}

    rag = toolkit.rag
    strategy = MultiPathRetrieval(
        graph_store=rag._graph_store,
        vector_store=rag._vector_store,
        embedder=rag.embedder,
        llm=rag.llm,
        router=Plan(),
    )
    result = await strategy.search("Who works at Acme Corp?")
    prov = result.metadata["provenance"]
    stored = await rag._graph_store.query_raw("MATCH (e:__Entity__) RETURN collect(e.id)")
    ids = set(stored.result_set[0][0])
    assert prov["entities"] and all(e["id"] in ids for e in prov["entities"])
    assert any("WORKS_AT" in r for r in prov["relationships"])


async def test_links_show_endpoints_without_a_name(real_falkordb_rag_factory):
    """Table rows mapped without a name column store no ``name``: links
    shows them by id instead of dropping the edge."""
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution
    from graphrag_sdk.tools import graph_ops as ops

    from .conftest import MockLLM

    rag = real_falkordb_rag_factory(llm=MockLLM(), resolver=ExactMatchResolution())
    store = rag._graph_store
    await store.query_raw(
        "CREATE (:__Entity__:Person {id: 'E-1'})-[:RELATES {rel_type: 'WORKS_AT'}]->"
        "(:__Entity__:Organization {id: 'ORG-42', name: 'Acme Corp'})"
    )
    triples = await ops.expand_triples(store, ["ORG-42"], hops=1)
    assert triples == [{"source": "E-1", "type": "WORKS_AT", "target": "Acme Corp", "fact": ""}]


async def test_citations_across_calls(toolkit: GraphRAGToolkit):
    session = toolkit.new_session()
    found = await session.call(
        "retrieve", {"question": "Who works at Acme Corp?", "paths": ["exact_names", "links"]}
    )
    passages = await session.call(
        "retrieve", {"question": "Where is Acme Corp headquartered?", "paths": ["passages"]}
    )
    works = [r for r in found.relations if r.source == "Alice" and r.type == "WORKS_AT"]
    hq = [c for c in passages.chunks if "Berlin" in c.text]
    edge, chunk = works[0].n, hq[0].n
    checked = await session.call(
        "check_citations",
        {"answer": f"Alice works at Acme Corp [{edge}]. Acme is in Berlin [{chunk}][999]."},
    )
    assert checked.grounded and checked.cited == [edge, chunk] and checked.invalid == [999]
    assert {s.tool for s in checked.sources} == {"retrieve"}
    assert "[999]" not in checked.answer

    fresh = await toolkit.new_session().call("check_citations", {"answer": f"x [{edge}]"})
    assert not fresh.grounded


async def test_read_only_toolkit(toolkit: GraphRAGToolkit):
    ro = GraphRAGToolkit(toolkit.rag, read_only=True)
    assert "ingest" not in [s.name for s in ro.tool_specs()]
    with pytest.raises(ReadOnlyViolation):
        await ro.call("ingest", {"text": "x"})
    found = await ro.call("retrieve", {"question": "Where does Bob work?"})
    assert any(e.name == "Bob" for e in found.entities) or any(
        "Bob" in c.text for c in found.chunks
    )


async def test_mcp_round_trip(toolkit: GraphRAGToolkit):
    pytest.importorskip("mcp")
    from graphrag_sdk.mcp import GraphRAGMCPServer

    from .test_mcp_server import connect

    server = GraphRAGMCPServer(toolkit.rag, read_only=True)
    async with connect(server) as (client, _):
        listed = await client.call_tool("status", {})
        assert json.loads(listed.content[0].text)["entities"] > 0
        args = {"question": "Who works at Acme Corp?", "paths": ["exact_names", "links"]}
        found = json.loads((await client.call_tool("retrieve", args)).content[0].text)
        works = [
            r for r in found["relations"] if r["type"] == "WORKS_AT" and r["target"] == "Acme Corp"
        ]
        source, n = works[0]["source"], works[0]["n"]
        checked = json.loads(
            (
                await client.call_tool(
                    "check_citations", {"answer": f"{source} works at Acme Corp [{n}]."}
                )
            )
            .content[0]
            .text
        )
        assert checked["grounded"] is True
        denied = await client.call_tool("ingest", {"text": "x"})
        assert "Unknown tool" in denied.content[0].text or "read-only" in denied.content[0].text


async def test_for_tenant_isolated_graphs(embedder):
    from graphrag_sdk.core.connection import ConnectionConfig

    from .conftest import MockLLM

    base = ConnectionConfig(
        host=os.getenv("FALKOR_HOST", "localhost"),
        port=int(os.getenv("FALKOR_PORT", "6379")),
        username=os.getenv("FALKOR_USERNAME") or None,
        password=os.getenv("FALKOR_PASSWORD") or None,
        graph_name=f"test_{uuid4().hex[:8]}",
    )
    llm_a = MockLLM(
        responses=[_step2([("Alice", "Person", "Engineer")]), "Alice"],
    )
    tk_a = GraphRAGToolkit.for_tenant(
        base, "tenant-a", llm=llm_a, embedder=embedder, embedding_dimension=embedder.dimension
    )
    tk_b = GraphRAGToolkit.for_tenant(
        base,
        "tenant-b",
        llm=MockLLM(responses=["Alice"]),
        embedder=embedder,
        embedding_dimension=embedder.dimension,
    )
    try:
        assert tk_a.rag._conn.config.graph_name == f"{base.graph_name}__tenant-a"
        assert tk_b.rag._conn.config.graph_name == f"{base.graph_name}__tenant-b"
        await tk_a.ingest("Alice is an engineer.", document_id="doc-a")
        await tk_a.finalize()
        assert any(e.name == "Alice" for e in (await tk_a.retrieve("Who is Alice?")).entities)
        # Tenant b's graph was never written, so it cannot see a's entities.
        with pytest.raises(ToolError, match="__tenant-b' does not exist"):
            await tk_b.retrieve("Who is Alice?")
    finally:
        for tk in (tk_a, tk_b):
            try:
                await tk.rag._graph_store.delete_all()
            finally:
                await tk.aclose()


async def test_get_ontology_on_a_fresh_graph_writes_nothing(real_falkordb_rag_factory):
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    from .conftest import MockLLM

    rag = real_falkordb_rag_factory(llm=MockLLM(responses=[]), resolver=ExactMatchResolution())
    tk = GraphRAGToolkit(rag, read_only=True)
    # Both read tools refuse on the missing graph without writing anything.
    with pytest.raises(ToolError, match="does not exist"):
        await tk.call("get_ontology", {})
    with pytest.raises(ToolError, match="does not exist"):
        await tk.call("retrieve", {"question": "Who founded Acme?"})
    stored = await rag._ontology_store.load()
    assert stored.entities == [] and stored.relations == []


# ── Agent ingestion over a folder ─────────────────────────────────────

FOLDER = {
    "notes/aspirin.md": "# Aspirin\n\nAspirin treats headache. Aspirin inhibits the COX1 gene.",
    "reports/ibuprofen.txt": "Ibuprofen treats fever.",
}
EXTRACTIONS = {
    "Aspirin treats": _step2(
        [
            ("Aspirin", "Drug", "A painkiller"),
            ("Headache", "Disease", "Pain in the head"),
            ("COX1", "Gene", "Cyclooxygenase 1"),
        ],
        [
            ("Aspirin", "TREATS", "Headache", "Aspirin treats headache"),
            ("Aspirin", "INHIBITS", "COX1", "Aspirin inhibits COX1"),
        ],
    ),
    "Ibuprofen treats": _step2(
        [("Ibuprofen", "Drug", "A painkiller"), ("Fever", "Disease", "High temperature")],
        [("Ibuprofen", "TREATS", "Fever", "Ibuprofen treats fever")],
    ),
}


def _routing_llm():
    """Answers by document text, so files ingested concurrently get their own
    extraction for both steps (the NER step reads ``entities`` too)."""
    from graphrag_sdk.core.models import LLMResponse

    from .conftest import MockLLM

    class RoutingLLM(MockLLM):
        def invoke(self, prompt: str, **kwargs):
            for marker, response in EXTRACTIONS.items():
                if marker in prompt:
                    return LLMResponse(content=response)
            return LLMResponse(content="[]")

        async def ainvoke_messages(self, messages, *, max_retries=3, **kwargs):
            text = "\n".join(str(getattr(m, "content", m)) for m in messages)
            return self.invoke(text)

    return RoutingLLM()


# The default limits allow only GLiNER, which needs a model download; the
# scripted LLM extractor keeps this test offline.
OFFLINE_LIMITS = {
    "chunkers": ("sentence", "fixed", "structural"),
    "extractors": ("llm",),
    "resolvers": ("exact",),
    "max_llm_pairs": 0,
}


async def test_retry_repairs_an_incomplete_file(real_falkordb_rag_factory, tmp_path):
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    from .conftest import MockEmbedder

    class RecoveringEmbedder(MockEmbedder):
        available = False

        def embed_query(self, text: str, **kwargs):
            if not self.available:
                raise RuntimeError("Embedding provider unavailable")
            return super().embed_query(text, **kwargs)

    embedder = RecoveringEmbedder()
    path = "ibuprofen.txt"
    (tmp_path / path).write_text(FOLDER["reports/ibuprofen.txt"])
    rag = real_falkordb_rag_factory(
        llm=_routing_llm(), resolver=ExactMatchResolution(), embedder=embedder
    )
    tk = GraphRAGToolkit(rag, files_root=tmp_path, plan_limits=OFFLINE_LIMITS)

    first = (await tk.ingest(files=[path])).documents[0]
    assert first.status == "incomplete"
    assert first.incomplete is not None and first.incomplete.not_embedded == 1
    before = await rag._graph_store.get_document_record(f"file:{path}")
    assert before is not None and before.content_hash is None

    embedder.available = True
    retry = (await tk.ingest(files=[path])).documents[0]
    assert retry.status == "updated" and retry.incomplete is None
    after = await rag._graph_store.get_document_record(f"file:{path}")
    assert after is not None and after.content_hash
    assert (await tk.ingest(files=[path])).documents[0].status == "unchanged"


async def test_agent_ingests_a_folder(real_falkordb_rag_factory, tmp_path):
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    for rel, text in FOLDER.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    rag = real_falkordb_rag_factory(llm=_routing_llm(), resolver=ExactMatchResolution())
    tk = GraphRAGToolkit(rag, files_root=tmp_path, plan_limits=OFFLINE_LIMITS)

    # 1. Look at the folder.
    sampled = await tk.call("preview_files", {})
    assert sampled.total == 2 and sampled.types == {"md": 1, "txt": 1}
    assert "Aspirin treats headache" in sampled.files[0].sample

    # 2. Declare the ontology before anything is stored: no default types.
    await tk.call(
        "set_ontology",
        {
            "entities": [{"label": "Drug"}, {"label": "Disease"}],
            "relations": [{"label": "TREATS", "patterns": [["Drug", "Disease"]]}],
        },
    )
    stored = await rag._ontology_store.load()
    assert {e.label for e in stored.entities} == {"Drug", "Disease"}

    # 3. Ingest the folder with one plan rule per file type.
    plan = [
        {"match": "*.md", "chunker": "structural", "extractor": "llm"},
        {"match": "*", "chunker": "fixed", "extractor": "llm"},
    ]
    first = await tk.call("ingest", {"files": ["**/*"], "plan": plan})
    docs = {d.path: d for d in first.documents}
    assert [d.status for d in first.documents] == ["ingested", "ingested"]
    assert docs["notes/aspirin.md"].plan["chunker"] == "structural"
    assert docs["notes/aspirin.md"].document_id == "file:notes/aspirin.md"
    assert docs["reports/ibuprofen.txt"].plan["chunker"] == "fixed"
    # Extraction is told the declared types, so COX1 is kept as Unknown and
    # its relation type is dropped: both point at what the ontology misses.
    assert first.pruned is not None and first.pruned.unknown == 1
    assert first.pruned.relations == {"INHIBITS": 1}
    assert "stored as Unknown" in first.hint
    unknown = await rag._graph_store.query_raw("MATCH (n:Unknown) RETURN n.name", read_only=True)
    assert [r[0] for r in unknown.result_set] == ["COX1"]
    assert "ingest(files=['notes/aspirin.md'], reextract=true)" in first.hint
    assert not first.finalized

    # 4. Same files again: unchanged, nothing re-extracted.
    again = await tk.call("ingest", {"files": ["**/*"], "plan": plan})
    assert {d.status for d in again.documents} == {"unchanged"}
    assert "reextract=true" in again.hint

    # 5. Extend the ontology, then re-extract only the affected file.
    await tk.call(
        "set_ontology",
        {
            "entities": [{"label": "Gene", "description": "A gene"}],
            "relations": [{"label": "INHIBITS", "patterns": [["Drug", "Gene"]]}],
        },
    )
    # Without a plan, the file keeps the plan of its last ingest.
    redo = await tk.call("ingest", {"files": ["notes/aspirin.md"], "reextract": True})
    assert [d.status for d in redo.documents] == ["reextracted"]
    assert redo.documents[0].plan["chunker"] == "structural"
    assert redo.documents[0].plan["extractor"] == "llm"
    assert redo.pruned is None

    # 6. Finalize once, then the graph holds every declared type.
    assert (await tk.call("finalize", {})).finalized
    status = await tk.call("status", {})
    labels = {t.label: t.count for t in status.entity_types}
    assert labels == {"Drug": 2, "Disease": 2, "Gene": 1}
    relations = {t.label: t.count for t in status.relation_types}
    assert relations == {"TREATS": 2, "INHIBITS": 1}
    assert status.documents == 2
    found = await rag._graph_store.query_raw("MATCH (g:Gene) RETURN g.name", read_only=True)
    assert [r[0] for r in found.result_set] == ["COX1"]


async def test_agent_ingestion_respects_the_root(real_falkordb_rag_factory, tmp_path):
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "secret.md").write_text("Aspirin treats headache.")
    rag = real_falkordb_rag_factory(llm=_routing_llm(), resolver=ExactMatchResolution())
    tk = GraphRAGToolkit(rag, files_root=root, plan_limits=OFFLINE_LIMITS)
    with pytest.raises(ToolError, match="outside the files root"):
        await tk.call("ingest", {"files": ["../secret.md"]})
    with pytest.raises(ToolError, match="outside the files root"):
        await tk.call("preview_files", {"pattern": "../*"})
    assert (await tk.call("status", {})).documents == 0
    with pytest.raises(ReadOnlyViolation):
        await GraphRAGToolkit(rag, files_root=root, read_only=True).call(
            "ingest", {"files": ["*.md"]}
        )


async def test_file_documents_have_file_ids_text_cannot_take(real_falkordb_rag_factory, tmp_path):
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "aspirin.md").write_text(FOLDER["notes/aspirin.md"])
    rag = real_falkordb_rag_factory(llm=_routing_llm(), resolver=ExactMatchResolution())
    tk = GraphRAGToolkit(rag, files_root=tmp_path, plan_limits=OFFLINE_LIMITS)
    plan = [{"match": "*"}]
    first = await tk.call("ingest", {"files": ["notes/aspirin.md"], "plan": plan})
    assert first.documents[0].document_id == "file:notes/aspirin.md"
    record = await rag._graph_store.get_document_record("file:notes/aspirin.md")
    assert record is not None and record.path == "notes/aspirin.md"  # no host path stored
    chunks = sorted(await rag._graph_store.get_document_chunk_ids("file:notes/aspirin.md"))
    assert chunks

    # The same file again is unchanged.
    again = await tk.call("ingest", {"files": ["notes/aspirin.md"], "plan": plan})
    assert [(d.status, d.document_id) for d in again.documents] == [
        ("unchanged", "file:notes/aspirin.md")
    ]

    # Text cannot take a file's id, with or without a files root.
    text_only = GraphRAGToolkit(rag, plan_limits=OFFLINE_LIMITS)
    for toolkit_ in (tk, text_only):
        for reextract in (True, False):
            with pytest.raises(ToolError, match="starts with 'file:'") as err:
                await toolkit_.call(
                    "ingest",
                    {
                        "text": "Other text.",
                        "document_id": "file:notes/aspirin.md",
                        "reextract": reextract,
                    },
                )
            assert "ingest(files=[...], reextract=true)" in (err.value.hint or "")

    # Text under the file's path is a document of its own; the file's is untouched.
    memo = await tk.call(
        "ingest", {"text": "Ibuprofen treats fever.", "document_id": "notes/aspirin.md"}
    )
    assert memo.status == "ingested" and memo.document_id == "notes/aspirin.md"
    after = await rag._graph_store.get_document_record("file:notes/aspirin.md")
    assert after is not None and after.content_hash == record.content_hash
    assert sorted(await rag._graph_store.get_document_chunk_ids("file:notes/aspirin.md")) == chunks
    assert (await tk.call("status", {})).documents == 2

    # A changed file re-extracted is replaced under the same id.
    (tmp_path / "notes" / "aspirin.md").write_text("# Aspirin\n\nAspirin treats headache.")
    redo = await tk.call("ingest", {"files": ["notes/aspirin.md"], "reextract": True})
    assert [(d.status, d.document_id) for d in redo.documents] == [
        ("reextracted", "file:notes/aspirin.md")
    ]
    replaced = await rag._graph_store.get_document_record("file:notes/aspirin.md")
    assert replaced is not None and replaced.content_hash != record.content_hash
    assert replaced.path == "notes/aspirin.md"
    assert (await tk.call("status", {})).documents == 2


async def test_text_cannot_replace_a_file_the_operator_ingested(
    real_falkordb_rag_factory, tmp_path, monkeypatch
):
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "aspirin.md").write_text(FOLDER["notes/aspirin.md"])
    monkeypatch.chdir(tmp_path)
    resolver = ExactMatchResolution()
    rag = real_falkordb_rag_factory(llm=_routing_llm(), resolver=resolver)
    # Ingested from the corpus folder by its relative path: path == id.
    await rag.ingest("notes/aspirin.md", resolver=resolver)
    record = await rag._graph_store.get_document_record("notes/aspirin.md")
    assert record is not None and record.path == "notes/aspirin.md"
    assert record.loader == "markdown"
    chunks = sorted(await rag._graph_store.get_document_chunk_ids("notes/aspirin.md"))
    assert chunks

    with_root = GraphRAGToolkit(rag, files_root=tmp_path, plan_limits=OFFLINE_LIMITS)
    for toolkit_ in (GraphRAGToolkit(rag), with_root):
        for reextract in (True, False):
            with pytest.raises(ToolError, match="was read from a file"):
                await toolkit_.call(
                    "ingest",
                    {
                        "text": "Ibuprofen treats fever.",
                        "document_id": "notes/aspirin.md",
                        "reextract": reextract,
                    },
                )
    after = await rag._graph_store.get_document_record("notes/aspirin.md")
    assert after is not None and after.content_hash == record.content_hash
    assert sorted(await rag._graph_store.get_document_chunk_ids("notes/aspirin.md")) == chunks


async def test_read_tools_on_a_fresh_graph_create_no_keys(real_falkordb_rag_factory):
    from graphrag_sdk.ingestion.resolution_strategies.exact_match import ExactMatchResolution

    from .conftest import MockLLM

    rag = real_falkordb_rag_factory(llm=MockLLM(responses=[]), resolver=ExactMatchResolution())
    tk = GraphRAGToolkit(rag, read_only=True)
    data_graph = rag._conn.config.graph_name
    with pytest.raises(ToolError, match=f"Graph '{data_graph}' does not exist"):
        await tk.call("get_ontology", {})
    with pytest.raises(ToolError, match=f"Graph '{data_graph}' does not exist"):
        await tk.call("retrieve", {"question": "Who founded Acme?"})
    status = await tk.call("status", {})
    assert "does not exist" in (status.hint or "")
    store = rag._ontology_store
    store._ensure_graph()
    graphs = await store._conn._driver.list_graphs()
    assert store.graph_name not in graphs and data_graph not in graphs
    # Retrieval ran without registering the default types.
    assert rag._ontology_initialized is False
