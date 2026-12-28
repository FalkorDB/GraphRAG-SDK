"""An ingest the model provider refused must not be reported as a success.

Seen live on 16 Dec 2026 (1.8.0, Gemini with an invalid key): the local NER
step wrote entities, every LLM and embedding call failed with
``AuthenticationError``, the pipeline logged "left incomplete writes" and
withheld the content hash, and the MCP ``ingest`` tool still replied
``{"status": "ingested", "failed": 0}``. These tests run the real
``GraphRAG.ingest`` and pipeline (over a mocked FalkorDB connection) with a
fake provider that rejects the key, through the toolkit and the MCP server.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphrag_sdk.api import main as main_mod
from graphrag_sdk.api.main import GraphRAG
from graphrag_sdk.core.connection import ConnectionConfig, FalkorDBConnection
from graphrag_sdk.core.models import DocumentInfo, ExtractedEntity, IngestionResult, LLMResponse
from graphrag_sdk.core.providers import Embedder, LLMInterface
from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import EntityExtractor
from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import GraphExtraction
from graphrag_sdk.mcp.server import GraphRAGMCPServer
from graphrag_sdk.tools import GraphRAGToolkit

from .test_tools_ingestion import FakeRAG

# What litellm raises for a rejected key; only its name and module matter.
AuthenticationError = type(
    "AuthenticationError", (Exception,), {"__module__": "litellm.exceptions"}
)
SECRET = "AIzaSy-not-a-real-key-0123456789"
NAMES = ("Alice", "Bob", "Carol", "Zed")


def _refuse() -> AuthenticationError:
    return AuthenticationError(f"API key not valid. Please pass a valid API key: {SECRET}")


class KeyRejectingLLM(LLMInterface):
    """Refuses every call, or only the prompts that mention ``refuse_if``.

    The other calls get a step-2 answer naming the people in the prompt.
    Refusals raise at once, as a provider does for a non-transient error.
    """

    def __init__(self, refuse_if: str | None = None) -> None:
        super().__init__(model_name="gemini/gemini-3.8-flash")
        self.refuse_if = refuse_if

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        if self.refuse_if is None or self.refuse_if in prompt:
            raise _refuse()
        people = [{"name": n, "type": "Person", "description": n} for n in NAMES if n in prompt]
        return LLMResponse(content=json.dumps({"entities": people, "relationships": []}))

    async def ainvoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        return self.invoke(prompt)


class KeyRejectingEmbedder(Embedder):
    def __init__(self, refuse_if: str | None = None) -> None:
        self.refuse_if = refuse_if

    @property
    def model_name(self) -> str:
        return "gemini/gemini-embedding-001"

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        if self.refuse_if is None or self.refuse_if in text:
            raise _refuse()
        return [0.1] * 8


class LocalNER(EntityExtractor):
    """Stands in for GLiNER: local, so it works whatever the key."""

    async def extract_entities(self, text, entity_types, source_chunk_id):
        return [
            ExtractedEntity(name=n, type="Person", source_chunk_ids=[source_chunk_id])
            for n in NAMES
            if n in text
        ]


def _connection() -> MagicMock:
    conn = MagicMock(spec=FalkorDBConnection)
    result = MagicMock()
    result.result_set = []
    conn.query = AsyncMock(return_value=result)
    conn.config = ConnectionConfig()
    ontology_graph = MagicMock()
    ontology_graph.query = AsyncMock(return_value=result)
    conn._driver = MagicMock()
    conn._driver.select_graph = MagicMock(return_value=ontology_graph)
    conn._ensure_client = MagicMock()
    return conn


@pytest.fixture
def make_rag(monkeypatch):
    """A real GraphRAG over a mocked connection, with ``LocalNER`` for step 1
    whichever way the extractor is built (text ingest or a file's plan)."""

    def extractor(name, *, llm, entity_types=None, params=None):
        return GraphExtraction(llm, entity_extractor=LocalNER(), entity_types=entity_types)

    monkeypatch.setattr(main_mod, "build_extractor", extractor)

    def make(refuse_if: str | None = None) -> GraphRAG:
        rag = GraphRAG(
            connection=_connection(),
            llm=KeyRejectingLLM(refuse_if),
            embedder=KeyRejectingEmbedder(refuse_if),
            embedding_dimension=8,
        )
        rag._default_extractor = lambda: extractor("graph", llm=rag.llm)  # type: ignore[method-assign]
        return rag

    return make


def _long_text(tail: str) -> str:
    """Several chunks of Alice and Bob, then ``tail`` in the last one only."""
    body = " ".join(f"Alice told Bob about item number {i} in the warehouse." for i in range(150))
    return f"{body} {tail}"


async def _call_ingest(rag: GraphRAG, args: dict[str, Any]) -> tuple[dict[str, Any], str, bool]:
    text, is_error = await GraphRAGMCPServer(rag).call_tool("ingest", args)
    return json.loads(text), text, is_error


class TestEveryModelCallFails:
    async def test_the_reply_says_the_document_is_incomplete(self, make_rag):
        rag = make_rag()
        reply, raw, is_error = await _call_ingest(
            rag, {"text": "Alice met Bob in Paris.", "document_id": "d1"}
        )

        assert reply["status"] == "incomplete"
        assert reply["incomplete"]["relations_failed"] == 1
        assert reply["incomplete"]["not_embedded"] == 1
        assert reply["incomplete"]["reported"]
        # The entities from the local step were written; the reply keeps
        # their counts so the agent knows what is in the graph.
        assert reply["nodes_created"] == 2
        hint = reply["hint"]
        assert "Relation extraction failed for 1 of 1 chunk(s)" in hint
        assert "1 of 1 chunk(s) were not embedded" in hint
        assert "A failure on every chunk points to the setup" in hint
        assert "API key" in hint and "server log" in hint
        assert "ingest again with the same input" in hint
        # Reported, not raised: the writes happened and the reply says what
        # they were. Nothing of the provider's message reaches the client.
        assert not is_error
        assert SECRET not in raw and "API key not valid" not in raw

    async def test_the_python_api_still_returns_without_raising(self, make_rag):
        rag = make_rag()
        result = await rag.ingest(text="Alice met Bob in Paris.", document_id="d1")

        # chunks_indexed counts chunks written to the graph, as documented;
        # chunks_embedded says how many of them got an embedding.
        assert result.chunks_indexed == 1
        assert result.metadata["chunks_embedded"] == 0
        assert result.metadata["incomplete_writes"]
        assert result.metadata["extraction"]["relation_failed_chunks"]


class TestSomeChunksFail:
    async def test_only_the_refused_chunks_are_counted(self, make_rag):
        rag = make_rag(refuse_if="Zed")
        reply, raw, is_error = await _call_ingest(
            rag, {"text": _long_text("Zed met Carol."), "document_id": "d2"}
        )

        assert not is_error
        assert reply["chunks_indexed"] > 1
        assert reply["status"] == "incomplete"
        assert reply["incomplete"]["relations_failed"] == 1
        assert reply["incomplete"]["extraction_failed"] == 0
        assert reply["incomplete"]["not_embedded"] == 1
        hint = reply["hint"]
        chunks = reply["chunks_indexed"]
        assert f"Relation extraction failed for 1 of {chunks} chunk(s)" in hint
        assert f"1 of {chunks} chunk(s) were not embedded" in hint
        assert "A failure on some chunks is usually passing" in hint
        assert "points to the setup" not in hint and "API key" not in hint
        assert "ingest again with the same input" in hint
        assert SECRET not in raw

    async def test_a_complete_ingest_is_still_ingested(self, make_rag):
        rag = make_rag(refuse_if="Zed")
        reply, _, is_error = await _call_ingest(
            rag, {"text": _long_text("Carol met Alice."), "document_id": "d3"}
        )

        assert not is_error
        assert reply["status"] == "ingested"
        assert "incomplete" not in reply
        assert "stored incompletely" not in (reply.get("hint") or "")

    async def test_files_report_each_incomplete_document(self, make_rag, tmp_path):
        root = tmp_path / "docs"
        root.mkdir()
        (root / "a.txt").write_text("Alice met Bob in Paris.")
        (root / "z.txt").write_text("Zed met Carol in Rome.")
        rag = make_rag(refuse_if="Zed")
        tk = GraphRAGToolkit(rag, files_root=root)

        result = await tk.ingest(files=["a.txt", "z.txt"])

        by_path = {d.path: d for d in result.documents}
        assert by_path["a.txt"].status == "ingested"
        assert by_path["a.txt"].incomplete is None
        assert by_path["z.txt"].status == "incomplete"
        assert by_path["z.txt"].incomplete is not None
        assert by_path["z.txt"].incomplete.relations_failed == 1
        assert by_path["z.txt"].incomplete.not_embedded == 1
        assert result.failed == 0
        assert "1 file(s) were stored incompletely" in (result.hint or "")
        # Only the incomplete file is retried: repeating the batch would
        # extract a.txt again too.
        assert "call ingest again with only the incomplete file(s) ('z.txt')" in result.hint
        assert "'a.txt'" not in result.hint
        assert "the same input" not in result.hint
        text = result.to_llm_text()
        assert "1 incomplete" in text and "z.txt: incomplete" in text


class _IncompleteRAG(FakeRAG):
    """FakeRAG whose writes all come back short, as a pipeline reports it."""

    def _result(self, path: str, plan: dict | None, uid: str | None = None) -> IngestionResult:
        res = super()._result(path, plan, uid)
        res.metadata["incomplete_writes"] = ["relationships 1/3"]
        return res


class TestIncompleteIsAWrite:
    async def test_on_write_finalizes_after_an_incomplete_ingest(self):
        from graphrag_sdk.tools.models import IncompleteWrites

        rag = _IncompleteRAG()
        tk = GraphRAGToolkit(rag, finalize_policy="on_write")  # type: ignore[arg-type]

        out = await tk.ingest(text="Alice met Bob.", document_id="d1")

        assert out.status == "incomplete"
        assert out.incomplete == IncompleteWrites(reported=["relationships 1/3"])
        assert rag.finalized == 1 and out.finalized
        # A graph-write shortfall is not blamed on the model.
        assert "API key" not in (out.hint or "")
        assert "ingest again with the same input" in (out.hint or "")

    def test_the_text_summary_says_what_is_missing(self):
        from graphrag_sdk.tools.models import IncompleteWrites, IngestResult

        out = IngestResult(
            document_id="d1",
            status="incomplete",
            chunks_indexed=1,
            incomplete=IncompleteWrites(
                relations_failed=1, not_embedded=1, reported=["chunks embedded 0/1"]
            ),
        )
        text = out.to_llm_text()
        assert "Stored document 'd1' incompletely" in text
        assert "chunks embedded 0/1" in text

    def test_no_report_means_complete(self):
        from graphrag_sdk.tools.models import IncompleteWrites

        res = IngestionResult(document_info=DocumentInfo(uid="d1"), chunks_indexed=2)
        assert IncompleteWrites.from_metadata(res.metadata, res.chunks_indexed) is None


class TestTheHintStatesWhatIsKnown:
    """The counts say which chunks lost what, not that a provider refused."""

    @staticmethod
    def _hint(chunks: int = 1, **counts: int) -> str:
        from graphrag_sdk.tools.models import IncompleteWrites, IngestResult
        from graphrag_sdk.tools.toolkit import _incomplete_hint

        out = IngestResult(
            document_id="d1",
            status="incomplete",
            chunks_indexed=chunks,
            incomplete=IncompleteWrites(**counts, reported=["..."]),
        )
        return _incomplete_hint(out) or ""

    def test_lost_vector_writes_are_not_blamed_on_the_key(self):
        # index_chunks() reports 0 when the embedder answered but every
        # vector write failed: the database is as likely as the provider.
        hint = self._hint(not_embedded=1)
        assert "1 of 1 chunk(s) were not embedded" in hint
        assert "the database refusing the vector writes" in hint
        assert "API key" not in hint

    def test_relations_lost_after_the_entity_step_answered(self):
        # With extractor="llm" the entity call can succeed and the relation
        # call fail on every chunk: not taken as a setup problem on its own.
        hint = self._hint(relations_failed=1)
        assert "Relation extraction failed for 1 of 1 chunk(s)" in hint
        assert "every LLM call" not in hint.lower()
        assert "points to the setup" not in hint
        assert "with an LLM extractor the model answered the entity step" in hint
        assert "if it fails the same way, tell the user" in hint
        assert "embedding" not in hint

    def test_mixed_failures_are_not_called_every_chunk(self):
        # One chunk lost its entity step, another its relation step: the
        # first chunk's relation step still ran and may have succeeded.
        hint = self._hint(chunks=2, extraction_failed=1, relations_failed=1)
        assert "relation extraction failed for 1 of 2 chunk(s)" in hint
        assert "on every chunk" not in hint
        assert "A failure on some chunks is usually passing" in hint

    def test_an_empty_file_does_not_vouch_for_the_setup(self):
        from graphrag_sdk.tools.models import IncompleteWrites, IngestedDocument, IngestResult
        from graphrag_sdk.tools.toolkit import _incomplete_hint

        refused = IncompleteWrites(relations_failed=1, not_embedded=1, reported=["..."])
        docs = [
            # An empty file is stored in full without a single model call.
            IngestedDocument(path="empty.txt", status="ingested", chunks_indexed=0),
            IngestedDocument(
                path="z.txt", status="incomplete", chunks_indexed=1, incomplete=refused
            ),
        ]
        hint = _incomplete_hint(IngestResult(documents=docs)) or ""
        assert "points to the setup" in hint and "API key" in hint

        docs[0] = IngestedDocument(path="a.txt", status="ingested", chunks_indexed=1)
        hint = _incomplete_hint(IngestResult(documents=docs)) or ""
        assert "points to the setup" not in hint

    def test_an_entity_step_failing_on_every_chunk_points_to_the_setup(self):
        hint = self._hint(extraction_failed=1)
        assert "Entity extraction failed for 1 of 1 chunk(s)" in hint
        assert "points to the setup" in hint and "local entity extractor" in hint
        assert "most likely the model provider" not in hint

    def test_budget_skips_tell_the_user_to_check_the_budget_before_retrying(self):
        from graphrag_sdk.tools.models import IncompleteWrites, IngestResult
        from graphrag_sdk.tools.toolkit import _incomplete_hint

        report = {
            "incomplete_writes": ["extraction skipped 1 chunk(s) (latency budget)"],
            "extraction": {"chunks_skipped": 1},
        }
        out = IngestResult(
            document_id="d1",
            status="incomplete",
            chunks_indexed=1,
            incomplete=IncompleteWrites.from_metadata(report, 1),
        )
        hint = _incomplete_hint(out) or ""
        assert "latency budget" in hint
        assert "before retrying" in hint
        assert "extracts the document in full" not in hint
