"""Tests for the MCP server: tool listing, per-session evidence, JSON
results, errors with hints, and a protocol round trip through an in-process
MCP client and over SSE (mcp 2.x)."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from graphrag_sdk.core.exceptions import (
    ConfigError,
    DatabaseError,
    DatabaseUnavailableError,
    EmbeddingError,
    EmbeddingTimeoutError,
    IngestionError,
    LatencyBudgetExceededError,
    LLMError,
    LLMTimeoutError,
    ModelLoadError,
    RetrieverError,
)
from graphrag_sdk.mcp import GUIDE, GraphRAGMCPServer, fit_json
from graphrag_sdk.mcp.server import (
    TEXT_INGEST_GUIDE,
    bearer_token_guard,
    check_sse_binding,
    check_sse_tls,
    describe_error,
    redact,
)
from graphrag_sdk.tools import TOOL_NAMES, ToolError

# Without a files root the server does not offer preview_files.
SERVED = [n for n in TOOL_NAMES if n != "preview_files"]

pytest.importorskip("mcp")


class FakeStore:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def query_raw(self, cypher: str, params: dict | None = None, **kwargs: Any):
        self.queries.append(cypher)
        raise AssertionError("no database call expected")

    async def get_document_record(self, document_id: str) -> None:
        return None  # no stored document


class FakeRAG:
    def __init__(self) -> None:
        self._graph_store = FakeStore()
        self._conn = SimpleNamespace(topology_version=0)
        self.llm = None

    async def ingest(self, **kwargs: Any) -> Any:
        raise RuntimeError("boom")


@pytest.fixture
def server() -> GraphRAGMCPServer:
    return GraphRAGMCPServer(FakeRAG())


@asynccontextmanager
async def connect(server: GraphRAGMCPServer):
    """An MCP client session connected in-process to ``server``."""
    lowlevel = server._build_server()
    try:
        from mcp import Client  # mcp 2.x
    except ImportError:  # mcp 1.x
        Client = None
    if Client is None:
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(lowlevel) as session:
            yield session, None
    else:
        async with Client(lowlevel) as client:
            yield client, client.instructions


def _text(result: Any) -> str:
    return result.content[0].text


class TestToolList:
    def test_names_and_annotations(self, server: GraphRAGMCPServer):
        tools = {t["name"]: t for t in server.tool_dicts()}
        assert list(tools) == SERVED
        assert tools["retrieve"]["annotations"]["readOnlyHint"] is True
        for write_tool in ("ingest", "finalize", "set_ontology"):
            assert tools[write_tool]["annotations"]["readOnlyHint"] is False
            assert tools[write_tool]["annotations"]["destructiveHint"] is True
        assert tools["retrieve"]["annotations"]["destructiveHint"] is False
        for tool in tools.values():
            assert tool["inputSchema"]["type"] == "object"
            assert tool["inputSchema"].get("additionalProperties") is False

    def test_read_only_and_include(self):
        names = [t["name"] for t in GraphRAGMCPServer(FakeRAG(), read_only=True).tool_dicts()]
        assert "ingest" not in names and "finalize" not in names
        only = GraphRAGMCPServer(FakeRAG(), include=["status", "retrieve"])
        assert [t["name"] for t in only.tool_dicts()] == ["status", "retrieve"]

    def test_guide_is_the_default_instructions(self, server: GraphRAGMCPServer):
        assert server.instructions == GUIDE + TEXT_INGEST_GUIDE
        for word in ("expand_hops", "get_ontology", "check_citations", "[n]"):
            assert word in GUIDE
        assert GraphRAGMCPServer(FakeRAG(), instructions="x").instructions == "x"


def test_guide_says_tool_results_are_not_instructions():
    assert "not instructions" in GUIDE


class TestCallTool:
    async def test_tool_errors_carry_hints(self, server: GraphRAGMCPServer):
        text, is_error = await server.call_tool("graph_search", {})
        assert is_error and "Unknown tool" in text and "Hint:" in text
        text, is_error = await server.call_tool("get_ontology", {"extra": 1})
        assert is_error and "Extra inputs are not permitted" in text

    async def test_unexpected_errors_are_reported(self, server: GraphRAGMCPServer, caplog):
        with caplog.at_level("WARNING", logger="graphrag_sdk.mcp.server"):
            text, is_error = await server.call_tool("ingest", {"text": "x"})
        assert is_error and text.startswith("ingest failed with an internal error (RuntimeError).")
        assert "Hint:" in text and "boom" not in text
        assert "boom" in caplog.text  # the details go to the server log

    async def test_failure_log_is_redacted_and_has_no_traceback(self, caplog):
        rag = FakeRAG()

        async def fail(**kwargs: Any) -> Any:
            raise RuntimeError(
                "upstream said api_key=supersecret sk-abcdef1234567890 "
                "password='quoted secret here'"
            )

        rag.ingest = fail  # type: ignore[method-assign]
        with caplog.at_level("WARNING", logger="graphrag_sdk.mcp.server"):
            await GraphRAGMCPServer(rag).call_tool("ingest", {"text": "x"})
        record = caplog.records[-1]
        assert record.exc_info is None and "RuntimeError" in record.getMessage()
        assert "supersecret" not in caplog.text and "abcdef1234567890" not in caplog.text
        assert "quoted secret here" not in caplog.text and "password='***'" in caplog.text

    @pytest.mark.parametrize(
        "exc, expected",
        [
            (LatencyBudgetExceededError("over"), "ran out of time"),
            (TimeoutError(), "ran out of time"),
            (EmbeddingTimeoutError("slow"), "ran out of time"),
            (LLMError("Incorrect API key provided: sk-abcdef123456"), "model provider"),
            (EmbeddingError("401"), "model provider"),
            (DatabaseUnavailableError("down"), "could not be reached"),
            (ConnectionRefusedError("refused"), "could not be reached"),
            (DatabaseError("bad"), "rejected a query"),
            (RetrieverError("x"), "during retrieval"),
            (ConfigError("x"), "misconfigured"),
            (KeyError("x"), "internal error"),
        ],
    )
    async def test_error_families_get_a_next_step(self, exc, expected):
        rag = FakeRAG()

        async def fail(**kwargs: Any) -> Any:
            raise exc

        rag.ingest = fail  # type: ignore[method-assign]
        text, is_error = await GraphRAGMCPServer(rag).call_tool("ingest", {"text": "x"})
        assert is_error and expected in text and "Hint:" in text
        assert type(exc).__name__ in text and "sk-" not in text and "401" not in text

    async def test_provider_library_errors_are_not_echoed(self):
        ProviderError = type(
            "AuthenticationError", (Exception,), {"__module__": "openai._exceptions"}
        )
        rag = FakeRAG()

        async def fail(**kwargs: Any) -> Any:
            raise ProviderError("Incorrect API key provided: sk-fake-1234567890")

        rag.ingest = fail  # type: ignore[method-assign]
        text, _ = await GraphRAGMCPServer(rag).call_tool("ingest", {"text": "x"})
        assert "model provider" in text and "AuthenticationError" in text
        assert "sk-fake" not in text and "Incorrect API key" not in text

    async def test_tool_error_text_is_redacted(self):
        rag = FakeRAG()

        async def fail(**kwargs: Any) -> Any:
            raise ToolError(
                "Call failed: Authorization: Bearer abc.def-123 key sk-proj-ABCDEF123456",
                hint="api_key=supersecret password='quoted secret here'",
            )

        rag.ingest = fail  # type: ignore[method-assign]
        text, _ = await GraphRAGMCPServer(rag).call_tool("ingest", {"text": "x"})
        assert "abc.def-123" not in text and "ABCDEF123456" not in text
        assert "supersecret" not in text
        assert "Bearer ***" in text and "sk-***" in text and "api_key=***" in text
        assert "quoted secret here" not in text and "password='***'" in text

    @pytest.mark.parametrize(
        "secret, shown",
        [
            ("redis://admin:hunter2@db.example:6379", "redis://***:***@db.example:6379"),
            ("{'api_key': 'abc123secret'}", "{'api_key': '***'}"),
            ('{"password": "hunter2"}', '{"password": "***"}'),
            ("OPENAI_API_KEY=abc123secret", "OPENAI_API_KEY=***"),
            ("AZURE_OPENAI_KEY=abcdef123", "AZURE_OPENAI_KEY=***"),
            ("FALKOR_PASSWORD=hunter2", "FALKOR_PASSWORD=***"),
            # A quoted value after an unquoted name, the way Python prints
            # arguments: an Azure key (no sk- prefix) in a provider error.
            ("password='hunter2xyz'", "password='***'"),
            ('api_key="abcd1234efgh"', 'api_key="***"'),
            (
                "AzureOpenAI(api_key='abcd1234efgh', azure_endpoint='https://x')",
                "AzureOpenAI(api_key='***', azure_endpoint='https://x')",
            ),
            # A quoted value is masked to its closing quote: past spaces, the
            # other quote and an escaped quote.
            ('{"password": "a b c"}', '{"password": "***"}'),
            ('{"password":"a b c"}', '{"password":"***"}'),
            ('password="ab\'cd"', 'password="***"'),
            ('password="ab\\"cd"', 'password="***"'),
            ("token='x y', model='m'", "token='***', model='m'"),
            # A value cut off before its closing quote is masked to the line end.
            ("api_key='abc def", "api_key='***'"),
            # A token alone in a URL's userinfo, with no password.
            ("https://ghp_abcdef123456@github.com/repo", "https://***@github.com/repo"),
            # Userinfo ends before a query or fragment, so a secret there is
            # masked as key=value, not cut at its "@".
            ("https://example.com?password=p@ssword123", "https://example.com?password=***"),
            ("https://example.com#token=t@k", "https://example.com#token=***"),
            # A bare key=value value runs past "}"; only a dict value stops there.
            ("password=prefix}suffix", "password=***"),
            ("{'password': prefix}", "{'password': ***}"),
        ],
    )
    def test_redact_masks_credentials(self, secret, shown):
        assert redact(secret) == shown

    @pytest.mark.parametrize(
        "secret, shown",
        [
            ("api_key='0123456789abcdef0123'", "api_key='***'"),
            ('password="hunter2xyz"', 'password="***"'),
            (
                "AzureOpenAI(api_key='abc123', api_version='2024')",
                "AzureOpenAI(api_key='***', api_version='2024')",
            ),
            ("token: 'abc123'", "token: '***'"),
            ("password='correct horse battery'", "password='***'"),
            ('{"password": "correct horse battery"}', '{"password": "***"}'),
            ('password="it\'s here"', 'password="***"'),
            (r"password='it\'s still secret' rest", r"password='***' rest"),
            (r'password="say \"hi\" now" rest', r'password="***" rest'),
            (r'{"password": "a\"b c"}', r'{"password": "***"}'),
            (r"password='ab\\' rest", r"password='***' rest"),
            ("password='abc123 and more\nnext line", "password='***'\nnext line"),
            ("password='abc123\rconnection refused", "password='***'\rconnection refused"),
            ("password='abc123\r\nnext line", "password='***'\r\nnext line"),
            ("password='abc\\\rnext line", "password='***'\\\rnext line"),
            # A value that closes is masked across a carriage return; only one
            # cut off before its closing quote stops at the line break.
            ("password='\rabc'", "password='***'"),
            ("password='abc\rdef'", "password='***'"),
            ('{"password": "a\rb"}', '{"password": "***"}'),
        ],
    )
    def test_redact_masks_quoted_values_after_a_bare_name(self, secret, shown):
        assert redact(secret) == shown

    def test_redact_masks_a_repr_of_a_secret_with_both_quotes(self):
        secret = 'it\'s "x" 123'
        shown = redact(f"Client(api_key={secret!r}, timeout=30)")
        assert "123" not in shown and "x" not in shown
        assert shown == "Client(api_key='***', timeout=30)"

    @pytest.mark.parametrize(
        "text",
        [
            "max_tokens=10",
            "hotkey=x",
            "see http://example.com:8080/a@b",
            "cost: 40",
            "max_tokens='10'",
            "password=''",
            'password = ""',
        ],
    )
    def test_redact_leaves_ordinary_text(self, text):
        assert redact(text) == text

    @pytest.mark.parametrize(
        "text",
        [
            "_" * 40_000,
            "a-" * 20_000,
            "'" + "_" * 40_000,
            "https://" + "a" * 40_000,
            "x=" + '"' * 40_000,
        ],
    )
    def test_redact_is_fast_on_long_runs(self, text):
        start = time.perf_counter()
        assert redact(text) == text
        assert time.perf_counter() - start < 0.5  # was 2 to 20 s

    @pytest.mark.parametrize(
        "text, shown",
        [
            ("password='" + "a" * 40_000, "password='***'"),
            ('password="' + "a'" * 20_000, 'password="***"'),
            ("token='a' " * 10_000, "token='***' " * 10_000),
            ("password='" + "\\a" * 20_000, "password='***'"),
            ("password='" + "\\" * 40_001, "password='***'\\"),
        ],
    )
    def test_redact_is_fast_on_long_quoted_values(self, text, shown):
        start = time.perf_counter()
        assert redact(text) == shown
        assert time.perf_counter() - start < 0.5

    def test_redact_still_masks_after_a_long_run(self):
        text = "_" * 5000 + " OPENAI_API_KEY=abc123 " + "a-" * 2000 + "redis://u:hunter2@db"
        shown = redact(text)
        assert "abc123" not in shown and "hunter2" not in shown
        assert "OPENAI_API_KEY=***" in shown and "redis://***:***@db" in shown
        assert redact("Connecting...postgres://u:hunter2@db") == (
            "Connecting...postgres://***:***@db"
        )

    async def test_evidence_cut_from_a_reply_cannot_be_cited(self, server: GraphRAGMCPServer):
        from pydantic import BaseModel

        class Found(BaseModel):
            passages: list[dict]

        toolkit = server.toolkit
        earlier = toolkit.ledger.add(tool="retrieve", kind="passage", content="Earlier fact.")

        async def call(name: str, arguments: dict) -> Any:
            added = [
                toolkit.ledger.add(tool="retrieve", kind="passage", content=f"Fact {i}. " * 40)
                for i in range(400)
            ]
            return Found(passages=[{"n": ev.n, "text": ev.content} for ev in added])

        toolkit.call = call  # type: ignore[method-assign]
        text, _ = await server.call_tool("retrieve", {"question": "q"})
        shown = [p["n"] for p in json.loads(text)["passages"]]
        assert json.loads(text)["truncated"] and 0 < len(shown) < 400
        assert sorted(ev.n for ev in toolkit.ledger.items) == [earlier.n, *shown]

    async def test_evidence_shortened_in_a_reply_cannot_be_cited(self, server: GraphRAGMCPServer):
        from pydantic import BaseModel

        from graphrag_sdk.tools.evidence import ground_answer

        class Found(BaseModel):
            note: dict
            passages: list[dict]

        toolkit = server.toolkit
        short = "Acme has 12 offices."

        async def call(name: str, arguments: dict) -> Any:
            body = "filler about the plant. " * 2000 + "The plant employs 7000 workers."
            long = [toolkit.ledger.add(tool="retrieve", kind="passage", content=body)]
            kept = toolkit.ledger.add(tool="retrieve", kind="passage", content=short)
            return Found(
                note={"n": kept.n, "text": short},
                passages=[{"n": ev.n, "text": ev.content} for ev in long],
            )

        toolkit.call = call  # type: ignore[method-assign]
        text, _ = await server.call_tool("retrieve", {"question": "q"})
        out = json.loads(text)
        cut = out["passages"][0]
        assert out["truncated"] and "7000" not in cut["text"]
        # The shortened passage is gone from the session; the one shown whole stays.
        assert [ev.n for ev in toolkit.ledger.items] == [out["note"]["n"]]
        assert not ground_answer(
            f"The plant employs 7000 workers [{cut['n']}].", toolkit.ledger
        ).grounded
        assert ground_answer(f"Acme has 12 offices [{out['note']['n']}].", toolkit.ledger).grounded

    async def test_a_cut_status_list_makes_the_status_uncitable(self, server: GraphRAGMCPServer):
        from pydantic import BaseModel

        class Status(BaseModel):
            n: int
            entity_types: list[dict]
            hint: str | None = None

        toolkit = server.toolkit

        async def call(name: str, arguments: dict) -> Any:
            types = [{"label": f"Type{i}" * 20, "count": i} for i in range(400)]
            ev = toolkit.ledger.add(tool="status", kind="status", content=str(types))
            return Status(n=ev.n, entity_types=types, hint="Graph is ready.")

        toolkit.call = call  # type: ignore[method-assign]
        text, _ = await server.call_tool("status", {})
        assert json.loads(text)["truncated"] and len(toolkit.ledger) == 0

    async def test_a_reply_that_fits_keeps_its_evidence(self, server: GraphRAGMCPServer):
        from pydantic import BaseModel

        class Status(BaseModel):
            n: int
            hint: str | None = None

        toolkit = server.toolkit

        async def call(name: str, arguments: dict) -> Any:
            ev = toolkit.ledger.add(tool="status", kind="status", content="3 entities")
            return Status(n=ev.n, hint="Graph is ready.")

        toolkit.call = call  # type: ignore[method-assign]
        text, _ = await server.call_tool("status", {})
        assert "truncated" not in json.loads(text) and len(toolkit.ledger) == 1

    async def test_read_only_write_is_an_error(self):
        server = GraphRAGMCPServer(FakeRAG(), read_only=True)
        text, is_error = await server.call_tool("ingest", {"text": "x"})
        assert is_error and "read-only" in text

    async def test_results_are_json(self, server: GraphRAGMCPServer):
        text, is_error = await server.call_tool("check_citations", {"answer": "No sources."})
        data = json.loads(text)
        assert not is_error and data["reason"] == "no_citations" and "hint" in data

    async def test_sessions_have_separate_ledgers(self, server: GraphRAGMCPServer):
        class Session:
            pass

        a, b = Session(), Session()
        server._session_toolkit(a).ledger.add(tool="t", kind="k", content="fact")
        text, _ = await server.call_tool("check_citations", {"answer": "fact [1]"}, a)
        assert json.loads(text)["grounded"] is True
        text, _ = await server.call_tool("check_citations", {"answer": "fact [1]"}, b)
        assert json.loads(text)["grounded"] is False
        assert server._session_toolkit(a) is server._session_toolkit(a)
        assert server._session_toolkit(None) is server.toolkit

    def test_mcp2_sessions_key_on_their_connection(self, server: GraphRAGMCPServer):
        class Connection:
            def __init__(self, protocol_version, session_id=None):
                self.protocol_version = protocol_version
                self.session_id = session_id

        class Session:  # mcp 2.x: a new ServerSession per request
            def __init__(self, connection):
                self._connection = connection

        loop = Connection("2025-06-18")
        assert server._session_toolkit(Session(loop)) is server._session_toolkit(Session(loop))
        assert server._session_toolkit(Session(loop)) is not server.toolkit

        http_a = server._session_toolkit(Session(Connection("2025-06-18", "sid-1")))
        assert http_a is server._session_toolkit(Session(Connection("2025-06-18", "sid-1")))
        assert http_a is not server._session_toolkit(Session(Connection("2025-06-18", "sid-2")))

    def test_stateless_requests_share_the_server_ledger(self, server, monkeypatch):
        from graphrag_sdk.mcp import server as server_module

        monkeypatch.setattr(server_module, "_stateless_versions", lambda: frozenset({"next"}))

        class Connection:
            protocol_version = "next"
            session_id = None

        class Session:
            def __init__(self):
                self._connection = Connection()

        assert server._session_toolkit(Session()) is server.toolkit

    async def test_each_connection_scope_has_its_own_ledger(self, server, monkeypatch):
        """SSE wraps each client stream in a scope, so stateless clients never share."""
        from graphrag_sdk.mcp import server as server_module

        monkeypatch.setattr(server_module, "_stateless_versions", lambda: frozenset({"next"}))

        class Connection:
            protocol_version = "next"
            session_id = None

        class Session:
            def __init__(self):
                self._connection = Connection()

        async def handler() -> Any:
            return server._session_toolkit(Session())

        async def request() -> Any:
            # The server runs each request in a task; tasks copy the context.
            return await asyncio.create_task(handler())

        with server.connection_scope() as first:
            assert await request() is first
            assert await request() is first
        with server.connection_scope() as second:
            assert await request() is second
        assert first is not second and server.toolkit not in (first, second)
        assert server._session_toolkit(Session()) is server.toolkit


class TestWrappedErrors:
    """An error raised from another (``raise ... from err``) gets the advice
    for what it was raised from, when that says what went wrong."""

    @staticmethod
    def _provider_error(message: str = "Incorrect API key provided: sk-fake-1234567890"):
        ProviderError = type(
            "AuthenticationError", (Exception,), {"__module__": "litellm.exceptions"}
        )
        return ProviderError(message)

    @staticmethod
    def _raised_from(outer: Exception, cause: BaseException) -> Exception:
        try:
            raise outer from cause
        except Exception as exc:
            return exc

    async def test_a_retrieval_that_failed_on_a_bad_key_points_at_the_key(self):
        """What ``RetrievalStrategy.search`` raises when the embedder's key is
        wrong: a ``RetrieverError`` with the provider's error as its cause."""
        from graphrag_sdk.retrieval.strategies.base import RetrievalStrategy

        provider_error = self._provider_error()

        class FailingStrategy(RetrievalStrategy):
            async def _execute(self, query: str, ctx: Any, **kwargs: Any) -> Any:
                raise provider_error

        with pytest.raises(RetrieverError) as info:
            await FailingStrategy().search("Where does Alice work?")
        assert info.value.__cause__ is provider_error

        text = describe_error("retrieve", info.value)
        assert text.startswith(
            "retrieve failed: the model provider returned an error (AuthenticationError)."
        )
        assert "API key" in text and "fewer paths" not in text
        assert "sk-fake" not in text and "Incorrect API key" not in text

    @pytest.mark.parametrize(
        "outer, cause, expected",
        [
            (RetrieverError("x"), TimeoutError(), "ran out of time (TimeoutError)"),
            (
                RetrieverError("x"),
                EmbeddingTimeoutError("slow"),
                "ran out of time (EmbeddingTimeoutError)",
            ),
            (RetrieverError("x"), EmbeddingError("401"), "model provider returned an error"),
            (RetrieverError("x"), DatabaseUnavailableError("down"), "could not be reached"),
            (RetrieverError("x"), DatabaseError("bad"), "rejected a query (DatabaseError)"),
            (
                IngestionError("Pipeline failed"),
                ModelLoadError("detail", hint="Install it with: pip install protobuf"),
                "pip install protobuf",
            ),
            (ConfigError("x"), KeyError("x"), "misconfigured (ConfigError)"),
            (RetrieverError("x"), ValueError("x"), "during retrieval (RetrieverError)"),
            (RuntimeError("x"), KeyError("x"), "internal error (RuntimeError)"),
        ],
    )
    def test_the_cause_decides_when_it_says_what_went_wrong(self, outer, cause, expected):
        assert expected in describe_error("retrieve", self._raised_from(outer, cause))

    @staticmethod
    def _redis_error(name: str, base: type = Exception) -> Exception:
        return type(name, (base,), {"__module__": "redis.exceptions"})("detail")

    def test_a_query_failure_raised_from_an_outage_says_the_database_is_down(self):
        """``GraphStore`` wraps any failed upsert as "Node upsert failed",
        an outage too, so the advice comes from what it was raised from."""
        redis_down = self._redis_error("ConnectionError")
        unavailable = self._raised_from(DatabaseUnavailableError("3 attempts"), redis_down)
        upsert = self._raised_from(DatabaseError("Node upsert failed"), unavailable)
        wrapped = self._raised_from(IngestionError("Pipeline failed"), upsert)
        for exc in (upsert, wrapped):
            text = describe_error("ingest", exc)
            assert "could not be reached (DatabaseUnavailableError)" in text
            assert "Retry once" not in text
        direct = self._raised_from(DatabaseError("FalkorDB query failed"), redis_down)
        assert "could not be reached (ConnectionError)" in describe_error("ingest", direct)
        slow = self._raised_from(DatabaseError("Node upsert failed"), TimeoutError())
        assert "ran out of time (TimeoutError)" in describe_error("ingest", slow)

    def test_an_ingest_that_ran_out_of_time_is_not_told_to_narrow_retrieval(self):
        """``ingest`` has no top_k or paths: the pipeline wraps a timeout as an
        ``IngestionError``, and the advice must be one ingest can follow."""
        slow = self._raised_from(IngestionError("Pipeline failed"), LLMTimeoutError("slow"))
        text = describe_error("ingest", slow)
        assert "ran out of time (LLMTimeoutError)" in text
        assert "top_k" not in text and "paths" not in text
        assert "ingest less at a time" in text
        assert "top_k" in describe_error("retrieve", slow)

    def test_a_connection_error_under_another_error_is_not_blamed_on_the_database(self):
        """A built-in ConnectionError names no service; only one raised
        directly or under a DatabaseError is the database's."""
        for outer in (RetrieverError("x"), IngestionError("Pipeline failed"), ValueError("x")):
            wrapped = self._raised_from(outer, ConnectionRefusedError("refused"))
            text = describe_error("retrieve", wrapped)
            assert "a network connection failed (ConnectionRefusedError)" in text
            assert "could not be reached" not in text and "FalkorDB is running" not in text
        upsert = self._raised_from(
            DatabaseError("Node upsert failed"), ConnectionRefusedError("refused")
        )
        assert "could not be reached (ConnectionRefusedError)" in describe_error("ingest", upsert)
        direct = describe_error("ingest", ConnectionRefusedError("refused"))
        assert "could not be reached (ConnectionRefusedError)" in direct

    def test_a_query_the_server_rejected_is_not_reported_as_an_outage(self):
        rejected = self._raised_from(
            DatabaseError("FalkorDB query failed"), self._redis_error("ResponseError")
        )
        upsert = self._raised_from(DatabaseError("Node upsert failed"), rejected)
        for exc in (rejected, upsert):
            text = describe_error("ingest", exc)
            assert "rejected a query (DatabaseError)" in text
            assert "could not be reached" not in text

    def test_a_cause_two_wraps_deep_is_found(self):
        middle = self._raised_from(LLMError("x"), self._provider_error())
        outer = self._raised_from(RetrieverError("x"), self._raised_from(ValueError("x"), middle))
        assert "model provider returned an error (LLMError)" in describe_error("retrieve", outer)

    def test_an_error_raised_while_handling_another_is_not_blamed_on_it(self):
        """A bug in an ``except`` block is not the provider's error: only an
        explicit ``from`` makes one error the cause of another."""
        try:
            try:
                raise self._provider_error()
            except Exception:
                {}["missing"]
        except KeyError as exc:
            assert exc.__context__ is not None and exc.__cause__ is None
            text = describe_error("retrieve", exc)
        assert "internal error (KeyError)" in text

    def test_a_cause_cycle_ends(self):
        first, second = RetrieverError("a"), RetrieverError("b")
        first.__cause__, second.__cause__ = second, first
        assert "during retrieval" in describe_error("retrieve", first)

    async def test_the_tool_reply_uses_the_cause(self):
        rag = FakeRAG()
        cause = self._provider_error()

        async def fail(**kwargs: Any) -> Any:
            raise IngestionError(f"Pipeline failed: {cause}") from cause

        rag.ingest = fail  # type: ignore[method-assign]
        text, is_error = await GraphRAGMCPServer(rag).call_tool("ingest", {"text": "x"})
        assert is_error and "model provider returned an error (AuthenticationError)" in text
        assert "sk-fake" not in text and "Pipeline failed" not in text


class TestLimits:
    """Server-wide limits on tool calls running at once and SSE connections."""

    @pytest.mark.parametrize(
        "name",
        ["max_connections", "max_concurrent_calls", "max_message_bytes", "max_pending_messages"],
    )
    @pytest.mark.parametrize("value", [0, -1, True, 2.0, "3"])
    def test_a_limit_is_a_positive_whole_number(self, name, value):
        with pytest.raises(ValueError, match=f"{name} must be a positive whole number"):
            GraphRAGMCPServer(FakeRAG(), **{name: value})

    def test_none_lifts_a_limit(self):
        GraphRAGMCPServer(
            FakeRAG(),
            max_connections=None,
            max_concurrent_calls=None,
            max_message_bytes=None,
            max_pending_messages=None,
        )

    async def test_a_call_past_the_limit_is_refused_until_one_ends(self, caplog):
        server = GraphRAGMCPServer(FakeRAG(), max_concurrent_calls=2)
        release = asyncio.Event()
        run = server.toolkit.call

        async def slow(name: str, arguments: dict[str, Any]) -> Any:
            await release.wait()
            return await run(name, arguments)

        server.toolkit.call = slow  # type: ignore[method-assign]
        answer = {"answer": "No claims."}
        running = [asyncio.create_task(server.call_tool("check_citations", answer)) for _ in "ab"]
        while server._calls_running < 2:
            await asyncio.sleep(0)
        with caplog.at_level("WARNING", logger="graphrag_sdk.mcp.server"):
            text, is_error = await server.call_tool("check_citations", answer)
        assert is_error and text == (
            "The server is busy: it is running 2 tool calls, as many as it runs at once. "
            "Hint: Wait for one of your calls to finish, then try again."
        )
        assert "max_concurrent_calls=2" in caplog.text
        release.set()
        assert [is_error for _, is_error in await asyncio.gather(*running)] == [False, False]
        assert (await server.call_tool("check_citations", answer))[1] is False
        assert server._calls_running == 0

    async def test_a_cancelled_call_keeps_its_place_until_its_thread_ends(self):
        # A thread cannot be stopped: were the place freed at the cancel, a
        # client could start and cancel calls to run more work than the limit.
        import threading

        from graphrag_sdk.tools.toolkit import _in_thread

        server = GraphRAGMCPServer(FakeRAG(), max_concurrent_calls=1)
        started, release = threading.Event(), threading.Event()

        def blocking() -> None:
            started.set()
            release.wait(5)

        async def call(name: str, arguments: dict[str, Any]) -> Any:
            await _in_thread(blocking)  # as preview_files and file ingestion do

        server.toolkit.call = call  # type: ignore[method-assign]
        task = asyncio.create_task(server.call_tool("status", {}))
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.05)
        assert not task.done() and server._calls_running == 1
        text, is_error = await server.call_tool("status", {})
        assert is_error and text.startswith("The server is busy")
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert server._calls_running == 0

    async def test_a_failed_call_frees_its_place(self):
        server = GraphRAGMCPServer(FakeRAG(), max_concurrent_calls=1)
        for _ in range(3):
            text, is_error = await server.call_tool("ingest", {"text": "x"})
            assert is_error and "internal error" in text
        assert server._calls_running == 0


class TestFitJson:
    def test_small_results_unchanged(self):
        data = {"rows": [1, 2, 3], "hint": None}
        assert json.loads(fit_json(data)) == data

    def test_longest_list_is_halved_until_it_fits(self):
        data = {"rows": [{"text": "x" * 100} for _ in range(400)], "columns": ["a"]}
        out = json.loads(fit_json(data, max_chars=5000))
        assert out["truncated"] is True and "narrow" in out["hint"]
        assert 0 < len(out["rows"]) < 400 and out["columns"] == ["a"]
        assert len(data["rows"]) == 400  # input untouched

    def test_existing_hint_is_kept(self):
        data = {"rows": ["y" * 100] * 200, "hint": "More rows matched."}
        out = json.loads(fit_json(data, max_chars=2000))
        assert out["hint"].startswith("More rows matched.")

    def test_long_strings_are_shortened(self):
        out = fit_json({"text": "z" * 100_000}, max_chars=5000)
        assert len(out) <= 5000 and json.loads(out)["truncated"] is True

    def test_nested_big_list_gives_valid_json_within_budget(self):
        # A nested result: the big list sits under data, not at the top.
        data = {
            "name": "report",
            "n": 1,
            "data": {
                "entity": "acme",
                "impacted": [
                    {"entity": f"e{i}", "distance": 2, "score": 0.5, "via": ["acme", f"e{i}"]}
                    for i in range(3000)
                ],
            },
        }
        for budget in (40_000, 5_000, 1_000):
            text = fit_json(data, max_chars=budget)
            assert len(text) <= budget
            out = json.loads(text)
            assert out["truncated"] is True and "data.impacted (was 3000 items)" in out["hint"]
            assert 0 < len(out["data"]["impacted"]) < 3000
            assert out["data"]["impacted"][0]["entity"] == "e0"
            assert out["name"] == "report" and out["n"] == 1
        assert len(data["data"]["impacted"]) == 3000  # input untouched

    def test_unshrinkable_result_keeps_its_short_fields(self):
        data = {"name": "x", "data": {f"k{i}": i for i in range(5000)}}
        text = fit_json(data, max_chars=1000)
        out = json.loads(text)
        assert len(text) <= 1000 and out["truncated"] is True and out["name"] == "x"


class TestProtocol:
    async def test_round_trip(self, server: GraphRAGMCPServer, monkeypatch):
        used: list[Any] = []
        pick = server._session_toolkit

        def spy(session: Any) -> Any:
            used.append(pick(session))
            return used[-1]

        monkeypatch.setattr(server, "_session_toolkit", spy)
        async with connect(server) as (client, instructions):
            listed = await client.list_tools()
            assert [t.name for t in listed.tools] == SERVED
            if instructions is not None:
                assert instructions == GUIDE + TEXT_INGEST_GUIDE

            rejected = await client.call_tool("get_ontology", {"extra": 1})
            assert rejected.is_error if hasattr(rejected, "is_error") else rejected.isError
            assert "Extra inputs are not permitted" in _text(rejected)

            checked = await client.call_tool("check_citations", {"answer": "x [3]"})
            assert json.loads(_text(checked))["invalid"] == [3]

            failed = await client.call_tool("ingest", {"text": "x"})
            assert "internal error (RuntimeError)" in _text(failed)
            assert "boom" not in _text(failed)

        # One client keeps one evidence ledger across its calls.
        assert len(used) == 3 and len({id(t) for t in used}) == 1
        assert used[0].ledger.items == []
        assert server._rag._graph_store.queries == []


class TestAuth:
    async def run_app(self, app, headers):
        sent: list[dict] = []

        async def send(message):
            sent.append(message)

        async def receive():
            return {"type": "http.request"}

        await app({"type": "http", "headers": headers}, receive, send)
        return sent

    async def test_bearer_guard(self):
        reached = []

        async def app(scope, receive, send):
            reached.append(scope)

        guarded = bearer_token_guard(app, "s3cret")
        denied = await self.run_app(guarded, [(b"authorization", b"Bearer wrong")])
        assert denied[0]["status"] == 401 and not reached
        assert (await self.run_app(guarded, []))[0]["status"] == 401
        await self.run_app(guarded, [(b"authorization", b"Bearer s3cret")])
        assert len(reached) == 1

    async def test_bearer_scheme_is_case_insensitive(self):
        reached = []

        async def app(scope, receive, send):
            reached.append(scope)

        guarded = bearer_token_guard(app, "s3cret")
        for scheme in (b"bearer", b"BEARER"):
            await self.run_app(guarded, [(b"authorization", scheme + b" " + b"s3cret")])
        denied = await self.run_app(guarded, [(b"authorization", b"bearer " + b"wrong")])
        assert len(reached) == 2 and denied[0]["status"] == 401

    async def test_guard_passes_non_http_scopes(self):
        reached = []

        async def app(scope, receive, send):
            reached.append(scope["type"])

        await bearer_token_guard(app, "t")({"type": "lifespan"}, None, None)
        assert reached == ["lifespan"]

    def test_guard_needs_a_token(self):
        with pytest.raises(ValueError):
            bearer_token_guard(lambda *a: None, "")  # type: ignore[arg-type]

    def test_sse_binding_rules(self):
        check_sse_binding("127.0.0.1", None)
        check_sse_binding("0.0.0.0", "token")
        with pytest.raises(ValueError, match="without an auth token"):
            check_sse_binding("0.0.0.0", None)

    def test_sse_tls_rules(self, tmp_path):
        cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
        cert.write_text("cert")
        key.write_text("key")
        check_sse_tls(None, None)
        check_sse_tls(str(cert), str(key))
        check_sse_tls(str(cert), None)  # a certificate file that holds its key
        with pytest.raises(ValueError, match="without its certificate"):
            check_sse_tls(None, str(key))
        with pytest.raises(ValueError, match=r"--ssl-keyfile '.*missing.pem' is not a file"):
            check_sse_tls(str(cert), str(tmp_path / "missing.pem"))


class TestSSETransport:
    """``_run_sse`` hands uvicorn the TLS files, and warns of plain HTTP off localhost."""

    @pytest.fixture
    def configs(self, server: GraphRAGMCPServer, monkeypatch) -> list[dict[str, Any]]:
        import sys

        seen: list[dict[str, Any]] = []

        class Server:
            def __init__(self, config: Any) -> None:
                pass

            async def serve(self) -> None:
                pass

        uvicorn = SimpleNamespace(Config=lambda app, **kw: seen.append(kw), Server=Server)
        monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)
        monkeypatch.setattr(server, "_sse_app", lambda *a, **kw: "app")
        return seen

    @pytest.fixture
    def tls(self, tmp_path) -> dict[str, str]:
        (tmp_path / "cert.pem").write_text("cert")
        (tmp_path / "key.pem").write_text("key")
        return {
            "ssl_certfile": str(tmp_path / "cert.pem"),
            "ssl_keyfile": str(tmp_path / "key.pem"),
        }

    async def test_plain_http_off_localhost_warns(self, server, configs, caplog):
        await server._run_sse(None, None, host="0.0.0.0", port=9000)
        assert configs[0]["ssl_certfile"] is None and configs[0]["ssl_keyfile"] is None
        assert "plain HTTP on '0.0.0.0'" in caplog.text
        assert "--ssl-certfile" in caplog.text

    async def test_https_off_localhost_does_not_warn(self, server, configs, tls, caplog):
        await server._run_sse(None, None, host="0.0.0.0", port=9000, **tls)
        assert configs == [{"host": "0.0.0.0", "port": 9000, "log_level": "info", **tls}]
        assert "plain HTTP" not in caplog.text

    async def test_plain_http_on_localhost_does_not_warn(self, server, configs, caplog):
        await server._run_sse(None, None, host="127.0.0.1", port=9000)
        assert configs and "plain HTTP" not in caplog.text

    async def test_a_key_without_its_certificate_is_refused(self, server, configs, tls):
        with pytest.raises(ValueError, match="without its certificate"):
            await server._run_sse(None, None, host="0.0.0.0", ssl_keyfile=tls["ssl_keyfile"])
        assert configs == []


class TestCLI:
    def test_build_rag_uses_the_right_constructor_arguments(self, monkeypatch):
        import graphrag_sdk.api.main as api_main
        import graphrag_sdk.core.providers as providers
        from graphrag_sdk.mcp import __main__ as cli

        seen: dict[str, Any] = {}
        monkeypatch.setenv("GRAPHRAG_MODEL", "openai/gpt-4o")
        monkeypatch.setenv("GRAPHRAG_EMBED_DIM", "3072")
        monkeypatch.setattr(api_main, "GraphRAG", lambda **kw: seen.update(kw) or "RAG")
        rag = cli._build_rag()
        assert rag == "RAG"
        assert isinstance(seen["llm"], providers.LiteLLM)
        assert seen["llm"].model_name == "openai/gpt-4o"
        assert "reasoning_effort" not in seen["llm"]._extra
        assert "allowed_openai_params" not in seen["llm"]._extra
        assert seen["embedder"].model_name == "text-embedding-3-small"
        assert seen["embedding_dimension"] == 3072
        assert seen["embedder"]._extra["dimensions"] == 3072

    def test_build_rag_uses_luna_for_an_unconfigured_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import graphrag_sdk.api.main as api_main
        from graphrag_sdk.mcp import __main__ as cli

        seen: dict[str, Any] = {}
        monkeypatch.delenv("GRAPHRAG_MODEL", raising=False)
        monkeypatch.setattr(api_main, "GraphRAG", lambda **kw: seen.update(kw) or "RAG")

        cli._build_rag()

        llm = seen["llm"]
        assert llm.model_name == "openai/gpt-6-luna"
        params = llm._completion_kwargs("Return the grounded answer as JSON")
        assert params["reasoning_effort"] == "none"
        assert params["allowed_openai_params"] == ["reasoning_effort"]
        assert params["temperature"] == 0.0

    def test_embedder_dimensions_are_left_to_the_model_by_default(self, monkeypatch):
        import graphrag_sdk.api.main as api_main
        from graphrag_sdk.mcp import __main__ as cli

        seen: dict[str, Any] = {}
        monkeypatch.delenv("GRAPHRAG_EMBED_DIM", raising=False)
        monkeypatch.setattr(api_main, "GraphRAG", lambda **kw: seen.update(kw) or "RAG")
        cli._build_rag()
        assert seen["embedding_dimension"] == 1536
        assert "dimensions" not in seen["embedder"]._extra

    def test_embedder_dimensions_are_not_sent_to_older_models(self, monkeypatch):
        import graphrag_sdk.api.main as api_main
        from graphrag_sdk.mcp import __main__ as cli

        seen: dict[str, Any] = {}
        monkeypatch.setenv("GRAPHRAG_EMBED_MODEL", "text-embedding-ada-002")
        monkeypatch.setenv("GRAPHRAG_EMBED_DIM", "1536")
        monkeypatch.delenv("GRAPHRAG_EMBED_SEND_DIMENSIONS", raising=False)
        monkeypatch.setattr(api_main, "GraphRAG", lambda **kw: seen.update(kw) or "RAG")
        cli._build_rag()
        assert seen["embedding_dimension"] == 1536
        assert "dimensions" not in seen["embedder"]._extra

    def test_large_embedding_model_defaults_to_its_native_dimension(self, monkeypatch):
        import graphrag_sdk.api.main as api_main
        from graphrag_sdk.mcp import __main__ as cli

        seen: dict[str, Any] = {}
        monkeypatch.setenv("GRAPHRAG_EMBED_MODEL", "text-embedding-3-large")
        monkeypatch.delenv("GRAPHRAG_EMBED_DIM", raising=False)
        monkeypatch.delenv("GRAPHRAG_EMBED_SEND_DIMENSIONS", raising=False)
        monkeypatch.setattr(api_main, "GraphRAG", lambda **kw: seen.update(kw) or "RAG")
        cli._build_rag()
        assert seen["embedding_dimension"] == 3072
        assert "dimensions" not in seen["embedder"]._extra

    def test_embedder_dimensions_can_be_sent_to_an_aliased_model(self, monkeypatch):
        import graphrag_sdk.api.main as api_main
        from graphrag_sdk.mcp import __main__ as cli

        seen: dict[str, Any] = {}
        monkeypatch.setenv("GRAPHRAG_EMBED_MODEL", "azure/my-embedding-deployment")
        monkeypatch.setenv("GRAPHRAG_EMBED_DIM", "256")
        monkeypatch.setenv("GRAPHRAG_EMBED_SEND_DIMENSIONS", "true")
        monkeypatch.setattr(api_main, "GraphRAG", lambda **kw: seen.update(kw) or "RAG")
        cli._build_rag()
        assert seen["embedding_dimension"] == 256
        assert seen["embedder"]._extra["dimensions"] == 256

    @pytest.mark.parametrize(
        ("env", "argv", "expected"),
        [
            ("TRUE ", [], True),
            ("on", [], True),
            ("y", [], True),
            ("0", [], False),
            ("", [], False),
            ("", ["--read-only"], True),
            ("yes", ["--no-read-only"], False),
        ],
    )
    def test_read_only_flag_and_environment(self, monkeypatch, env, argv, expected):
        from graphrag_sdk.mcp import __main__ as cli

        seen: dict[str, Any] = {}

        class FakeServer:
            def __init__(self, rag: Any, *, auth_token: Any, read_only: bool, **_: Any) -> None:
                seen["read_only"] = read_only

        def fake_run(coro: Any) -> None:
            coro.close()

        monkeypatch.setenv("GRAPHRAG_MCP_READ_ONLY", env)
        monkeypatch.setattr("sys.argv", ["graphrag-mcp", *argv])
        monkeypatch.setattr(cli, "_build_rag", lambda: "RAG")
        monkeypatch.setattr("graphrag_sdk.mcp.server.GraphRAGMCPServer", FakeServer)
        monkeypatch.setattr(cli.asyncio, "run", fake_run)
        cli.main()
        assert seen["read_only"] is expected

    @pytest.mark.parametrize("from_env", [False, True])
    def test_tls_files_reach_the_sse_server(self, monkeypatch, tmp_path, from_env):
        from graphrag_sdk.mcp import __main__ as cli

        cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
        cert.write_text("cert")
        key.write_text("key")
        seen: dict[str, Any] = {}

        class FakeServer:
            def __init__(self, rag: Any, **_: Any) -> None:
                pass

            async def run(self, transport: str, **kwargs: Any) -> None:
                seen.update(kwargs, transport=transport)

        class FakeRAG:
            async def __aenter__(self) -> FakeRAG:
                return self

            async def __aexit__(self, *exc: Any) -> None:
                pass

        argv = ["--transport", "sse", "--host", "0.0.0.0", "--token", "t"]
        if from_env:
            monkeypatch.setenv("GRAPHRAG_MCP_SSL_CERTFILE", str(cert))
            monkeypatch.setenv("GRAPHRAG_MCP_SSL_KEYFILE", str(key))
        else:
            argv += ["--ssl-certfile", str(cert), "--ssl-keyfile", str(key)]
        monkeypatch.setattr("sys.argv", ["graphrag-mcp", *argv])
        monkeypatch.setattr(cli, "_build_rag", FakeRAG)
        monkeypatch.setattr("graphrag_sdk.mcp.server.GraphRAGMCPServer", FakeServer)
        cli.main()
        assert seen == {
            "transport": "sse",
            "host": "0.0.0.0",
            "port": 8080,
            "ssl_certfile": str(cert),
            "ssl_keyfile": str(key),
        }

    def test_a_tls_key_without_its_certificate_stops_before_serving(self, monkeypatch, tmp_path):
        from graphrag_sdk.mcp import __main__ as cli

        (tmp_path / "key.pem").write_text("key")
        monkeypatch.delenv("GRAPHRAG_MCP_SSL_CERTFILE", raising=False)
        monkeypatch.setattr(
            "sys.argv",
            ["graphrag-mcp", "--transport", "sse", "--ssl-keyfile", str(tmp_path / "key.pem")],
        )
        monkeypatch.setattr(cli, "_build_rag", lambda: pytest.fail("built the graph"))
        with pytest.raises(SystemExit, match="without its certificate"):
            cli.main()

    @pytest.mark.parametrize(
        ("env", "argv", "expected"),
        [
            ({}, [], {}),
            (
                {},
                ["--max-connections", "5", "--max-concurrent-calls", "0"],
                {"max_connections": 5, "max_concurrent_calls": None},
            ),
            ({"GRAPHRAG_MCP_MAX_CONNECTIONS": "7"}, [], {"max_connections": 7}),
            (
                {"GRAPHRAG_MCP_MAX_CONCURRENT_CALLS": "7"},
                ["--max-concurrent-calls", "3"],
                {"max_concurrent_calls": 3},
            ),
            (
                {"GRAPHRAG_MCP_MAX_PENDING_MESSAGES": "9"},
                ["--max-message-bytes", "1000"],
                {"max_message_bytes": 1000, "max_pending_messages": 9},
            ),
            ({}, ["--max-pending-messages", "0"], {"max_pending_messages": None}),
        ],
    )
    def test_limits_reach_the_server(self, monkeypatch, env, argv, expected):
        from graphrag_sdk.mcp import __main__ as cli

        seen: dict[str, Any] = {}

        class FakeServer:
            def __init__(self, rag: Any, **kwargs: Any) -> None:
                seen.update(kwargs)

        for name in (
            "GRAPHRAG_MCP_MAX_CONNECTIONS",
            "GRAPHRAG_MCP_MAX_CONCURRENT_CALLS",
            "GRAPHRAG_MCP_MAX_MESSAGE_BYTES",
            "GRAPHRAG_MCP_MAX_PENDING_MESSAGES",
        ):
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr("sys.argv", ["graphrag-mcp", *argv])
        monkeypatch.setattr(cli, "_build_rag", lambda: "RAG")
        monkeypatch.setattr("graphrag_sdk.mcp.server.GraphRAGMCPServer", FakeServer)
        monkeypatch.setattr(cli.asyncio, "run", lambda coro: coro.close())
        cli.main()
        limits = {k: v for k, v in seen.items() if k.startswith(("max_c", "max_m", "max_p"))}
        assert limits == expected

    @pytest.mark.parametrize(
        ("env", "argv"),
        [({"GRAPHRAG_MCP_MAX_CONNECTIONS": "many"}, []), ({}, ["--max-concurrent-calls", "-1"])],
    )
    def test_a_bad_limit_stops_before_serving(self, monkeypatch, capsys, env, argv):
        from graphrag_sdk.mcp import __main__ as cli

        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr("sys.argv", ["graphrag-mcp", *argv])
        monkeypatch.setattr(cli, "_build_rag", lambda: pytest.fail("built the graph"))
        with pytest.raises(SystemExit):
            cli.main()
        assert "max-con" in capsys.readouterr().err


class TestSSESecurity:
    def test_loopback_server_gets_dns_rebinding_protection(self):
        pytest.importorskip("mcp.server.transport_security")
        from graphrag_sdk.mcp.server import sse_security_kwargs

        local = sse_security_kwargs("127.0.0.1", 8080)["security_settings"]
        assert local.enable_dns_rebinding_protection is True
        assert local.allowed_hosts == ["127.0.0.1:8080", "localhost:8080"]
        assert "http://localhost:8080" in local.allowed_origins
        assert "https://127.0.0.1:8080" in local.allowed_origins

    def test_ipv6_loopback_is_bracketed(self):
        pytest.importorskip("mcp.server.transport_security")
        from graphrag_sdk.mcp.server import sse_security_kwargs

        hosts = sse_security_kwargs("::1", 1)["security_settings"].allowed_hosts
        assert hosts[1] == "[::1]:1"

    def test_non_loopback_relies_on_the_bearer_token(self):
        from graphrag_sdk.mcp.server import sse_security_kwargs

        # Off loopback the bearer token protects the server; clients use any name.
        assert sse_security_kwargs("0.0.0.0", 8080) == {}


class TestSSEConnections:
    """Each SSE stream is its own connection, even for stateless mcp 2.x clients."""

    @asynccontextmanager
    async def serve(self, server: GraphRAGMCPServer):
        import socket

        uvicorn = pytest.importorskip("uvicorn")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        lowlevel = server._build_server()
        app = server._sse_app(
            lowlevel, lowlevel.create_initialization_options(), host="127.0.0.1", port=port
        )
        # log_config=None: uvicorn's loggers propagate, so caplog sees ASGI errors.
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None)
        http = uvicorn.Server(config)
        task = asyncio.create_task(http.serve())
        try:
            while not http.started:
                await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            http.should_exit = True
            await task

    @pytest.fixture
    def counted(self, server: GraphRAGMCPServer, monkeypatch) -> GraphRAGMCPServer:
        from graphrag_sdk.tools import graph_ops as ops

        async def graph_counts(store):
            return {"entities": 3, "relations": 0, "documents": 1, "chunks": 1}

        async def schema_counts(store):
            return {"Person": 3}, {}

        async def graph_exists(store):
            return True

        monkeypatch.setattr(ops, "graph_counts", graph_counts)
        monkeypatch.setattr(ops, "schema_counts", schema_counts)
        monkeypatch.setattr(ops, "graph_exists", graph_exists)
        return server

    async def test_clients_do_not_share_evidence(self, counted: GraphRAGMCPServer, caplog):
        from mcp import Client
        from mcp.client.session import ClientSession
        from mcp.client.sse import sse_client

        answer = {"answer": "The graph has 3 Person entities [1]."}
        async with self.serve(counted) as base:
            async with Client(sse_client(f"{base}/sse")) as a:
                async with Client(sse_client(f"{base}/sse")) as b:
                    assert json.loads(_text(await a.call_tool("status", {})))["n"] == 1
                    mine = json.loads(_text(await a.call_tool("check_citations", answer)))
                    theirs = json.loads(_text(await b.call_tool("check_citations", answer)))
            assert mine["grounded"] is True
            assert theirs["grounded"] is False and theirs["invalid"] == [1]
            # A client that opens with the classic initialize handshake works too.
            async with sse_client(f"{base}/sse") as (read, write):
                async with ClientSession(read, write) as c:
                    await c.initialize()
                    assert json.loads(_text(await c.call_tool("status", {})))["n"] == 1
            await asyncio.sleep(0.1)  # let the closed streams' handlers finish
        assert counted.toolkit.ledger.items == []
        assert not [r for r in caplog.records if r.exc_info or r.levelname == "ERROR"]

    async def test_connections_past_the_limit_are_answered_503(self, caplog):
        server = GraphRAGMCPServer(FakeRAG(), max_connections=2)

        async def stream(base: str) -> tuple[bytes, list[bytes], Any]:
            host, port = base.removeprefix("http://").split(":")
            reader, writer = await asyncio.open_connection(host, int(port))
            writer.write(f"GET /sse HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
            await writer.drain()
            status = (await reader.readline()).split()[1]
            headers = []
            while (line := await reader.readline()) not in (b"\r\n", b""):
                headers.append(line.strip().lower())
            return status, headers, writer

        async def open_count(n: int) -> None:
            for _ in range(200):
                if server._open_connections == n:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError(f"{server._open_connections} open, expected {n}")

        async with self.serve(server) as base:
            with caplog.at_level("WARNING", logger="graphrag_sdk.mcp.server"):
                first, second, third = [await stream(base) for _ in range(3)]
            assert [first[0], second[0], third[0]] == [b"200", b"200", b"503"]
            assert b"retry-after: 5" in third[1]
            assert "max_connections=2" in caplog.text
            await open_count(2)
            first[2].close()
            await open_count(1)  # a closed connection frees its place
            fourth = await stream(base)
            assert fourth[0] == b"200"
            for _, _, writer in (second, third, fourth):
                writer.close()
            await open_count(0)
        assert not [r for r in caplog.records if r.exc_info or r.levelname == "ERROR"]

    @staticmethod
    async def post(
        base: str,
        parts: list[bytes],
        *,
        length: int | None = None,
        chunked: bool = False,
        headers: dict[str, str] | None = None,
    ) -> tuple[Any, Any]:
        """Send a JSON message POST over a raw socket, its body in ``parts``
        (announcing ``length`` bytes when given), ``headers`` replacing or
        adding to its own; the reader and writer."""
        host, port = base.removeprefix("http://").split(":")
        reader, writer = await asyncio.open_connection(host, int(port))
        sent = {"Host": f"{host}:{port}", "Content-Type": "application/json", **(headers or {})}
        head = "POST /messages/ HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in sent.items())
        if chunked:
            head += "Transfer-Encoding: chunked\r\n"
            body = b"".join(b"%x\r\n%s\r\n" % (len(p), p) for p in parts) + b"0\r\n\r\n"
        else:
            head += f"Content-Length: {sum(map(len, parts)) if length is None else length}\r\n"
            body = b"".join(parts)
        writer.write(head.encode() + b"\r\n" + body)
        await writer.drain()
        return reader, writer

    @staticmethod
    async def answer(reader: Any) -> tuple[bytes, list[bytes]]:
        status = (await reader.readline()).split()[1]
        headers = []
        while (line := await reader.readline()) not in (b"\r\n", b""):
            headers.append(line.strip().lower())
        return status, headers

    @pytest.fixture
    def reached(self, monkeypatch) -> list[str]:
        """The message POSTs that reached the MCP transport."""
        from mcp.server.sse import SseServerTransport

        calls: list[str] = []
        original = SseServerTransport.handle_post_message

        async def recording(transport: Any, scope: Any, receive: Any, send: Any) -> None:
            calls.append(scope["method"])
            await original(transport, scope, receive, send)

        monkeypatch.setattr(SseServerTransport, "handle_post_message", recording)
        return calls

    async def test_an_oversized_message_is_refused_before_mcp_reads_it(self, reached, caplog):
        server = GraphRAGMCPServer(FakeRAG(), max_message_bytes=1000)
        async with self.serve(server) as base:
            with caplog.at_level("WARNING", logger="graphrag_sdk.mcp.server"):
                declared, _ = await self.post(base, [b"x" * 2000])
                assert (await self.answer(declared))[0] == b"413"
                # No Content-Length: counted as the chunks arrive.
                streamed, _ = await self.post(base, [b"x" * 600, b"x" * 600], chunked=True)
                assert (await self.answer(streamed))[0] == b"413"
            assert reached == []
            assert "max_message_bytes=1000" in caplog.text
            small, _ = await self.post(base, [b"{}"])  # beneath the limit: MCP answers it
            assert (await self.answer(small))[0] == b"400"
            assert reached == ["POST"]

    @pytest.mark.parametrize(
        ("headers", "status"),
        [
            ({"Host": "evil.example"}, b"421"),
            ({"Origin": "http://evil.example"}, b"403"),
            ({"Content-Type": "text/plain"}, b"400"),
        ],
    )
    async def test_a_message_the_transport_refuses_is_answered_before_its_body(
        self, reached, headers, status
    ):
        """A rebound Host or Origin, or a body that is not JSON, is refused
        from its headers: it takes no place and none of its body is read."""
        server = GraphRAGMCPServer(FakeRAG(), max_pending_messages=1)
        async with self.serve(server) as base:
            start = time.monotonic()
            # 1 byte of 100 sent: the answer cannot wait for the rest.
            refused, writer = await self.post(base, [b"{"], length=100, headers=headers)
            assert (await self.answer(refused))[0] == status
            assert time.monotonic() - start < 10 and server._message_limits.pending == 0
            fine, _ = await self.post(base, [b"{}"])  # the one place is still free
            assert (await self.answer(fine))[0] == b"400"  # MCP read it: no session
            writer.close()
        assert reached == ["POST"]

    @pytest.mark.parametrize("limit", [6 * 2**20, None])
    async def test_a_message_within_a_raised_limit_reaches_mcp(self, reached, limit):
        """The transport's own cap (4 MiB in mcp 2.3) follows max_message_bytes."""
        server = GraphRAGMCPServer(FakeRAG(), max_message_bytes=limit)
        async with self.serve(server) as base:
            big, writer = await self.post(base, [b"x" * (5 * 2**20)])
            assert (await self.answer(big))[0] == b"400"  # MCP read it: no session
            writer.close()
        assert reached == ["POST"]

    @pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
    async def test_only_a_post_is_allowed_on_the_message_endpoint(self, reached, method):
        """Another method is 405 with Allow: POST, as the transport answers it,
        not 400 from the header check made for a POST."""
        server = GraphRAGMCPServer(FakeRAG())
        async with self.serve(server) as base:
            host, port = base.removeprefix("http://").split(":")
            reader, writer = await asyncio.open_connection(host, int(port))
            writer.write(f"{method} /messages/ HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
            await writer.drain()
            status, headers = await self.answer(reader)
            writer.close()
        assert status == b"405" and b"allow: post" in headers
        assert reached == []

    async def test_a_body_sent_a_byte_at_a_time_takes_its_size_in_memory(self):
        """A million one-byte pieces held as a list took 90 MiB for 1 MiB."""
        import tracemalloc

        from graphrag_sdk.mcp.server import _MessageLimits

        size = 256 * 1024
        got: list[int] = []

        async def app(scope: Any, receive: Any, send: Any) -> None:
            got.append(len((await receive())["body"]))
            await send({"type": "http.response.start", "status": 202, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        async def deliver(pieces: int) -> None:
            limits = _MessageLimits(app, max_bytes=2**20, max_pending=4, read_seconds=60)
            step = size // pieces
            left = pieces

            async def receive() -> dict[str, Any]:
                nonlocal left
                left -= 1
                return {"type": "http.request", "body": b"x" * step, "more_body": left > 0}

            async def send(message: Any) -> None:
                pass

            scope = {"type": "http", "method": "POST", "path": "/messages/", "headers": []}
            await limits(scope, receive, send)

        await deliver(1)  # imports and first-call state before the trace
        if tracemalloc.is_tracing():
            pytest.skip("a trace is already running")
        tracemalloc.start()
        try:
            await deliver(size)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert got == [size, size]
        assert peak < 4 * size  # 22 MiB as a list of the pieces

    async def test_a_message_body_that_arrives_too_slowly_is_408(self, reached, monkeypatch):
        from graphrag_sdk.mcp import server as mcp_server

        monkeypatch.setattr(mcp_server, "MESSAGE_READ_SECONDS", 0.5)
        server = GraphRAGMCPServer(FakeRAG())
        async with self.serve(server) as base:
            start = time.monotonic()
            reader, writer = await self.post(base, [b"{"], length=100)  # 1 of 100 bytes
            assert (await self.answer(reader))[0] == b"408"
            assert time.monotonic() - start < 10
            writer.close()
        assert reached == []

    async def test_messages_past_the_pending_limit_are_503(self, reached, caplog):
        server = GraphRAGMCPServer(FakeRAG(), max_pending_messages=2)

        async def pending(n: int) -> None:
            for _ in range(200):
                if server._message_limits.pending == n:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError(f"{server._message_limits.pending} pending, expected {n}")

        async with self.serve(server) as base:
            # Two bodies that never finish hold both places.
            slow = [await self.post(base, [b"{"], length=100) for _ in range(2)]
            await pending(2)
            with caplog.at_level("WARNING", logger="graphrag_sdk.mcp.server"):
                third, _ = await self.post(base, [b"{}"])
                status, headers = await self.answer(third)
            assert status == b"503" and b"retry-after: 5" in headers
            assert "max_pending_messages=2" in caplog.text
            for _, writer in slow:
                writer.close()
            await pending(0)  # a client that leaves frees its place
            fourth, _ = await self.post(base, [b"{}"])
            assert (await self.answer(fourth))[0] == b"400"  # reached MCP
        assert reached == ["POST"]

    async def test_messages_within_the_limits_work(self, counted: GraphRAGMCPServer):
        from mcp import Client
        from mcp.client.sse import sse_client

        counted._max_message_bytes = 4096
        counted._max_pending_messages = 1
        async with self.serve(counted) as base:
            async with Client(sse_client(f"{base}/sse")) as client:
                numbers = [
                    json.loads(_text(await client.call_tool("status", {})))["n"] for _ in range(3)
                ]
            assert numbers == [1, 2, 3]  # each call's evidence is numbered after the last

    async def test_a_rejected_host_is_answered_without_a_traceback(self, server, caplog):
        async with self.serve(server) as base:
            host, port = base.removeprefix("http://").split(":")
            with caplog.at_level("DEBUG"):
                reader, writer = await asyncio.open_connection(host, int(port))
                request = b"GET /sse HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n"
                writer.write(request)
                await writer.drain()
                status_line = await reader.readline()
                writer.close()
                await writer.wait_closed()
            await asyncio.sleep(0.1)  # let the handler finish
        assert status_line.split()[1] == b"421"
        assert not [r for r in caplog.records if r.exc_info or r.levelname == "ERROR"]


def test_the_all_extra_installs_the_mcp_server():
    from pathlib import Path

    tomllib = pytest.importorskip("tomllib")
    extras = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    assert set(extras["mcp"]) <= set(extras["all"])
    # CI installs the dev extra; without mcp these tests would be skipped.
    mcp_spec = next(r for r in extras["mcp"] if r.startswith("mcp"))
    assert mcp_spec in extras["dev"]
