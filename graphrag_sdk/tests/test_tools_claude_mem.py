"""Hermetic loopback HTTP tests for graphrag_sdk.tools.claude_mem."""

from __future__ import annotations

import hashlib
import gzip
import json
import sys
import threading
import zlib
import time
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import pytest

from graphrag_sdk.tools import (
    CLAUDE_MEM_MCP_PRESETS,
    ClaudeMemClient,
    ClaudeMemConfig,
    ClaudeMemError,
    ClaudeMemMemory,
)
from graphrag_sdk.tools.claude_mem import (
    DEFAULT_WORKER_URL,
    REDACTED_MARKER,
    REDACTED_PRIVATE_KEY_MARKER,
    USER_AGENT,
    ClaudeMemObservation,
    ClaudeMemRecallResult,
    extract_timeline_ids,
    redact_payload,
    redact_private_tags,
    redact_secrets,
    redact_text,
    resolve_project,
    validate_worker_url,
)


class _MockWorkerState:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.routes: dict[str, Any] = {}
        self.raw_handlers: dict[str, Any] = {}


def _start_mock_worker() -> tuple[ThreadingHTTPServer, str, _MockWorkerState]:
    state = _MockWorkerState()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _handle(self, method: str) -> None:
            parsed = urlsplit(self.path)
            length = int(self.headers.get("Content-Length") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b""
            body_json: Any = None
            if raw_body:
                try:
                    body_json = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    body_json = raw_body.decode("utf-8", errors="replace")

            headers_lower = {k.lower(): v for k, v in self.headers.items()}
            state.requests.append(
                {
                    "method": method,
                    "path": parsed.path,
                    "query": parse_qs(parsed.query, keep_blank_values=True),
                    "headers": headers_lower,
                    "body": body_json,
                }
            )

            raw_fn = state.raw_handlers.get(parsed.path)
            if raw_fn is not None:
                raw_fn(self, method, parsed, body_json)
                return

            spec = state.routes.get(parsed.path)
            if callable(spec):
                spec = spec(method, parsed, body_json, headers_lower)

            if spec is None:
                status, payload = 404, {"error": "not found"}
            else:
                status, payload = spec

            if isinstance(payload, bytes):
                data = payload
            else:
                data = json.dumps(payload).encode("utf-8")

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}", state


# ── URL, Project & Header Validation ─────────────────────────────


def test_validate_worker_url_loopback_only() -> None:
    assert validate_worker_url("http://127.0.0.1:37777/") == DEFAULT_WORKER_URL
    assert validate_worker_url("http://localhost:37777") == "http://localhost:37777"
    assert validate_worker_url("http://[::1]:37777") == "http://[::1]:37777"

    for bad in (
        "",
        "   ",
        "ftp://127.0.0.1:37777",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:37777",
        "http://127.0.0.1:37777?x=1",
        "http://127.0.0.1:37777#frag",
        "http://127.0.0.1:37777/sub",
        "http://localhost:37777/api",
        "http://127.0.0.1%2eexample.com:37777",
        "http://example.com:37777",
        "http://169.254.169.254:37777",
        "http://0.0.0.0:37777",
        "http://127.0.0.1:37777\r\nX-Injected: 1",
    ):
        with pytest.raises(ClaudeMemError):
            validate_worker_url(bad)

    assert (
        validate_worker_url("https://cmem.example.org:8443", allow_remote=True)
        == "https://cmem.example.org:8443"
    )
    assert (
        validate_worker_url(
            "https://cmem.example.org:8443", allow_remote=True, has_credentials=True
        )
        == "https://cmem.example.org:8443"
    )
    # Remote workers MUST unconditionally use https:// (with or without credentials) and reject non-empty paths
    with pytest.raises(ClaudeMemError):
        validate_worker_url("http://example.com:37777", allow_remote=True)
    with pytest.raises(ClaudeMemError):
        validate_worker_url("https://example.com:37777/sub", allow_remote=True)
    # Credentialed non-loopback HTTP MUST be rejected; local loopback HTTP with token stays allowed
    with pytest.raises(ClaudeMemError):
        validate_worker_url("http://worker.example:37777", allow_remote=True, has_credentials=True)
    with pytest.raises(ClaudeMemError):
        ClaudeMemConfig(
            worker_url="http://worker.example:37777",
            allow_remote=True,
            token="secret-tok",
            project="p",
        )
    local_with_tok = ClaudeMemConfig(
        worker_url="http://127.0.0.1:37777",
        token="secret-tok",
        project="p",
    )
    assert local_with_tok.worker_url == "http://127.0.0.1:37777"
    remote_https_with_tok = ClaudeMemConfig(
        worker_url="https://worker.example:37777",
        allow_remote=True,
        token="secret-tok",
        project="p",
    )
    assert remote_https_with_tok.worker_url == "https://worker.example:37777"


def test_resolve_project_fail_closed_and_path_hash(tmp_path: Path) -> None:
    with pytest.raises(ClaudeMemError):
        resolve_project(None)
    with pytest.raises(ClaudeMemError):
        resolve_project("")
    with pytest.raises(ClaudeMemError):
        resolve_project("   ")
    with pytest.raises(ClaudeMemError):
        resolve_project("proj\nbad")
    with pytest.raises(ClaudeMemError):
        resolve_project("proj\rbad")

    assert resolve_project("  alpha-repo  ") == "alpha-repo"

    workspace = tmp_path / "my-app"
    workspace.mkdir()
    expected_hash = hashlib.sha256(str(workspace.resolve()).encode("utf-8")).hexdigest()[:8]
    derived = resolve_project(project_dir=workspace)
    assert derived == f"my-app-{expected_hash}"

    client = ClaudeMemClient(ClaudeMemConfig())
    with pytest.raises(ClaudeMemError):
        client.search_sync("anything")


def test_token_rejects_control_characters() -> None:
    with pytest.raises(ClaudeMemError):
        ClaudeMemConfig(project="p", token="tok\r\nInjected: yes")
    with pytest.raises(ClaudeMemError):
        ClaudeMemConfig(project="p", token="tok\x00bad")


def test_mcp_presets_are_pinned() -> None:
    assert CLAUDE_MEM_MCP_PRESETS["local"] == {
        "command": "npx",
        "args": ["-y", "claude-mem@17.18.1", "mcp"],
    }
    assert CLAUDE_MEM_MCP_PRESETS["hosted"]["url"] == "https://cmem.ai/api/mcp"
    assert CLAUDE_MEM_MCP_PRESETS["hosted"]["auth"]["kind"] == "oauth"


# ── Privacy & Secret Redaction ───────────────────────────────────


def test_private_tag_redaction_nested_stray_unclosed_and_linear_time() -> None:
    # Nested innermost-first + case-insensitive
    assert (
        redact_private_tags("keep <PRIVATE>a <private>b</private> c</PRIVATE> end") == "keep  end"
    )

    # Reconstructed opener from stray </private> inside tag prefix
    reconstructed = "ok <pri</private>vate>SECRET</private>"
    assert "SECRET" not in redact_private_tags(reconstructed)
    assert redact_private_tags(reconstructed) == "ok "

    reconstructed_nested = "ok <pri<private>mid</private>vate>SECRET</private> tail"
    assert redact_private_tags(reconstructed_nested) == "ok  tail"

    # Unclosed <private... to EOF
    assert redact_private_tags("visible <private attr='1'>hidden secret") == "visible "
    assert redact_private_tags("visible <private incomplete") == "visible "
    # Unrelated tag prefix stays intact
    assert redact_private_tags("<privateer>safe</privateer>") == "<privateer>safe</privateer>"

    # Linear-time safety on 50,000 malformed <private prefixes
    malformed = "<private " * 50_000
    t0 = time.perf_counter()
    out = redact_private_tags(malformed)
    elapsed = time.perf_counter() - t0
    assert out == ""
    assert elapsed < 0.5

    # Linear-time safety on quadratic reconstruction attack pattern
    n = 10_000
    reconstruct_attack = "<pri" * n + "<private>x</private>" + "vate>x</private>" * n
    t1 = time.perf_counter()
    assert redact_private_tags(reconstruct_attack) == ""
    assert time.perf_counter() - t1 < 0.5

    # Nested reconstruction inside an outer <private> block & Unicode case-expansion
    nested_outer = (
        "<private>outer <pri<private>mid</private>vate>inner</private> still_outer</private> tail"
    )
    assert redact_private_tags(nested_outer) == " tail"
    # Reconstructed closer inside an original private scope MUST NOT leak SECRET
    assert redact_private_tags("<private></pri<private>x</private>vate>SECRET</private>") == ""
    assert (
        redact_private_tags(
            "<private><pri<private>x</private>vate>INNER</private>OUTER</private> safe"
        )
        == " safe"
    )
    assert redact_private_tags('keep <private reason="x<y">SECRET</private> end') == "keep  end"
    assert redact_private_tags("İ<private>SECRET</private>") == "İ"

    # Runtime mutation of cfg.token / cfg.worker_url cannot bypass remote https:// rule
    mutated_cfg = ClaudeMemConfig(
        worker_url="https://worker.example:37777",
        allow_remote=True,
        project="p",
    )
    mutated_cfg.worker_url = "http://worker.example:37777"
    mutated_cfg.token = "runtime-secret"
    with pytest.raises(ClaudeMemError, match="https://"):
        ClaudeMemClient(mutated_cfg).search_sync("anything")

    # Explicit None snapshot in _build_headers MUST NOT fall back to a later mutated cfg.token
    snap_cfg = ClaudeMemConfig(
        worker_url="https://worker.example:37777",
        allow_remote=True,
        project="p",
    )
    snap_client = ClaudeMemClient(snap_cfg)
    snap_cfg.token = "raced-secret"
    snap_headers = snap_client._build_headers(include_auth=True, has_body=False, token=None)
    assert "X-Claude-Mem-Token" not in snap_headers
    assert "Authorization" not in snap_headers


def test_secret_and_recursive_payload_redaction() -> None:
    sample = (
        "auth: bearer tok_abc123.xyz "
        "md: _sk-proj1234567890_ "
        "gh: ghp_1234567890abcdef "
        "pat: github_pat_11ABCDEFGHIJ123456 "
        "goog: AIzaSyDummyKey123456 "
        "aws: AKIAIOSFODNN7EXAMPLE "
        "slack: xoxb-12345678-abcdef"
    )
    redacted = redact_secrets(sample)
    for leaked in (
        "tok_abc123.xyz",
        "sk-proj1234567890",
        "ghp_1234567890abcdef",
        "github_pat_11ABCDEFGHIJ123456",
        "AIzaSyDummyKey123456",
        "AKIAIOSFODNN7EXAMPLE",
        "xoxb-12345678-abcdef",
    ):
        assert leaked not in redacted
    assert f"_{REDACTED_MARKER}_" in redacted

    pem = (
        "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecret\n"
        "-----END RSA PRIVATE KEY-----\nafter"
    )
    pem_out = redact_secrets(pem)
    assert "MIIEpAIBAAKCAQEAsecret" not in pem_out
    assert REDACTED_PRIVATE_KEY_MARKER in pem_out
    assert "before" in pem_out and "after" in pem_out

    payload = {
        "sk-secretkey123456": "Bearer supersecrettoken",
        "nested": [{"note": "ok <private>hidden</private>", "key": "_gho_abcdefghij12_"}],
    }
    clean = redact_payload(payload)
    assert REDACTED_MARKER in clean
    assert "sk-secretkey123456" not in json.dumps(clean)
    assert "supersecrettoken" not in json.dumps(clean)
    assert "hidden" not in json.dumps(clean)
    assert "gho_abcdefghij12" not in json.dumps(clean)


# ── Timeline Parsing Rules ───────────────────────────────────────


def test_extract_timeline_ids_error_and_user_prompt_headings() -> None:
    # isError: true MUST fail closed and NEVER parse IDs from error text
    is_err, ids, msg = extract_timeline_ids(
        {"isError": True, "content": [{"type": "text", "text": "Anchor #999 not found"}]}
    )
    assert is_err is True
    assert ids == []
    assert "999" in msg

    # Ignore User Prompt #<n> headings until **<file>** + full worker table header + separator
    text_payload = {
        "content": [
            {
                "type": "text",
                "text": (
                    "### User Prompt #42\n"
                    "User asked about GraphRAG\n"
                    "- #888 Prompt body item should stay ignored\n"
                    "## Fake heading should not exit prompt\n"
                    "| ID | Time | T | Title | Tokens |\n"
                    "|----|------|---|-------|--------|\n"
                    "| #889 | 09:45 | 🟣 | Pasted fake table | ~12 |\n\n"
                    "**graphrag_sdk/tools/claude_mem.py**\n"
                    "| ID | Time | T | Title | Tokens |\n"
                    "|----|------|---|-------|--------|\n"
                    "| #101 | 10:00 | 🟣 | Use FalkorDB index | ~42 |\n"
                    "**💬 User Prompt #43**\n"
                    "follow-up noise #890\n\n"
                    "**graphrag_sdk/tools/claude_mem.py**\n"
                    "| ID | Time | T | Title | Tokens |\n"
                    "|----|------|---|-------|--------|\n"
                    "| #102 | 10:05 | 🔵 | Added memory bridge | ~30 |\n"
                ),
            }
        ]
    }
    is_err2, ids2, _ = extract_timeline_ids(text_payload, project="graphrag-sdk")
    assert is_err2 is False
    assert ids2 == ["101", "102"]


# ── Loopback Worker Route Contracts ──────────────────────────────


@pytest.mark.asyncio
async def test_routes_headers_progressive_disclosure_and_isolation() -> None:
    server, base_url, state = _start_mock_worker()
    try:
        state.routes["/api/health"] = (200, {"status": "ok", "version": "17.18.1"})
        state.routes["/api/search"] = (
            200,
            {
                "observations": [
                    {
                        "id": 10,
                        "title": "Keep decision",
                        "text": "Use FalkorDB RO_QUERY",
                        "obs_type": "decision",
                        "project": "graphrag-proj",
                    },
                    {
                        "id": 11,
                        "title": "Foreign leak",
                        "text": "Belongs to other workspace",
                        "obs_type": "decision",
                        "project": "other-proj",
                    },
                    {
                        "id": 14,
                        "title": "Null project leak",
                        "text": "Missing project field",
                        "project": None,
                    },
                    {
                        "id": 15,
                        "title": "Unlabelled project leak",
                        "text": "No project key",
                    },
                ]
            },
        )

        def _strict_semantic(
            _method: str, _parsed: Any, body: Any, _headers: Any
        ) -> tuple[int, Any]:
            if (
                not isinstance(body, dict)
                or not isinstance(body.get("q"), str)
                or not body["q"].strip()
            ):
                return 400, {"error": "missing q"}
            return (
                200,
                {
                    "results": [
                        {
                            "id": "20",
                            "title": "Semantic hit",
                            "text": "Graph ontology rule",
                            "project": "graphrag-proj",
                        },
                        {
                            "id": "21",
                            "title": "Foreign semantic",
                            "text": "Should be filtered",
                            "project": "other-proj",
                        },
                    ]
                },
            )

        state.routes["/api/context/semantic"] = _strict_semantic
        state.routes["/api/timeline"] = (
            200,
            {
                "observations": [
                    {"id": 10, "project": "graphrag-proj"},
                    {"id": 12, "project": "graphrag-proj"},
                    {"id": 99, "project": "other-proj"},
                ],
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "### User Prompt #777\n"
                            "- #888 Prompt noise\n\n"
                            "**graphrag_sdk/tools/claude_mem.py**\n"
                            "| ID | Time | T | Title | Tokens |\n"
                            "|----|------|---|-------|--------|\n"
                            "| #13 | 10:10 | 🐛 | Guarded | ~20 |\n"
                        ),
                    },
                ],
            },
        )
        # Raw JSON list shape on /api/observations/batch
        state.routes["/api/observations/batch"] = (
            200,
            [
                {
                    "id": 10,
                    "title": "Decision 10",
                    "text": "Full observation 10",
                    "project": "graphrag-proj",
                },
                {
                    "id": 12,
                    "title": "Neighbor 12",
                    "text": "Full observation 12",
                    "project": "graphrag-proj",
                },
                {
                    "id": 99,
                    "title": "Wrong project",
                    "text": "Should be filtered out",
                    "project": "other-proj",
                },
            ],
        )

        client = ClaudeMemClient(
            worker_url=base_url,
            project="graphrag-proj",
            token="secret-worker-token",
        )

        # 1. /api/health MUST NOT carry auth headers
        health = await client.health()
        assert health.ok is True
        assert health.offline is False
        health_req = state.requests[-1]
        assert health_req["headers"]["user-agent"] == USER_AGENT
        assert "x-claude-mem-token" not in health_req["headers"]
        assert "authorization" not in health_req["headers"]
        assert "origin" not in health_req["headers"]
        assert "referer" not in health_req["headers"]
        assert not any(k.startswith("sec-fetch-") for k in health_req["headers"])

        # 2. /api/search?format=json maps obs_type, type, project
        search_res = await client.search(
            "FalkorDB",
            obs_type="decision",
            result_type="observations",
            limit=5,
        )
        assert search_res.ok is True
        assert [o.id for o in search_res.items] == ["10"]
        s_req = state.requests[-1]
        assert s_req["path"] == "/api/search"
        assert s_req["query"]["format"] == ["json"]
        assert s_req["query"]["obs_type"] == ["decision"]
        assert s_req["query"]["type"] == ["observations"]
        assert s_req["query"]["project"] == ["graphrag-proj"]
        assert s_req["headers"]["x-claude-mem-token"] == "secret-worker-token"
        assert s_req["headers"]["authorization"] == "Bearer secret-worker-token"

        # 3. /api/context/semantic gated by len(query.strip()) >= 20
        for short_query in ("ab", "ontology rule"):
            short_res = await client.semantic_context(short_query)
            assert short_res.used_semantic is False
            assert state.requests[-1]["path"] == "/api/search"

        before_no_fb = len(state.requests)
        no_fb_res = client.semantic_context_sync("ontology rule", fallback_to_search=False)
        assert no_fb_res.ok is True
        assert no_fb_res.used_semantic is False
        assert no_fb_res.items == []
        assert len(state.requests) == before_no_fb

        blank_res = await client.semantic_context("  ")
        assert blank_res.ok is True
        assert blank_res.items == []
        assert len(state.requests) == before_no_fb  # no new request sent

        sem_res = await client.semantic_context("graphrag ontology rule query")
        assert sem_res.ok is True
        assert sem_res.used_semantic is True
        assert [o.id for o in sem_res.items] == ["20"]
        assert state.requests[-1]["path"] == "/api/context/semantic"

        # 3a. Semantic {context, count} payload surfaces context + observation_ids & feeds recall
        state.routes["/api/context/semantic"] = (
            200,
            {
                "context": (
                    "## Relevant Past Work\n- #10 Keep decision\n"
                    "### User Prompt #999\n- #888 Prompt noise\n\n"
                    "**graphrag_sdk/tools/claude_mem.py**\n"
                    "| ID | Time | T | Title | Tokens |\n"
                    "|----|------|---|-------|--------|\n"
                    "| #12 | 10:05 | 🔵 | Neighbor | ~20 |"
                ),
                "count": 2,
            },
        )
        sem_ctx = await client.semantic_context("graphrag ontology query")
        assert sem_ctx.ok is True
        assert "Keep decision" in sem_ctx.context
        assert sem_ctx.observation_ids == ["10", "12"]
        assert "Keep decision" in sem_ctx.to_llm_text(max_chars=500)

        ctx_sem_recall = await ClaudeMemMemory(client).recall_context(
            "graphrag ontology query", use_semantic=True, max_chars=500
        )
        assert "Full observation 10" in ctx_sem_recall or "Dict shape" in ctx_sem_recall

        # 3b. Unparsed semantic context (no #id) still renders context text via recall_context
        state.routes["/api/context/semantic"] = (
            200,
            {"context": "Use FalkorDB RO_QUERY for read-only traversals", "count": 1},
        )
        sem_plain = await ClaudeMemMemory(client).recall_context(
            "read-only traversals", use_semantic=True, max_chars=500
        )
        assert "RO_QUERY" in sem_plain

        # 3c. Long (9000-char) semantic context truncates to budget rather than being omitted
        long_ctx = "EXCERPT_START " + ("x" * 9000)
        state.routes["/api/context/semantic"] = (200, {"context": long_ctx, "count": 1})
        sem_long = await client.semantic_context("graphrag long context query")
        rendered_search = sem_long.to_llm_text(max_chars=500)
        assert len(rendered_search) <= 500
        assert "EXCERPT_START" in rendered_search
        rendered_recall = await ClaudeMemMemory(client).recall_context(
            "graphrag long context query", use_semantic=True, max_chars=4000
        )
        assert len(rendered_recall) <= 4000
        assert "EXCERPT_START" in rendered_recall

        # Mixed-section recall where Memories and Semantic Context share max_chars
        # keeps both rendered memory items and a semantic excerpt
        mixed_tight = ClaudeMemRecallResult(
            ok=True,
            project="graphrag-proj",
            query="graphrag mixed budget",
            observations=[
                ClaudeMemObservation(
                    id="10",
                    project="graphrag-proj",
                    title="Short decision",
                    text="M" * 40,
                    obs_type="decision",
                )
            ],
            semantic_context=long_ctx,
            used_semantic=True,
        ).to_llm_text(max_chars=344)
        assert len(mixed_tight) <= 344
        assert "Memories" in mixed_tight
        assert "#10 [decision] Short decision" in mixed_tight
        assert "Semantic Context" in mixed_tight
        assert "EXCERPT_START" in mixed_tight

        mixed_long_mem = ClaudeMemRecallResult(
            ok=True,
            project="graphrag-proj",
            query="graphrag mixed budget",
            observations=[
                ClaudeMemObservation(
                    id="10",
                    project="graphrag-proj",
                    title="Long decision",
                    text="M" * 240,
                    obs_type="decision",
                )
            ],
            semantic_context=long_ctx,
            used_semantic=True,
        ).to_llm_text(max_chars=700)
        assert len(mixed_long_mem) <= 700
        assert "#10 [decision] Long decision" in mixed_long_mem
        assert "Semantic Context" in mixed_long_mem
        assert "EXCERPT_START" in mixed_long_mem

        many_memories = ClaudeMemRecallResult(
            ok=True,
            project="graphrag-proj",
            query="graphrag limit 20 budget",
            observations=[
                ClaudeMemObservation(
                    id=str(i),
                    project="graphrag-proj",
                    title=f"Decision {i}",
                    text="M" * 240,
                    obs_type="decision",
                )
                for i in range(20)
            ],
            semantic_context=long_ctx,
            used_semantic=True,
        ).to_llm_text(max_chars=4000)
        assert len(many_memories) <= 4000
        assert "Memories" in many_memories
        assert "#0 [decision] Decision 0" in many_memories
        assert "Semantic Context" in many_memories
        assert "EXCERPT_START" in many_memories
        state.routes["/api/context/semantic"] = _strict_semantic

        # 4. /api/timeline enforces anchor XOR query & filters User Prompt #n
        with pytest.raises(ClaudeMemError):
            await client.timeline()
        with pytest.raises(ClaudeMemError):
            await client.timeline(anchor="10", query="FalkorDB")

        tl_res = await client.timeline(anchor="10")
        assert tl_res.ok is True
        assert tl_res.observation_ids == ["10", "12", "13"]
        assert "777" not in tl_res.observation_ids
        assert "99" not in tl_res.observation_ids
        tl_req = state.requests[-1]
        assert "anchor" in tl_req["query"] and "query" not in tl_req["query"]

        # 5. /api/observations/batch always sends countAccess=False & supports list + dict shapes
        batch = await client.get_observations_batch(["10", "12"])
        assert [b.id for b in batch] == ["10", "12"]
        assert state.requests[-1]["body"]["countAccess"] is False

        state.routes["/api/observations/batch"] = (
            200,
            {"observations": [{"id": "10", "text": "Dict shape", "project": "graphrag-proj"}]},
        )
        batch_dict = await client.get_observations_batch(["10"])
        assert [b.id for b in batch_dict] == ["10"]

        # 6. Full 3-step progressive disclosure via ClaudeMemMemory
        memory = ClaudeMemMemory(client)
        ctx = await memory.recall_context("FalkorDB", max_chars=500)
        assert "Dict shape" in ctx
        assert len(ctx) <= 500
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_save_memory_opt_in_redaction_and_refusals() -> None:
    server, base_url, state = _start_mock_worker()
    try:

        def _strict_save(_method: str, _parsed: Any, body: Any, _headers: Any) -> tuple[int, Any]:
            allowed_keys = {"text", "title", "project", "metadata", "cwd"}
            if not isinstance(body, dict) or not set(body).issubset(allowed_keys):
                extra = (
                    sorted(set(body) - allowed_keys) if isinstance(body, dict) else ["<non-dict>"]
                )
                return 400, {"error": f"Unexpected top-level keys: {extra}"}
            return 200, {"success": True, "id": "obs-55"}

        state.routes["/api/memory/save"] = _strict_save

        # Default allow_save=False -> zero network calls (even without configured project)
        no_proj_client = ClaudeMemClient(worker_url=base_url)
        no_proj_denied = await ClaudeMemMemory(no_proj_client).remember("Should not send")
        assert no_proj_denied.ok is False
        assert no_proj_denied.saved is False
        assert no_proj_denied.skipped is True
        assert state.requests == []

        read_only_client = ClaudeMemClient(worker_url=base_url, project="graphrag-proj")
        denied = await read_only_client.save_memory("Should not send")
        assert denied.saved is False
        assert denied.skipped is True
        assert state.requests == []

        # Opt-in allow_save=True
        writer = ClaudeMemClient(
            worker_url=base_url,
            project="graphrag-proj",
            allow_save=True,
        )

        # Empty after redaction -> skipped without network call
        empty_after = await writer.save_memory("<private>everything hidden</private>   ")
        assert empty_after.ok is True
        assert empty_after.saved is False
        assert empty_after.skipped is True
        assert state.requests == []

        # Secret + nested private tag scrubbed before POST /api/memory/save
        saved = await writer.save_memory(
            "Kept note <private>secret</private> token _sk-1234567890ab_",
            title="Title Bearer mysecrettok",
            metadata={"ghp_1234567890ab": "<private>drop</private>kept"},
        )
        assert saved.ok is True
        assert saved.saved is True
        assert saved.id == "obs-55"
        sent = state.requests[-1]
        assert sent["path"] == "/api/memory/save"
        sent_dump = json.dumps(sent["body"])
        assert "secret" not in sent_dump
        assert "sk-1234567890ab" not in sent_dump
        assert "mysecrettok" not in sent_dump
        assert "ghp_1234567890ab" not in sent_dump
        assert "Kept note" in sent["body"]["text"]

        # Worker 2xx refusal with success: false or saved: false
        state.routes["/api/memory/save"] = (200, {"success": False, "error": "quota"})
        refused1 = await writer.save_memory("valid text")
        assert refused1.ok is False
        assert refused1.saved is False

        state.routes["/api/memory/save"] = (200, {"saved": False, "reason": "filtered"})
        refused2 = await writer.save_memory("valid text")
        assert refused2.ok is False
        assert refused2.saved is False
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_redirect_proxy_incomplete_read_oversized_and_offline_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, base_url, state = _start_mock_worker()
    try:
        # Ensure proxy env vars are ignored via ProxyHandler({})
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")

        # 302 redirect must be refused, not followed
        def redirect_handler(handler: BaseHTTPRequestHandler, *_args: Any) -> None:
            handler.send_response(302)
            handler.send_header("Location", "http://example.com/steal")
            handler.send_header("Content-Length", "0")
            handler.end_headers()

        state.raw_handlers["/api/health"] = redirect_handler

        # IncompleteRead on /api/search
        def incomplete_handler(handler: BaseHTTPRequestHandler, *_args: Any) -> None:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", "500")
            handler.end_headers()
            handler.wfile.write(b'{"observations": [')
            handler.wfile.flush()
            handler.close_connection = True

        state.raw_handlers["/api/search"] = incomplete_handler

        # Oversized response on /api/context/semantic
        big_text = "x" * 5000
        state.routes["/api/context/semantic"] = (200, {"results": [{"id": 1, "text": big_text}]})

        # Timeline isError: true
        state.routes["/api/timeline"] = (
            200,
            {"isError": True, "content": [{"type": "text", "text": "Missing #888"}]},
        )

        client = ClaudeMemClient(
            worker_url=base_url,
            project="graphrag-proj",
            max_response_bytes=2048,
        )

        h = await client.health()
        assert h.ok is False
        assert "Redirect refused" in (h.error or "")

        # Oversized integer (>4300 digits) triggers ValueError on Python 3.11+ -> clean failure
        state.raw_handlers.pop("/api/health", None)
        state.routes["/api/health"] = (200, b'{"value":' + (b"1" * 5000) + b"}")
        default_cap_client = ClaudeMemClient(worker_url=base_url, project="graphrag-proj")
        get_max_digits = getattr(sys, "get_int_max_str_digits", None)
        set_max_digits = getattr(sys, "set_int_max_str_digits", None)
        prev_max_digits = get_max_digits() if callable(get_max_digits) else None
        if prev_max_digits is not None and callable(set_max_digits):
            set_max_digits(4300)
            patch_ctx: Any = nullcontext()
        else:
            patch_ctx = mock.patch(
                "graphrag_sdk.tools.claude_mem.json.loads",
                side_effect=ValueError("Exceeds the limit (4300 digits)"),
            )
        try:
            with patch_ctx:
                big_int_health = await default_cap_client.health()
        finally:
            if prev_max_digits is not None and callable(set_max_digits):
                set_max_digits(prev_max_digits)
        assert big_int_health.ok is False
        assert "Invalid JSON" in (big_int_health.error or "")

        s = await client.search("test")
        assert s.ok is False
        assert s.offline is True
        assert s.items == []

        sem = await client.semantic_context("long semantic query string")
        assert sem.ok is False
        assert "exceeded" in (sem.error or "")

        tl = await client.timeline(anchor="888")
        assert tl.ok is False
        assert tl.observation_ids == []
    finally:
        server.shutdown()
        server.server_close()

    # Unreachable closed port degrades gracefully without raising
    offline_client = ClaudeMemClient(
        worker_url=base_url,
        project="graphrag-proj",
        timeout_seconds=1.0,
    )
    mem = ClaudeMemMemory(offline_client)
    assert (await offline_client.health()).offline is True
    assert (await offline_client.search("test")).offline is True
    assert await mem.recall_context("test") == ""
    assert redact_text("hi <private>secret</private> sk-abcdefghij") == f"hi  {REDACTED_MARKER}"


@pytest.mark.asyncio
async def test_chunked_incomplete_read_query_timeline_and_memory_remember() -> None:
    server, base_url, state = _start_mock_worker()
    try:
        # Chunked transfer-encoding truncated before terminator triggers http.client.IncompleteRead
        def chunked_incomplete(handler: BaseHTTPRequestHandler, *_args: Any) -> None:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            handler.wfile.write(b'5\r\n{"a":\r\n')
            handler.wfile.flush()
            handler.close_connection = True

        state.raw_handlers["/api/search"] = chunked_incomplete
        state.routes["/api/timeline"] = (
            200,
            {"observations": [{"id": 301, "project": "graphrag-proj"}]},
        )
        state.routes["/api/memory/save"] = (200, {"success": True, "id": "obs-901"})

        client = ClaudeMemClient(worker_url=base_url, project="graphrag-proj", allow_save=True)

        chunked_res = await client.search("chunked")
        assert chunked_res.ok is False
        assert chunked_res.offline is True

        # query-mode timeline (anchor=None, query="FalkorDB")
        tl_q = await client.timeline(query="FalkorDB")
        assert tl_q.ok is True
        assert tl_q.observation_ids == ["301"]
        tl_req = state.requests[-1]
        assert tl_req["query"]["query"] == ["FalkorDB"]
        assert "anchor" not in tl_req["query"]
        assert len(tl_q.to_llm_text(max_chars=120)) <= 120

        # High-level ClaudeMemMemory.remember + strict save schema (no top-level 'type')
        def _strict_save_901(
            _method: str, _parsed: Any, body: Any, _headers: Any
        ) -> tuple[int, Any]:
            allowed_keys = {"text", "title", "project", "metadata", "cwd"}
            if not isinstance(body, dict) or not set(body).issubset(allowed_keys):
                return 400, {"error": "Unexpected top-level keys"}
            return 200, {"success": True, "id": "obs-901"}

        state.routes["/api/memory/save"] = _strict_save_901
        mem = ClaudeMemMemory(client)
        remembered = await mem.remember("Saved decision", title="Decision")
        assert remembered.ok is True
        assert remembered.saved is True
        assert remembered.id == "obs-901"
        save_body = state.requests[-1]["body"]
        assert "type" not in save_body
        assert "metadata" not in save_body
        assert "obs-901" in remembered.to_llm_text(max_chars=200)
    finally:
        server.shutdown()
        server.server_close()

    # Unclosed PEM block is redacted to EOF
    unclosed_pem = "prefix\n-----BEGIN EC PRIVATE KEY-----\nSECRET_KEY_BODY"
    assert redact_secrets(unclosed_pem) == f"prefix\n{REDACTED_PRIVATE_KEY_MARKER}"


@pytest.mark.asyncio
async def test_r2_hardening_regressions() -> None:
    # 1. ClaudeMemConfig repr/str must mask token
    masked_cfg = ClaudeMemConfig(project="graphrag-proj", token="super-secret-worker-token")
    assert "super-secret-worker-token" not in repr(masked_cfg)
    assert "super-secret-worker-token" not in str(masked_cfg)

    # 2. %2e / zone-ID IPv6 bypass must be rejected
    for bad_ipv6 in (
        "http://[::1%2eexample.com]:37777",
        "http://[::1%25eth0]:37777",
        "http://[::1%eth0]:37777",
    ):
        with pytest.raises(ClaudeMemError):
            validate_worker_url(bad_ipv6, allow_remote=False)

    # 5. Structural-only timeline ID extraction & >20-digit rejection
    tl_err, tl_ids, _ = extract_timeline_ids(
        {
            "content": [
                {
                    "type": "text",
                    "text": (
                        "### User Prompt #42\n"
                        "**User Prompt #43**\n"
                        "Inline prose mentioning #105 should be ignored.\n"
                        "> - #888 quoted prompt block ignored\n"
                        "```\n- #777 fenced block ignored\n```\n\n"
                        "**graphrag_sdk/tools/claude_mem.py**\n"
                        "| ID | Time | T | Title | Tokens |\n"
                        "|----|------|---|-------|--------|\n"
                        "| #101 | 10:00 | 🟣 | Follow up on PR #425 | ~30 |\n"
                        "| #102 | 10:05 | 🔵 | Table item #205 | ~20 |\n"
                        "Observation #103\n"
                        "- #123456789012345678901 too many digits\n"
                        "- #0 zero id\n"
                    ),
                }
            ]
        },
        project="graphrag-proj",
    )
    assert tl_err is False
    assert tl_ids == ["101", "102", "103"]

    server, base_url, state = _start_mock_worker()
    try:
        client = ClaudeMemClient(
            worker_url=base_url,
            project="graphrag-proj",
            allow_save=True,
        )

        # 3. GET /api/health rejects 200 OK {"isError": true}, ok/success false, and 200 OK []
        for bad_health in (
            {"isError": True, "error": "unhealthy"},
            {"ok": False},
            {"success": False},
            ["not", "a", "mapping"],
        ):
            state.routes["/api/health"] = (200, bad_health)
            h_res = await client.health()
            assert h_res.ok is False
        state.routes["/api/health"] = (200, {"status": "ok"})

        # 4. GET /api/timeline rejects bool, int <= 0, non-positive strings, and invalid anchors
        before_tl = len(state.requests)
        for bad_anchor in (0, -1, False, True, "0", "-1", "000", "abc", 1.5, "", "   "):
            with pytest.raises(ClaudeMemError):
                await client.timeline(anchor=bad_anchor)  # type: ignore[arg-type]
        assert len(state.requests) == before_tl

        # 6. POST /api/observations/batch rejects 200 isError and filters missing-id rows
        state.routes["/api/observations/batch"] = (200, {"isError": True, "error": "batch refused"})
        batch_ok, _off, batch_rows, batch_err = client._get_observations_batch_result_sync(
            ["10"], project="graphrag-proj"
        )
        assert batch_ok is False
        assert batch_rows == []
        assert "batch refused" in (batch_err or "")
        assert await client.get_observations_batch(["10"]) == []

        state.routes["/api/observations/batch"] = (
            200,
            {
                "observations": [
                    {"id": 10, "project": "graphrag-proj", "text": "valid"},
                    {"project": "graphrag-proj", "text": "missing id"},
                    {"id": None, "project": "graphrag-proj", "text": "null id"},
                    {"id": "", "project": "graphrag-proj", "text": "empty id"},
                    {"id": 0, "project": "graphrag-proj", "text": "zero id"},
                    {"id": False, "project": "graphrag-proj", "text": "bool id"},
                ]
            },
        )
        filtered_batch = await client.get_observations_batch(["10"])
        assert [row.id for row in filtered_batch] == ["10"]

        # 7. save_memory fails closed (0 HTTP calls) on real 600k-char input & 2xx refusals
        before_save = len(state.requests)
        huge_private = "<private>secret</private> " + ("x" * 600_000)
        res_600k_sync = client.save_memory_sync(huge_private)
        res_600k_async = await client.save_memory(huge_private)
        res_big_title = await client.save_memory("valid", title="t" * 250_000)
        res_big_meta = await client.save_memory("valid", metadata={"big": "m" * 250_000})
        for r in (res_600k_sync, res_600k_async, res_big_title, res_big_meta):
            assert r.ok is False
            assert r.saved is False
        assert len(state.requests) == before_save

        for save_refusal in (
            {"isError": True, "saved": True, "error": "refused"},
            {"ok": False, "saved": True},
            {"success": False, "saved": True},
            {"saved": False},
        ):
            state.routes["/api/memory/save"] = (200, save_refusal)
            refused_save = await client.save_memory("safe text")
            assert refused_save.ok is False
            assert refused_save.saved is False

        # 8. Content-Length: +46, duplicate Content-Length, and 5000-digit int under limit=0
        def _send_raw_cl(value: str) -> Any:
            def _handler(handler: BaseHTTPRequestHandler, *_args: Any) -> None:
                payload = b'{"status":"ok","ok":true}'
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", value)
                handler.end_headers()
                handler.wfile.write(payload)

            return _handler

        for bad_cl in ("+46", "-1", "9" * 21):
            state.raw_handlers["/api/health"] = _send_raw_cl(bad_cl)
            assert (await client.health()).ok is False

        def _dup_cl(handler: BaseHTTPRequestHandler, *_args: Any) -> None:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", "25")
            handler.send_header("Content-Length", "99")
            handler.end_headers()
            handler.wfile.write(b'{"status":"ok","ok":true}')

        state.raw_handlers["/api/health"] = _dup_cl
        assert (await client.health()).ok is False

        # Leading-zero normalized Content-Length succeeds
        def _zero_padded_cl(handler: BaseHTTPRequestHandler, *_args: Any) -> None:
            payload = b'{"status":"ok"}'
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", f"0000{len(payload)}")
            handler.end_headers()
            handler.wfile.write(payload)

        state.raw_handlers["/api/health"] = _zero_padded_cl
        assert (await client.health()).ok is True
        state.raw_handlers.pop("/api/health", None)

        # 5000-digit JSON integer rejected even when PYTHONINTMAXSTRDIGITS=0 (un-monkeypatched)
        state.routes["/api/health"] = (200, b'{"value":' + (b"1" * 5000) + b"}")
        get_max_digits = getattr(sys, "get_int_max_str_digits", None)
        set_max_digits = getattr(sys, "set_int_max_str_digits", None)
        prev_digits = get_max_digits() if callable(get_max_digits) else None
        try:
            if callable(set_max_digits):
                set_max_digits(0)
            big_int_unpatched = await client.health()
            assert big_int_unpatched.ok is False
            assert "Invalid JSON" in (big_int_unpatched.error or "")
        finally:
            if prev_digits is not None and callable(set_max_digits):
                set_max_digits(prev_digits)

        # Excessive JSON nesting (> 64) rejected cleanly
        nested = ("[" * 70) + "1" + ("]" * 70)
        state.routes["/api/health"] = (200, nested.encode("utf-8"))
        assert (await client.health()).ok is False
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_recall_preserves_record_kind_and_reports_partial_failures() -> None:
    server, base_url, state = _start_mock_worker()
    try:
        # 1. Sessions returned by search MUST NOT be sent to /api/observations/batch
        state.routes["/api/search"] = (
            200,
            {
                "sessions": [
                    {
                        "id": 42,
                        "title": "Session 42",
                        "summary": "GraphRAG migration session",
                        "project": "graphrag-proj",
                    }
                ]
            },
        )
        state.routes["/api/observations/batch"] = (
            200,
            [
                {
                    "id": 42,
                    "title": "Unrelated Obs 42",
                    "text": "Wrong record",
                    "project": "graphrag-proj",
                }
            ],
        )
        client = ClaudeMemClient(worker_url=base_url, project="graphrag-proj")
        sess_res = await client.recall("migration", result_type="sessions", include_timeline=False)
        assert sess_res.ok is True
        assert sess_res.degraded is False
        assert len(sess_res.observations) == 1
        assert sess_res.observations[0].id == "42"
        assert sess_res.observations[0].record_kind == "session"
        assert sess_res.observations[0].title == "Session 42"
        assert not any(r["path"] == "/api/observations/batch" for r in state.requests)

        # 2. Default search with mixed observations + sessions only batches observation IDs
        state.requests.clear()
        state.routes["/api/search"] = (
            200,
            {
                "observations": [
                    {"id": 10, "title": "Obs 10", "text": "Brief", "project": "graphrag-proj"}
                ],
                "sessions": [
                    {
                        "id": 42,
                        "title": "Session 42",
                        "summary": "Matched session",
                        "project": "graphrag-proj",
                    }
                ],
            },
        )
        state.routes["/api/observations/batch"] = (
            200,
            [
                {
                    "id": 10,
                    "title": "Full Obs 10",
                    "text": "Expanded obs",
                    "project": "graphrag-proj",
                }
            ],
        )
        mixed_res = await client.recall("mixed", include_timeline=False)
        assert mixed_res.ok is True
        batch_reqs = [r for r in state.requests if r["path"] == "/api/observations/batch"]
        assert len(batch_reqs) == 1
        assert batch_reqs[0]["body"]["ids"] == ["10"]
        assert [o.id for o in mixed_res.observations] == ["10", "42"]
        assert [o.record_kind for o in mixed_res.observations] == ["observation", "session"]

        # 3. Partial failures (timeline + batch 503) set degraded=True & error with fallback items
        state.routes["/api/timeline"] = (
            200,
            {"isError": True, "content": [{"type": "text", "text": "Timeline unavailable"}]},
        )
        state.routes["/api/observations/batch"] = (503, {"error": "batch down"})
        degraded_res = await client.recall("mixed", include_timeline=True)
        assert degraded_res.ok is False
        assert degraded_res.degraded is True
        assert degraded_res.error is not None
        assert "timeline:" in degraded_res.error
        assert "batch:" in degraded_res.error
        assert [o.id for o in degraded_res.observations] == ["10", "42"]
        assert "degraded:" in degraded_res.to_llm_text(max_chars=500)

        # High-level recall_context still surfaces fallback items on degraded recall
        mem = ClaudeMemMemory(client)
        degraded_ctx = await mem.recall_context("mixed", max_chars=500)
        assert "Obs 10" in degraded_ctx
        assert "degraded:" in degraded_ctx
    finally:
        server.shutdown()
        server.server_close()


def test_recall_obs_type_filters_batch_and_skips_empty_timeline_fallback() -> None:
    server, base_url, state = _start_mock_worker()
    try:
        client = ClaudeMemClient(worker_url=base_url, project="graphrag-proj")

        # 1. Filtered search finds 1 decision; timeline returns mixed-type neighbors.
        #    recall_sync(obs_type="decision") must NEVER return discovery/bugfix rows.
        state.routes["/api/search"] = (
            200,
            {
                "observations": [
                    {
                        "id": 10,
                        "type": "decision",
                        "title": "Use FalkorDB",
                        "text": "Index choice",
                        "project": "graphrag-proj",
                    }
                ]
            },
        )
        state.routes["/api/timeline"] = (
            200,
            {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "- #10 [decision] Use FalkorDB (PR #425)\n"
                            "- #11 [discovery] Paris note\n"
                            "- #12 [bugfix] Unrelated fix\n"
                            "- #13 [decision] Second decision\n"
                        ),
                    }
                ]
            },
        )
        state.routes["/api/observations/batch"] = (
            200,
            [
                {
                    "id": 10,
                    "type": "decision",
                    "title": "Use FalkorDB",
                    "text": "Index choice",
                    "project": "graphrag-proj",
                },
                {
                    "id": 11,
                    "type": "discovery",
                    "title": "Paris note",
                    "text": "Discovery row",
                    "project": "graphrag-proj",
                },
                {
                    "id": 12,
                    "type": "bugfix",
                    "title": "Unrelated fix",
                    "text": "Bugfix row",
                    "project": "graphrag-proj",
                },
                {
                    "id": 13,
                    "type": "decision",
                    "title": "Second decision",
                    "text": "Another decision",
                    "project": "graphrag-proj",
                },
            ],
        )

        dec_res = client.recall_sync("Paris", obs_type="decision", limit=8)
        assert dec_res.ok is True
        assert [o.id for o in dec_res.observations] == ["10", "13"]
        assert all(o.obs_type == "decision" for o in dec_res.observations)

        # Comma-separated / sequence obs_type keeps all requested types and drops others
        multi_res = client.recall_sync("Paris", obs_type=["decision", "bugfix"], limit=8)
        assert multi_res.ok is True
        assert [o.id for o in multi_res.observations] == ["10", "12", "13"]
        assert all(o.obs_type in {"decision", "bugfix"} for o in multi_res.observations)

        # 2. Filtered search returns empty -> MUST skip timeline(query=...) fallback
        #    so discovery rows from unfiltered timeline query never leak through.
        state.requests.clear()
        state.routes["/api/search"] = (200, {"observations": []})
        state.routes["/api/timeline"] = (
            200,
            {
                "observations": [
                    {"id": 11, "type": "discovery", "project": "graphrag-proj"},
                ]
            },
        )
        empty_filtered = client.recall_sync("Paris", obs_type="decision", limit=8)
        assert empty_filtered.ok is True
        assert empty_filtered.observations == []
        assert not any(r["path"] == "/api/timeline" for r in state.requests)
        assert not any(r["path"] == "/api/observations/batch" for r in state.requests)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_recall_obs_type_skips_semantic_route_and_never_leaks_excluded_types() -> None:
    """When obs_type is set, recall skips /api/context/semantic even if use_semantic=True."""
    server, base_url, state = _start_mock_worker()
    try:
        client = ClaudeMemClient(worker_url=base_url, project="graphrag-proj")
        state.routes["/api/context/semantic"] = (
            200,
            {
                "context": (
                    "## Relevant Past Work\n"
                    "- #21 [bugfix] Leaked bugfix detail\n"
                    "- #22 [discovery] Leaked discovery detail\n"
                ),
                "count": 2,
            },
        )
        state.routes["/api/search"] = (
            200,
            {
                "observations": [
                    {
                        "id": 10,
                        "type": "decision",
                        "title": "Vector index choice",
                        "text": "Chose HNSW cosine index for GraphRAG recall.",
                        "project": "graphrag-proj",
                    }
                ]
            },
        )
        state.routes["/api/timeline"] = (
            200,
            {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "- #10 [decision] Vector index choice\n"
                            "- #21 [bugfix] Leaked bugfix detail\n"
                            "- #22 [discovery] Leaked discovery detail\n"
                        ),
                    }
                ]
            },
        )
        state.routes["/api/observations/batch"] = (
            200,
            [
                {
                    "id": 10,
                    "type": "decision",
                    "title": "Vector index choice",
                    "text": "Chose HNSW cosine index for GraphRAG recall.",
                    "project": "graphrag-proj",
                },
                {
                    "id": 21,
                    "type": "bugfix",
                    "title": "Leaked bugfix detail",
                    "text": "Excluded bugfix text",
                    "project": "graphrag-proj",
                },
                {
                    "id": 22,
                    "type": "discovery",
                    "title": "Leaked discovery detail",
                    "text": "Excluded discovery text",
                    "project": "graphrag-proj",
                },
            ],
        )

        query = "why did we choose this vector index"
        sync_res = client.recall_sync(query, obs_type="decision", use_semantic=True)
        assert sync_res.ok is True
        assert sync_res.used_semantic is False
        assert sync_res.semantic_context == ""
        assert [o.id for o in sync_res.observations] == ["10"]
        assert all(o.obs_type == "decision" for o in sync_res.observations)
        llm_text = sync_res.to_llm_text(max_chars=2000)
        assert "Vector index choice" in llm_text
        assert "Semantic Context" not in llm_text
        assert "Leaked bugfix" not in llm_text
        assert "Leaked discovery" not in llm_text
        assert not any(r["path"] == "/api/context/semantic" for r in state.requests)
        search_reqs = [r for r in state.requests if r["path"] == "/api/search"]
        assert len(search_reqs) == 1
        assert search_reqs[0]["query"].get("obs_type") == ["decision"]

        # Async recall() must behave identically
        state.requests.clear()
        async_res = await client.recall(query, obs_type="decision", use_semantic=True)
        assert async_res.ok is True
        assert async_res.used_semantic is False
        assert async_res.semantic_context == ""
        assert [o.id for o in async_res.observations] == ["10"]
        assert not any(r["path"] == "/api/context/semantic" for r in state.requests)
        assert "Leaked bugfix" not in async_res.to_llm_text(max_chars=2000)
        assert "Leaked discovery" not in async_res.to_llm_text(max_chars=2000)
    finally:
        server.shutdown()
        server.server_close()



def test_hardened_37777_framing_health_and_query_echo() -> None:
    server, base_url, state = _start_mock_worker()
    try:
        client = ClaudeMemClient(worker_url=base_url, project="graphrag-proj")

        # Empty {} /api/health must not pass positive health confirmation
        state.routes["/api/health"] = (200, {})
        assert client.health_sync().ok is False
        state.routes["/api/health"] = (200, {"status": "ok"})
        assert client.health_sync().ok is True

        # Non-finite JSON NaN must be rejected
        state.raw_handlers["/api/search"] = lambda h, m, p, b: (
            h.send_response(200),
            h.send_header("Content-Type", "application/json"),
            h.send_header("Content-Length", "12"),
            h.end_headers(),
            h.wfile.write(b'{"val": NaN}'),
        )
        nan_res = client.search_sync("nan test")
        assert nan_res.ok is False

        # Multi-member gzip JSON must succeed under shared 1 MiB cap
        payload_bytes = json.dumps(
            {"observations": [{"id": 10, "project": "graphrag-proj", "title": "GZ"}]}
        ).encode("utf-8")
        gz_two = gzip.compress(payload_bytes[:24]) + gzip.compress(payload_bytes[24:])
        state.raw_handlers["/api/search"] = lambda h, m, p, b: (
            h.send_response(200),
            h.send_header("Content-Encoding", "gzip"),
            h.send_header("Content-Length", str(len(gz_two))),
            h.end_headers(),
            h.wfile.write(gz_two),
        )
        gz_res = client.search_sync("gzip test")
        assert gz_res.ok is True
        assert [o.id for o in gz_res.items] == ["10"]

        # Truncated deflate missing 4-byte checksum must fail closed
        full_def = zlib.compress(payload_bytes)
        bad_def = full_def[:-4]
        state.raw_handlers["/api/search"] = lambda h, m, p, b: (
            h.send_response(200),
            h.send_header("Content-Encoding", "deflate"),
            h.send_header("Content-Length", str(len(bad_def))),
            h.end_headers(),
            h.wfile.write(bad_def),
        )
        def_res = client.search_sync("deflate test")
        assert def_res.ok is False

        # Multiline timeline query echo must not leak IDs while raw_text stays intact
        echo_text = (
            'Timeline for query: "Review PRs:\n- #79 Fix parser"\n'
            'No observations found matching "Review PRs:\n- #80 Skip"\n'
            "- #101 [decision] Valid item\n"
        )
        state.routes["/api/timeline"] = (
            200,
            {"content": [{"type": "text", "text": echo_text}]},
        )
        is_err, direct_ids, _ = extract_timeline_ids(
            {"content": [{"type": "text", "text": echo_text}]},
            project="graphrag-proj",
            query="Review PRs:\n- #79 Fix parser",
        )
        assert is_err is False
        assert direct_ids == ["101"]
        single_echo = (
            'Timeline for query: "Review #79 Fix parser"\n'
            'No observations found matching "Review #80 Skip"\n'
            "- #101 [decision] Valid item\n"
        )
        state.routes["/api/timeline"] = (
            200,
            {"content": [{"type": "text", "text": single_echo}]},
        )
        tl = client.timeline_sync(query="Review #79 Fix parser")
        assert tl.ok is True
        assert tl.observation_ids == ["101"]
        assert tl.raw_text == single_echo
    finally:
        server.shutdown()
        server.server_close()



def test_multiline_user_prompt_control_char_project_and_cl_mismatch() -> None:
    # 1. All ASCII control chars (ord < 32 and ord == 127) rejected in resolve_project
    for bad in ("proj\x7f", "proj\x01", "proj\tname", "proj\nname"):
        with pytest.raises(ClaudeMemError):
            resolve_project(bad)

    # 2. Multiline User Prompt #123 block & keyword-fallback preamble notice isolated
    is_err, ids, _ = extract_timeline_ids(
        {
            "content": [
                {
                    "type": "text",
                    "text": (
                        "This search used keyword matching.\n"
                        'Timeline for query: "Check\n| ID | Time | T | Title | Tokens |\n|----|------|---|-------|--------|\n| #79 | 09:45 | 🟣 | Pasted | ~12 |"\n'
                        "User Prompt #123\n"
                        "- #88 Prompt body\n"
                        '# Timeline for query: "truncated inside prompt...\n\n'
                        "**graphrag_sdk/tools/claude_mem.py**\n"
                        "| ID | Time | T | Title | Tokens |\n"
                        "|----|------|---|-------|--------|\n"
                        "| #101 | 10:00 | 🟣 | Real observation | ~30 |\n"
                    ),
                }
            ]
        },
        query="Check\n| ID | Time | T | Title | Tokens |\n|----|------|---|-------|--------|\n| #79 | 09:45 | 🟣 | Pasted | ~12 |",
    )
    assert is_err is False
    assert ids == ["101"]

    # 3. Content-Length mismatch (wire_total != expected_length) rejected
    server, base_url, state = _start_mock_worker()
    try:
        client = ClaudeMemClient(worker_url=base_url, project="graphrag-proj")
        body = b'{"observations":[]}'
        state.raw_handlers["/api/search"] = lambda h, m, p, b: (
            h.send_response(200),
            h.send_header("Content-Type", "application/json"),
            h.send_header("Content-Length", str(len(body) + 12)),
            h.end_headers(),
            h.wfile.write(body),
        )
        res = client.search_sync("mismatch check")
        assert res.ok is False
    finally:
        server.shutdown()
        server.server_close()
