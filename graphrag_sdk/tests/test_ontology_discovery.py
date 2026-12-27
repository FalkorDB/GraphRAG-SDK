"""Unit tests for ``Ontology.from_sources`` and its discovery internals.

Three layers covered:
  - ``extract_with_retry`` (instructor pattern wrapper)
  - ``_validate_proposal`` (semantic validation)
  - ``discover_ontology`` + the public ``Ontology.from_sources`` classmethod
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from graphrag_sdk import Ontology, OntologyDiscoveryError, SchemaExtensionProposal
from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import (
    Attribute,
    Entity,
    Relation,
    TextChunk,
    TextChunks,
)
from graphrag_sdk.discovery.instructor import extract_with_retry
from graphrag_sdk.discovery.pipeline import (
    _diff_ontologies,
    _ensure_sdk_managed_attributes,
    _validate_proposal,
    discover_ontology,
    suggest_extensions,
)
from graphrag_sdk.discovery.proposal import (
    ChunkProposal,
    DocSummary,
    _ProposedAttribute,
    _ProposedEntity,
    _ProposedRelation,
)
from graphrag_sdk.ingestion.chunking_strategies.base import ChunkingStrategy

from .conftest import MockLLM


# ── Test helpers ───────────────────────────────────────────────────


class RecordingMockLLM(MockLLM):
    """MockLLM that captures every call's full message history.

    The base ``MockLLM`` only stores the latest. For instructor-pattern
    tests we want to verify retry feedback is appended to the
    conversation, which means inspecting an arbitrary attempt's
    messages.
    """

    def __init__(self, responses: list[str], **kwargs: Any) -> None:
        super().__init__(responses=responses, strict=True, **kwargs)
        self.all_calls: list[list] = []

    async def ainvoke_messages(self, messages, *, max_retries=3, **kwargs):
        # Snapshot the message list (caller mutates it after the call).
        self.all_calls.append([m.model_copy() for m in messages])
        self.last_messages = messages
        return self.invoke("")


class FixedChunker(ChunkingStrategy):
    """Deterministic chunker that yields a pre-specified chunk list.

    Lets pipeline tests pin the exact number of chunk-level LLM calls.
    """

    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks

    async def chunk(self, text: str, ctx: Context) -> TextChunks:
        return TextChunks(
            chunks=[
                TextChunk(text=c, index=i, uid=f"chunk-{i}") for i, c in enumerate(self._chunks)
            ]
        )


def _valid_chunk_proposal_json() -> str:
    return json.dumps(
        {
            "entities": [
                {"label": "Person", "description": "A human", "properties": []},
                {"label": "Company", "description": "A business", "properties": []},
            ],
            "relations": [
                {
                    "label": "WORKS_AT",
                    "description": "Employment",
                    "patterns": [["Person", "Company"]],
                    "properties": [],
                },
            ],
        }
    )


def _valid_doc_summary_json() -> str:
    return json.dumps({"main_entities": ["Alice", "Acme Corp"], "aboutness": "Test doc"})


def _valid_normalized_json() -> str:
    # Same shape as ChunkProposal but interpreted as a NormalizedDraft.
    return _valid_chunk_proposal_json()


# ── extract_with_retry ─────────────────────────────────────────────


class TestExtractWithRetry:
    """The single piece lifted from ``barakb/text-to-rdf``."""

    @pytest.mark.asyncio
    async def test_succeeds_on_first_try(self) -> None:
        llm = RecordingMockLLM([_valid_doc_summary_json()])
        result = await extract_with_retry(
            llm,
            system_prompt="sys",
            user_prompt="usr",
            response_model=DocSummary,
            max_retries=2,
        )
        assert isinstance(result, DocSummary)
        assert result.main_entities == ["Alice", "Acme Corp"]
        assert len(llm.all_calls) == 1

    @pytest.mark.asyncio
    async def test_parse_fail_then_succeed_with_feedback(self) -> None:
        llm = RecordingMockLLM(["not valid json", _valid_doc_summary_json()])
        result = await extract_with_retry(
            llm,
            system_prompt="sys",
            user_prompt="usr",
            response_model=DocSummary,
            max_retries=2,
        )
        assert result.aboutness == "Test doc"
        # Two calls happened.
        assert len(llm.all_calls) == 2
        # Second call's history contains a user message with parse feedback.
        second_call = llm.all_calls[1]
        feedback_messages = [m for m in second_call if m.role == "user"]
        assert len(feedback_messages) == 2  # original + feedback
        assert "could not be parsed" in feedback_messages[1].content

    @pytest.mark.asyncio
    async def test_validate_fail_then_succeed_with_feedback(self) -> None:
        # First response: valid JSON but bad attribute type → validator rejects.
        bad = json.dumps(
            {
                "entities": [
                    {
                        "label": "Person",
                        "properties": [{"name": "age", "type": "INT", "description": None}],
                    }
                ],
                "relations": [],
            }
        )
        good = _valid_chunk_proposal_json()
        llm = RecordingMockLLM([bad, good])
        result = await extract_with_retry(
            llm,
            system_prompt="sys",
            user_prompt="usr",
            response_model=ChunkProposal,
            extra_validate=_validate_proposal,
            max_retries=2,
        )
        assert isinstance(result, ChunkProposal)
        assert len(llm.all_calls) == 2
        second_call_user_msgs = [m for m in llm.all_calls[1] if m.role == "user"]
        # Second user message is the validation feedback citing the bad type.
        assert "did not pass validation" in second_call_user_msgs[1].content
        assert "INT" in second_call_user_msgs[1].content

    @pytest.mark.asyncio
    async def test_exhausts_retries_raises(self) -> None:
        llm = RecordingMockLLM(["bad1", "bad2", "bad3"])
        with pytest.raises(OntologyDiscoveryError) as exc_info:
            await extract_with_retry(
                llm,
                system_prompt="sys",
                user_prompt="usr",
                response_model=DocSummary,
                max_retries=2,  # 1 initial + 2 retries = 3 attempts
                chunk_id="chunk-X",
            )
        err = exc_info.value
        assert err.attempts == 3
        assert err.chunk_id == "chunk-X"
        assert err.last_error is not None

    @pytest.mark.asyncio
    async def test_strips_markdown_fences(self) -> None:
        # LLM sometimes wraps JSON in ```json … ``` fences.
        fenced = f"```json\n{_valid_doc_summary_json()}\n```"
        llm = RecordingMockLLM([fenced])
        result = await extract_with_retry(
            llm,
            system_prompt="sys",
            user_prompt="usr",
            response_model=DocSummary,
            max_retries=0,
        )
        assert result.aboutness == "Test doc"

    @pytest.mark.asyncio
    async def test_disables_provider_retries(self) -> None:
        """The wrapper owns retry policy — provider retries would multiply
        the budget and skew OntologyDiscoveryError.attempts."""

        # Build a MockLLM that records the kwargs each ainvoke_messages
        # call receives so we can assert max_retries=1 is forwarded.
        observed_max_retries: list[int] = []

        class _Spy(MockLLM):
            async def ainvoke_messages(self, messages, *, max_retries=3, **kwargs):
                observed_max_retries.append(max_retries)
                self.last_messages = messages
                return self.invoke("")

        llm = _Spy(responses=[_valid_doc_summary_json()], strict=True)
        await extract_with_retry(
            llm,
            system_prompt="sys",
            user_prompt="usr",
            response_model=DocSummary,
            max_retries=2,
        )
        assert observed_max_retries == [1], (
            "extract_with_retry must pass max_retries=1 so the provider does "
            "not silently multiply the retry budget."
        )

    @pytest.mark.asyncio
    async def test_extra_field_in_response_triggers_retry(self) -> None:
        """Unknown keys in the LLM JSON must be rejected (extra='forbid')
        so the retry loop can ask the model to remove them, instead of
        silently dropping fields that may reflect a misunderstood schema."""
        bad = json.dumps({"main_entities": [], "aboutness": "ok", "junk": 1})
        good = _valid_doc_summary_json()
        llm = RecordingMockLLM([bad, good])
        result = await extract_with_retry(
            llm,
            system_prompt="sys",
            user_prompt="usr",
            response_model=DocSummary,
            max_retries=1,
        )
        assert result.aboutness == "Test doc"
        assert len(llm.all_calls) == 2, "Expected parse-then-retry on extra='junk'"


class _ProviderError(Exception):
    """Stands in for a provider exception that carries an HTTP status
    (litellm's ``APIError`` / ``InternalServerError``, openai's ``APIStatusError``)."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class _FlakyLLM(MockLLM):
    """Raises the queued exceptions first, then answers from ``responses``."""

    def __init__(self, failures: list[BaseException], responses: list[str]) -> None:
        super().__init__(responses=responses, strict=True)
        self._failures = list(failures)
        self.calls: list[list] = []

    async def ainvoke_messages(self, messages, *, max_retries=3, **kwargs):
        self.calls.append([m.model_copy() for m in messages])
        if self._failures:
            raise self._failures.pop(0)
        self.last_messages = messages
        return self.invoke("")


class TestExtractWithRetryTransientErrors:
    """A model call that fails for a temporary reason (5xx, 429, a dropped
    connection) is retried, apart from the budget for bad JSON. One such
    failure used to sink a whole discovery run, because the provider's own
    retries are disabled here and only parse failures were retried."""

    @pytest.fixture(autouse=True)
    def _no_backoff(self, monkeypatch: pytest.MonkeyPatch) -> list[float]:
        """Records the waits instead of sleeping, without jitter so they are exact."""
        slept: list[float] = []

        async def _sleep(delay: float) -> None:
            slept.append(delay)

        monkeypatch.setattr("graphrag_sdk.discovery.instructor.asyncio.sleep", _sleep)
        monkeypatch.setattr("graphrag_sdk.discovery.instructor._jittered", lambda delay: delay)
        return slept

    @pytest.mark.asyncio
    async def test_server_error_is_retried(self) -> None:
        llm = _FlakyLLM([_ProviderError(500)], [_valid_doc_summary_json()])
        result = await extract_with_retry(
            llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary, max_retries=0
        )
        assert result.aboutness == "Test doc"
        assert len(llm.calls) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [408, 409, 429, 502, 503, 504])
    async def test_other_temporary_statuses_are_retried(self, status: int) -> None:
        llm = _FlakyLLM([_ProviderError(status)], [_valid_doc_summary_json()])
        result = await extract_with_retry(
            llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary, max_retries=0
        )
        assert result.aboutness == "Test doc"

    @pytest.mark.asyncio
    async def test_connection_error_is_retried(self) -> None:
        llm = _FlakyLLM([ConnectionResetError("reset")], [_valid_doc_summary_json()])
        result = await extract_with_retry(
            llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary, max_retries=0
        )
        assert result.aboutness == "Test doc"

    @pytest.mark.asyncio
    async def test_retry_resends_the_same_conversation(self) -> None:
        llm = _FlakyLLM([_ProviderError(500)], [_valid_doc_summary_json()])
        await extract_with_retry(
            llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary, max_retries=0
        )
        assert [m.content for m in llm.calls[0]] == [m.content for m in llm.calls[1]]

    @pytest.mark.asyncio
    async def test_backoff_grows_between_attempts(self, _no_backoff: list[float]) -> None:
        llm = _FlakyLLM([_ProviderError(503), _ProviderError(503)], [_valid_doc_summary_json()])
        await extract_with_retry(
            llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary, max_retries=0
        )
        assert _no_backoff == [1.0, 4.0]

    @staticmethod
    def _rate_limited(headers: dict[str, str]) -> _ProviderError:
        """A 429 whose reply carries ``headers`` (``exc.response.headers``)."""
        from types import SimpleNamespace

        error = _ProviderError(429)
        error.response = SimpleNamespace(headers=headers)  # type: ignore[attr-defined]
        return error

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("headers", "waited"),
        [
            ({"retry-after": "7"}, 7.0),
            ({"retry-after-ms": "2500"}, 2.5),
            ({"retry-after": "0"}, 1.0),
        ],
    )
    async def test_the_provider_wait_is_honoured(
        self, _no_backoff: list[float], headers: dict[str, str], waited: float
    ) -> None:
        llm = _FlakyLLM([self._rate_limited(headers)], [_valid_doc_summary_json()])
        await extract_with_retry(
            llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary, max_retries=0
        )
        assert _no_backoff == [waited]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "headers",
        [
            {"retry-after": "300"},
            {"retry-after": "1e400"},  # too large for a float: an endless wait
            {"retry-after-ms": "1e400"},
            {"x-should-retry": "false"},
        ],
    )
    async def test_the_provider_can_end_the_retries(self, headers: dict[str, str]) -> None:
        """A wait past the cap, or an explicit 'do not retry' (an exhausted
        quota is a 429 too), is raised at once instead of resent."""
        llm = _FlakyLLM([self._rate_limited(headers)], [_valid_doc_summary_json()])
        with pytest.raises(_ProviderError):
            await extract_with_retry(
                llm,
                system_prompt="sys",
                user_prompt="usr",
                response_model=DocSummary,
                max_retries=0,
            )
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_a_wrapped_reply_still_governs_the_retry(self) -> None:
        """The classifier finds a 429 a custom provider wrapped; the reply's
        'do not retry' on that 429 must be read from the same place."""
        try:
            try:
                raise self._rate_limited({"x-should-retry": "false"})
            except _ProviderError as reply:
                raise RuntimeError("provider failed") from reply
        except RuntimeError as wrapped:
            error = wrapped
        llm = _FlakyLLM([error], [_valid_doc_summary_json()])
        with pytest.raises(RuntimeError):
            await extract_with_retry(
                llm,
                system_prompt="sys",
                user_prompt="usr",
                response_model=DocSummary,
                max_retries=0,
            )
        assert len(llm.calls) == 1

    def test_retry_headers_are_read_where_aiohttp_keeps_them(self) -> None:
        """aiohttp's ClientResponseError has its status on ``status`` and its
        headers on ``headers``, not on a response object."""
        from graphrag_sdk.core.providers._retry import provider_refuses_retry, retry_after_seconds

        class ClientResponseError(Exception):
            def __init__(self, status: int, headers: dict[str, str]) -> None:
                super().__init__(str(status))
                self.status = status
                self.headers = headers

        assert retry_after_seconds(ClientResponseError(429, {"retry-after": "5"})) == 5.0
        assert provider_refuses_retry(ClientResponseError(429, {"x-should-retry": "false"}))

    def test_header_names_match_in_any_case(self) -> None:
        """A plain dict of headers (a custom provider's, or a stand-in) keeps the
        server's spelling; HTTP header names are case-insensitive."""
        from graphrag_sdk.core.providers._retry import provider_refuses_retry, retry_after_seconds

        assert retry_after_seconds(self._rate_limited({"Retry-After": "7"})) == 7.0
        assert retry_after_seconds(self._rate_limited({"Retry-After-Ms": "2500"})) == 2.5
        assert provider_refuses_retry(self._rate_limited({"X-Should-Retry": "False"}))

    def test_retry_after_reads_an_http_date(self) -> None:
        from email.utils import format_datetime
        from datetime import datetime, timedelta, timezone

        from graphrag_sdk.core.providers._retry import retry_after_seconds

        when = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
        seconds = retry_after_seconds(self._rate_limited({"retry-after": when}))
        assert seconds is not None and 25 <= seconds <= 30
        assert retry_after_seconds(self._rate_limited({"retry-after": "soon"})) is None
        assert retry_after_seconds(_ProviderError(429)) is None

    @pytest.mark.asyncio
    async def test_the_retry_warning_names_the_type_and_status_only(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The exception text can carry request content and the chunk id a file path."""
        error = _ProviderError(500)
        error.args = ("Azure said: SECRET-REQUEST-BODY",)
        llm = _FlakyLLM([error], [_valid_doc_summary_json()])
        with caplog.at_level("WARNING", logger="graphrag_sdk.discovery.instructor"):
            await extract_with_retry(
                llm,
                system_prompt="sys",
                user_prompt="usr",
                response_model=DocSummary,
                chunk_id="summary:file:private/report.pdf",
            )
        (record,) = caplog.records
        message = record.getMessage()
        assert "_ProviderError (HTTP 500)" in message
        assert "SECRET" not in message and "private/report.pdf" not in message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("chunk_id", "stage"),
        [
            ("summary:file:private/report.pdf", "discovery summary"),
            ("normalize", "discovery normalization"),
            ("table:employees", "table mapping proposal"),
            ("chunk-3", "discovery chunk proposal"),
        ],
    )
    async def test_the_retry_warning_names_the_step(
        self, caplog: pytest.LogCaptureFixture, chunk_id: str, stage: str
    ) -> None:
        """A CSV ingest retrying its mapping proposal must not read as a
        discovery failure; the id itself (a file path, a table) stays out."""
        llm = _FlakyLLM([_ProviderError(503)], [_valid_doc_summary_json()])
        with caplog.at_level("WARNING", logger="graphrag_sdk.discovery.instructor"):
            await extract_with_retry(
                llm,
                system_prompt="sys",
                user_prompt="usr",
                response_model=DocSummary,
                chunk_id=chunk_id,
            )
        (record,) = caplog.records
        message = record.getMessage()
        assert message.startswith(f"{stage} call failed")
        # The last part of the id (a file path, a table name) is what must stay out.
        assert chunk_id.rsplit(":", 1)[-1] not in message or chunk_id == "normalize"

    @pytest.mark.asyncio
    async def test_a_recovered_call_logs_nothing_above_warning_through_a_real_provider(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Through the SDK's own provider loop (not a stand-in for it): the
        provider gives up after its single attempt, and must not log that as an
        ERROR carrying the exception text when discovery then retries and
        succeeds."""
        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.core.providers.base import LLMInterface

        class _OnceFailingProvider(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="flaky")
                self.calls = 0

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                self.calls += 1
                if self.calls == 1:
                    error = _ProviderError(500)
                    error.args = ("Azure said: SECRET-REQUEST-BODY",)
                    raise error
                return LLMResponse(content=_valid_doc_summary_json())

        llm = _OnceFailingProvider()
        with caplog.at_level("WARNING"):
            result = await extract_with_retry(
                llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary
            )
        assert result.aboutness == "Test doc"
        assert llm.calls == 2
        assert not [r for r in caplog.records if r.levelname == "ERROR"]
        assert not [r for r in caplog.records if "SECRET" in r.getMessage()]

    @pytest.mark.asyncio
    async def test_persistent_server_error_is_raised_after_the_budget(self) -> None:
        failures = [_ProviderError(500) for _ in range(10)]
        llm = _FlakyLLM(failures, [_valid_doc_summary_json()])
        with pytest.raises(_ProviderError):
            await extract_with_retry(
                llm,
                system_prompt="sys",
                user_prompt="usr",
                response_model=DocSummary,
                max_retries=0,
            )
        assert len(llm.calls) == 3, "1 call + 2 retries for a temporary failure"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
    async def test_permanent_error_is_raised_at_once(self, status: int) -> None:
        llm = _FlakyLLM([_ProviderError(status)], [_valid_doc_summary_json()])
        with pytest.raises(_ProviderError):
            await extract_with_retry(
                llm,
                system_prompt="sys",
                user_prompt="usr",
                response_model=DocSummary,
                max_retries=2,
            )
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_unclassified_error_is_raised_at_once(self) -> None:
        llm = _FlakyLLM([ValueError("bad config")], [_valid_doc_summary_json()])
        with pytest.raises(ValueError):
            await extract_with_retry(
                llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary
            )
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_timeout_is_not_retried(self) -> None:
        from graphrag_sdk.core.exceptions import LLMTimeoutError

        llm = _FlakyLLM([LLMTimeoutError("slow")], [_valid_doc_summary_json()])
        with pytest.raises(LLMTimeoutError):
            await extract_with_retry(
                llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary
            )
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_temporary_failures_leave_the_parse_budget_alone(self) -> None:
        # Each logical attempt may hit a temporary failure; the bad-JSON
        # budget (max_retries=1 -> 2 parsed responses) is still honoured.
        llm = _FlakyLLM(
            [_ProviderError(500)],
            ["not json", _valid_doc_summary_json()],
        )
        result = await extract_with_retry(
            llm, system_prompt="sys", user_prompt="usr", response_model=DocSummary, max_retries=1
        )
        assert result.aboutness == "Test doc"
        assert len(llm.calls) == 3


def test_the_retry_backoff_is_jittered() -> None:
    """Discovery runs calls at once; those that failed together must not all
    resend in the same instant."""
    from graphrag_sdk.discovery.instructor import _jittered

    waits = [_jittered(4.0) for _ in range(200)]
    assert all(2.0 <= wait <= 6.0 for wait in waits)
    assert len(set(waits)) > 1


class TestIsTransientLLMError:
    def test_classifies_by_status_code(self) -> None:
        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        assert is_transient_llm_error(_ProviderError(500))
        assert is_transient_llm_error(_ProviderError(529))
        assert is_transient_llm_error(_ProviderError(429))
        assert not is_transient_llm_error(_ProviderError(401))
        assert not is_transient_llm_error(_ProviderError(400))

    def test_connection_errors_are_transient(self) -> None:
        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        assert is_transient_llm_error(ConnectionError("down"))

    def test_status_on_the_response_is_read(self) -> None:
        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        class _WithResponse(Exception):
            def __init__(self) -> None:
                super().__init__("x")
                self.response = type("R", (), {"status_code": 503})()

        assert is_transient_llm_error(_WithResponse())

    def test_a_status_outside_5xx_is_not_transient(self) -> None:
        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        assert not is_transient_llm_error(_ProviderError(600))
        assert not is_transient_llm_error(_ProviderError(999))
        assert is_transient_llm_error(_ProviderError(599))

    def test_a_status_less_provider_connection_error_is_transient(self, monkeypatch) -> None:
        """OpenRouter's OpenAI client raises ``APIConnectionError``: no HTTP
        status, and not a subclass of the built-in ``ConnectionError``."""
        from graphrag_sdk.core.providers import _retry

        class APIConnectionError(Exception):
            pass

        monkeypatch.setattr(_retry, "_provider_connection_errors", lambda: (APIConnectionError,))
        assert _retry.is_transient_llm_error(APIConnectionError("Connection error."))

    def test_openai_api_connection_error_is_transient(self) -> None:
        openai = pytest.importorskip("openai")

        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        def bare(cls):
            # Only the class matters; its constructor wants a request object
            # whose type differs between openai majors (httpx / httpx2).
            exc = cls.__new__(cls)
            Exception.__init__(exc, "Connection error.")
            return exc

        assert is_transient_llm_error(bare(openai.APIConnectionError))
        assert is_transient_llm_error(bare(openai.APITimeoutError))

    def test_unknown_errors_are_not_transient(self) -> None:
        from graphrag_sdk.core.exceptions import LLMTimeoutError
        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        assert not is_transient_llm_error(ValueError("x"))
        assert not is_transient_llm_error(LLMTimeoutError("slow"))

    def test_a_loaded_openai_connection_error_is_found(self, monkeypatch) -> None:
        """Exercises the real lookup even where openai is not installed (CI):
        the classifier reads whatever ``openai`` module is loaded."""
        import sys
        import types

        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        class APIConnectionError(Exception):
            pass

        fake_openai = types.ModuleType("openai")
        fake_openai.APIConnectionError = APIConnectionError  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "openai", fake_openai)
        assert is_transient_llm_error(APIConnectionError("Connection error."))
        assert not is_transient_llm_error(ValueError("x"))

    def test_custom_provider_connection_errors_are_transient(self, monkeypatch) -> None:
        """A custom provider on httpx, aiohttp or requests drops a connection
        the same way OpenRouter does; its status, if any, may sit on ``status``."""
        import sys
        import types

        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        class ClientConnectionError(Exception):
            pass

        class ServerDisconnectedError(ClientConnectionError):
            pass

        fake_aiohttp = types.ModuleType("aiohttp")
        fake_aiohttp.ClientConnectionError = ClientConnectionError  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)
        assert is_transient_llm_error(ServerDisconnectedError("Server disconnected"))

        class ClientResponseError(Exception):
            def __init__(self, status: int) -> None:
                super().__init__(f"{status}")
                self.status = status

        assert is_transient_llm_error(ClientResponseError(503))
        assert not is_transient_llm_error(ClientResponseError(401))

        httpx = pytest.importorskip("httpx")
        assert is_transient_llm_error(httpx.ConnectError("refused"))
        assert is_transient_llm_error(httpx.RemoteProtocolError("Server disconnected"))
        assert not is_transient_llm_error(httpx.UnsupportedProtocol("ftp://"))

    def test_a_wrapped_connection_error_is_transient(self) -> None:
        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        def wrapped(cause: Exception, *, hide: bool = False) -> RuntimeError:
            try:
                try:
                    raise cause
                except Exception as inner:
                    if hide:
                        raise RuntimeError("provider failed") from None
                    raise RuntimeError("provider failed") from inner
            except RuntimeError as outer:
                return outer

        assert is_transient_llm_error(wrapped(ConnectionResetError("reset")))
        assert not is_transient_llm_error(wrapped(ConnectionResetError("reset"), hide=True))
        assert not is_transient_llm_error(wrapped(ValueError("bad config")))

    def test_a_missing_dependency_is_not_transient_even_as_a_500(self) -> None:
        """LiteLLM wraps e.g. a missing google-auth for vertex_ai/ models in an
        APIConnectionError with status 500; retrying cannot install it."""
        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        try:
            try:
                raise ModuleNotFoundError("No module named 'google'")
            except ModuleNotFoundError as missing:
                raise _ProviderError(500) from missing
        except _ProviderError as wrapped:
            assert not is_transient_llm_error(wrapped)
        assert is_transient_llm_error(_ProviderError(500))

    def test_an_exception_group_is_transient_only_if_every_member_is(self) -> None:
        import builtins

        group = getattr(builtins, "ExceptionGroup", None)
        if group is None:
            pytest.skip("ExceptionGroup needs Python 3.11+")
        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        assert is_transient_llm_error(
            group("fan-out", [ConnectionResetError("a"), _ProviderError(503)])
        )
        assert not is_transient_llm_error(
            group("fan-out", [ConnectionResetError("a"), ValueError("b")])
        )

        # A member that is a "500" wrapping a missing dependency (as LiteLLM
        # reports one) keeps the group permanent too.
        try:
            try:
                raise ModuleNotFoundError("No module named 'google'")
            except ModuleNotFoundError as missing:
                raise _ProviderError(500) from missing
        except _ProviderError as wrapped:
            assert not is_transient_llm_error(
                group("fan-out", [ConnectionResetError("a"), wrapped])
            )

    def test_classifying_does_not_import_openai(self, monkeypatch) -> None:
        """An openai exception cannot exist unless openai is loaded, and a cold
        import on the first error would block the event loop."""
        import sys

        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        monkeypatch.delitem(sys.modules, "openai", raising=False)
        assert not is_transient_llm_error(ValueError("x"))
        assert "openai" not in sys.modules

    def test_a_mocked_openai_module_does_not_break_classifying(self, monkeypatch) -> None:
        """Tests that put a MagicMock in sys.modules['openai'] (as the provider
        tests do) must not turn every error into a TypeError from isinstance."""
        import sys
        from unittest.mock import MagicMock

        from graphrag_sdk.core.providers._retry import is_transient_llm_error

        monkeypatch.setitem(sys.modules, "openai", MagicMock())
        assert not is_transient_llm_error(ValueError("x"))
        assert is_transient_llm_error(ConnectionResetError("reset"))


# ── _validate_proposal ─────────────────────────────────────────────


class TestValidateProposal:
    def test_accepts_valid_proposal(self) -> None:
        proposal = ChunkProposal(
            entities=[
                _ProposedEntity(label="Person", properties=[]),
                _ProposedEntity(label="Company", properties=[]),
            ],
            relations=[
                _ProposedRelation(label="WORKS_AT", patterns=[("Person", "Company")], properties=[])
            ],
        )
        assert _validate_proposal(proposal) == []

    def test_rejects_reserved_entity_label(self) -> None:
        """An LLM-proposed `Document` type must be sent back for correction
        here, in the retry loop, rather than persisted and left to break
        every later ingest."""
        proposal = ChunkProposal(
            entities=[_ProposedEntity(label="Document", properties=[])],
            relations=[],
        )
        errors = _validate_proposal(proposal)
        assert any("reserved" in e and "Document" in e for e in errors)

    def test_rejects_reserved_entity_label_with_surrounding_whitespace(self) -> None:
        """`reject_reserved_labels` strips before matching, so a proposal of
        `"Document "` must be caught here as a retryable error too -- otherwise
        it slips past the retry loop and is raised from `register` instead."""
        proposal = ChunkProposal(
            entities=[_ProposedEntity(label=" Document ", properties=[])],
            relations=[],
        )
        errors = _validate_proposal(proposal)
        assert any("reserved" in e and "Document" in e for e in errors)

    def test_rejects_bad_attribute_type(self) -> None:
        proposal = ChunkProposal(
            entities=[
                _ProposedEntity(
                    label="Person",
                    properties=[_ProposedAttribute(name="age", type="INT")],
                )
            ],
            relations=[],
        )
        errors = _validate_proposal(proposal)
        assert any("INT" in e for e in errors)

    def test_rejects_reserved_attribute_name_on_entity(self) -> None:
        """Truly-internal reserved names are rejected on entities."""
        # `description` is one of the names the SDK auto-fills on every node;
        # `name` is the entity identifier and is allowed in the schema as
        # documentation (filtered out of extraction). This test uses
        # `description` to ensure non-managed reserved names still raise.
        proposal = ChunkProposal(
            entities=[
                _ProposedEntity(
                    label="Person",
                    properties=[_ProposedAttribute(name="description")],
                )
            ],
            relations=[],
        )
        errors = _validate_proposal(proposal)
        assert any("reserved" in e for e in errors)

    @pytest.mark.parametrize("name", ["description_piece_count", "descriptions"])
    def test_rejects_the_description_bookkeeping_names_on_entities(self, name) -> None:
        """How the SDK stores a description: never an attribute."""
        proposal = ChunkProposal(
            entities=[_ProposedEntity(label="Person", properties=[_ProposedAttribute(name=name)])],
            relations=[],
        )
        assert any("reserved" in e for e in _validate_proposal(proposal))

    def test_accepts_name_as_sdk_managed_attribute_on_entity(self) -> None:
        """`name` is in _RESERVED but in _SDK_MANAGED — allowed on entities."""
        proposal = ChunkProposal(
            entities=[
                _ProposedEntity(
                    label="Person",
                    properties=[_ProposedAttribute(name="name", type="STRING")],
                )
            ],
            relations=[],
        )
        assert _validate_proposal(proposal) == []

    def test_rejects_name_on_relation_attribute(self) -> None:
        """`name` is SDK-managed on entities but relations don't have a
        name field, so it must still be rejected there."""
        proposal = ChunkProposal(
            entities=[_ProposedEntity(label="Person")],
            relations=[
                _ProposedRelation(
                    label="MENTIONS",
                    properties=[_ProposedAttribute(name="name")],
                )
            ],
        )
        errors = _validate_proposal(proposal)
        assert any("reserved" in e for e in errors)

    def test_rejects_reserved_attribute_name_on_relation(self) -> None:
        proposal = ChunkProposal(
            entities=[_ProposedEntity(label="Person")],
            relations=[
                _ProposedRelation(
                    label="MENTIONS",
                    properties=[_ProposedAttribute(name="source_chunk_ids")],
                )
            ],
        )
        errors = _validate_proposal(proposal)
        assert any("reserved" in e for e in errors)

    def test_rejects_pattern_with_missing_entity(self) -> None:
        proposal = ChunkProposal(
            entities=[_ProposedEntity(label="Person")],
            relations=[
                _ProposedRelation(
                    label="WORKS_AT",
                    patterns=[("Person", "Company")],  # Company not declared
                )
            ],
        )
        errors = _validate_proposal(proposal)
        assert any("Company" in e for e in errors)


# ── discover_ontology pipeline ─────────────────────────────────────


class TestPipeline:
    @pytest.mark.asyncio
    async def test_one_doc_one_chunk_end_to_end(self, tmp_path: Path) -> None:
        # Source file with one chunk's worth of text.
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme Corp.")

        # Sequence: 1 doc summary + 1 chunk proposal + 1 normalize.
        llm = RecordingMockLLM(
            [
                _valid_doc_summary_json(),
                _valid_chunk_proposal_json(),
                _valid_normalized_json(),
            ]
        )

        ontology = await discover_ontology(
            str(src),
            llm,
            sample_chunks_per_doc=1,
            max_retries=1,
            concurrency=1,
            chunker=FixedChunker(["Alice works at Acme Corp."]),
            seed=42,
        )

        assert len(llm.all_calls) == 3, "Expected 1 summary + 1 chunk + 1 normalize"
        labels = {e.label for e in ontology.entities}
        assert {"Person", "Company"} <= labels
        rel_labels = {r.label for r in ontology.relations}
        assert "WORKS_AT" in rel_labels

    @pytest.mark.asyncio
    async def test_existing_prior_is_merged_into_result(self, tmp_path: Path) -> None:
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme Corp.")
        existing = Ontology(
            entities=[Entity(label="Document", description="A file")],
            relations=[],
        )
        llm = RecordingMockLLM(
            [
                _valid_doc_summary_json(),
                _valid_chunk_proposal_json(),
                _valid_normalized_json(),
            ]
        )
        result = await discover_ontology(
            str(src),
            llm,
            existing=existing,
            sample_chunks_per_doc=1,
            max_retries=1,
            concurrency=1,
            chunker=FixedChunker(["Alice works at Acme Corp."]),
            seed=42,
        )
        labels = {e.label for e in result.entities}
        assert "Document" in labels  # from `existing`
        assert "Person" in labels  # from discovery

    @pytest.mark.asyncio
    async def test_soft_fails_on_unrecoverable_chunk(self, tmp_path: Path) -> None:
        """A chunk that exhausts its retries is skipped, not fatal."""
        src = tmp_path / "doc.txt"
        src.write_text("Some content.")
        # Sequence: summary OK, chunk1 fails twice (bad+bad), chunk2 succeeds,
        # then normalize succeeds.
        llm = RecordingMockLLM(
            [
                _valid_doc_summary_json(),  # 1: summary
                "garbage",  # 2: chunk1 attempt 1
                "still bad",  # 3: chunk1 attempt 2 → exhausted
                _valid_chunk_proposal_json(),  # 4: chunk2 attempt 1 OK
                _valid_normalized_json(),  # 5: normalize
            ]
        )
        result = await discover_ontology(
            str(src),
            llm,
            sample_chunks_per_doc=2,
            max_retries=1,  # 1 initial + 1 retry = 2 attempts per call
            concurrency=1,  # sequential so the script order is deterministic
            chunker=FixedChunker(["chunk1 text", "chunk2 text"]),
            seed=42,
        )
        # Despite chunk1 failing, the final ontology came through.
        assert len(result.entities) >= 1
        assert {"Person", "Company"} <= {e.label for e in result.entities}

    @pytest.mark.asyncio
    async def test_classmethod_dispatches(self, tmp_path: Path) -> None:
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme Corp.")
        llm = RecordingMockLLM(
            [
                _valid_doc_summary_json(),
                _valid_chunk_proposal_json(),
                _valid_normalized_json(),
            ]
        )
        ontology = await Ontology.from_sources(
            str(src),
            llm,
            sample_chunks_per_doc=1,
            max_retries=1,
            concurrency=1,
            chunker=FixedChunker(["text"]),
            seed=42,
        )
        assert isinstance(ontology, Ontology)
        assert {"Person", "Company"} <= {e.label for e in ontology.entities}

    @pytest.mark.asyncio
    async def test_normalization_failure_falls_back_to_unnormalized(self, tmp_path: Path) -> None:
        """If the final normalize LLM call fails, return the merged draft."""
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme.")
        # Summary OK, chunk OK, normalize permanently bad.
        llm = RecordingMockLLM(
            [
                _valid_doc_summary_json(),
                _valid_chunk_proposal_json(),
                "still not json",
                "still not json",
            ]
        )
        result = await discover_ontology(
            str(src),
            llm,
            sample_chunks_per_doc=1,
            max_retries=1,
            concurrency=1,
            chunker=FixedChunker(["text"]),
            seed=42,
        )
        # Fell back to the un-normalized merged draft, which still has the entities.
        assert {"Person", "Company"} <= {e.label for e in result.entities}


class _ScriptedLLM(RecordingMockLLM):
    """Each call takes the next step: a reply, or an exception to raise."""

    def __init__(self, steps: list[str | BaseException]) -> None:
        super().__init__(responses=[])
        self._steps = list(steps)

    async def ainvoke_messages(self, messages, *, max_retries=3, **kwargs):
        self.all_calls.append([m.model_copy() for m in messages])
        step = self._steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        from graphrag_sdk.core.models import LLMResponse

        return LLMResponse(content=step)


class TestPipelineTemporaryFailures:
    """A temporary model failure that outlasts the wrapper's retries (three
    tries per call) takes the same fallback as a call that never returned
    valid JSON, except for a chunk proposal: skipping every chunk during an
    outage would return an empty draft as if the documents held nothing."""

    @pytest.fixture(autouse=True)
    def _no_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def _sleep(delay: float) -> None:
            return None

        monkeypatch.setattr("graphrag_sdk.discovery.instructor.asyncio.sleep", _sleep)

    @staticmethod
    async def _run(tmp_path: Path, llm: _ScriptedLLM) -> Ontology:
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme.")
        return await discover_ontology(
            str(src),
            llm,
            sample_chunks_per_doc=1,
            max_retries=0,
            concurrency=1,
            chunker=FixedChunker(["text"]),
            seed=42,
        )

    @pytest.mark.asyncio
    async def test_normalization_falls_back_to_the_merged_draft(self, tmp_path: Path) -> None:
        down = [_ProviderError(503) for _ in range(3)]
        llm = _ScriptedLLM([_valid_doc_summary_json(), _valid_chunk_proposal_json(), *down])
        result = await self._run(tmp_path, llm)
        assert {"Person", "Company"} <= {e.label for e in result.entities}
        assert len(llm.all_calls) == 5

    @pytest.mark.asyncio
    async def test_the_summary_is_skipped_and_the_chunks_still_run(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        down = [_ProviderError(503) for _ in range(3)]
        llm = _ScriptedLLM(
            [*down, _valid_chunk_proposal_json(), _valid_normalized_json()],
        )
        with caplog.at_level("WARNING"):
            result = await self._run(tmp_path, llm)
        assert {"Person", "Company"} <= {e.label for e in result.entities}
        # The source path (the document id) stays out of WARNING logs.
        assert not [r for r in caplog.records if str(tmp_path) in r.getMessage()]

    @pytest.mark.asyncio
    async def test_a_chunk_proposal_still_fails_the_run(self, tmp_path: Path) -> None:
        down = [_ProviderError(503) for _ in range(3)]
        llm = _ScriptedLLM([_valid_doc_summary_json(), *down])
        with pytest.raises(_ProviderError):
            await self._run(tmp_path, llm)

    @pytest.mark.asyncio
    async def test_the_grounded_trim_keeps_every_property(self) -> None:
        from graphrag_sdk.discovery.pipeline import _trim_type_properties

        properties = [
            Attribute(name="name", type="STRING"),
            Attribute(name="founded", type="DATE"),
        ]
        llm = _ScriptedLLM([_ProviderError(503) for _ in range(3)])
        kept = await _trim_type_properties(
            llm,
            "Company",
            properties,
            [TextChunk(text="Acme was founded in 1999.", index=0, uid="c0")],
            max_retries=0,
        )
        assert kept == properties
        assert len(llm.all_calls) == 3

    @pytest.mark.asyncio
    async def test_a_failing_chunk_cancels_the_calls_still_in_flight(self, tmp_path: Path) -> None:
        """The run fails as soon as one chunk does; the other calls must not
        keep running (and retrying) in the background after that."""
        import asyncio

        from graphrag_sdk.core.models import LLMResponse

        class _OneHangs(RecordingMockLLM):
            def __init__(self) -> None:
                super().__init__(responses=[])
                self.cancelled = False

            async def ainvoke_messages(self, messages, *, max_retries=3, **kwargs):
                prompt = messages[-1].content
                if "FAILING-CHUNK" in prompt:
                    raise _ProviderError(401)
                if "HANGING-CHUNK" in prompt:
                    try:
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        self.cancelled = True
                        raise
                return LLMResponse(content=_valid_doc_summary_json())

        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme.")
        llm = _OneHangs()
        with pytest.raises(_ProviderError):
            await discover_ontology(
                str(src),
                llm,
                sample_chunks_per_doc=2,
                max_retries=0,
                concurrency=2,
                chunker=FixedChunker(["HANGING-CHUNK", "FAILING-CHUNK"]),
                seed=42,
            )
        assert llm.cancelled

    @pytest.mark.asyncio
    async def test_a_permanent_error_on_normalization_still_fails_the_run(
        self, tmp_path: Path
    ) -> None:
        llm = _ScriptedLLM(
            [_valid_doc_summary_json(), _valid_chunk_proposal_json(), _ProviderError(401)]
        )
        with pytest.raises(_ProviderError):
            await self._run(tmp_path, llm)


# ── _ensure_sdk_managed_attributes ────────────────────────────────


class TestEnsureSDKManagedAttributes:
    def test_adds_name_to_entity_that_lacks_it(self) -> None:
        ont = Ontology(entities=[Entity(label="Person", properties=[Attribute(name="role")])])
        result = _ensure_sdk_managed_attributes(ont)
        person = next(e for e in result.entities if e.label == "Person")
        attr_names = [a.name for a in person.properties]
        assert "name" in attr_names
        assert attr_names[0] == "name", "name should appear first"
        assert "role" in attr_names

    def test_preserves_existing_name_attribute(self) -> None:
        original_attr = Attribute(name="name", type="STRING", description="custom")
        ont = Ontology(entities=[Entity(label="Person", properties=[original_attr])])
        result = _ensure_sdk_managed_attributes(ont)
        person = next(e for e in result.entities if e.label == "Person")
        # The original (custom-described) attribute is kept, not overwritten.
        name_attr = next(a for a in person.properties if a.name == "name")
        assert name_attr.description == "custom"

    def test_no_op_on_empty_ontology(self) -> None:
        empty = Ontology()
        assert _ensure_sdk_managed_attributes(empty).entities == []

    def test_returns_same_instance_when_nothing_changes(self) -> None:
        """Optimisation check — don't rebuild when every entity already has name."""
        ont = Ontology(
            entities=[
                Entity(label="Person", properties=[Attribute(name="name")]),
                Entity(label="Company", properties=[Attribute(name="name")]),
            ]
        )
        assert _ensure_sdk_managed_attributes(ont) is ont

    def test_does_not_touch_relations(self) -> None:
        """Relations are not entity-shaped; no name attribute is added there."""
        rel = Relation(label="WORKS_AT", patterns=[("Person", "Company")])
        ont = Ontology(entities=[Entity(label="Person")], relations=[rel])
        result = _ensure_sdk_managed_attributes(ont)
        result_rel = next(r for r in result.relations if r.label == "WORKS_AT")
        assert result_rel.properties == []


# ── _diff_ontologies (Layer B internal) ────────────────────────────


class TestDiffOntologies:
    def test_empty_diff_when_identical(self) -> None:
        ont = Ontology(
            entities=[Entity(label="Person")],
            relations=[Relation(label="KNOWS", patterns=[("Person", "Person")])],
        )
        proposal = _diff_ontologies(ont, ont)
        assert proposal.is_empty

    def test_detects_new_entity(self) -> None:
        existing = Ontology(entities=[Entity(label="Person")])
        discovered = Ontology(entities=[Entity(label="Person"), Entity(label="Company")])
        proposal = _diff_ontologies(existing, discovered)
        assert [e.label for e in proposal.new_entities] == ["Company"]
        assert proposal.new_attributes == []

    def test_detects_new_attribute_on_existing_entity(self) -> None:
        existing = Ontology(entities=[Entity(label="Person")])
        discovered = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[Attribute(name="role", type="STRING")],
                )
            ]
        )
        proposal = _diff_ontologies(existing, discovered)
        assert proposal.new_entities == []
        assert len(proposal.new_attributes) == 1
        owner, attr = proposal.new_attributes[0]
        assert owner == "Person"
        assert attr.name == "role"

    def test_detects_new_relation_and_pattern(self) -> None:
        existing = Ontology(
            entities=[Entity(label="Person"), Entity(label="Company")],
            relations=[Relation(label="WORKS_AT", patterns=[("Person", "Company")])],
        )
        discovered = Ontology(
            entities=[Entity(label="Person"), Entity(label="Company")],
            relations=[
                Relation(
                    label="WORKS_AT",
                    patterns=[("Person", "Company"), ("Person", "NonProfit")],
                ),
                Relation(label="FOUNDED", patterns=[("Person", "Company")]),
            ],
        )
        proposal = _diff_ontologies(existing, discovered)
        assert [r.label for r in proposal.new_relations] == ["FOUNDED"]
        assert proposal.new_patterns == [("WORKS_AT", "Person", "NonProfit")]

    def test_detects_new_attribute_on_existing_relation(self) -> None:
        """A discovered relation that adds a new property to an existing
        relation label must surface in proposal.new_attributes — without
        this we silently drop relation-property additions."""
        existing = Ontology(
            entities=[Entity(label="Person"), Entity(label="Company")],
            relations=[Relation(label="WORKS_AT", patterns=[("Person", "Company")])],
        )
        discovered = Ontology(
            entities=[Entity(label="Person"), Entity(label="Company")],
            relations=[
                Relation(
                    label="WORKS_AT",
                    patterns=[("Person", "Company")],
                    properties=[Attribute(name="since", type="DATE")],
                )
            ],
        )
        proposal = _diff_ontologies(existing, discovered)
        assert any(
            owner == "WORKS_AT" and attr.name == "since" for owner, attr in proposal.new_attributes
        )

    def test_does_not_propose_deletions(self) -> None:
        """Schema-shrinking is never proposed — absence from the new corpus
        is not evidence of irrelevance."""
        existing = Ontology(entities=[Entity(label="Person"), Entity(label="Country")])
        discovered = Ontology(entities=[Entity(label="Person")])
        proposal = _diff_ontologies(existing, discovered)
        assert proposal.is_empty


# ── suggest_extensions (Layer B end-to-end) ────────────────────────


class TestSuggestExtensions:
    @pytest.mark.asyncio
    async def test_returns_proposal_with_additions_only(self, tmp_path: Path) -> None:
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme Corp.")
        existing = Ontology(entities=[Entity(label="Person")])
        # Discovery emits Person + Company + WORKS_AT(Person, Company).
        llm = RecordingMockLLM(
            [
                _valid_doc_summary_json(),
                _valid_chunk_proposal_json(),
                _valid_normalized_json(),
            ]
        )
        proposal = await suggest_extensions(
            existing,
            str(src),
            llm,
            sample_chunks_per_doc=1,
            max_retries=1,
            concurrency=1,
            chunker=FixedChunker(["text"]),
            seed=42,
        )
        assert isinstance(proposal, SchemaExtensionProposal)
        new_labels = {e.label for e in proposal.new_entities}
        assert "Company" in new_labels
        assert "Person" not in new_labels  # already in `existing`
        assert any(r.label == "WORKS_AT" for r in proposal.new_relations)
        assert proposal.sources_scanned == [str(src)]

    @pytest.mark.asyncio
    async def test_proposal_is_empty_when_discovery_adds_nothing(self, tmp_path: Path) -> None:
        """If the discovery output is already covered by ``existing``,
        the proposal returns empty."""
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme Corp.")
        existing = Ontology(
            entities=[Entity(label="Person"), Entity(label="Company")],
            relations=[Relation(label="WORKS_AT", patterns=[("Person", "Company")])],
        )
        llm = RecordingMockLLM(
            [
                _valid_doc_summary_json(),
                _valid_chunk_proposal_json(),
                _valid_normalized_json(),
            ]
        )
        proposal = await suggest_extensions(
            existing,
            str(src),
            llm,
            sample_chunks_per_doc=1,
            max_retries=1,
            concurrency=1,
            chunker=FixedChunker(["text"]),
            seed=42,
        )
        assert proposal.is_empty
        # Coarse evidence still populated.
        assert proposal.sources_scanned == [str(src)]


# ── Catalog + grounded discovery ───────────────────────────────────


# Minimal Schema.org JSON-LD subset used to exercise DBpediaCatalog's
# Schema.org lookup branch without touching the network. Realistic
# shape — same ``@graph`` / ``@type`` / ``schema:domainIncludes`` /
# ``rdfs:subClassOf`` keys the live endpoint emits. Just enough to
# cover all parsing branches.
_SCHEMA_ORG_FIXTURE = json.dumps(
    {
        "@context": {"schema": "https://schema.org/", "rdf": "...", "rdfs": "..."},
        "@graph": [
            {
                "@id": "schema:Person",
                "@type": "rdfs:Class",
                "rdfs:label": "Person",
                "rdfs:comment": "A human individual.",
            },
            {
                "@id": "schema:Organization",
                "@type": "rdfs:Class",
                "rdfs:label": "Organization",
                "rdfs:comment": "A business or institution.",
            },
            {
                "@id": "schema:Place",
                "@type": "rdfs:Class",
                "rdfs:label": "Place",
                "rdfs:comment": "A geographic place.",
            },
            {
                "@id": "schema:CreativeWork",
                "@type": "rdfs:Class",
                "rdfs:label": "CreativeWork",
                "rdfs:comment": "An authored work.",
            },
            {
                "@id": "schema:Article",
                "@type": "rdfs:Class",
                "rdfs:label": "Article",
                "rdfs:comment": "An article.",
                "rdfs:subClassOf": {"@id": "schema:CreativeWork"},
            },
            # Attribute on Person: birthDate → Date (primitive range).
            {
                "@id": "schema:birthDate",
                "@type": "rdf:Property",
                "rdfs:comment": "Date of birth.",
                "schema:domainIncludes": {"@id": "schema:Person"},
                "schema:rangeIncludes": {"@id": "schema:Date"},
            },
            # Relation on Person: worksFor → Organization (entity range).
            {
                "@id": "schema:worksFor",
                "@type": "rdf:Property",
                "rdfs:comment": "Organization the Person works for.",
                "schema:domainIncludes": {"@id": "schema:Person"},
                "schema:rangeIncludes": {"@id": "schema:Organization"},
            },
            # Attribute on CreativeWork: datePublished → Date. Article
            # should inherit this via subClassOf.
            {
                "@id": "schema:datePublished",
                "@type": "rdf:Property",
                "rdfs:comment": "Date the work was published.",
                "schema:domainIncludes": {"@id": "schema:CreativeWork"},
                "schema:rangeIncludes": {"@id": "schema:Date"},
            },
            # Relation on CreativeWork: author → Person. Article should
            # inherit this too.
            {
                "@id": "schema:author",
                "@type": "rdf:Property",
                "rdfs:comment": "The author of the work.",
                "schema:domainIncludes": {"@id": "schema:CreativeWork"},
                "schema:rangeIncludes": {"@id": "schema:Person"},
            },
        ],
    }
).encode("utf-8")


def _mock_urlopen_fixture(*args, **kwargs):
    """Drop-in replacement for ``urllib.request.urlopen`` that yields the
    Schema.org fixture bytes as a context-manager-compatible BytesIO."""
    import io

    return io.BytesIO(_SCHEMA_ORG_FIXTURE)


# The two vocabularies DBpedia types an entity with. A bare name in the
# fixtures below is a ``dbo:`` type.
_TYPE_PREFIXES = {
    "dbo": "http://dbpedia.org/ontology/",
    "schema": "http://schema.org/",
}


# DBpedia SPARQL result fixture for ``link_entity``.
# Real Spotlight/SPARQL responses use this exact JSON shape.
def _dbpedia_sparql_fixture(types: list[str], query: str) -> bytes:
    """Synthesise a SPARQL-results JSON payload for the given types.

    Like the endpoint, it leaves out the vocabularies ``query`` filters out.
    """
    uris = []
    for t in types:
        vocabulary, _, local = t.rpartition(":")
        prefix = _TYPE_PREFIXES[vocabulary or "dbo"]
        if f'"{prefix}"' in query:
            uris.append(f"{prefix}{local}")
    return json.dumps(
        {
            "head": {"link": [], "vars": ["type"]},
            "results": {
                "distinct": False,
                "ordered": True,
                "bindings": [{"type": {"type": "uri", "value": uri}} for uri in uris],
            },
        }
    ).encode("utf-8")


def _make_mock_urlopen(*, sparql_types_for: dict[str, list[str]] | None = None):
    """Return a urlopen replacement that picks the right fixture by URL.

    - URLs containing ``schema.org`` → the Schema.org JSON-LD fixture
    - URLs containing ``sparql``     → a synthesised SPARQL result based
      on the entity name embedded in the query (via ``sparql_types_for``)
    """
    sparql_types_for = sparql_types_for or {}

    def _mock(url_or_request, *_args, **_kwargs):
        import io

        url = url_or_request.full_url if hasattr(url_or_request, "full_url") else url_or_request
        # Use parsed-host comparison rather than substring matching so
        # CodeQL's "incomplete URL substring sanitization" check doesn't
        # flag the dispatcher.
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        path = (parsed.path or "").lower()
        if host == "schema.org":
            return io.BytesIO(_SCHEMA_ORG_FIXTURE)
        if host == "dbpedia.org" and path.startswith("/sparql"):
            # Pull the entity name out of the SPARQL query string in the URL.
            decoded = urllib.parse.unquote(url)
            name = None
            for candidate in sparql_types_for.keys():
                if f'"{candidate}"@en' in decoded:
                    name = candidate
                    break
            types = sparql_types_for.get(name or "", []) if name else []
            return io.BytesIO(_dbpedia_sparql_fixture(types, decoded))
        raise ValueError(f"unexpected URL in mock urlopen: {url}")

    return _mock


class TestDBpediaCatalog:
    """Live-lookup DBpediaCatalog with the network mocked.

    DBpediaCatalog uses:
      - DBpedia SPARQL (https://dbpedia.org/sparql) for ``link_entity``
      - Schema.org JSON-LD (live) for ``lookup`` and ``relations_among``

    Both are mocked via a single replacement for
    ``urllib.request.urlopen`` that picks the right fixture by URL.
    """

    @pytest.fixture
    def catalog(self, tmp_path):
        """A fresh catalog with both endpoints mocked + cache under tmp_path."""
        from unittest.mock import patch
        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        mock = _make_mock_urlopen(
            sparql_types_for={
                "Albert Einstein": ["Person", "Scientist"],
                "Apple Inc.": ["schema:Organization", "Company", "Agent", "Organisation"],
                "Lake Superior": ["schema:Place", "Place", "Lake"],
            }
        )
        cache_path = tmp_path / "schema_org.json"
        with patch("graphrag_sdk.discovery.catalog.urllib.request.urlopen", new=mock):
            yield DBpediaCatalog(cache_path=cache_path)

    def test_link_entity_returns_dbpedia_types(self, catalog) -> None:
        """SPARQL response is parsed into local-name types."""
        types = catalog.link_entity("Albert Einstein")
        assert types == ["Person", "Scientist"]

    def test_link_entity_returns_the_schema_org_name_of_a_type(self, catalog) -> None:
        """DBpedia spells it ``Organisation``, which Schema.org does not have."""
        types = catalog.link_entity("Apple Inc.")
        assert [t for t in types if catalog.lookup(t)] == ["Organization"]

    def test_link_entity_lists_a_name_both_vocabularies_use_once(self, catalog) -> None:
        assert catalog.link_entity("Lake Superior") == ["Place", "Lake"]

    def test_link_entity_empty_string_short_circuits(self, catalog) -> None:
        assert catalog.link_entity("") == []

    def test_link_entity_unknown_name_returns_empty(self, catalog) -> None:
        # No entry in the SPARQL fixture → empty bindings → empty list.
        assert catalog.link_entity("Someone Not In KB") == []

    def test_sparql_escape_covers_control_characters(self) -> None:
        """A short literal may not hold a raw newline, tab or other control character."""
        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        assert DBpediaCatalog._sparql_escape("Ada\nLovelace") == "Ada\\nLovelace"
        assert DBpediaCatalog._sparql_escape("tab\there") == "tab\\there"
        assert DBpediaCatalog._sparql_escape("bell\x07") == "bell\\u0007"
        assert DBpediaCatalog._sparql_escape("delete\x7f") == "delete\\u007F"
        assert (
            DBpediaCatalog._sparql_escape('a "quote" and a \\ backslash')
            == 'a \\"quote\\" and a \\\\ backslash'
        )

    def test_link_entity_query_keeps_a_newline_out_of_the_literal(self, tmp_path) -> None:
        """A name with a newline still produces a single-line SPARQL query."""
        from unittest.mock import patch

        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        queries: list[str] = []
        inner = _make_mock_urlopen()

        def capture(url_or_request, *args, **kwargs):
            url = url_or_request.full_url if hasattr(url_or_request, "full_url") else url_or_request
            if "/sparql" in url:
                queries.append(urllib.parse.unquote(url))
            return inner(url_or_request, *args, **kwargs)

        with patch("graphrag_sdk.discovery.catalog.urllib.request.urlopen", new=capture):
            catalog = DBpediaCatalog(cache_path=tmp_path / "schema_org.json")
            catalog.link_entity("Ada\nLovelace")

        assert len(queries) == 1
        assert '"Ada\\nLovelace"@en' in queries[0]
        assert "\n" not in queries[0]

    def test_link_entity_results_are_cached(self, tmp_path) -> None:
        """A second link_entity call for the same name hits the in-memory
        cache and does not re-issue the SPARQL query."""
        from unittest.mock import patch, MagicMock
        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        spy = MagicMock(
            side_effect=_make_mock_urlopen(sparql_types_for={"Einstein": ["Person", "Scientist"]})
        )
        with patch("graphrag_sdk.discovery.catalog.urllib.request.urlopen", new=spy):
            cat = DBpediaCatalog(cache_path=tmp_path / "so.json")
            cat.link_entity("Einstein")
            cat.link_entity("Einstein")
            cat.link_entity("Einstein")

        def _call_url(call) -> str:
            arg = call.args[0]
            return arg.full_url if hasattr(arg, "full_url") else str(arg)

        sparql_calls = [c for c in spy.call_args_list if "sparql" in _call_url(c)]
        assert len(sparql_calls) == 1

    def test_link_entity_caller_cannot_change_the_cache(self, tmp_path) -> None:
        """Clearing the returned list does not empty the cached result."""
        from unittest.mock import patch

        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        mock = _make_mock_urlopen(sparql_types_for={"Einstein": ["Person"]})
        with patch("graphrag_sdk.discovery.catalog.urllib.request.urlopen", new=mock):
            cat = DBpediaCatalog(cache_path=tmp_path / "so.json")
            cat.link_entity("Einstein").clear()
            again = cat.link_entity("Einstein")
            again.clear()
            assert cat.link_entity("Einstein") == ["Person"]

    def test_link_entity_asks_again_after_a_failed_lookup(self, tmp_path) -> None:
        """A failed request says nothing about the name, so it is not cached as a miss."""
        from unittest.mock import MagicMock, patch

        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        answer = _make_mock_urlopen(sparql_types_for={"Einstein": ["Person"]})
        responses = iter([TimeoutError("timed out"), answer])

        def flaky(*args, **kwargs):
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            return response(*args, **kwargs)

        spy = MagicMock(side_effect=flaky)
        with patch("graphrag_sdk.discovery.catalog.urllib.request.urlopen", new=spy):
            cat = DBpediaCatalog(cache_path=tmp_path / "so.json")
            assert cat.link_entity("Einstein") == []
            assert cat.link_entity("Einstein") == ["Person"]
            # The answer is cached as usual.
            assert cat.link_entity("Einstein") == ["Person"]
        assert spy.call_count == 2

    def test_link_entity_caches_a_name_dbpedia_does_not_know(self, tmp_path) -> None:
        """An empty answer is an answer: it is cached like any other."""
        from unittest.mock import MagicMock, patch

        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        spy = MagicMock(side_effect=_make_mock_urlopen())
        with patch("graphrag_sdk.discovery.catalog.urllib.request.urlopen", new=spy):
            cat = DBpediaCatalog(cache_path=tmp_path / "so.json")
            assert cat.link_entity("Someone Not In KB") == []
            assert cat.link_entity("Someone Not In KB") == []
        assert spy.call_count == 1

    def test_lookup_returns_schema_org_provenance(self, catalog) -> None:
        """Person comes from Schema.org's JSON-LD vocabulary."""
        person = catalog.lookup("Person")
        assert person is not None
        assert person.label == "Person"
        assert person.description is not None
        assert "Schema.org: https://schema.org/Person" in person.description
        birth = next(a for a in person.properties if a.name == "birth_date")
        assert birth.type == "DATE"
        assert birth.description.startswith("Schema.org birthDate")

    def test_lookup_unknown_type_returns_none(self, catalog) -> None:
        assert catalog.lookup("Penguin") is None

    def test_relations_among_filters_to_input_set(self, catalog) -> None:
        rels = catalog.relations_among({"Person", "Organization"})
        for r in rels:
            for src, tgt in r.patterns:
                assert src in {"Person", "Organization"}
                assert tgt in {"Person", "Organization"}
        assert any(("Person", "Organization") in r.patterns for r in rels)

    def test_subclass_inherits_base_class_attributes(self, catalog) -> None:
        """Article subClassOf CreativeWork → Article inherits the attrs/relations."""
        article = catalog.lookup("Article")
        creative_work = catalog.lookup("CreativeWork")
        assert article is not None and creative_work is not None
        article_attrs = {a.name for a in article.properties}
        cw_attrs = {a.name for a in creative_work.properties}
        assert "date_published" in article_attrs
        assert cw_attrs <= article_attrs
        rels = catalog.relations_among({"Article", "Person"})
        assert any(r.label == "AUTHOR" for r in rels)

    def test_schema_org_cache_is_used_on_second_construction(self, tmp_path) -> None:
        from unittest.mock import patch, MagicMock
        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        cache_path = tmp_path / "so.json"
        with patch(
            "graphrag_sdk.discovery.catalog.urllib.request.urlopen",
            new=_make_mock_urlopen(),
        ):
            first = DBpediaCatalog(cache_path=cache_path)
            first.lookup("Person")
        assert cache_path.exists()
        sentinel = MagicMock(side_effect=AssertionError("schema.org should not be hit"))
        with patch("graphrag_sdk.discovery.catalog.urllib.request.urlopen", new=sentinel):
            second = DBpediaCatalog(cache_path=cache_path)
            assert second.lookup("Person") is not None

    def test_schema_org_fetch_failure_raises_when_cache_missing(self, tmp_path) -> None:
        from unittest.mock import patch, MagicMock
        from graphrag_sdk.discovery.catalog import (
            DBpediaCatalog,
            DBpediaFetchError,
        )

        cache_path = tmp_path / "missing.json"
        with patch(
            "graphrag_sdk.discovery.catalog.urllib.request.urlopen",
            new=MagicMock(side_effect=OSError("connection refused")),
        ):
            cat = DBpediaCatalog(cache_path=cache_path)
            with pytest.raises(DBpediaFetchError) as exc_info:
                cat.lookup("Person")
            # Use a multi-word phrase the catalog actually emits so this
            # doesn't look like an "is this URL Schema.org?" check (that's
            # the CodeQL "incomplete URL substring sanitization" complaint).
            msg = str(exc_info.value)
            assert "Schema.org vocabulary" in msg
            assert "no offline fallback" in msg.lower()


class TestDiscoverGrounded:
    """End-to-end grounded discovery with a mock catalog + mock extractor."""

    @pytest.fixture
    def tiny_catalog(self):
        """A toy in-process catalog with name→types and type→schema."""
        from graphrag_sdk.discovery.catalog import Catalog

        class _ToyCatalog(Catalog):
            _NAME_TO_TYPES = {
                "Alice": ["Person"],
                "Bob": ["Person"],
                "Acme": ["Organization"],
                "AcmeCorp": ["Organization"],
                "Paris": ["Place"],
            }

            def link_entity(self, name: str):
                return self._NAME_TO_TYPES.get(name, [])

            def lookup(self, name: str):
                if name == "Person":
                    return Entity(
                        label="Person",
                        properties=[Attribute(name="role", type="STRING")],
                    )
                if name == "Organization":
                    return Entity(
                        label="Organization",
                        properties=[Attribute(name="founded", type="DATE")],
                    )
                if name == "Place":
                    return Entity(label="Place", properties=[])
                return None

            def relations_among(self, names):
                wanted = set(names)
                result = []
                if {"Person", "Organization"} <= wanted:
                    result.append(Relation(label="WORKS_AT", patterns=[("Person", "Organization")]))
                if {"Person", "Place"} <= wanted:
                    result.append(Relation(label="BORN_IN", patterns=[("Person", "Place")]))
                return result

        return _ToyCatalog()

    class _FakeExtractor:
        """Returns scripted mention NAMES per chunk.

        In the new grounded flow, NER returns names (not types). The
        types come from the catalog's per-name lookup. Scripts here are
        lists of names per chunk — e.g. ``[["Alice", "Acme"]]`` means
        one chunk with two mentions.
        """

        def __init__(self, names_per_chunk: list[list[str]]) -> None:
            self._scripts = list(names_per_chunk)
            self._calls = 0

        async def extract_entities(self, text, entity_types, source_chunk_id):
            from graphrag_sdk.core.models import ExtractedEntity

            names = self._scripts[min(self._calls, len(self._scripts) - 1)]
            self._calls += 1
            return [
                ExtractedEntity(name=n, type=(entity_types[0] if entity_types else "person"))
                for n in names
            ]

    @pytest.mark.asyncio
    async def test_returns_only_types_detected_in_corpus(
        self, tmp_path: Path, tiny_catalog
    ) -> None:
        from graphrag_sdk.discovery.pipeline import discover_grounded

        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme")
        # Detect only Person + Organization — Place is in the catalog but
        # not in the corpus, so it must not appear in the result.
        extractor = self._FakeExtractor([["Alice", "Acme"]])
        ontology = await discover_grounded(
            str(src),
            catalog=tiny_catalog,
            entity_extractor=extractor,
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["Alice works at Acme"]),
            seed=42,
        )
        labels = {e.label for e in ontology.entities}
        assert labels == {"Person", "Organization"}
        rel_labels = {r.label for r in ontology.relations}
        assert "WORKS_AT" in rel_labels
        assert "BORN_IN" not in rel_labels

    @pytest.mark.asyncio
    async def test_catalog_lookups_respect_concurrency(self, tmp_path: Path) -> None:
        """concurrency=1 must cap in-flight catalog lookups, not just the trim (#472 item 9)."""
        import asyncio
        import threading

        from graphrag_sdk.discovery.catalog import Catalog
        from graphrag_sdk.discovery.pipeline import discover_grounded

        lock = threading.Lock()
        release = threading.Event()
        in_flight = 0
        peak = 0

        class _BlockingCatalog(Catalog):
            def link_entity(self, name: str):
                return {"Alice": ["Person"], "Acme": ["Organization"]}.get(name, [])

            def lookup(self, type_name: str):
                nonlocal in_flight, peak
                with lock:
                    in_flight += 1
                    peak = max(peak, in_flight)
                    (second_started if first_started.is_set() else first_started).set()
                release.wait(timeout=10)
                with lock:
                    in_flight -= 1
                return Entity(label=type_name, properties=[])

            def relations_among(self, names):
                return []

        first_started = threading.Event()
        second_started = threading.Event()
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme")
        task = asyncio.create_task(
            discover_grounded(
                str(src),
                catalog=_BlockingCatalog(),
                entity_extractor=self._FakeExtractor([["Alice", "Acme"]]),
                sample_chunks_per_doc=1,
                concurrency=1,
                chunker=FixedChunker(["Alice works at Acme"]),
                seed=42,
            )
        )

        try:
            # Wait for the first lookup to start, however slow the runner is.
            assert await asyncio.to_thread(first_started.wait, 30), "no catalog lookup started"
            # The first lookup is held; a second one starting while it is held
            # means the cap is not applied to the lookup.
            overlapped = await asyncio.to_thread(second_started.wait, 0.5)
            assert not overlapped, "2 catalog lookups ran at once with concurrency=1"
        finally:
            release.set()
        await asyncio.wait_for(task, timeout=30)
        assert peak == 1

    @pytest.mark.asyncio
    async def test_a_model_load_error_cancels_the_other_chunks_and_sources(
        self, tiny_catalog
    ) -> None:
        """A model that cannot load ends discovery at once: the other chunks of
        its source and the other sources still loading are cancelled, not left
        running after the caller has the error."""
        import asyncio

        from graphrag_sdk.core.exceptions import ModelLoadError
        from graphrag_sdk.core.models import DocumentInfo, DocumentOutput
        from graphrag_sdk.discovery.pipeline import discover_grounded
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import (
            EntityExtractor,
        )
        from graphrag_sdk.ingestion.loaders.base import LoaderStrategy

        cancelled: list[str] = []

        async def hang(what: str) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(what)
                raise

        class Loader(LoaderStrategy):
            async def load(self, source, ctx):
                if source == "slow":
                    await hang("source")
                return DocumentOutput(text="x", document_info=DocumentInfo(path=source))

        class Broken(EntityExtractor):
            async def extract_entities(self, text, entity_types, source_chunk_id):
                if text == "fail":
                    raise ModelLoadError("no model", hint="could not load")
                await hang("chunk")
                return []

        with pytest.raises(ModelLoadError):
            await asyncio.wait_for(
                discover_grounded(
                    ["fast", "slow"],
                    catalog=tiny_catalog,
                    entity_extractor=Broken(),
                    sample_chunks_per_doc=2,
                    concurrency=4,
                    chunker=FixedChunker(["hang", "fail"]),
                    loader=Loader(),
                    seed=1,
                ),
                timeout=5,
            )
        assert sorted(cancelled) == ["chunk", "source"]

    @pytest.mark.asyncio
    async def test_bridge_relations_to_existing_labels_are_surfaced(
        self, tmp_path: Path, tiny_catalog
    ) -> None:
        """If ``existing`` carries Person and the corpus surfaces only
        Organization, the catalog must still be queried with the union
        so the Person↔Organization bridge relation (``WORKS_AT``)
        appears in the result. Regression test for the gap where
        relations_among was called with detected_types only."""
        from graphrag_sdk.discovery.pipeline import discover_grounded

        src = tmp_path / "doc.txt"
        src.write_text("Acme Corp")
        existing = Ontology(entities=[Entity(label="Person")])
        # NER only sees Organization in the corpus.
        extractor = self._FakeExtractor([["Acme"]])
        ontology = await discover_grounded(
            str(src),
            catalog=tiny_catalog,
            entity_extractor=extractor,
            existing=existing,
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["Acme Corp"]),
            seed=42,
        )
        labels = {e.label for e in ontology.entities}
        assert {"Person", "Organization"} <= labels
        rel_labels = {r.label for r in ontology.relations}
        assert "WORKS_AT" in rel_labels, (
            "Bridge relation Person->Organization should appear because "
            "Person is in `existing` and Organization is newly detected — "
            "even though Person was not part of detected_types."
        )

    @pytest.mark.asyncio
    async def test_existing_prior_is_merged(self, tmp_path: Path, tiny_catalog) -> None:
        from graphrag_sdk.discovery.pipeline import discover_grounded

        src = tmp_path / "doc.txt"
        src.write_text("Alice")
        existing = Ontology(entities=[Entity(label="Document")])
        extractor = self._FakeExtractor([["Alice"]])
        result = await discover_grounded(
            str(src),
            catalog=tiny_catalog,
            entity_extractor=extractor,
            existing=existing,
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["Alice"]),
            seed=42,
        )
        labels = {e.label for e in result.entities}
        assert "Document" in labels
        assert "Person" in labels

    @pytest.mark.asyncio
    async def test_no_mentions_returns_empty_ontology_without_a_relation_lookup(
        self, tmp_path: Path, tiny_catalog
    ) -> None:
        """A corpus with no mentions yields the empty ontology instead of
        asking the catalog for relations the filter would drop anyway."""
        from graphrag_sdk.discovery.pipeline import discover_grounded

        def _unreachable(names):
            raise AssertionError("relations_among must not be called")

        tiny_catalog.relations_among = _unreachable
        src = tmp_path / "doc.txt"
        src.write_text("nothing to link here")
        extractor = self._FakeExtractor([[]])
        ontology = await discover_grounded(
            str(src),
            catalog=tiny_catalog,
            entity_extractor=extractor,
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["nothing to link here"]),
            seed=42,
        )
        assert ontology.entities == []
        assert ontology.relations == []

    @pytest.mark.asyncio
    async def test_from_sources_dispatches_to_grounded(self, tmp_path: Path, tiny_catalog) -> None:
        """Public API: from_sources(method='grounded') routes to grounded path."""
        src = tmp_path / "doc.txt"
        src.write_text("Alice works at Acme")
        extractor = self._FakeExtractor([["Alice", "Acme"]])
        ontology = await Ontology.from_sources(
            str(src),
            method="grounded",
            catalog=tiny_catalog,
            entity_extractor=extractor,
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["Alice works at Acme"]),
            seed=42,
        )
        assert {"Person", "Organization"} <= {e.label for e in ontology.entities}

    @pytest.mark.asyncio
    async def test_from_sources_with_dbpedia_finds_organizations(self, tmp_path: Path) -> None:
        """An organization DBpedia knows reaches the ontology, with its relations."""
        from unittest.mock import patch

        from graphrag_sdk.discovery.catalog import DBpediaCatalog

        text = "Tim Cook works at Apple Inc."
        src = tmp_path / "doc.txt"
        src.write_text(text)
        mock = _make_mock_urlopen(
            sparql_types_for={
                "Tim Cook": ["schema:Person", "Person"],
                "Apple Inc.": ["schema:Organization", "Company", "Agent", "Organisation"],
            }
        )
        with patch("graphrag_sdk.discovery.catalog.urllib.request.urlopen", new=mock):
            ontology = await Ontology.from_sources(
                str(src),
                method="grounded",
                catalog=DBpediaCatalog(cache_path=tmp_path / "schema_org.json"),
                entity_extractor=self._FakeExtractor([["Tim Cook", "Apple Inc."]]),
                sample_chunks_per_doc=1,
                concurrency=1,
                chunker=FixedChunker([text]),
                seed=42,
            )
        assert {e.label for e in ontology.entities} == {"Person", "Organization"}
        assert [(r.label, r.patterns) for r in ontology.relations] == [
            ("WORKS_FOR", [("Person", "Organization")])
        ]

    @pytest.mark.asyncio
    async def test_from_sources_grounded_requires_catalog(self, tmp_path: Path) -> None:
        src = tmp_path / "doc.txt"
        src.write_text("text")
        with pytest.raises(ValueError, match="catalog"):
            await Ontology.from_sources(
                str(src),
                method="grounded",
                sample_chunks_per_doc=1,
            )

    @pytest.mark.asyncio
    async def test_from_sources_llm_requires_llm(self, tmp_path: Path) -> None:
        src = tmp_path / "doc.txt"
        src.write_text("text")
        with pytest.raises(ValueError, match="llm"):
            await Ontology.from_sources(
                str(src),
                method="llm",
                sample_chunks_per_doc=1,
            )

    @pytest.mark.asyncio
    async def test_from_sources_unknown_method_raises(self, tmp_path: Path) -> None:
        src = tmp_path / "doc.txt"
        src.write_text("text")
        with pytest.raises(ValueError, match="unknown method"):
            await Ontology.from_sources(
                str(src),
                method="bogus",
                sample_chunks_per_doc=1,
            )


class TestGroundedTrim:
    """Per-type LLM trim pass on grounded discovery — passing llm to
    ``method="grounded"`` filters each catalog type's property list down
    to what the corpus actually mentions."""

    @pytest.fixture
    def trim_catalog(self):
        """Catalog whose Person carries many properties — the trim's job
        is to shrink this list."""
        from graphrag_sdk.discovery.catalog import Catalog

        class _RichCatalog(Catalog):
            def link_entity(self, name: str):
                return ["Person"] if name == "Alice" else []

            def lookup(self, name: str):
                if name == "Person":
                    return Entity(
                        label="Person",
                        properties=[
                            Attribute(name="name", type="STRING"),
                            Attribute(name="birth_date", type="DATE"),
                            Attribute(name="job_title", type="STRING"),
                            Attribute(name="email", type="STRING"),
                            Attribute(name="duns", type="STRING"),
                            Attribute(name="call_sign", type="STRING"),
                        ],
                    )
                return None

            def relations_among(self, names):
                return []

        return _RichCatalog()

    class _FakeExtractor:
        async def extract_entities(self, text, entity_types, source_chunk_id):
            from graphrag_sdk.core.models import ExtractedEntity

            # NER returns a NAME — the catalog's link_entity maps it to
            # a Person type downstream.
            return [ExtractedEntity(name="Alice", type="person")]

    @pytest.mark.asyncio
    async def test_trim_keeps_only_llm_selected_properties(
        self, tmp_path: Path, trim_catalog
    ) -> None:
        from graphrag_sdk.discovery.pipeline import discover_grounded

        src = tmp_path / "doc.txt"
        src.write_text("Alice is a software engineer born in 1990")
        # LLM keeps name + birth_date + job_title, drops the rest.
        llm = RecordingMockLLM([json.dumps({"keep": ["name", "birth_date", "job_title"]})])
        ontology = await discover_grounded(
            str(src),
            catalog=trim_catalog,
            llm=llm,
            entity_extractor=self._FakeExtractor(),
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["Alice is a software engineer born in 1990"]),
            seed=42,
        )
        person = next(e for e in ontology.entities if e.label == "Person")
        kept = {a.name for a in person.properties}
        assert kept == {"name", "birth_date", "job_title"}
        assert "duns" not in kept
        assert "call_sign" not in kept

    @pytest.mark.asyncio
    async def test_trim_always_keeps_name(self, tmp_path: Path, trim_catalog) -> None:
        """Even if the LLM forgets ``name``, the trim adds it back —
        the SDK-managed identifier filter relies on it being declared."""
        from graphrag_sdk.discovery.pipeline import discover_grounded

        src = tmp_path / "doc.txt"
        src.write_text("Alice was born in 1990")
        llm = RecordingMockLLM([json.dumps({"keep": ["birth_date"]})])
        ontology = await discover_grounded(
            str(src),
            catalog=trim_catalog,
            llm=llm,
            entity_extractor=self._FakeExtractor(),
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["Alice was born in 1990"]),
            seed=42,
        )
        person = next(e for e in ontology.entities if e.label == "Person")
        kept = {a.name for a in person.properties}
        assert "name" in kept
        assert "birth_date" in kept

    @pytest.mark.asyncio
    async def test_trim_soft_fails_to_full_list(self, tmp_path: Path, trim_catalog) -> None:
        """If the LLM call exhausts retries, the pipeline falls back to
        the catalog's full property list — flaky LLM does not silently
        lose schema information."""
        from graphrag_sdk.discovery.pipeline import discover_grounded

        src = tmp_path / "doc.txt"
        src.write_text("Alice")
        # All responses bad — the wrapper exhausts retries and raises
        # OntologyDiscoveryError, which discover_grounded catches.
        llm = RecordingMockLLM(["garbage", "still garbage"])
        ontology = await discover_grounded(
            str(src),
            catalog=trim_catalog,
            llm=llm,
            entity_extractor=self._FakeExtractor(),
            sample_chunks_per_doc=1,
            max_retries=1,
            concurrency=1,
            chunker=FixedChunker(["Alice"]),
            seed=42,
        )
        person = next(e for e in ontology.entities if e.label == "Person")
        # Full catalog list preserved.
        assert {a.name for a in person.properties} == {
            "name",
            "birth_date",
            "job_title",
            "email",
            "duns",
            "call_sign",
        }

    @pytest.mark.asyncio
    async def test_no_trim_when_llm_not_provided(self, tmp_path: Path, trim_catalog) -> None:
        """Without llm=, the catalog's full property list is returned —
        unchanged from the prior behavior."""
        from graphrag_sdk.discovery.pipeline import discover_grounded

        src = tmp_path / "doc.txt"
        src.write_text("Alice")
        ontology = await discover_grounded(
            str(src),
            catalog=trim_catalog,
            entity_extractor=self._FakeExtractor(),
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["Alice"]),
            seed=42,
        )
        person = next(e for e in ontology.entities if e.label == "Person")
        assert len(person.properties) == 6

    @pytest.mark.asyncio
    async def test_from_sources_grounded_with_llm_runs_trim(
        self, tmp_path: Path, trim_catalog
    ) -> None:
        """Public API: from_sources(method='grounded', llm=...) triggers trim."""
        src = tmp_path / "doc.txt"
        src.write_text("Alice")
        llm = RecordingMockLLM([json.dumps({"keep": ["name", "email"]})])
        ontology = await Ontology.from_sources(
            str(src),
            llm=llm,
            method="grounded",
            catalog=trim_catalog,
            entity_extractor=self._FakeExtractor(),
            sample_chunks_per_doc=1,
            concurrency=1,
            chunker=FixedChunker(["Alice"]),
            seed=42,
        )
        person = next(e for e in ontology.entities if e.label == "Person")
        assert {a.name for a in person.properties} == {"name", "email"}
