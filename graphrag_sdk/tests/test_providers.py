"""Tests for core/providers.py — Embedder and LLMInterface ABCs + built-in providers."""

from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from graphrag_sdk.core.exceptions import EmbeddingError, EmbeddingTimeoutError, LLMTimeoutError
from graphrag_sdk.core.models import LLMResponse
from graphrag_sdk.core.providers import (
    Embedder,
    LiteLLM,
    LiteLLMEmbedder,
    LLMBatchItem,
    LLMInterface,
    OpenRouterEmbedder,
    OpenRouterLLM,
)

# ── Concrete test implementations ──────────────────────────────


class SimpleEmbedder(Embedder):
    @property
    def model_name(self) -> str:
        return "simple-test-embedder"

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        return [float(len(text)), 0.5, 0.1]


class SimpleLLM(LLMInterface):
    def __init__(self) -> None:
        super().__init__(model_name="simple-test")

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        return LLMResponse(content=f"Echo: {prompt[:20]}")


class TestEmbedder:
    def test_embed_query(self):
        emb = SimpleEmbedder()
        result = emb.embed_query("hello")
        assert isinstance(result, list)
        assert len(result) == 3
        assert result[0] == 5.0  # len("hello")

    async def test_aembed_query_default(self):
        """Default async falls back to sync via asyncio.to_thread."""
        emb = SimpleEmbedder()
        result = await emb.aembed_query("world")
        assert isinstance(result, list)
        assert result[0] == 5.0  # len("world")

    async def test_aembed_query_timeout_raises_typed_error(self):
        class SlowEmbedder(SimpleEmbedder):
            def embed_query(self, text: str, **kwargs: Any) -> list[float]:
                time.sleep(0.05)
                return super().embed_query(text, **kwargs)

        emb = SlowEmbedder()
        with pytest.raises(EmbeddingTimeoutError, match="timed out"):
            await emb.aembed_query("world", timeout=0.001)

    async def test_aembed_documents_timeout_raises_typed_error(self):
        class SlowEmbedder(SimpleEmbedder):
            def embed_documents(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
                time.sleep(0.05)
                return super().embed_documents(texts, **kwargs)

        emb = SlowEmbedder()
        with pytest.raises(EmbeddingTimeoutError, match="timed out"):
            await emb.aembed_documents(["world"], timeout=0.001)

    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            Embedder()  # type: ignore[abstract]


class TestLLMInterface:
    def test_invoke(self):
        llm = SimpleLLM()
        response = llm.invoke("What is 2+2?")
        assert response.content.startswith("Echo:")
        assert "What is 2+2?" in response.content

    def test_model_name(self):
        llm = SimpleLLM()
        assert llm.model_name == "simple-test"

    def test_model_params_default(self):
        llm = SimpleLLM()
        assert llm.model_params == {}

    async def test_ainvoke_default(self):
        llm = SimpleLLM()
        response = await llm.ainvoke("Async test")
        assert response.content.startswith("Echo:")

    async def test_ainvoke_timeout_raises_typed_error(self):
        class SlowLLM(SimpleLLM):
            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                time.sleep(0.05)
                return super().invoke(prompt, **kwargs)

        llm = SlowLLM()
        with pytest.raises(LLMTimeoutError, match="timed out"):
            await llm.ainvoke("Async test", timeout=0.001, max_retries=1)

    async def test_ainvoke_rejects_non_positive_timeout(self):
        llm = SimpleLLM()
        with pytest.raises(ValueError, match="timeout must be > 0"):
            await llm.ainvoke("Async test", timeout=0)

    async def test_invoke_with_model(self):
        class Result(BaseModel):
            answer: int

        class StructuredLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="struct-test")

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                return LLMResponse(content='{"answer": 42}')

        llm = StructuredLLM()
        result = llm.invoke_with_model("What?", response_model=Result)
        assert isinstance(result, Result)
        assert result.answer == 42

    async def test_ainvoke_with_model(self):
        class Result(BaseModel):
            value: str

        class StructuredLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="struct-test")

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                return LLMResponse(content='{"value": "hello"}')

        llm = StructuredLLM()
        result = await llm.ainvoke_with_model("prompt", response_model=Result)
        assert result.value == "hello"

    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            LLMInterface(model_name="abstract")  # type: ignore[abstract]

    def test_max_concurrency_default(self):
        llm = SimpleLLM()
        assert llm.max_concurrency == 12

    def test_max_concurrency_custom(self):
        class CustomLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="custom", max_concurrency=5)

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                return LLMResponse(content="ok")

        llm = CustomLLM()
        assert llm.max_concurrency == 5

    async def test_ainvoke_warning_does_not_leak_exception_body(self, caplog):
        """S6: retry WARNING must not include multi-line exception bodies."""

        attempts = {"n": 0}
        secret_body = (
            "Authorization: Bearer SECRET_KEY_xyz\nresponse_body=...\nproxy=https://internal"
        )

        class FlakyLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="flaky")

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    error = RuntimeError(f"upstream 500\n{secret_body}")
                    error.status_code = 503  # type: ignore[attr-defined]
                    raise error
                return LLMResponse(content="ok")

        import logging

        llm = FlakyLLM()
        with caplog.at_level(logging.WARNING, logger="graphrag_sdk.core.providers.base"):
            response = await llm.ainvoke("hi", max_retries=3)
        assert response.content == "ok"

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings, "expected a retry WARNING"
        msg = warnings[0].getMessage()
        # Sanitized: class name + first line only, no leaked body
        assert "RuntimeError" in msg
        assert "upstream 500" in msg
        assert "SECRET_KEY_xyz" not in msg
        assert "proxy=" not in msg
        # Single-line invariant
        assert "\n" not in msg

    async def test_ainvoke_exhaustion_logs_error_without_exception_body(self, caplog):
        secret_body = "Authorization: Bearer SECRET_KEY_xyz\nproxy=https://internal"

        class FailingLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="fail")

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                error = RuntimeError(f"upstream 500\n{secret_body}")
                error.status_code = 503  # type: ignore[attr-defined]
                raise error

        import logging

        llm = FailingLLM()
        with caplog.at_level(logging.ERROR, logger="graphrag_sdk.core.providers.base"):
            with pytest.raises(RuntimeError):
                await llm.ainvoke("hi", max_retries=1)
        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert errors
        msg = errors[0].getMessage()
        assert "LLM call failed after 1 attempts" in msg
        assert "upstream 500" in msg
        assert "SECRET_KEY_xyz" not in msg
        assert "proxy=" not in msg

    @staticmethod
    def _failing_llm(error: Exception) -> LLMInterface:
        class FailingLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="fail")

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                raise error

        return FailingLLM()

    async def test_a_failure_the_caller_retries_is_not_logged_as_final(self, caplog):
        """Ontology discovery retries temporary failures itself: inside its
        retry loop a provider's last attempt is not final, so it must not log an
        ERROR (with the exception text) for a call that can still succeed."""
        import logging

        from graphrag_sdk.core.providers._retry import caller_retries_transient_errors

        error = RuntimeError("upstream 503: SECRET-REQUEST-BODY")
        error.status_code = 503  # type: ignore[attr-defined]
        with caplog.at_level(logging.DEBUG, logger="graphrag_sdk.core.providers.base"):
            with caller_retries_transient_errors(), pytest.raises(RuntimeError):
                await self._failing_llm(error).ainvoke("hi", max_retries=1)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert any("failed after 1 attempts" in r.getMessage() for r in caplog.records)

    async def test_a_permanent_failure_is_an_error_even_when_the_caller_retries(self, caplog):
        """The caller retries only temporary failures; a permanent one is final."""
        import logging

        from graphrag_sdk.core.providers._retry import caller_retries_transient_errors

        with caplog.at_level(logging.ERROR, logger="graphrag_sdk.core.providers.base"):
            with caller_retries_transient_errors(), pytest.raises(ValueError):
                await self._failing_llm(ValueError("bad request")).ainvoke("hi", max_retries=1)
        assert [r for r in caplog.records if r.levelno == logging.ERROR]


class TestSummarizeException:
    """S6: WARNING-level exception logs must be single-line and length-bounded."""

    def test_includes_class_name_and_message(self):
        from graphrag_sdk.core.providers._retry import summarize_exception

        s = summarize_exception(ValueError("bad input"))
        assert s == "ValueError: bad input"

    def test_class_name_only_when_message_is_empty(self):
        from graphrag_sdk.core.providers._retry import summarize_exception

        s = summarize_exception(RuntimeError())
        assert s == "RuntimeError"

    def test_strips_to_first_line(self):
        from graphrag_sdk.core.providers._retry import summarize_exception

        s = summarize_exception(RuntimeError("first line\nsecret payload\nmore"))
        assert "secret payload" not in s
        assert s == "RuntimeError: first line"

    def test_truncates_long_messages(self):
        from graphrag_sdk.core.providers._retry import summarize_exception

        long_msg = "x" * 1000
        s = summarize_exception(RuntimeError(long_msg))
        assert len(s) < 250  # class name + truncated body + ellipsis
        assert s.endswith("...")


class TestTransientEmbeddingError:
    """A token count is not an HTTP status: a batch refused for its length still splits."""

    def test_a_context_length_error_is_transient(self):
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        exc = Exception(
            "Error code: 400 - maximum context length is 8192 tokens, the input has 14019 tokens"
        )
        assert is_transient_embedding_error(exc) is True

    def test_a_token_count_containing_403_is_not_a_forbidden_status(self):
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        assert is_transient_embedding_error(Exception("the input has 4032 tokens")) is True

    def test_a_count_of_401_or_403_tokens_is_not_a_status(self):
        """A length refusal that reports exactly 401 or 403 tokens is still a
        length refusal: splitting the batch is what makes it pass."""
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        for count in ("401", "403", "401,000", "401 input", "403 total"):
            exc = Exception(
                f"Error code: 400 - maximum context length is 8192 tokens, "
                f"the input has {count} tokens"
            )
            assert is_transient_embedding_error(exc) is True

    def test_the_status_the_exception_carries_counts_without_a_number_in_the_text(self):
        """An openai APIStatusError keeps the raw body as its message, so a 403
        can read only "Forbidden": the status itself has to be read."""
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        class _Status(Exception):
            status_code = 403

        assert is_transient_embedding_error(_Status("Forbidden")) is False

        # A 400 that names a credential failure in its text still counts.
        class _BadRequest(Exception):
            status_code = 400

        assert is_transient_embedding_error(_BadRequest("Incorrect API key provided")) is False

    def test_a_status_before_a_comma_is_still_a_status(self):
        """``403, access denied`` is a status with punctuation, not a count."""
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        assert is_transient_embedding_error(Exception("403, access denied")) is False
        # A grouped count is still a count.
        assert is_transient_embedding_error(Exception("the input has 403,000 tokens")) is True

    def test_a_carried_status_decides_and_the_message_is_only_read_for_wording(self):
        """A 400 that happens to name a status number in its text stays a 400:
        the batch is split, not raised."""
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        class _BadRequest(Exception):
            status_code = 400

        length_refusal = _BadRequest(
            "maximum context length 8192, the input has 403 total input embedding tokens"
        )
        assert is_transient_embedding_error(length_refusal) is True
        # The credential wording still counts whatever the status.
        assert is_transient_embedding_error(_BadRequest("authentication failed")) is False

    def test_a_status_the_provider_could_not_map_lets_the_text_decide(self):
        """LiteLLM's ``APIConnectionError`` carries ``status_code`` 500 whatever
        the real reply was, so a gateway's 403 reaches us as a 500 whose text is
        the only place the status appears."""
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        class _ConnectionError(Exception):
            status_code = 500

        exc = _ConnectionError("litellm.APIConnectionError: <title>403 Forbidden</title>")
        assert is_transient_embedding_error(exc) is False
        # A 500 that names no status is still worth retrying by splitting.
        assert is_transient_embedding_error(_ConnectionError("upstream connect error")) is True

    def test_a_singular_unit_word_does_not_hide_a_status(self):
        """``401 invalid token`` names a credential failure, not a count."""
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        assert is_transient_embedding_error(Exception("401 invalid token")) is False
        assert is_transient_embedding_error(Exception("403 expired access token")) is False
        assert is_transient_embedding_error(Exception("403 Forbidden tokens")) is False
        # A plural unit after the number is still a count.
        assert is_transient_embedding_error(Exception("the input has 401 tokens")) is True

    def test_forbidden_content_in_a_bad_request_is_not_a_credential_failure(self):
        """A 400 that refuses one input for its content splits the batch so the
        other inputs are still embedded; only a 403 or a bare "Forbidden" reply
        is a credential failure."""
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        class _BadRequest(Exception):
            status_code = 400

        class _Forbidden(Exception):
            status_code = 403

        message = "input contains forbidden characters"
        assert is_transient_embedding_error(_BadRequest(message)) is True
        assert is_transient_embedding_error(Exception(message)) is True
        assert is_transient_embedding_error(_Forbidden(message)) is False
        assert is_transient_embedding_error(Exception("Forbidden")) is False

    def test_a_credential_word_before_the_unit_does_not_make_a_count(self):
        """``401 invalid bearer tokens`` is a credential failure, with or without
        the status on the exception; ``401 input tokens`` is still a count."""
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        class _Unauthorized(Exception):
            status_code = 401

        message = "401 invalid bearer tokens"
        assert is_transient_embedding_error(_Unauthorized(message)) is False
        assert is_transient_embedding_error(Exception(message)) is False
        assert is_transient_embedding_error(Exception("the input has 401 input tokens")) is True

    @pytest.mark.parametrize(
        "message",
        [
            "Error code: 401 - Incorrect API key provided",
            "Error code: 403 - permission denied",
            "Invalid API key",
            "unauthorized",
        ],
    )
    def test_a_credential_error_is_not_transient(self, message):
        from graphrag_sdk.core.providers._retry import is_transient_embedding_error

        assert is_transient_embedding_error(Exception(message)) is False

    def test_a_batch_refused_for_its_length_is_embedded_by_splitting_it(self):
        from graphrag_sdk.core.providers._retry import binary_split_retry_sync

        calls: list[list[str]] = []

        def embed(texts: list[str], **kwargs: Any) -> list[list[float]]:
            calls.append(list(texts))
            if len(texts) > 1:
                raise Exception(
                    "Error code: 400 - maximum context length is 8192 tokens, "
                    "the input has 14019 tokens"
                )
            return [[float(len(text))] for text in texts]

        assert binary_split_retry_sync(embed, ["a", "bb", "ccc"]) == [
            [1.0],
            [2.0],
            [3.0],
        ]
        assert calls[0] == ["a", "bb", "ccc"]


class TestLLMBatchItem:
    def test_ok_with_response(self):
        item = LLMBatchItem(index=0, response=LLMResponse(content="hi"))
        assert item.ok is True
        assert item.error is None

    def test_not_ok_with_error(self):
        item = LLMBatchItem(index=1, error=RuntimeError("fail"))
        assert item.ok is False
        assert item.response is None

    def test_index_preserved(self):
        item = LLMBatchItem(index=42, response=LLMResponse(content=""))
        assert item.index == 42


class TestAbatchInvoke:
    @pytest.mark.asyncio
    async def test_returns_all_results(self):
        llm = SimpleLLM()
        prompts = ["a", "b", "c"]
        results = await llm.abatch_invoke(prompts)
        assert len(results) == 3
        for item in results:
            assert item.ok

    @pytest.mark.asyncio
    async def test_preserves_order(self):
        llm = SimpleLLM()
        prompts = ["first", "second", "third"]
        results = await llm.abatch_invoke(prompts)
        for i, item in enumerate(results):
            assert item.index == i

    @pytest.mark.asyncio
    async def test_captures_errors(self):
        class FailingLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="fail-test")

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                if "fail" in prompt:
                    raise RuntimeError("intentional failure")
                return LLMResponse(content=f"ok: {prompt}")

        llm = FailingLLM()
        results = await llm.abatch_invoke(["good", "fail_me", "also_good"], max_retries=1)
        assert len(results) == 3

        ok_items = [r for r in results if r.ok]
        err_items = [r for r in results if not r.ok]
        assert len(ok_items) == 2
        assert len(err_items) == 1
        assert isinstance(err_items[0].error, RuntimeError)

    @pytest.mark.asyncio
    async def test_empty_list(self):
        llm = SimpleLLM()
        results = await llm.abatch_invoke([])
        assert results == []

    @pytest.mark.asyncio
    async def test_respects_max_concurrency(self):
        """Verify concurrency limit is respected via tracking."""
        peak_concurrent = 0
        current_concurrent = 0
        lock = asyncio.Lock()

        class TrackingLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="tracking", max_concurrency=2)

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                return LLMResponse(content="ok")

            async def ainvoke(self, prompt, *, max_retries=3, **kwargs):
                nonlocal peak_concurrent, current_concurrent
                async with lock:
                    current_concurrent += 1
                    if current_concurrent > peak_concurrent:
                        peak_concurrent = current_concurrent
                await asyncio.sleep(0.01)  # simulate work
                async with lock:
                    current_concurrent -= 1
                return LLMResponse(content="ok")

        llm = TrackingLLM()
        results = await llm.abatch_invoke([f"prompt-{i}" for i in range(6)], max_concurrency=2)
        assert len(results) == 6
        assert all(r.ok for r in results)
        assert peak_concurrent <= 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [0, -1])
    async def test_rejects_non_positive_max_concurrency(self, bad):
        calls = 0

        class CountingLLM(LLMInterface):
            def __init__(self) -> None:
                super().__init__(model_name="counting", max_concurrency=3)

            def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
                return LLMResponse(content="ok")

            async def ainvoke(self, prompt, *, max_retries=3, **kwargs):
                nonlocal calls
                calls += 1
                return LLMResponse(content="ok")

        llm = CountingLLM()
        with pytest.raises(ValueError, match="max_concurrency"):
            await llm.abatch_invoke(["a", "b", "c"], max_concurrency=bad)
        assert calls == 0


# ═══════════════════════════════════════════════════════════════════
# Helpers for built-in provider tests
# ═══════════════════════════════════════════════════════════════════


def _mock_litellm_completion_response(content: str = "Hello!"):
    """Build a mock response matching litellm.completion() shape."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _mock_litellm_embedding_response(vectors: list[list[float]]):
    """Build a mock response matching litellm.embedding() shape (dict-like data)."""
    data = [{"index": i, "embedding": v} for i, v in enumerate(vectors)]
    resp = MagicMock()
    resp.data = data
    return resp


def _mock_openai_completion_response(content: str = "Hello!"):
    """Build a mock response matching openai.chat.completions.create() shape."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def _mock_openai_embedding_response(vectors: list[list[float]]):
    """Build a mock response matching openai.embeddings.create() shape (attribute access)."""
    data = []
    for i, v in enumerate(vectors):
        item = MagicMock()
        item.index = i
        item.embedding = v
        data.append(item)
    resp = MagicMock()
    resp.data = data
    return resp


# ═══════════════════════════════════════════════════════════════════
# TestLiteLLM
# ═══════════════════════════════════════════════════════════════════


class TestLiteLLM:
    def test_invoke(self):
        mock_litellm = MagicMock()
        mock_litellm.completion.return_value = _mock_litellm_completion_response("Hi there")
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(
                model="azure/gpt-4", api_key="test-key", api_base="https://test.openai.azure.com"
            )
            result = llm.invoke("Hello")

        assert isinstance(result, LLMResponse)
        assert result.content == "Hi there"
        mock_litellm.completion.assert_called_once()
        call_kwargs = mock_litellm.completion.call_args[1]
        assert call_kwargs["model"] == "azure/gpt-4"
        assert call_kwargs["api_key"] == "test-key"
        assert call_kwargs["api_base"] == "https://test.openai.azure.com"

    def test_invoke_passes_extra_kwargs(self):
        mock_litellm = MagicMock()
        mock_litellm.completion.return_value = _mock_litellm_completion_response("ok")
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="gpt-4", temperature=0.5, top_p=0.9)
            llm.invoke("test")

        call_kwargs = mock_litellm.completion.call_args[1]
        assert call_kwargs["temperature"] == 0.5
        assert call_kwargs["top_p"] == 0.9

    @pytest.mark.asyncio
    async def test_ainvoke(self):
        mock_litellm = MagicMock()
        mock_litellm.acompletion = AsyncMock(
            return_value=_mock_litellm_completion_response("async hi")
        )
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="azure/gpt-4")
            result = await llm.ainvoke("Hello")

        assert result.content == "async hi"
        mock_litellm.acompletion.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_ainvoke_timeout_raises_typed_error(self):
        async def slow_completion(**kwargs):
            await asyncio.sleep(0.05)
            return _mock_litellm_completion_response("too late")

        mock_litellm = MagicMock()
        mock_litellm.acompletion = slow_completion
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="azure/gpt-4")
            with pytest.raises(LLMTimeoutError, match="timed out"):
                await llm.ainvoke("Hello", timeout=0.001, max_retries=1)

    @pytest.mark.asyncio
    async def test_ainvoke_retries_on_failure(self):
        mock_litellm = MagicMock()
        rate_limited = RuntimeError("rate limit")
        rate_limited.status_code = 429  # type: ignore[attr-defined]
        mock_litellm.acompletion = AsyncMock(
            side_effect=[
                rate_limited,
                _mock_litellm_completion_response("recovered"),
            ]
        )
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                llm = LiteLLM(model="gpt-4")
                result = await llm.ainvoke("test", max_retries=3)

        assert result.content == "recovered"
        assert mock_litellm.acompletion.await_count == 2

    def test_import_error(self):
        with patch.dict("sys.modules", {"litellm": None}):
            llm = LiteLLM(model="gpt-4")
            with pytest.raises(ImportError, match="pip install graphrag-sdk\\[litellm\\]"):
                llm.invoke("test")


class TestLiteLLMReasoningModelDetection:
    """Reasoning-model branch translates `temperature` and `max_tokens`."""

    def test_classifier_recognizes_gpt5_o1_o3(self):
        is_rm = LiteLLM._is_reasoning_model
        # GPT-5 family (with and without provider prefix)
        assert is_rm("openai/gpt-5")
        assert is_rm("openai/gpt-5.4")
        assert is_rm("openai/gpt-5.5")
        assert is_rm("openai/gpt-5-mini")
        assert is_rm("gpt-5.5")
        # o-series
        assert is_rm("openai/o1")
        assert is_rm("openai/o1-mini")
        assert is_rm("openai/o3")
        assert is_rm("openai/o3-mini")
        # Non-reasoning models
        assert not is_rm("openai/gpt-4o")
        assert not is_rm("openai/gpt-4o-mini")
        assert not is_rm("openai/gpt-4-turbo")
        assert not is_rm("anthropic/claude-3-5-sonnet")

    def test_kwargs_omit_temperature_for_reasoning_model(self):
        llm = LiteLLM(model="openai/gpt-5.5", temperature=0.0)
        kw = llm._completion_kwargs("hello")
        assert "temperature" not in kw

    def test_kwargs_translate_max_tokens_for_reasoning_model(self):
        llm = LiteLLM(model="openai/gpt-5.5", max_tokens=500)
        kw = llm._completion_kwargs("hello")
        assert "max_tokens" not in kw
        assert kw["max_completion_tokens"] == 500

    def test_kwargs_keep_temperature_and_max_tokens_for_chat_model(self):
        llm = LiteLLM(model="openai/gpt-4o", temperature=0.0, max_tokens=500)
        kw = llm._completion_kwargs("hello")
        assert kw["temperature"] == 0.0
        assert kw["max_tokens"] == 500
        assert "max_completion_tokens" not in kw

    def test_messages_kwargs_apply_same_translation(self):
        from graphrag_sdk.core.models import ChatMessage

        llm = LiteLLM(model="openai/gpt-5.5", temperature=0.5, max_tokens=200)
        kw = llm._messages_completion_kwargs([ChatMessage(role="user", content="hi")])
        assert "temperature" not in kw
        assert kw["max_completion_tokens"] == 200

    def test_caller_supplied_temperature_dropped_for_reasoning_model(self):
        """A caller passing temperature= via **kwargs must not bypass the
        reasoning-model strip — the API would reject the request."""
        llm = LiteLLM(model="openai/gpt-5.5")
        kw = llm._completion_kwargs("hello", temperature=0.5)
        assert "temperature" not in kw

    def test_caller_supplied_max_tokens_translated_for_reasoning_model(self):
        """Caller-supplied max_tokens must be translated to max_completion_tokens
        for reasoning models, not silently dropped or leaked through."""
        llm = LiteLLM(model="openai/gpt-5.5")
        kw = llm._completion_kwargs("hello", max_tokens=123)
        assert "max_tokens" not in kw
        assert kw["max_completion_tokens"] == 123

    def test_extra_temperature_dropped_for_reasoning_model(self):
        """Same protection applies when temperature comes via the
        constructor's **kwargs (self._extra) rather than the call site."""
        llm = LiteLLM(model="openai/gpt-5.5", temperature=0.7)
        # temperature=0.7 was explicitly passed; for reasoning models it
        # should not appear in the request kwargs.
        kw = llm._completion_kwargs("hello")
        assert "temperature" not in kw

    def test_caller_temperature_overrides_instance_default_for_chat_model(self):
        """For non-reasoning models, a caller passing ``temperature=`` must
        override the instance default — not be silently overwritten by it."""
        llm = LiteLLM(model="openai/gpt-4o", temperature=0.0)
        kw = llm._completion_kwargs("hi", temperature=0.7)
        assert kw["temperature"] == 0.7

    def test_caller_max_tokens_overrides_instance_default_for_chat_model(self):
        llm = LiteLLM(model="openai/gpt-4o", max_tokens=100)
        kw = llm._completion_kwargs("hi", max_tokens=500)
        assert kw["max_tokens"] == 500


class TestOpenRouterReasoningModelDetection:
    def test_kwargs_omit_temperature_for_reasoning_model(self):
        llm = OpenRouterLLM(model="openai/gpt-5.5", api_key="test", temperature=0.0)
        kw = llm._build_create_kwargs([{"role": "user", "content": "hi"}], extra={})
        assert "temperature" not in kw

    def test_kwargs_translate_max_tokens_for_reasoning_model(self):
        llm = OpenRouterLLM(model="openai/gpt-5.5", api_key="test", max_tokens=300)
        kw = llm._build_create_kwargs([{"role": "user", "content": "hi"}], extra={})
        assert "max_tokens" not in kw
        assert kw["max_completion_tokens"] == 300

    def test_kwargs_keep_temperature_for_chat_model(self):
        llm = OpenRouterLLM(model="openai/gpt-4o", api_key="test", temperature=0.0)
        kw = llm._build_create_kwargs([{"role": "user", "content": "hi"}], extra={})
        assert kw["temperature"] == 0.0

    def test_caller_supplied_temperature_dropped_for_reasoning_model(self):
        """Caller-supplied temperature in extra must be stripped for
        reasoning models — same fix as the LiteLLM provider."""
        llm = OpenRouterLLM(model="openai/gpt-5.5", api_key="test")
        kw = llm._build_create_kwargs(
            [{"role": "user", "content": "hi"}], extra={"temperature": 0.5}
        )
        assert "temperature" not in kw

    def test_caller_supplied_max_tokens_translated_for_reasoning_model(self):
        llm = OpenRouterLLM(model="openai/gpt-5.5", api_key="test")
        kw = llm._build_create_kwargs(
            [{"role": "user", "content": "hi"}], extra={"max_tokens": 100}
        )
        assert "max_tokens" not in kw
        assert kw["max_completion_tokens"] == 100

    def test_caller_temperature_overrides_instance_default_for_chat_model(self):
        """Non-reasoning models must let caller temperature win over the
        instance default — same regression as the LiteLLM provider."""
        llm = OpenRouterLLM(model="openai/gpt-4o", api_key="test", temperature=0.0)
        kw = llm._build_create_kwargs(
            [{"role": "user", "content": "hi"}], extra={"temperature": 0.7}
        )
        assert kw["temperature"] == 0.7


# ═══════════════════════════════════════════════════════════════════
# A rejected temperature / max_tokens is learned, and the request sent again
# ═══════════════════════════════════════════════════════════════════


class _Rejected(Exception):
    """A provider's 400 answer, as LiteLLM and the OpenAI SDK raise it."""

    status_code = 400


# Wording of real rejections (OpenAI / Azure 400 answers, LiteLLM's own check).
_TEMPERATURE_REJECTED = (
    "litellm.BadRequestError: AzureException - Unsupported value: 'temperature' does "
    "not support 0.0 with this model. Only the default (1) value is supported."
)
_MAX_TOKENS_REJECTED = (
    "litellm.BadRequestError: OpenAIException - Unsupported parameter: 'max_tokens' "
    "is not supported with this model. Use 'max_completion_tokens' instead."
)
_TEMPERATURE_DEPRECATED = (
    'litellm.BadRequestError: AnthropicException - {"type":"error","error":'
    '{"type":"invalid_request_error","message":"`temperature` is deprecated for this model."}}'
)


class TestRejectedParams:
    def test_names_the_rejected_parameter(self):
        from graphrag_sdk.core.providers._sampling import rejected_params

        assert rejected_params(_Rejected(_TEMPERATURE_REJECTED)) == {"temperature"}
        # ``max_completion_tokens`` in the hint is not read as ``max_tokens``.
        assert rejected_params(_Rejected(_MAX_TOKENS_REJECTED)) == {"max_tokens"}
        assert rejected_params(
            _Rejected("O-series models don't support temperature=0.0. Only temperature=1")
        ) == {"temperature"}

    def test_reads_a_deprecated_temperature(self):
        """Newer Claude models word the rejection as a deprecation."""
        from graphrag_sdk.core.providers._sampling import rejected_params

        assert rejected_params(_Rejected(_TEMPERATURE_DEPRECATED)) == {"temperature"}

    def test_a_deprecation_of_something_else_names_nothing(self):
        """Only "is deprecated" right after ``temperature`` counts: a deprecated
        model, or another parameter beside a deprecated temperature, does not."""
        from graphrag_sdk.core.providers._sampling import rejected_params

        assert (
            rejected_params(
                _Rejected(
                    "The model `claude-3-sonnet` is deprecated; temperature and max_tokens are fine"
                )
            )
            == set()
        )
        assert rejected_params(
            _Rejected("`temperature` is deprecated for this model; max_tokens must be <= 32000")
        ) == {"temperature"}

    def test_other_failures_name_nothing(self):
        from graphrag_sdk.core.providers._sampling import rejected_params

        # Not a 400.
        assert rejected_params(RuntimeError(_TEMPERATURE_REJECTED)) == set()
        server_error = _Rejected(_TEMPERATURE_REJECTED)
        server_error.status_code = 500
        assert rejected_params(server_error) == set()
        # A 400 that rejects something else.
        assert rejected_params(_Rejected("This model's maximum context length is 8192")) == set()
        assert rejected_params(_Rejected("Unsupported parameter: 'logprobs'")) == set()

    def test_reads_litellms_own_rejection(self):
        """LiteLLM rejects temperature=0 for an o-series model before sending
        anything; the port is closed, so a request that did go out fails as
        a connection error, which names nothing."""
        litellm = pytest.importorskip("litellm")
        from graphrag_sdk.core.providers._sampling import rejected_params

        with pytest.raises(Exception) as caught:
            litellm.completion(
                model="openai/o3",
                messages=[{"role": "user", "content": "hi"}],
                temperature=0.0,
                api_key="sk-test",
                api_base="http://127.0.0.1:9/v1",
                num_retries=0,
                timeout=2,
            )
        assert rejected_params(caught.value) == {"temperature"}


class TestSamplingParams:
    def test_name_guess_covers_o4_and_gpt6(self):
        is_rm = LiteLLM._is_reasoning_model
        assert is_rm("openai/o4-mini")
        assert is_rm("openai/gpt-6-luna")
        assert is_rm("azure/gpt-6.1-sol")
        assert not is_rm("openai/gpt-4.1")
        assert not is_rm("anthropic/claude-sonnet-4-5")
        assert OpenRouterLLM._is_reasoning_model("openai/gpt-6-luna")

    def test_reasoning_effort_none_keeps_the_temperature(self):
        """With reasoning off a gpt-5.x model takes a temperature, so it is
        sent; the token cap is still renamed."""
        llm = LiteLLM(model="openai/gpt-5.5", reasoning_effort="none", max_tokens=100)
        kw = llm._completion_kwargs("hi")
        assert kw["temperature"] == 0.0
        assert kw["reasoning_effort"] == "none"
        assert kw["max_completion_tokens"] == 100
        assert "max_tokens" not in kw

    def test_reasoning_effort_none_on_a_call_keeps_the_temperature(self):
        """Per call it counts too, and on OpenRouter, which has no
        constructor extras; gpt-6-luna got temperature=0 before the name
        guess knew it."""
        llm = LiteLLM(model="openai/gpt-6-luna")
        assert "temperature" not in llm._completion_kwargs("hi")
        assert llm._completion_kwargs("hi", reasoning_effort="none")["temperature"] == 0.0

        router = OpenRouterLLM(model="openai/gpt-6-luna", api_key="test")
        msgs = [{"role": "user", "content": "hi"}]
        assert "temperature" not in router._build_create_kwargs(msgs, extra={})
        kw = router._build_create_kwargs(msgs, extra={"reasoning_effort": "none"})
        assert kw["temperature"] == 0.0

    def test_a_callers_max_completion_tokens_is_not_sent_beside_the_default(self):
        """A per-call cap in the newer spelling must not arrive with the
        instance's default in the older one: two caps leave the provider to
        pick one, and the caller's is the one that should count."""
        chat = LiteLLM(model="openai/gpt-4o", max_tokens=100)
        kw = chat._completion_kwargs("hi", max_completion_tokens=50)
        assert kw["max_completion_tokens"] == 50
        assert "max_tokens" not in kw

    def test_a_callers_max_tokens_none_means_no_cap(self):
        """An explicit ``max_tokens=None`` overrides the instance cap rather
        than falling back to it, on both paths."""
        chat = LiteLLM(model="openai/gpt-4o", max_tokens=100)
        kw = chat._completion_kwargs("hi", max_tokens=None)
        assert "max_tokens" not in kw
        assert "max_completion_tokens" not in kw
        reasoning = LiteLLM(model="openai/gpt-5.5", max_tokens=100)
        kw = reasoning._completion_kwargs("hi", max_tokens=None)
        assert "max_tokens" not in kw
        assert "max_completion_tokens" not in kw
        router = OpenRouterLLM(model="openai/gpt-4o", api_key="test", max_tokens=100)
        kw = router._build_create_kwargs([], extra={"max_tokens": None})
        assert "max_tokens" not in kw

    def test_the_default_cap_does_not_overwrite_a_callers_max_completion_tokens(self):
        llm = LiteLLM(model="openai/gpt-5.5", max_tokens=100)
        assert (
            llm._completion_kwargs("hi", max_completion_tokens=500)["max_completion_tokens"] == 500
        )
        # The caller's own max_tokens still wins, renamed.
        assert llm._completion_kwargs("hi", max_tokens=300)["max_completion_tokens"] == 300

    def test_a_request_built_before_the_change_is_sent_again(self):
        """Another thread already dropped the temperature: a request that
        still carried it is sent again, not failed."""
        from graphrag_sdk.core.providers._sampling import SamplingParams

        params = SamplingParams("azure/prod-chat")
        stale = {"temperature": 0.0}
        assert params.adapt(_Rejected(_TEMPERATURE_REJECTED), stale)
        assert params.adapt(_Rejected(_TEMPERATURE_REJECTED), stale)
        assert not params.adapt(_Rejected(_TEMPERATURE_REJECTED), {})


class TestLiteLLMLearnsRejectedParams:
    def test_invoke_drops_a_rejected_temperature_for_good(self):
        mock_litellm = MagicMock()
        mock_litellm.completion.side_effect = [
            _Rejected(_TEMPERATURE_REJECTED),
            _mock_litellm_completion_response("first"),
            _mock_litellm_completion_response("second"),
        ]
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="azure/prod-chat")
            assert llm.invoke("hi").content == "first"
            assert llm.invoke("again").content == "second"

        sent = [c.kwargs for c in mock_litellm.completion.call_args_list]
        assert len(sent) == 3
        assert sent[0]["temperature"] == 0.0
        assert "temperature" not in sent[1]
        assert "temperature" not in sent[2]

    @pytest.mark.asyncio
    async def test_ainvoke_learns_both_parameters_without_spending_retries(self):
        mock_litellm = MagicMock()
        mock_litellm.acompletion = AsyncMock(
            side_effect=[
                _Rejected(_TEMPERATURE_REJECTED),
                _Rejected(_MAX_TOKENS_REJECTED),
                _mock_litellm_completion_response("ok"),
            ]
        )
        sleep = AsyncMock()
        with (
            patch.dict("sys.modules", {"litellm": mock_litellm}),
            patch("graphrag_sdk.core.providers.litellm.asyncio.sleep", sleep),
        ):
            llm = LiteLLM(model="azure/prod-chat", max_tokens=300)
            result = await llm.ainvoke("hi", max_retries=1)

        assert result.content == "ok"
        sleep.assert_not_awaited()
        last = mock_litellm.acompletion.call_args_list[-1].kwargs
        assert "temperature" not in last
        assert "max_tokens" not in last
        assert last["max_completion_tokens"] == 300

    def test_invoke_drops_a_deprecated_temperature(self):
        mock_litellm = MagicMock()
        mock_litellm.completion.side_effect = [
            _Rejected(_TEMPERATURE_DEPRECATED),
            _mock_litellm_completion_response("ok"),
        ]
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="anthropic/claude-opus-4-9")
            assert llm.invoke("hi").content == "ok"

        sent = [c.kwargs for c in mock_litellm.completion.call_args_list]
        assert sent[0]["temperature"] == 0.0
        assert "temperature" not in sent[1]

    @pytest.mark.asyncio
    async def test_ainvoke_drops_a_deprecated_temperature(self):
        mock_litellm = MagicMock()
        mock_litellm.acompletion = AsyncMock(
            side_effect=[
                _Rejected(_TEMPERATURE_DEPRECATED),
                _mock_litellm_completion_response("ok"),
            ]
        )
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="anthropic/claude-opus-4-9")
            result = await llm.ainvoke("hi", max_retries=1)

        assert result.content == "ok"
        sent = [c.kwargs for c in mock_litellm.acompletion.call_args_list]
        assert sent[0]["temperature"] == 0.0
        assert "temperature" not in sent[1]

    @pytest.mark.asyncio
    async def test_ainvoke_messages_learns_too(self):
        from graphrag_sdk.core.models import ChatMessage

        mock_litellm = MagicMock()
        mock_litellm.acompletion = AsyncMock(
            side_effect=[_Rejected(_TEMPERATURE_REJECTED), _mock_litellm_completion_response("ok")]
        )
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="azure/prod-chat")
            result = await llm.ainvoke_messages([ChatMessage(role="user", content="hi")])

        assert result.content == "ok"
        assert "temperature" not in mock_litellm.acompletion.call_args_list[-1].kwargs

    def test_a_rejection_at_one_effort_does_not_stick_at_another(self):
        """One call at "low" loses its temperature; the instance's own
        "none" calls keep theirs. (An Azure name, so the name guess does not
        already drop it at "low".)"""
        mock_litellm = MagicMock()
        mock_litellm.completion.side_effect = [
            _Rejected(_TEMPERATURE_REJECTED),
            _mock_litellm_completion_response("low"),
            _mock_litellm_completion_response("none"),
            _mock_litellm_completion_response("low again"),
        ]
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="azure/prod-chat", reasoning_effort="none")
            llm.invoke("hi", reasoning_effort="low")
            llm.invoke("hi")
            llm.invoke("hi", reasoning_effort="low")

        sent = [c.kwargs for c in mock_litellm.completion.call_args_list]
        assert [k["reasoning_effort"] for k in sent] == ["low", "low", "none", "low"]
        assert sent[0]["temperature"] == 0.0
        assert "temperature" not in sent[1]
        assert sent[2]["temperature"] == 0.0
        assert "temperature" not in sent[3]

    def test_one_rejection_naming_both_parameters_fixes_both(self):
        mock_litellm = MagicMock()
        mock_litellm.completion.side_effect = [
            _Rejected(
                "Unsupported parameters: 'temperature' and 'max_tokens' are not "
                "supported with this model."
            ),
            _mock_litellm_completion_response("ok"),
        ]
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="azure/prod-chat", max_tokens=300)
            assert llm.invoke("hi").content == "ok"

        assert mock_litellm.completion.call_count == 2
        last = mock_litellm.completion.call_args_list[-1].kwargs
        assert "temperature" not in last
        assert "max_tokens" not in last
        assert last["max_completion_tokens"] == 300

    def test_other_failures_are_not_sent_again(self):
        mock_litellm = MagicMock()
        mock_litellm.completion.side_effect = _Rejected("maximum context length is 8192")
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="azure/prod-chat")
            with pytest.raises(_Rejected):
                llm.invoke("hi")
        assert mock_litellm.completion.call_count == 1

    def test_a_parameter_is_dropped_once_then_the_failure_stands(self):
        """A provider that still answers 'temperature' once it is gone is
        not asked forever."""
        mock_litellm = MagicMock()
        mock_litellm.completion.side_effect = _Rejected(_TEMPERATURE_REJECTED)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            llm = LiteLLM(model="azure/prod-chat")
            with pytest.raises(_Rejected):
                llm.invoke("hi")
        assert mock_litellm.completion.call_count == 2


class TestOpenRouterLearnsRejectedParams:
    def test_invoke_drops_a_rejected_temperature(self):
        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            _Rejected(_TEMPERATURE_REJECTED),
            _mock_openai_completion_response("ok"),
        ]
        mock_openai.OpenAI.return_value = mock_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            llm = OpenRouterLLM(model="openai/some-new-model", api_key="test")
            assert llm.invoke("hi").content == "ok"

        sent = [c.kwargs for c in mock_client.chat.completions.create.call_args_list]
        assert sent[0]["temperature"] == 0.0
        assert "temperature" not in sent[1]

    def test_invoke_drops_a_deprecated_temperature(self):
        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            _Rejected(_TEMPERATURE_DEPRECATED),
            _mock_openai_completion_response("ok"),
        ]
        mock_openai.OpenAI.return_value = mock_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            llm = OpenRouterLLM(model="anthropic/claude-opus-4.7", api_key="test")
            assert llm.invoke("hi").content == "ok"

        sent = [c.kwargs for c in mock_client.chat.completions.create.call_args_list]
        assert sent[0]["temperature"] == 0.0
        assert "temperature" not in sent[1]

    def test_invoke_raises_a_deprecated_model_without_sending_again(self):
        mock_openai = MagicMock()
        mock_client = MagicMock()
        error = _Rejected(
            "The model `claude-3-sonnet` is deprecated; temperature is still supported"
        )
        mock_client.chat.completions.create.side_effect = [error]
        mock_openai.OpenAI.return_value = mock_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            llm = OpenRouterLLM(model="anthropic/claude-3-sonnet", api_key="test")
            with pytest.raises(_Rejected) as caught:
                llm.invoke("hi")

        assert caught.value is error
        assert mock_client.chat.completions.create.call_count == 1

    @pytest.mark.asyncio
    async def test_ainvoke_renames_a_rejected_max_tokens(self):
        mock_openai = MagicMock()
        mock_async_client = MagicMock()
        mock_async_client.chat.completions.create = AsyncMock(
            side_effect=[_Rejected(_MAX_TOKENS_REJECTED), _mock_openai_completion_response("ok")]
        )
        mock_openai.AsyncOpenAI.return_value = mock_async_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            llm = OpenRouterLLM(model="openai/some-new-model", api_key="test", max_tokens=50)
            result = await llm.ainvoke("hi", max_retries=1)

        assert result.content == "ok"
        last = mock_async_client.chat.completions.create.call_args_list[-1].kwargs
        assert last["max_completion_tokens"] == 50
        assert "max_tokens" not in last

    @pytest.mark.asyncio
    async def test_ainvoke_messages_drops_a_rejected_temperature(self):
        from graphrag_sdk.core.models import ChatMessage

        mock_openai = MagicMock()
        mock_async_client = MagicMock()
        mock_async_client.chat.completions.create = AsyncMock(
            side_effect=[_Rejected(_TEMPERATURE_REJECTED), _mock_openai_completion_response("ok")]
        )
        mock_openai.AsyncOpenAI.return_value = mock_async_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            llm = OpenRouterLLM(model="openai/some-new-model", api_key="test")
            result = await llm.ainvoke_messages(
                [ChatMessage(role="user", content="hi")], max_retries=1
            )

        assert result.content == "ok"
        sent = [c.kwargs for c in mock_async_client.chat.completions.create.call_args_list]
        assert sent[0]["temperature"] == 0.0
        assert "temperature" not in sent[1]
        assert sent[1]["messages"] == [{"role": "user", "content": "hi"}]


# ═══════════════════════════════════════════════════════════════════
# TestLiteLLMEmbedder
# ═══════════════════════════════════════════════════════════════════


class TestLiteLLMEmbedder:
    @pytest.mark.parametrize("bad", [0, -1])
    def test_rejects_non_positive_batch_size(self, bad):
        with pytest.raises(ValueError, match="batch_size"):
            LiteLLMEmbedder(model="text-embedding-ada-002", batch_size=bad)

    def test_embed_query(self):
        vec = [0.1, 0.2, 0.3]
        mock_litellm = MagicMock()
        mock_litellm.embedding.return_value = _mock_litellm_embedding_response([vec])
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="azure/text-embedding-ada-002", api_key="k")
            result = embedder.embed_query("hello")

        assert result == vec
        mock_litellm.embedding.assert_called_once()

    @pytest.mark.asyncio
    async def test_query_without_a_vector_raises_embedding_error(self):
        """An empty single-text response is EmbeddingError; a null index is still used."""
        empty = _mock_litellm_embedding_response([])
        null_index = _mock_litellm_embedding_response([[0.4, 0.5]])
        null_index.data[0]["index"] = None
        mock_litellm = MagicMock()
        mock_litellm.embedding.return_value = empty
        mock_litellm.aembedding = AsyncMock(return_value=empty)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            with pytest.raises(EmbeddingError, match="one vector per input"):
                embedder.embed_query("hello")
            with pytest.raises(EmbeddingError, match="one vector per input"):
                await embedder.aembed_query("hello")
            mock_litellm.embedding.return_value = null_index
            mock_litellm.aembedding = AsyncMock(return_value=null_index)
            assert embedder.embed_query("hello") == [0.4, 0.5]
            assert await embedder.aembed_query("hello") == [0.4, 0.5]

    def test_embed_documents_batching(self):
        mock_litellm = MagicMock()
        batch1_vecs = [[0.1, 0.2], [0.3, 0.4]]
        batch2_vecs = [[0.5, 0.6]]
        mock_litellm.embedding.side_effect = [
            _mock_litellm_embedding_response(batch1_vecs),
            _mock_litellm_embedding_response(batch2_vecs),
        ]
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002", batch_size=2)
            result = embedder.embed_documents(["a", "b", "c"])

        assert len(result) == 3
        assert result == batch1_vecs + batch2_vecs
        assert mock_litellm.embedding.call_count == 2

    @pytest.mark.asyncio
    async def test_partial_batch_is_not_shifted_onto_other_texts(self):
        """Only index 1 comes back for two texts: it must stay with the second."""
        vectors = {"first": [0.1], "second": [0.2]}

        def response(**kwargs):
            texts = kwargs["input"]
            reply = _mock_litellm_embedding_response([vectors[t] for t in texts])
            if len(texts) > 1:
                reply.data = reply.data[1:]
            return reply

        mock_litellm = MagicMock()
        mock_litellm.embedding.side_effect = response
        mock_litellm.aembedding = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], [0.2]]

    @pytest.mark.asyncio
    async def test_duplicate_indices_in_full_length_batch_are_retried(self):
        """Index 0 twice for two texts: the length matches, the pairing does not."""
        vectors = {"first": [0.1], "second": [0.2]}

        def response(**kwargs):
            texts = kwargs["input"]
            reply = _mock_litellm_embedding_response([vectors[t] for t in texts])
            if len(texts) > 1:
                reply.data = [reply.data[0], reply.data[0]]
            return reply

        mock_litellm = MagicMock()
        mock_litellm.embedding.side_effect = response
        mock_litellm.aembedding = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], [0.2]]

    @pytest.mark.asyncio
    async def test_text_with_no_vector_on_its_own_is_left_empty(self):
        """The second text gets no vector even alone: it keeps an empty slot."""
        vectors = {"first": [0.1], "second": [0.2]}

        def response(**kwargs):
            texts = kwargs["input"]
            reply = _mock_litellm_embedding_response([vectors[t] for t in texts])
            reply.data = [d for d, t in zip(reply.data, texts) if t != "second"]
            return reply

        mock_litellm = MagicMock()
        mock_litellm.embedding.side_effect = response
        mock_litellm.aembedding = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], []]

    @pytest.mark.asyncio
    async def test_mixed_cache_hit_is_retried_without_reading_the_cache(self):
        """Cached and fresh vectors numbered separately give repeated indices."""

        def response(**kwargs):
            reply = _mock_litellm_embedding_response([[0.1], [0.2]])
            if not kwargs.get("cache", {}).get("no-cache"):
                reply.data[1]["index"] = 0
            return reply

        mock_litellm = MagicMock()
        mock_litellm.embedding.side_effect = response
        mock_litellm.aembedding = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], [0.2]]
        assert mock_litellm.embedding.call_count == 2
        assert mock_litellm.aembedding.call_count == 2

    @pytest.mark.asyncio
    async def test_null_vector_is_not_stored(self):
        """A null vector fails the batch; the text alone keeps an empty slot."""
        vectors = {"first": [0.1], "second": None}

        def response(**kwargs):
            return _mock_litellm_embedding_response([vectors[t] for t in kwargs["input"]])

        mock_litellm = MagicMock()
        mock_litellm.embedding.side_effect = response
        mock_litellm.aembedding = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], []]

    @pytest.mark.asyncio
    async def test_null_index_from_cache_is_retried_without_reading_the_cache(self):
        """A null index is rejected like other bad indices, so the cache is bypassed."""

        def response(**kwargs):
            reply = _mock_litellm_embedding_response([[0.1], [0.2]][: len(kwargs["input"])])
            if not kwargs.get("cache", {}).get("no-cache"):
                reply.data[0]["index"] = None
            return reply

        mock_litellm = MagicMock()
        mock_litellm.embedding.side_effect = response
        mock_litellm.aembedding = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], [0.2]]
        assert mock_litellm.embedding.call_count == 2

    def test_embed_documents_empty(self):
        mock_litellm = MagicMock()
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            result = embedder.embed_documents([])

        assert result == []
        mock_litellm.embedding.assert_not_called()

    @pytest.mark.asyncio
    async def test_aembed_query(self):
        vec = [0.7, 0.8, 0.9]
        mock_litellm = MagicMock()
        mock_litellm.aembedding = AsyncMock(return_value=_mock_litellm_embedding_response([vec]))
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            result = await embedder.aembed_query("hello")

        assert result == vec

    @pytest.mark.asyncio
    async def test_aembed_query_timeout_raises_typed_error(self):
        async def slow_embedding(**kwargs):
            await asyncio.sleep(0.05)
            return _mock_litellm_embedding_response([[0.7, 0.8, 0.9]])

        mock_litellm = MagicMock()
        mock_litellm.aembedding = slow_embedding
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            with pytest.raises(EmbeddingTimeoutError, match="timed out"):
                await embedder.aembed_query("hello", timeout=0.001)

    @pytest.mark.asyncio
    async def test_aembed_documents(self):
        mock_litellm = MagicMock()
        vecs = [[0.1, 0.2], [0.3, 0.4]]
        mock_litellm.aembedding = AsyncMock(return_value=_mock_litellm_embedding_response(vecs))
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            result = await embedder.aembed_documents(["a", "b"])

        assert result == vecs

    @pytest.mark.asyncio
    async def test_aembed_documents_timeout_is_not_binary_split(self):
        async def slow_embedding(**kwargs):
            await asyncio.sleep(0.05)
            return _mock_litellm_embedding_response([[0.1, 0.2]])

        mock_litellm = MagicMock()
        mock_litellm.aembedding = AsyncMock(side_effect=slow_embedding)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            with pytest.raises(EmbeddingTimeoutError, match="timed out"):
                await embedder.aembed_documents(["a", "b"], timeout=0.001)

        assert mock_litellm.aembedding.await_count == 1

    @pytest.mark.asyncio
    async def test_aembed_documents_timeout_is_overall_deadline(self):
        async def slow_embedding(**kwargs):
            await asyncio.sleep(0.02)
            return _mock_litellm_embedding_response([[0.1, 0.2]])

        mock_litellm = MagicMock()
        mock_litellm.aembedding = AsyncMock(side_effect=slow_embedding)
        with patch.dict("sys.modules", {"litellm": mock_litellm}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002", batch_size=1)
            started = time.monotonic()
            with pytest.raises(EmbeddingTimeoutError, match="timed out"):
                await embedder.aembed_documents(["a", "b"], timeout=0.03)

        assert time.monotonic() - started < 0.2
        assert mock_litellm.aembedding.await_count == 2

    def test_import_error(self):
        with patch.dict("sys.modules", {"litellm": None}):
            embedder = LiteLLMEmbedder(model="text-embedding-ada-002")
            with pytest.raises(ImportError, match="pip install graphrag-sdk\\[litellm\\]"):
                embedder.embed_query("test")


# ═══════════════════════════════════════════════════════════════════
# TestOpenRouterLLM
# ═══════════════════════════════════════════════════════════════════


class TestOpenRouterLLM:
    def test_invoke(self):
        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_openai_completion_response(
            "router hi"
        )
        mock_openai.OpenAI.return_value = mock_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            llm = OpenRouterLLM(model="anthropic/claude-sonnet-4-20250514", api_key="or-key")
            result = llm.invoke("Hello")

        assert result.content == "router hi"
        mock_openai.OpenAI.assert_called_once()
        call_kwargs = mock_openai.OpenAI.call_args[1]
        assert call_kwargs["base_url"] == "https://openrouter.ai/api/v1"
        assert call_kwargs["api_key"] == "or-key"

    @pytest.mark.asyncio
    async def test_ainvoke(self):
        mock_openai = MagicMock()
        mock_async_client = MagicMock()
        mock_async_client.chat.completions.create = AsyncMock(
            return_value=_mock_openai_completion_response("async router")
        )
        mock_openai.AsyncOpenAI.return_value = mock_async_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            llm = OpenRouterLLM(model="openai/gpt-4", api_key="or-key")
            result = await llm.ainvoke("Hello")

        assert result.content == "async router"
        mock_openai.AsyncOpenAI.assert_called_once()

    @pytest.mark.asyncio
    async def test_ainvoke_timeout_raises_typed_error(self):
        mock_openai = MagicMock()
        mock_async_client = MagicMock()

        async def slow_create(**kwargs):
            await asyncio.sleep(0.05)
            return _mock_openai_completion_response("too late")

        mock_async_client.chat.completions.create = slow_create
        mock_openai.AsyncOpenAI.return_value = mock_async_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            llm = OpenRouterLLM(model="openai/gpt-4", api_key="or-key")
            with pytest.raises(LLMTimeoutError, match="timed out"):
                await llm.ainvoke("Hello", timeout=0.001, max_retries=1)

    def test_env_var_fallback(self):
        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_openai_completion_response("ok")
        mock_openai.OpenAI.return_value = mock_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            with patch.dict("os.environ", {"OPENROUTER_API_KEY": "env-key"}):
                llm = OpenRouterLLM(model="gpt-4")
                assert llm._api_key == "env-key"

    def test_import_error(self):
        with patch.dict("sys.modules", {"openai": None}):
            llm = OpenRouterLLM(model="gpt-4", api_key="k")
            with pytest.raises(ImportError, match="pip install graphrag-sdk\\[openrouter\\]"):
                llm.invoke("test")


# ═══════════════════════════════════════════════════════════════════
# TestOpenRouterEmbedder
# ═══════════════════════════════════════════════════════════════════


class TestOpenRouterEmbedder:
    @pytest.mark.asyncio
    async def test_partial_batch_is_not_shifted_onto_other_texts(self):
        """Only index 1 comes back for two texts: it must stay with the second."""
        vectors = {"first": [0.1], "second": [0.2]}

        def response(**kwargs):
            texts = kwargs["input"]
            reply = _mock_openai_embedding_response([vectors[t] for t in texts])
            if len(texts) > 1:
                reply.data = reply.data[1:]
            return reply

        mock_openai = MagicMock()
        mock_openai.OpenAI.return_value.embeddings.create.side_effect = response
        mock_openai.AsyncOpenAI.return_value.embeddings.create = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(model="openai/text-embedding-3-small", api_key="k")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], [0.2]]

    @pytest.mark.asyncio
    async def test_duplicate_indices_in_full_length_batch_are_retried(self):
        """Index 0 twice for two texts: the length matches, the pairing does not."""
        vectors = {"first": [0.1], "second": [0.2]}

        def response(**kwargs):
            texts = kwargs["input"]
            reply = _mock_openai_embedding_response([vectors[t] for t in texts])
            if len(texts) > 1:
                reply.data = [reply.data[0], reply.data[0]]
            return reply

        mock_openai = MagicMock()
        mock_openai.OpenAI.return_value.embeddings.create.side_effect = response
        mock_openai.AsyncOpenAI.return_value.embeddings.create = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(model="openai/text-embedding-3-small", api_key="k")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], [0.2]]

    @pytest.mark.asyncio
    async def test_text_with_no_vector_on_its_own_is_left_empty(self):
        """The second text gets no vector even alone: it keeps an empty slot."""
        vectors = {"first": [0.1], "second": [0.2]}

        def response(**kwargs):
            texts = kwargs["input"]
            reply = _mock_openai_embedding_response([vectors[t] for t in texts])
            reply.data = [d for d, t in zip(reply.data, texts) if t != "second"]
            return reply

        mock_openai = MagicMock()
        mock_openai.OpenAI.return_value.embeddings.create.side_effect = response
        mock_openai.AsyncOpenAI.return_value.embeddings.create = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(model="openai/text-embedding-3-small", api_key="k")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], []]

    @pytest.mark.asyncio
    async def test_null_vector_is_not_stored(self):
        """A null vector fails the batch; the text alone keeps an empty slot."""
        vectors = {"first": [0.1], "second": None}

        def response(**kwargs):
            return _mock_openai_embedding_response([vectors[t] for t in kwargs["input"]])

        mock_openai = MagicMock()
        mock_openai.OpenAI.return_value.embeddings.create.side_effect = response
        mock_openai.AsyncOpenAI.return_value.embeddings.create = AsyncMock(side_effect=response)
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(model="openai/text-embedding-3-small", api_key="k")
            sync_result = embedder.embed_documents(["first", "second"])
            async_result = await embedder.aembed_documents(["first", "second"])

        assert sync_result == async_result == [[0.1], []]

    @pytest.mark.parametrize("bad", [0, -1])
    def test_rejects_non_positive_batch_size(self, bad):
        with pytest.raises(ValueError, match="batch_size"):
            OpenRouterEmbedder(model="openai/text-embedding-ada-002", api_key="k", batch_size=bad)

    def test_embed_query(self):
        vec = [0.1, 0.2, 0.3]
        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = _mock_openai_embedding_response([vec])
        mock_openai.OpenAI.return_value = mock_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(model="openai/text-embedding-ada-002", api_key="k")
            result = embedder.embed_query("hello")

        assert result == vec

    @pytest.mark.asyncio
    async def test_query_without_a_vector_raises_embedding_error(self):
        """An empty single-text response is EmbeddingError; a null index is still used."""
        empty = _mock_openai_embedding_response([])
        null_index = _mock_openai_embedding_response([[0.4, 0.5]])
        null_index.data[0].index = None
        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_async = MagicMock()
        mock_client.embeddings.create.return_value = empty
        mock_async.embeddings.create = AsyncMock(return_value=empty)
        mock_openai.OpenAI.return_value = mock_client
        mock_openai.AsyncOpenAI.return_value = mock_async
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(model="openai/text-embedding-ada-002", api_key="k")
            with pytest.raises(EmbeddingError, match="one vector per input"):
                embedder.embed_query("hello")
            with pytest.raises(EmbeddingError, match="one vector per input"):
                await embedder.aembed_query("hello")
            mock_client.embeddings.create.return_value = null_index
            mock_async.embeddings.create = AsyncMock(return_value=null_index)
            assert embedder.embed_query("hello") == [0.4, 0.5]
            assert await embedder.aembed_query("hello") == [0.4, 0.5]

    def test_embed_documents_batching(self):
        mock_openai = MagicMock()
        mock_client = MagicMock()
        batch1_vecs = [[0.1, 0.2], [0.3, 0.4]]
        batch2_vecs = [[0.5, 0.6]]
        mock_client.embeddings.create.side_effect = [
            _mock_openai_embedding_response(batch1_vecs),
            _mock_openai_embedding_response(batch2_vecs),
        ]
        mock_openai.OpenAI.return_value = mock_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(
                model="openai/text-embedding-ada-002",
                api_key="k",
                batch_size=2,
            )
            result = embedder.embed_documents(["a", "b", "c"])

        assert len(result) == 3
        assert result == batch1_vecs + batch2_vecs
        assert mock_client.embeddings.create.call_count == 2

    @pytest.mark.asyncio
    async def test_aembed_query(self):
        vec = [0.4, 0.5, 0.6]
        mock_openai = MagicMock()
        mock_async_client = MagicMock()
        mock_async_client.embeddings.create = AsyncMock(
            return_value=_mock_openai_embedding_response([vec])
        )
        mock_openai.AsyncOpenAI.return_value = mock_async_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(model="openai/text-embedding-ada-002", api_key="k")
            result = await embedder.aembed_query("hello")

        assert result == vec

    @pytest.mark.asyncio
    async def test_aembed_query_timeout_raises_typed_error(self):
        mock_openai = MagicMock()
        mock_async_client = MagicMock()

        async def slow_create(**kwargs):
            await asyncio.sleep(0.05)
            return _mock_openai_embedding_response([[0.4, 0.5, 0.6]])

        mock_async_client.embeddings.create = slow_create
        mock_openai.AsyncOpenAI.return_value = mock_async_client
        with patch.dict("sys.modules", {"openai": mock_openai}):
            embedder = OpenRouterEmbedder(model="openai/text-embedding-ada-002", api_key="k")
            with pytest.raises(EmbeddingTimeoutError, match="timed out"):
                await embedder.aembed_query("hello", timeout=0.001)

    def test_import_error(self):
        with patch.dict("sys.modules", {"openai": None}):
            embedder = OpenRouterEmbedder(model="text-embedding-ada-002", api_key="k")
            with pytest.raises(ImportError, match="pip install graphrag-sdk\\[openrouter\\]"):
                embedder.embed_query("test")


class TestVectorsInInputOrder:
    @pytest.mark.parametrize(
        "indexed",
        [[(None, [0.1]), (1, [0.2])], [(0, [0.1]), (1, None)]],
        ids=["null-index", "null-vector"],
    )
    def test_null_index_or_vector_is_a_transient_embedding_error(self, indexed):
        from graphrag_sdk.core.providers._retry import (
            is_transient_embedding_error,
            vectors_in_input_order,
        )

        with pytest.raises(EmbeddingError) as excinfo:
            vectors_in_input_order(indexed, 2)
        assert is_transient_embedding_error(excinfo.value)

    def test_response_error_is_transient_even_with_an_auth_code_in_the_message(self):
        from graphrag_sdk.core.providers._retry import (
            EmbeddingResponseError,
            is_transient_embedding_error,
        )

        assert is_transient_embedding_error(EmbeddingResponseError("expected 401, got 400"))
