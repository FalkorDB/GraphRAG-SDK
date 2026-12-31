"""A provider call is sent again only when another attempt can help.

A 5xx, a timeout or a rate limit is worth another try. A 400, 401, 403 or 404
gets the same answer however often it is sent, so it is raised at once. When
the reply says how long to wait, the loop waits that long instead of guessing,
and a wait past the cap is not served at all.
"""

from __future__ import annotations

import asyncio
import sys
import types
from typing import Any

import pytest

from graphrag_sdk.core.models import LLMResponse
from graphrag_sdk.core.providers import LiteLLM, LLMInterface, OpenRouterLLM


class ProviderError(Exception):
    """A provider error carrying the status and headers a real one carries."""

    def __init__(
        self,
        message: str,
        status: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        if status is not None:
            self.status_code = status
        if headers is not None:
            self.response = types.SimpleNamespace(status_code=status, headers=headers)


class CountingLLM(LLMInterface):
    """A provider whose every call fails, counting how many times it was asked."""

    def __init__(self, error: BaseException) -> None:
        super().__init__(model_name="counting")
        self.error = error
        self.calls = 0

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        raise self.error


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the waits instead of serving them."""
    waited: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return waited


# ── The base provider loop ─────────────────────────────────────


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
async def test_a_rejected_request_is_sent_once(status: int, sleeps: list[float]) -> None:
    llm = CountingLLM(ProviderError("the request was rejected", status))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 1
    assert sleeps == []


@pytest.mark.parametrize("status", [500, 502, 503, 504])
async def test_a_server_error_is_sent_again(status: int, sleeps: list[float]) -> None:
    llm = CountingLLM(ProviderError("upstream failed", status))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 3
    assert len(sleeps) == 2


async def test_a_rate_limit_is_sent_again(sleeps: list[float]) -> None:
    llm = CountingLLM(ProviderError("rate limited", 429))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=2)
    assert llm.calls == 2


async def test_a_status_less_error_is_still_sent_again(sleeps: list[float]) -> None:
    """Nothing in it says the next attempt fails too, so it keeps the old behaviour."""
    llm = CountingLLM(RuntimeError("something went wrong"))
    with pytest.raises(RuntimeError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 3


async def test_a_provider_side_timeout_is_sent_again(sleeps: list[float]) -> None:
    """A provider can time out on its own when no deadline was set."""
    llm = CountingLLM(TimeoutError("the provider gave up waiting"))
    with pytest.raises(TimeoutError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 3


async def test_a_body_with_no_choices_is_sent_again(sleeps: list[float]) -> None:
    """OpenRouter reports a failed upstream as HTTP 200 with an error body.

    The OpenAI client does not raise for it, so reading ``choices[0]`` is what
    fails, with no status to classify.
    """
    llm = CountingLLM(IndexError("list index out of range"))
    with pytest.raises(IndexError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 3


async def test_a_reply_that_refuses_a_retry_is_sent_once(sleeps: list[float]) -> None:
    """A 503 with ``x-should-retry: false`` is final whatever its status says."""
    error = ProviderError("quota exhausted", 503, {"x-should-retry": "false"})
    llm = CountingLLM(error)
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 1


async def test_a_rate_limit_waits_as_long_as_the_provider_asked(sleeps: list[float]) -> None:
    llm = CountingLLM(ProviderError("rate limited", 429, {"retry-after": "2"}))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=2)
    assert llm.calls == 2
    assert sleeps == [2.0]


async def test_a_wait_past_the_cap_is_not_served(sleeps: list[float]) -> None:
    llm = CountingLLM(ProviderError("rate limited", 429, {"retry-after": "3600"}))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 1
    assert sleeps == []


# ── The provider implementations ───────────────────────────────


def _stub_litellm(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> dict[str, int]:
    calls = {"n": 0}

    async def acompletion(**kwargs: Any) -> Any:
        calls["n"] += 1
        raise error

    module = types.ModuleType("litellm")
    module.acompletion = acompletion  # type: ignore[attr-defined]
    module.completion = lambda **kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "litellm", module)
    return calls


async def test_litellm_does_not_resend_a_rejected_request(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    calls = _stub_litellm(monkeypatch, ProviderError("no such model", 404))
    llm = LiteLLM(model="openai/gpt-5-mini")
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3)
    assert calls["n"] == 1


async def test_litellm_resends_a_rate_limited_request_after_the_wait(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    calls = _stub_litellm(monkeypatch, ProviderError("rate limited", 429, {"retry-after": "3"}))
    llm = LiteLLM(model="openai/gpt-5-mini")
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=2)
    assert calls["n"] == 2
    assert sleeps == [3.0]


class _FailingCompletions:
    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    async def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        raise self.error


class _FailingClient:
    def __init__(self, error: BaseException) -> None:
        self.completions = _FailingCompletions(error)
        self.chat = types.SimpleNamespace(completions=self.completions)


async def test_openrouter_does_not_resend_a_rejected_request(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    client = _FailingClient(ProviderError("prompt is too long", 400))
    llm = OpenRouterLLM(model="anthropic/claude-sonnet-5", api_key="test")
    monkeypatch.setattr(OpenRouterLLM, "_get_async_client", lambda self: client)
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3)
    assert client.completions.calls == 1


async def test_openrouter_waits_as_long_as_the_provider_asked(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    client = _FailingClient(ProviderError("rate limited", 429, {"retry-after": "2"}))
    llm = OpenRouterLLM(model="anthropic/claude-sonnet-5", api_key="test")
    monkeypatch.setattr(OpenRouterLLM, "_get_async_client", lambda self: client)
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=2)
    assert client.completions.calls == 2
    assert sleeps == [2.0]


class _ReturningCompletions:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls = 0

    async def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        return self.response


class _ReturningClient:
    def __init__(self, response: Any) -> None:
        self.completions = _ReturningCompletions(response)
        self.chat = types.SimpleNamespace(completions=self.completions)


def _error_body(code: int, message: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(error={"code": code, "message": message})


async def test_openrouter_does_not_resend_a_permanent_error_in_a_200_body(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    """An exhausted quota comes back as 200 with an error body, not a 4xx."""
    client = _ReturningClient(_error_body(402, "Insufficient credits"))
    llm = OpenRouterLLM(model="anthropic/claude-sonnet-5", api_key="test")
    monkeypatch.setattr(OpenRouterLLM, "_get_async_client", lambda self: client)

    with pytest.raises(RuntimeError, match="Insufficient credits"):
        await llm.ainvoke("hi", max_retries=3)

    assert client.completions.calls == 1
    assert sleeps == []


async def test_openrouter_resends_a_temporary_error_in_a_200_body(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    client = _ReturningClient(_error_body(502, "upstream disconnected"))
    llm = OpenRouterLLM(model="anthropic/claude-sonnet-5", api_key="test")
    monkeypatch.setattr(OpenRouterLLM, "_get_async_client", lambda self: client)

    with pytest.raises(RuntimeError, match="upstream disconnected"):
        await llm.ainvoke_messages([], max_retries=2)

    assert client.completions.calls == 2


async def test_a_200_that_could_not_be_read_is_sent_again(sleeps: list[float]) -> None:
    """LiteLLM reports an unreadable reply as an error carrying status 200."""
    llm = CountingLLM(ProviderError("the reply could not be read", 200))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 3


async def test_a_provider_error_code_is_sent_again(sleeps: list[float]) -> None:
    """An upstream's own code is not an HTTP status, so it decides nothing."""
    llm = CountingLLM(ProviderError("upstream said 1302", 1302))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3)
    assert llm.calls == 3


async def test_a_wait_past_the_callers_deadline_is_not_served(sleeps: list[float]) -> None:
    """A latency budget is not worth sleeping through for a retry."""
    llm = CountingLLM(ProviderError("rate limited", 429, {"retry-after": "30"}))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3, timeout=2.0)
    assert llm.calls == 1
    assert sleeps == []


async def test_a_wait_inside_the_callers_deadline_is_served(sleeps: list[float]) -> None:
    llm = CountingLLM(ProviderError("rate limited", 429, {"retry-after": "1"}))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=2, timeout=2.0)
    assert llm.calls == 2
    # The jittered backoff for the first attempt is at most 1.5s, and the
    # provider's own second is the floor.
    assert len(sleeps) == 1
    assert 1.0 <= sleeps[0] <= 1.5


async def test_a_body_error_code_that_is_not_a_status_is_sent_again(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    client = _ReturningClient(_error_body(1302, "upstream said 1302"))
    llm = OpenRouterLLM(model="anthropic/claude-sonnet-5", api_key="test")
    monkeypatch.setattr(OpenRouterLLM, "_get_async_client", lambda self: client)

    with pytest.raises(RuntimeError, match="1302"):
        await llm.ainvoke("hi", max_retries=2)

    assert client.completions.calls == 2


async def test_a_wait_that_outlasts_the_budget_is_not_served_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The budget covers the whole call, not each wait on its own."""
    clock = {"now": 0.0}
    waited: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waited.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(
        "graphrag_sdk.core.providers.base.time",
        types.SimpleNamespace(monotonic=lambda: clock["now"]),
    )

    llm = CountingLLM(ProviderError("rate limited", 429, {"retry-after": "9"}))
    with pytest.raises(ProviderError):
        await llm.ainvoke("hi", max_retries=3, timeout=10.0)

    # The first nine-second wait fits; after it only a second of budget is
    # left, so the second is not served and the call ends.
    assert llm.calls == 2
    assert waited == [9.0]
