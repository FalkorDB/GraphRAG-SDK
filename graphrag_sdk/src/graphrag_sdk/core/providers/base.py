# GraphRAG SDK — Core: Provider ABCs
# Thin abstract interfaces for Embedders and LLMs.

from __future__ import annotations

import asyncio
import logging
import random
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from graphrag_sdk.core.exceptions import EmbeddingTimeoutError, LLMTimeoutError
from graphrag_sdk.core.models import ChatMessage, LLMResponse
from graphrag_sdk.core.providers._retry import (
    final_failure_log_level,
    retry_delay,
    summarize_exception,
)
from graphrag_sdk.core.providers._timeout import validate_timeout, wait_for_provider_call

logger = logging.getLogger(__name__)


@dataclass
class LLMBatchItem:
    """Result of one item in a batch invocation."""

    index: int
    response: LLMResponse | None = None
    error: Exception | None = None

    @property
    def ok(self) -> bool:
        return self.response is not None


class Embedder(ABC):
    """Abstract base class for all embedding providers.

    Subclasses must implement ``embed_query`` and expose a
    ``model_name`` property identifying the model (used for
    graph config validation).

    Example::

        class OpenAIEmbedder(Embedder):
            @property
            def model_name(self) -> str:
                return "text-embedding-ada-002"
            def embed_query(self, text: str, **kw) -> list[float]:
                return openai.embed(text)
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the embedding model (e.g. ``"text-embedding-ada-002"``)."""
        ...

    @abstractmethod
    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """Embed a single text string into a float vector."""
        ...

    async def aembed_query(
        self,
        text: str,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> list[float]:
        """Async variant — defaults to sync-in-thread."""
        validate_timeout(timeout)
        return await wait_for_provider_call(
            asyncio.to_thread(self.embed_query, text, **kwargs),
            timeout=timeout,
            timeout_error=EmbeddingTimeoutError,
            operation=f"embedding query with {self.model_name}",
        )

    def embed_documents(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        """Batch embed multiple texts. Default: sequential fallback."""
        return [self.embed_query(t, **kwargs) for t in texts]

    async def aembed_documents(
        self,
        texts: list[str],
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """Async batch embed. Default: sync-in-thread."""
        validate_timeout(timeout)
        return await wait_for_provider_call(
            asyncio.to_thread(self.embed_documents, texts, **kwargs),
            timeout=timeout,
            timeout_error=EmbeddingTimeoutError,
            operation=f"embedding documents with {self.model_name}",
        )


class LLMInterface(ABC):
    """Abstract base class for LLM providers.

    Supports both simple text-in/text-out and structured output
    (via ``response_model``).  Async variant defaults to sync-in-thread.

    Attributes:
        model_name: Identifier of the model (e.g. ``"gpt-4o"``).
        model_params: Provider-specific parameters (temperature, etc.).
    """

    def __init__(
        self,
        model_name: str,
        model_params: dict[str, Any] | None = None,
        max_concurrency: int = 12,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.model_name = model_name
        self.model_params = model_params or {}
        self.max_concurrency = max_concurrency

    @abstractmethod
    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        """Synchronous text-in / text-out invocation."""
        ...

    async def ainvoke(
        self,
        prompt: str,
        *,
        max_retries: int = 3,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Async variant with retry + jittered exponential backoff.

        A status the provider sent decides it: a 5xx, 408, 409 or 429 is
        sent again, while a 400, 401, 403, 404 or 422 fails the same way
        however often it is sent and is raised at once, as is a reply the
        provider marked ``x-should-retry: false``. An error that carries no
        status is still retried. When the reply says how long to wait, that
        sets the delay, unless the wait is longer than *timeout*.
        """
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        validate_timeout(timeout)
        # One budget for the whole call: every wait and every attempt after
        # the first comes out of what is left of it.
        deadline = None if timeout is None else time.monotonic() + timeout
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                return await wait_for_provider_call(
                    asyncio.to_thread(self.invoke, prompt, **kwargs),
                    timeout=timeout,
                    timeout_error=LLMTimeoutError,
                    operation=f"LLM call to {self.model_name}",
                )
            except LLMTimeoutError:
                raise
            except Exception as exc:
                delay = retry_delay(exc, (2**attempt) * (0.5 + random.random()), remaining)
                if delay is None:
                    logger.log(
                        final_failure_log_level(exc),
                        "LLM call failed, not retried: %s",
                        summarize_exception(exc),
                    )
                    raise
                last_exc = exc
                if attempt < max_retries - 1:
                    logger.warning(
                        "LLM call failed (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1,
                        max_retries,
                        delay,
                        summarize_exception(exc),
                    )
                    logger.debug("LLM call failure details", exc_info=True)
                    await asyncio.sleep(delay)
        # ERROR, unless the caller retries this temporary failure itself
        # (ontology discovery): see final_failure_log_level.
        logger.log(
            final_failure_log_level(last_exc),
            "LLM call failed after %d attempts: %s",
            max_retries,
            summarize_exception(last_exc) if last_exc is not None else "UnknownError",
        )
        if last_exc is not None:
            logger.debug(
                "LLM call final failure details",
                exc_info=(type(last_exc), last_exc, last_exc.__traceback__),
            )
        raise last_exc  # type: ignore[misc]

    async def ainvoke_messages(
        self,
        messages: list[ChatMessage],
        *,
        max_retries: int = 3,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Invoke the LLM with a list of structured chat messages.

        Override this in provider subclasses to pass messages natively
        to the LLM API (OpenAI, Anthropic, etc.).  The default
        implementation concatenates messages into a single prompt
        string and delegates to ``ainvoke()``, so custom providers
        that only implement ``invoke()`` still work.

        Args:
            messages: Ordered list of ``ChatMessage`` objects.
            max_retries: Retry count forwarded to ``ainvoke``.
            **kwargs: Extra arguments forwarded to the underlying call.

        Returns:
            LLMResponse with the model's reply.
        """
        validate_timeout(timeout)
        # Default fallback: flatten messages into a single prompt string.
        parts: list[str] = []
        for msg in messages:
            parts.append(f"{msg.role.capitalize()}: {msg.content}")
        prompt = "\n\n".join(parts)
        return await self.ainvoke(
            prompt,
            max_retries=max_retries,
            timeout=timeout,
            **kwargs,
        )

    async def astream(
        self,
        prompt: str,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Async streaming — default yields the full response as one chunk."""
        resp = await self.ainvoke(prompt, timeout=timeout, **kwargs)
        yield resp.content

    def invoke_with_model(
        self,
        prompt: str,
        response_model: type[BaseModel],
        **kwargs: Any,
    ) -> BaseModel:
        """Invoke LLM requesting structured output validated against a Pydantic model.

        Default: call ``invoke()`` and parse JSON into ``response_model``.
        Override for providers with native structured-output support.
        """
        response = self.invoke(prompt, **kwargs)
        return response_model.model_validate_json(response.content)

    async def ainvoke_with_model(
        self,
        prompt: str,
        response_model: type[BaseModel],
        *,
        max_retries: int = 3,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> BaseModel:
        """Async structured output invocation with retry."""
        response = await self.ainvoke(
            prompt,
            max_retries=max_retries,
            timeout=timeout,
            **kwargs,
        )
        return response_model.model_validate_json(response.content)

    async def abatch_invoke(
        self,
        prompts: list[str],
        *,
        max_concurrency: int | None = None,
        max_retries: int = 3,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> list[LLMBatchItem]:
        """Invoke LLM on multiple prompts concurrently with per-item error handling.

        Args:
            prompts: List of prompt strings to process.
            max_concurrency: Override the instance default concurrency limit.
                Must be >= 1 when given.
            max_retries: Retry count passed to each ``ainvoke`` call.
            **kwargs: Extra arguments forwarded to ``ainvoke``.

        Returns:
            List of ``LLMBatchItem`` in the same order as *prompts*.
        """
        if max_concurrency is None:
            max_concurrency = self.max_concurrency
        elif max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if not prompts:
            return []

        sem = asyncio.Semaphore(max_concurrency)

        async def _call(i: int, prompt: str) -> LLMBatchItem:
            async with sem:
                try:
                    resp = await self.ainvoke(
                        prompt,
                        max_retries=max_retries,
                        timeout=timeout,
                        **kwargs,
                    )
                    return LLMBatchItem(index=i, response=resp)
                except Exception as exc:
                    logger.error(
                        "Batch LLM item %d failed: %s",
                        i,
                        summarize_exception(exc),
                    )
                    logger.debug("Batch LLM item failure details", exc_info=True)
                    return LLMBatchItem(index=i, error=exc)

        return list(await asyncio.gather(*[_call(i, p) for i, p in enumerate(prompts)]))
