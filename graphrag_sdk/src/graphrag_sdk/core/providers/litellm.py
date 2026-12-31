# GraphRAG SDK — LiteLLM Provider
# LLM and Embedder backed by LiteLLM (100+ providers via unified interface).
# Requires: pip install graphrag-sdk[litellm]

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from graphrag_sdk.core.exceptions import EmbeddingError, EmbeddingTimeoutError, LLMTimeoutError
from graphrag_sdk.core.models import ChatMessage, LLMResponse
from graphrag_sdk.core.providers._retry import (
    binary_split_retry_async,
    binary_split_retry_sync,
    final_failure_log_level,
    retry_delay,
    summarize_exception,
    vectors_in_input_order,
)
from graphrag_sdk.core.providers._sampling import SamplingParams, name_says_reasoning
from graphrag_sdk.core.providers._timeout import validate_timeout, wait_for_provider_call
from graphrag_sdk.core.providers.base import Embedder, LLMInterface

logger = logging.getLogger(__name__)


class LiteLLM(LLMInterface):
    """LLM provider backed by LiteLLM.

    Supports 100+ providers via a unified interface.  Requires
    ``pip install graphrag-sdk[litellm]``.

    Example::

        llm = LiteLLM(model="azure/gpt-4", api_key="...", api_base="...", api_version="...")
        response = llm.invoke("Hello!")

    Reasoning models (o-series, gpt-5, gpt-6 …) need no setting: when a
    model rejects ``temperature`` or ``max_tokens``, the request goes again
    without the temperature, or with ``max_completion_tokens``, and so do
    the instance's later requests (for the temperature, those at the same
    ``reasoning_effort``; with ``"none"`` it is sent). Extra keyword
    arguments, such as ``reasoning_effort="low"``, are sent with every
    request.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        api_version: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name=model)
        self._api_key = api_key
        self._api_base = api_base
        self._api_version = api_version
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._extra = kwargs
        self._sampling = SamplingParams(model)

    @staticmethod
    def _is_reasoning_model(model: str) -> bool:
        """Whether the name marks a reasoning model (o-series, gpt-5, gpt-6).

        Only the first guess of how to send ``temperature`` and the token
        cap; a rejected request corrects it (see ``SamplingParams``).
        """
        return name_says_reasoning(model)

    def _completion_kwargs(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            **self._extra,
            **kwargs,
        }
        # Caller values win over the instance defaults; a temperature the
        # model rejects is dropped whoever set it (see ``SamplingParams``).
        self._sampling.apply(kw, self._temperature, self._max_tokens)
        if self._api_key is not None:
            kw["api_key"] = self._api_key
        if self._api_base is not None:
            kw["api_base"] = self._api_base
        if self._api_version is not None:
            kw["api_version"] = self._api_version
        return kw

    def invoke(self, prompt: str, **kwargs: Any) -> LLMResponse:
        try:
            import litellm
        except ImportError:
            raise ImportError(
                "LiteLLM is required for the LiteLLM provider. "
                "Install with: pip install graphrag-sdk[litellm]"
            )
        response = self._complete(litellm, lambda: self._completion_kwargs(prompt, **kwargs))
        content = response.choices[0].message.content or ""
        return LLMResponse(content=content)

    def _complete(self, litellm: Any, build: Callable[[], dict[str, Any]]) -> Any:
        """``litellm.completion`` on ``build()``, sent again when a parameter is rejected."""
        while True:
            kw = build()
            try:
                return litellm.completion(**kw)
            except Exception as exc:
                if not self._sampling.adapt(exc, kw):
                    raise

    async def _acomplete(
        self,
        litellm: Any,
        build: Callable[[], dict[str, Any]],
        *,
        timeout: float | None,
        operation: str,
    ) -> Any:
        """``litellm.acompletion`` on ``build()``, sent again when a parameter is rejected.

        The request sent again is a new request, with a fresh *timeout*; it
        is not one of the caller's ``max_retries``.
        """
        while True:
            kw = build()
            try:
                return await wait_for_provider_call(
                    litellm.acompletion(**kw),
                    timeout=timeout,
                    timeout_error=LLMTimeoutError,
                    operation=operation,
                )
            except Exception as exc:
                if not self._sampling.adapt(exc, kw):
                    raise

    async def ainvoke(
        self,
        prompt: str,
        *,
        max_retries: int = 3,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        validate_timeout(timeout)
        try:
            import litellm
        except ImportError:
            raise ImportError(
                "LiteLLM is required for the LiteLLM provider. "
                "Install with: pip install graphrag-sdk[litellm]"
            )
        # One budget for the whole call: every wait and every attempt after
        # the first comes out of what is left of it.
        deadline = None if timeout is None else time.monotonic() + timeout
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                response = await self._acomplete(
                    litellm,
                    lambda: self._completion_kwargs(prompt, **kwargs),
                    timeout=timeout,
                    operation=f"LiteLLM call to {self.model_name}",
                )
                content = response.choices[0].message.content or ""
                return LLMResponse(content=content)
            except LLMTimeoutError:
                raise
            except Exception as exc:
                delay = retry_delay(exc, float(2**attempt), remaining)
                if delay is None:
                    logger.log(
                        final_failure_log_level(exc),
                        "LiteLLM call failed, not retried: %s",
                        summarize_exception(exc),
                    )
                    raise
                last_exc = exc
                if attempt < max_retries - 1:
                    logger.warning(
                        "LiteLLM call failed (attempt %d/%d), retrying in %ds: %s",
                        attempt + 1,
                        max_retries,
                        delay,
                        summarize_exception(exc),
                    )
                    logger.debug("LiteLLM call failure details", exc_info=True)
                    await asyncio.sleep(delay)
        # ERROR, unless the caller retries this temporary failure itself
        # (ontology discovery): see final_failure_log_level.
        logger.log(
            final_failure_log_level(last_exc),
            "LiteLLM call failed after %d attempts: %s",
            max_retries,
            summarize_exception(last_exc) if last_exc is not None else "UnknownError",
        )
        if last_exc is not None:
            logger.debug(
                "LiteLLM call final failure details",
                exc_info=(type(last_exc), last_exc, last_exc.__traceback__),
            )
        raise last_exc  # type: ignore[misc]

    def _messages_completion_kwargs(
        self, messages: list[ChatMessage], **kwargs: Any
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": self.model_name,
            "messages": [m.to_dict() for m in messages],
            **self._extra,
            **kwargs,
        }
        # Same rules as ``_completion_kwargs``.
        self._sampling.apply(kw, self._temperature, self._max_tokens)
        if self._api_key is not None:
            kw["api_key"] = self._api_key
        if self._api_base is not None:
            kw["api_base"] = self._api_base
        if self._api_version is not None:
            kw["api_version"] = self._api_version
        return kw

    async def ainvoke_messages(
        self,
        messages: list[ChatMessage],
        *,
        max_retries: int = 3,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Native multi-turn completion via LiteLLM."""
        if max_retries < 1:
            raise ValueError("max_retries must be >= 1")
        validate_timeout(timeout)
        try:
            import litellm
        except ImportError:
            raise ImportError(
                "LiteLLM is required for the LiteLLM provider. "
                "Install with: pip install graphrag-sdk[litellm]"
            )
        # One budget for the whole call: every wait and every attempt after
        # the first comes out of what is left of it.
        deadline = None if timeout is None else time.monotonic() + timeout
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                response = await self._acomplete(
                    litellm,
                    lambda: self._messages_completion_kwargs(messages, **kwargs),
                    timeout=timeout,
                    operation=f"LiteLLM messages call to {self.model_name}",
                )
                content = response.choices[0].message.content or ""
                return LLMResponse(content=content)
            except LLMTimeoutError:
                raise
            except Exception as exc:
                delay = retry_delay(exc, float(2**attempt), remaining)
                if delay is None:
                    logger.log(
                        final_failure_log_level(exc),
                        "LiteLLM call failed, not retried: %s",
                        summarize_exception(exc),
                    )
                    raise
                last_exc = exc
                if attempt < max_retries - 1:
                    logger.warning(
                        "LiteLLM call failed (attempt %d/%d), retrying in %ds: %s",
                        attempt + 1,
                        max_retries,
                        delay,
                        summarize_exception(exc),
                    )
                    logger.debug("LiteLLM call failure details", exc_info=True)
                    await asyncio.sleep(delay)
        # ERROR, unless the caller retries this temporary failure itself
        # (ontology discovery): see final_failure_log_level.
        logger.log(
            final_failure_log_level(last_exc),
            "LiteLLM messages call failed after %d attempts: %s",
            max_retries,
            summarize_exception(last_exc) if last_exc is not None else "UnknownError",
        )
        if last_exc is not None:
            logger.debug(
                "LiteLLM messages call final failure details",
                exc_info=(type(last_exc), last_exc, last_exc.__traceback__),
            )
        raise last_exc  # type: ignore[misc]


class LiteLLMEmbedder(Embedder):
    """Embedding provider backed by LiteLLM.

    Supports OpenAI, Azure, Cohere, and other embedding models.
    Requires ``pip install graphrag-sdk[litellm]``.

    Example::

        embedder = LiteLLMEmbedder(model="azure/text-embedding-ada-002",
                                    api_key="...", api_base="...", api_version="...")
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        api_version: str | None = None,
        batch_size: int = 2048,
        **kwargs: Any,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model = model
        self._api_key = api_key
        self._api_base = api_base
        self._api_version = api_version
        self.batch_size = batch_size
        self._extra = kwargs

    @property
    def model_name(self) -> str:
        """Identifier of the embedding model."""
        return self.model

    def _embedding_kwargs(self, input_: str | list[str], **kwargs: Any) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": self.model,
            "input": input_,
            **self._extra,
            **kwargs,
        }
        if self._api_key is not None:
            kw["api_key"] = self._api_key
        if self._api_base is not None:
            kw["api_base"] = self._api_base
        if self._api_version is not None:
            kw["api_version"] = self._api_version
        return kw

    def _import_litellm(self):
        try:
            import litellm

            return litellm
        except ImportError:
            raise ImportError(
                "LiteLLM is required for the LiteLLMEmbedder provider. "
                "Install with: pip install graphrag-sdk[litellm]"
            )

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        litellm = self._import_litellm()
        response = litellm.embedding(**self._embedding_kwargs(text, **kwargs))
        if not response.data or len(response.data) != 1:
            raise EmbeddingError("Embedding response does not have one vector per input text")
        return response.data[0]["embedding"]

    def _raw_embed_sync(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        """Raw sync embed without retry — called by binary_split_retry_sync."""
        litellm = self._import_litellm()
        request = self._embedding_kwargs(texts, **kwargs)
        try:
            return self._ordered_vectors(litellm.embedding(**request), len(texts))
        except EmbeddingError:
            if getattr(litellm, "cache", None) is None:
                raise
        response = litellm.embedding(**self._without_cache_read(request))
        return self._ordered_vectors(response, len(texts))

    @staticmethod
    def _ordered_vectors(response: Any, expected: int) -> list[list[float]]:
        return vectors_in_input_order(
            [(d["index"], d["embedding"]) for d in response.data], expected
        )

    @staticmethod
    def _without_cache_read(request: dict[str, Any]) -> dict[str, Any]:
        """Same request, answered by the provider instead of the LiteLLM cache.

        A partial cache hit can number cached and fresh vectors separately, and
        splitting the batch would hit the same cache entries again.
        """
        return {**request, "cache": {**(request.get("cache") or {}), "no-cache": True}}

    async def _raw_embed_async(
        self,
        texts: list[str],
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """Raw async embed without retry — called by binary_split_retry_async."""
        validate_timeout(timeout)
        litellm = self._import_litellm()
        request = self._embedding_kwargs(texts, **kwargs)

        async def embed() -> list[list[float]]:
            response = await litellm.aembedding(**request)
            try:
                return self._ordered_vectors(response, len(texts))
            except EmbeddingError:
                if getattr(litellm, "cache", None) is None:
                    raise
            response = await litellm.aembedding(**self._without_cache_read(request))
            return self._ordered_vectors(response, len(texts))

        # One deadline covers both attempts.
        return await wait_for_provider_call(
            embed(),
            timeout=timeout,
            timeout_error=EmbeddingTimeoutError,
            operation=f"LiteLLM embedding batch with {self.model}",
        )

    def embed_documents(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            results.extend(binary_split_retry_sync(self._raw_embed_sync, batch, **kwargs))
        return results

    async def aembed_query(
        self,
        text: str,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> list[float]:
        validate_timeout(timeout)
        litellm = self._import_litellm()
        response = await wait_for_provider_call(
            litellm.aembedding(**self._embedding_kwargs(text, **kwargs)),
            timeout=timeout,
            timeout_error=EmbeddingTimeoutError,
            operation=f"LiteLLM embedding query with {self.model}",
        )
        if not response.data or len(response.data) != 1:
            raise EmbeddingError("Embedding response does not have one vector per input text")
        return response.data[0]["embedding"]

    async def aembed_documents(
        self,
        texts: list[str],
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        validate_timeout(timeout)
        if not texts:
            return []
        deadline = time.monotonic() + timeout if timeout is not None else None

        def remaining_timeout() -> float | None:
            if deadline is None:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EmbeddingTimeoutError(
                    f"LiteLLM embedding documents with {self.model} timed out after {timeout:.3g}s"
                )
            return remaining

        async def embed_batch_with_deadline(
            batch: list[str], **inner_kwargs: Any
        ) -> list[list[float]]:
            return await self._raw_embed_async(
                batch,
                timeout=remaining_timeout(),
                **inner_kwargs,
            )

        results: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            results.extend(
                await binary_split_retry_async(
                    embed_batch_with_deadline,
                    batch,
                    **kwargs,
                )
            )
        return results
