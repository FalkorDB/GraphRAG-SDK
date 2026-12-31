# GraphRAG SDK — Embedding retry utilities
# Binary-split recovery for transient batch embedding failures.

from __future__ import annotations

import builtins
import email.utils
import logging
import math
import re
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from graphrag_sdk.core.exceptions import (
    EmbeddingError,
    EmbeddingTimeoutError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

_MAX_EXC_SUMMARY_LEN = 200


def summarize_exception(exc: BaseException) -> str:
    """Render an exception for a sanitized one-line WARNING log.

    Returns ``ExcType: <first-line, truncated>``. Provider exception strings
    can include request payloads, response bodies, or proxy URLs; those
    belong at DEBUG via ``exc_info=``, not in a single-line WARNING that may
    be aggregated into shared log streams.
    """
    text = str(exc)
    msg = text.splitlines()[0] if text else ""
    if len(msg) > _MAX_EXC_SUMMARY_LEN:
        msg = msg[:_MAX_EXC_SUMMARY_LEN] + "..."
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


#: HTTP statuses a provider returns for a condition that passes on its own:
#: request timeout, conflict, rate limit. Every 5xx counts as well.
_TRANSIENT_STATUSES = frozenset({408, 409, 429})


def _status_code(exc: BaseException) -> int | None:
    """The HTTP status a provider exception carries, on itself or its response.

    ``status_code`` is the openai/LiteLLM/httpx spelling; aiohttp's
    ``ClientResponseError`` keeps it on ``status``, which is only trusted as
    an HTTP status (100-599).
    """
    for owner in (exc, getattr(exc, "response", None)):
        status = getattr(owner, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            return status
        status = getattr(owner, "status", None)
        if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599:
            return status
    return None


#: How far down a chain of wrapped exceptions the classifier looks.
_MAX_CAUSE_DEPTH = 5


def is_transient_llm_error(exc: BaseException) -> bool:
    """Return True if an LLM call failed for a reason worth retrying shortly.

    Provider exceptions (LiteLLM, OpenAI, Azure) carry an HTTP status: a
    5xx, 408, 409 or 429 is temporary, anything else (400, 401, 403, 404,
    422, a content filter) will fail the same way again. Without a status,
    only a dropped connection counts: the built-in ``ConnectionError``, or
    the connection error of an HTTP client that is loaded (openai's
    ``APIConnectionError``, httpx, aiohttp, requests), also when it is the
    cause of the exception a custom provider raises, or every member of an
    exception group. An ``LLMTimeoutError`` is not retried: the timeout is
    the caller's deadline, and retrying would stretch it.

    A missing optional dependency is never temporary, although LiteLLM
    reports it as an ``APIConnectionError`` with status 500. Other local
    failures LiteLLM stamps 500 (a missing ``api_base``, a reply it cannot
    convert) are still retried: from the outside they look like an empty or
    cut-off reply, which can pass on a retry.
    """
    if _wraps_missing_dependency(exc):
        return False
    return _is_transient(exc, _MAX_CAUSE_DEPTH)


def _wraps_missing_dependency(exc: BaseException, depth: int = _MAX_CAUSE_DEPTH) -> bool:
    """Whether ``exc``, what it wraps, or a member of an exception group
    among them is an ``ImportError``."""
    for link in _wrapped_chain(exc):
        if isinstance(link, ImportError):
            return True
        members = getattr(link, "exceptions", None)
        if depth > 0 and isinstance(link, _EXCEPTION_GROUPS) and members:
            if any(_wraps_missing_dependency(member, depth - 1) for member in members):
                return True
    return False


def _is_transient(exc: BaseException, depth: int) -> bool:
    if isinstance(exc, LLMTimeoutError):
        return False
    status = _status_code(exc)
    if status is not None:
        return 500 <= status < 600 or status in _TRANSIENT_STATUSES
    if isinstance(exc, (ConnectionError, *_provider_connection_errors())):
        return True
    if depth <= 0:
        return False
    members = getattr(exc, "exceptions", None)
    if isinstance(exc, _EXCEPTION_GROUPS) and members:
        return all(_is_transient(member, depth - 1) for member in members)
    # What a provider wrapped: ``raise ProviderError(...) from err``, or an
    # error raised while handling one (unless ``from None`` hid it).
    cause = exc.__cause__
    if cause is None and not exc.__suppress_context__:
        cause = exc.__context__
    return cause is not None and cause is not exc and _is_transient(cause, depth - 1)


#: ``BaseExceptionGroup`` exists from Python 3.11.
_EXCEPTION_GROUPS: tuple[type[BaseException], ...] = tuple(
    group for group in (getattr(builtins, "BaseExceptionGroup", None),) if group is not None
)


#: Set while a caller makes a model call whose temporary failure it retries
#: itself (ontology discovery passes ``max_retries=1`` and retries in
#: ``_call_once``), so the provider does not report that failure as final.
_CALLER_RETRIES_TRANSIENT: ContextVar[bool] = ContextVar(
    "graphrag_caller_retries_transient", default=False
)


@contextmanager
def caller_retries_transient_errors() -> Iterator[None]:
    """Mark the model calls made inside as ones whose temporary failure the
    caller retries itself."""
    token = _CALLER_RETRIES_TRANSIENT.set(True)
    try:
        yield
    finally:
        _CALLER_RETRIES_TRANSIENT.reset(token)


def final_failure_log_level(exc: BaseException | None) -> int:
    """The level a provider logs its last failed attempt at.

    ERROR, unless the caller said it retries this temporary failure itself:
    then the call can still succeed, and an ERROR carrying the exception
    text would be both wrong and a leak, so it is DEBUG. A permanent error,
    or any failure of a caller that does not retry, stays an ERROR.
    """
    if exc is not None and _CALLER_RETRIES_TRANSIENT.get() and is_transient_llm_error(exc):
        return logging.DEBUG
    return logging.ERROR


def _wrapped_chain(exc: BaseException) -> Iterator[BaseException]:
    """``exc``, then what it wraps: ``raise ... from err``, or an error raised
    while handling one (unless ``from None`` hid it), up to the classifier's
    depth."""
    current: BaseException | None = exc
    for _ in range(_MAX_CAUSE_DEPTH + 1):
        if current is None:
            return
        yield current
        following = current.__cause__
        if following is None and not current.__suppress_context__:
            following = current.__context__
        if following is current:
            return
        current = following


def _reply_header(exc: BaseException, name: str) -> str | None:
    """A header of the HTTP reply a provider exception carries, if any.

    Looked for wherever the classifier can find the status: on the exception
    and on what it wraps. openai, LiteLLM and httpx keep the reply on
    ``exc.response`` (an ``httpx.Response``); LiteLLM also copies its headers
    to ``exc.litellm_response_headers``; aiohttp's ``ClientResponseError``
    has them on ``exc.headers``. Header names are matched without regard to
    case, in a plain dict as in ``httpx.Headers``.
    """
    for link in _wrapped_chain(exc):
        for headers in (
            getattr(getattr(link, "response", None), "headers", None),
            getattr(link, "litellm_response_headers", None),
            getattr(link, "headers", None),
        ):
            getter = getattr(headers, "get", None)
            if getter is None:
                continue
            try:
                value = getter(name)
                if value is None and isinstance(headers, Mapping):
                    value = next(
                        (v for k, v in headers.items() if isinstance(k, str) and k.lower() == name),
                        None,
                    )
            except Exception:  # noqa: BLE001 - reading a header must never mask the error
                continue
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


#: A provider asking for a longer wait than this is asking us to give up:
#: sitting in the retry loop that long only stalls the caller.
MAX_RETRY_AFTER_SECONDS = 60.0


def is_permanent_llm_error(exc: BaseException) -> bool:
    """True when the status the provider sent says a retry cannot help.

    Only a client error is permanent: a 4xx the provider will answer the same
    way again. A 5xx, a rate limit, and anything that is not a 4xx at all, such
    as a 200 whose body could not be read or a provider's own error code, is
    left to the retry loop. An error with no status, such as a custom
    provider's own exception or a bare ``TimeoutError`` raised before any
    deadline, is left to it as well.
    """
    if _wraps_missing_dependency(exc):
        return True
    for link in _wrapped_chain(exc):
        status = _status_code(link)
        if status is not None:
            return 400 <= status < 500 and status not in _TRANSIENT_STATUSES
    return False


def retry_delay(exc: BaseException, fallback: float, timeout: float | None = None) -> float | None:
    """How long to wait before the next attempt, or ``None`` when there is none.

    ``None`` when another attempt cannot help: a status that says so, a reply
    the provider marked with ``x-should-retry: false``, or a wait past what the
    caller has left. *timeout* is the caller's own deadline, so a wait longer
    than it is not worth starting: a call made under a latency budget would
    otherwise sleep through it. A provider's ``Retry-After`` wins over
    *fallback* when it is longer, up to ``MAX_RETRY_AFTER_SECONDS``.
    """
    if is_permanent_llm_error(exc) or provider_refuses_retry(exc):
        return None
    asked = retry_after_seconds(exc)
    if asked is not None and asked > MAX_RETRY_AFTER_SECONDS:
        return None
    wait = fallback if asked is None else max(fallback, asked)
    if timeout is not None and wait > timeout:
        return None
    return wait


def retry_after_seconds(exc: BaseException) -> float | None:
    """How long the provider asked to wait before a retry, or ``None``.

    Reads ``retry-after-ms`` (milliseconds, sent by OpenAI and Azure), then
    ``retry-after`` (seconds or an HTTP date) from the reply the exception
    carries. A value that does not parse is ignored; one too large for a
    float is an endless wait (``math.inf``), past any cap, not "no hint".
    """
    raw_ms = _reply_header(exc, "retry-after-ms")
    if raw_ms is not None:
        try:
            millis = float(raw_ms)
        except ValueError:
            millis = math.nan
        if millis == math.inf:
            return math.inf
        if math.isfinite(millis) and millis >= 0:
            return millis / 1000
    raw = _reply_header(exc, "retry-after")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    if math.isnan(seconds):
        return None
    return max(seconds, 0.0)


def provider_refuses_retry(exc: BaseException) -> bool:
    """True when the provider's reply says a retry will not help.

    OpenAI sends ``x-should-retry: false`` with errors such as an exhausted
    quota, where the status alone (a 429) looks temporary.
    """
    return (_reply_header(exc, "x-should-retry") or "").lower() == "false"


def describe_llm_error(exc: BaseException) -> str:
    """``TypeName (HTTP 503)``: an LLM error for a shared log, without its text.

    The exception text can carry request content, so a WARNING that may
    reach shared log streams names only the type and the HTTP status.
    """
    status = _status_code(exc)
    name = type(exc).__name__
    return f"{name} (HTTP {status})" if status is not None else name


#: Status-less connection errors of optional HTTP clients, as
#: ``(module, attribute)``. Only modules already imported are consulted: an
#: exception of a client that was never imported cannot exist, and importing
#: one here would block the event loop on the first error.
_CONNECTION_ERRORS = (
    # OpenRouter, and LiteLLM's OpenAI and Azure routes; outside the
    # built-in ConnectionError hierarchy.
    ("openai", "APIConnectionError"),
    # Custom providers (Ollama, vLLM, ...) built on a plain HTTP client.
    ("httpx", "NetworkError"),
    ("httpx", "RemoteProtocolError"),
    ("httpx", "TimeoutException"),
    ("aiohttp", "ClientConnectionError"),
    ("requests.exceptions", "ConnectionError"),
)


def _provider_connection_errors() -> tuple[type[BaseException], ...]:
    """Status-less connection errors of the HTTP clients that are loaded.

    An attribute that is not an exception class (a test that put a mock in
    ``sys.modules``, say) is skipped rather than handed to ``isinstance``.
    """
    found: list[type[BaseException]] = []
    for module_name, attribute in _CONNECTION_ERRORS:
        module = sys.modules.get(module_name)
        candidate = getattr(module, attribute, None) if module is not None else None
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            found.append(candidate)
    return tuple(found)


class EmbeddingResponseError(EmbeddingError):
    """A provider returned a malformed embedding batch (worth retrying via split)."""


#: Statuses that fail the same way on every retry.
_NON_TRANSIENT_STATUSES = frozenset({401, 403})
#: Words that make "401 ... tokens" a credential failure rather than a count.
_CREDENTIAL_WORDS = r"(?:invalid|expired|bearer|access|auth\w*|api|unauthori[sz]ed|forbidden)\b"
#: A status in the message, as a whole number and not a count: "14019 tokens"
#: and "401 tokens" are lengths, and a batch refused for its length can still
#: be embedded by splitting it.
_NON_TRANSIENT_STATUS_RE = re.compile(
    r"(?<!\d)(?:401|403)"
    r"(?!\d)(?!,\d)"  # not a longer or grouped number: 4019, 401,000
    # Not a count. Only the plural unit, and at most two words before it:
    # "401 tokens" and "401 input tokens" are lengths, while "401 invalid
    # token" is a credential failure that the singular word must not hide,
    # and neither must a credential word: "401 invalid bearer tokens".
    r"(?!\s*(?:(?!" + _CREDENTIAL_WORDS + r")\w+\s+){0,2}(?:tokens|characters|chars)\b)"
)
#: A reply that says only "Forbidden". Anywhere else in a message the word
#: is not a credential failure: "input contains forbidden characters".
_FORBIDDEN_REPLY_RE = re.compile(r"^\W*forbidden\W*$")
#: Wording of a credential failure, whatever status the provider put on it.
_NON_TRANSIENT_MARKERS = (
    "invalid api key",
    # OpenAI's own wording, which the list missed.
    "incorrect api key",
    "authentication",
    "unauthorized",
    "permission denied",
    "invalid_api_key",
)


def is_transient_embedding_error(exc: Exception) -> bool:
    """Return True if the embedding error is transient (worth retrying via split).

    Non-transient errors (auth failures, invalid key, permission denied)
    should be raised immediately instead of binary-splitting down to
    single texts. The status the exception carries is read before its text,
    so a 403 whose body says only "Forbidden" counts, and a 400 whose text
    happens to carry a status number or the word "forbidden" is not
    mistaken for one of these.
    """
    if isinstance(exc, EmbeddingResponseError):
        return True
    status = _status_code(exc)
    if status in _NON_TRANSIENT_STATUSES:
        return False
    msg = str(exc).lower()
    # A 4xx status decides on its own. A status the provider could not map
    # does not: LiteLLM raises ``APIConnectionError`` with ``status_code``
    # 500 whatever the real reply was, so a gateway's 403 reaches us as a
    # 500 whose text is the only place the status appears.
    if (status is None or status >= 500) and (
        _NON_TRANSIENT_STATUS_RE.search(msg) or _FORBIDDEN_REPLY_RE.match(msg)
    ):
        return False
    return not any(marker in msg for marker in _NON_TRANSIENT_MARKERS)


def vectors_in_input_order(
    indexed: list[tuple[int, list[float]]],
    expected: int,
) -> list[list[float]]:
    """Order ``(index, vector)`` pairs, requiring exactly one per input.

    Callers pair vectors with texts by position, so a missing or repeated
    index would attach a vector to the wrong text. Indices must follow the
    OpenAI contract (0-based), so 1-based ones are rejected even if the list
    looks complete. A null index or a null vector is rejected the same way.

    Raises:
        EmbeddingResponseError: if the indices are not ``0 .. expected - 1``
            or a vector is ``None``.
    """
    # No counts in these messages: is_transient_embedding_error() reads
    # "401"/"403" in the message as an auth failure.
    if any(not isinstance(index, int) or isinstance(index, bool) for index, _ in indexed):
        raise EmbeddingResponseError("Embedding response has an item without an integer index")
    ordered = sorted(indexed, key=lambda pair: pair[0])
    if [index for index, _ in ordered] != list(range(expected)):
        raise EmbeddingResponseError("Embedding response does not have one vector per input text")
    if any(vector is None for _, vector in ordered):
        raise EmbeddingResponseError("Embedding response has an item without a vector")
    return [vector for _, vector in ordered]


def binary_split_retry_sync(
    embed_fn: Callable[..., list[list[float]]],
    texts: list[str],
    **kwargs: Any,
) -> list[list[float]]:
    """Try to embed *texts* as one batch; on transient failure, split and retry.

    Args:
        embed_fn: Callable that takes a list of texts and returns embeddings.
        texts: Texts to embed.
        **kwargs: Extra keyword arguments forwarded to *embed_fn*.

    Returns:
        List of embedding vectors (one per text). Failed single-text
        embeddings return ``[[]]`` (empty vector) instead of raising.
    """
    try:
        return embed_fn(texts, **kwargs)
    except EmbeddingTimeoutError:
        raise
    except Exception as exc:
        if not is_transient_embedding_error(exc):
            logger.error("Non-transient embedding failure: %s", summarize_exception(exc))
            logger.debug("Non-transient embedding failure details", exc_info=True)
            raise
        if len(texts) == 1:
            logger.warning("Embedding failed for text (len=%d): skipped", len(texts[0]))
            return [[]]
        mid = len(texts) // 2
        left = binary_split_retry_sync(embed_fn, texts[:mid], **kwargs)
        right = binary_split_retry_sync(embed_fn, texts[mid:], **kwargs)
        return left + right


async def binary_split_retry_async(
    embed_fn: Callable[..., Awaitable[list[list[float]]]],
    texts: list[str],
    **kwargs: Any,
) -> list[list[float]]:
    """Async variant of :func:`binary_split_retry_sync`."""
    try:
        return await embed_fn(texts, **kwargs)
    except EmbeddingTimeoutError:
        raise
    except Exception as exc:
        if not is_transient_embedding_error(exc):
            logger.error("Non-transient embedding failure: %s", summarize_exception(exc))
            logger.debug("Non-transient embedding failure details", exc_info=True)
            raise
        if len(texts) == 1:
            logger.warning("Embedding failed for text (len=%d): skipped", len(texts[0]))
            return [[]]
        mid = len(texts) // 2
        left = await binary_split_retry_async(embed_fn, texts[:mid], **kwargs)
        right = await binary_split_retry_async(embed_fn, texts[mid:], **kwargs)
        return left + right
