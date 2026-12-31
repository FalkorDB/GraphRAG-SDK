# GraphRAG SDK — Tools: opt-in Claude-Mem progressive-disclosure memory bridge
# Connects to a local Claude-Mem worker (:37777 by default) using pure stdlib HTTP
# transport with strict loopback validation, header hygiene, pre-save privacy
# scrubbing, and fail-closed project isolation.

from __future__ import annotations

import asyncio
import hashlib
import http.client
import ipaddress
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from graphrag_sdk.tools.errors import ToolError
from graphrag_sdk.tools.models import (
    _ELLIPSIS,
    ToolResult,
    _fair_share,
    _omitted,
    _render,
    _snippet,
)

DEFAULT_WORKER_URL = "http://127.0.0.1:37777"
USER_AGENT = "claude-mem-graphrag-sdk/0.1.0"
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_RESPONSE_BYTES = 1024 * 1024
MAX_ALLOWED_RESPONSE_BYTES = 1024 * 1024
MAX_JSON_INT_DIGITS = 4300
MAX_JSON_DEPTH = 64
MAX_ID_DIGITS = 20
DEFAULT_MAX_SCAN_CHARS = 500_000
DEFAULT_MAX_METADATA_CHARS = 200_000
DEFAULT_MAX_SCAN_OPS = 2_000_000
DEFAULT_MAX_SCRUB_PASSES = 4
DEFAULT_MAX_PAYLOAD_NODES = 10_000
DEFAULT_MAX_PAYLOAD_DEPTH = 32
REDACTED_MARKER = "[REDACTED]"
REDACTED_PRIVATE_KEY_MARKER = "[REDACTED_PRIVATE_KEY]"
_UNSET: Any = object()

CLAUDE_MEM_LOCAL_STDIO_MCP: dict[str, Any] = {
    "command": "npx",
    "args": ["-y", "claude-mem@17.18.1", "mcp"],
}

CLAUDE_MEM_HOSTED_HTTP_MCP: dict[str, Any] = {
    "type": "streamable-http",
    "url": "https://cmem.ai/api/mcp",
    "auth": {
        "kind": "oauth",
        "registration_url": "https://cmem.ai/oauth/register",
    },
}

CLAUDE_MEM_MCP_PRESETS: dict[str, dict[str, Any]] = {
    "local": CLAUDE_MEM_LOCAL_STDIO_MCP,
    "hosted": CLAUDE_MEM_HOSTED_HTTP_MCP,
}

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_UNCLOSED_PRIVATE_RE = re.compile(r"<private(?=\s|>|$)", re.IGNORECASE)
_PRIVATE_BACKTRACK_WINDOW = 16

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Case-insensitive Bearer token
    re.compile(
        r"(?i)(?<![A-Za-z0-9])Bearer[ \t]+"
        r"(?:[A-Za-z0-9_~+/=.-]*[A-Za-z0-9=+/~.-]|[A-Za-z0-9]+)(?![A-Za-z0-9])"
    ),
    # OpenAI / Anthropic / generic sk- keys
    re.compile(r"(?<![A-Za-z0-9])sk-(?:[A-Za-z0-9_-]{7,}[A-Za-z0-9])(?![A-Za-z0-9])"),
    # GitHub classic & fine-grained tokens
    re.compile(r"(?<![A-Za-z0-9])gh[pousr]_(?:[A-Za-z0-9_]{7,}[A-Za-z0-9])(?![A-Za-z0-9])"),
    re.compile(r"(?<![A-Za-z0-9])github_pat_(?:[A-Za-z0-9_]{11,}[A-Za-z0-9])(?![A-Za-z0-9])"),
    # Google API keys
    re.compile(r"(?<![A-Za-z0-9])AIza(?:[A-Za-z0-9_-]{11,}[A-Za-z0-9])(?![A-Za-z0-9])"),
    # AWS access key IDs
    re.compile(r"(?<![A-Za-z0-9])AKIA[A-Z0-9]{12,}(?![A-Za-z0-9])"),
    # Slack tokens
    re.compile(r"(?<![A-Za-z0-9])xox[bpas]-(?:[A-Za-z0-9-]{7,}[A-Za-z0-9])(?![A-Za-z0-9])"),
)

_PEM_BEGIN_RE = re.compile(r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----")
_PEM_END_RE = re.compile(r"-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----")

_POSITIVE_HEALTH_STATUSES = frozenset({"ok", "healthy", "ready"})
_QUERY_ECHO_PREFIXES = (
    "Timeline for query: ",
    "No observations found matching ",
    "Found observation matching ",
)
_KEYWORD_FALLBACK_NOTICE_RE = re.compile(
    r"^(?:[ \t]*This search used keyword matching\.[^\n]*\n+)",
    re.IGNORECASE,
)
_QUERY_ECHO_OPEN_RE = re.compile(
    r"^(?:\s*#{1,6}\s+)?(?:Timeline\s+for\s+query:\s*|No\s+observations\s+found\s+matching\s+|Found\s+observation\s+matching\s+)(.*)$",
    re.IGNORECASE,
)
_QUERY_ECHO_NO_MATCH_END_RE = re.compile(r'"\.\s*Try\s+a\s+different\s+search\s+query\.?$', re.IGNORECASE)
_QUERY_ECHO_NO_CTX_END_RE = re.compile(r'",\s*but\s+no\s+timeline\s+context\s+available\b', re.IGNORECASE)
_TABLE_CELL_ID_RE = re.compile(r"^(?:\*\*|\[)?#(\d{1,20})(?:\*\*|\])?$")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_WORKER_TABLE_META_COLS = frozenset(
    {"title", "time", "date", "type", "summary", "read", "work", "t", "tokens", "created", "observation"}
)
_WORKER_OBS_TABLE_HEADERS = frozenset(
    {
        ("id", "time", "t", "title", "tokens"),
        ("id", "time", "t", "title", "read"),
        ("id", "time", "t", "title", "read", "work"),
    }
)
_USER_PROMPT_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{1,2}|💬\s*)?User\s+Prompt\s*#\d+\b",
    re.IGNORECASE,
)

_USER_PROMPT_LINE_RE = re.compile(r"\bUser\s+Prompt\s*#\d+\b", re.IGNORECASE)
_STRUCTURAL_ID_RE = re.compile(
    r"^(?:\|\s*(?:\*\*|\[)?#(\d+)\b(?:\*\*|\])?\s*\|"
    r"|\s*(?:[-*•]|\d+\.)?\s*(?:\*\*|\[)?(?:Observation\s+)?#(\d+)\b(?:\*\*|\])?(?=\s|$|[:\-–—.,;)\]]))"
)
_EXPLICIT_OBS_ID_RE = re.compile(
    r"^\s*(?:[-*•]|\d+\.)?\s*(?:obs(?:ervation)?[_-]?id\s*[:=]\s*#?|Observation\s+#)(\d+)\b",
    re.IGNORECASE,
)


class ClaudeMemError(ToolError):
    """Fail-closed validation or configuration error for Claude-Mem integration."""


class _ScrubCapExceededError(ClaudeMemError):
    """Raised internally when redaction exceeds finite scan caps."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP 3xx redirects rather than following them."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


def _reject_control_chars(value: str, field_name: str) -> str:
    if _CONTROL_CHARS_RE.search(value):
        raise ClaudeMemError(
            f"{field_name} contains disallowed control characters (CR/LF/NUL).",
            hint=f"Remove newline or null bytes from {field_name}.",
        )
    return value


def validate_worker_url(
    worker_url: str,
    *,
    allow_remote: bool = False,
    has_credentials: bool = False,
) -> str:
    """Validate and normalize the Claude-Mem worker URL (loopback-only by default)."""
    if not isinstance(worker_url, str) or not worker_url.strip():
        raise ClaudeMemError(
            "worker_url must be a non-empty URL.",
            hint=f"Use {DEFAULT_WORKER_URL!r} for the local Claude-Mem worker.",
        )
    cleaned = _reject_control_chars(worker_url.strip(), "worker_url")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ClaudeMemError(
            f"Unsupported worker_url scheme {parsed.scheme!r}; only http and https are allowed.",
            hint=f"Use {DEFAULT_WORKER_URL!r}.",
        )
    if parsed.username is not None or parsed.password is not None:
        raise ClaudeMemError(
            "Embedded credentials in worker_url are not allowed.",
            hint="Pass authentication via token instead of URL userinfo.",
        )
    if parsed.query or parsed.fragment:
        raise ClaudeMemError(
            "worker_url must not include a query string or fragment.",
            hint=f"Use a base URL such as {DEFAULT_WORKER_URL!r}.",
        )
    if not parsed.netloc or any(ch.isspace() for ch in parsed.netloc) or "%" in parsed.netloc:
        raise ClaudeMemError(
            "worker_url authority is invalid or contains disallowed characters.",
            hint=f"Use a clean base URL such as {DEFAULT_WORKER_URL!r}.",
        )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ClaudeMemError(
            f"Invalid port in worker_url: {exc}",
            hint=f"Use a valid port or {DEFAULT_WORKER_URL!r}.",
        ) from exc
    if port is not None and not (1 <= port <= 65535):
        raise ClaudeMemError(
            f"Port {port} in worker_url is out of range (1..65535).",
            hint=f"Use a valid port or {DEFAULT_WORKER_URL!r}.",
        )
    hostname = parsed.hostname
    if not hostname:
        raise ClaudeMemError(
            "worker_url must include a valid host.",
            hint=f"Use {DEFAULT_WORKER_URL!r}.",
        )
    is_loopback = _is_loopback_host(hostname)
    if not allow_remote and not is_loopback:
        raise ClaudeMemError(
            f"Non-loopback worker_url host {hostname!r} is refused when allow_remote=False.",
            hint="Use 127.0.0.1, localhost, or ::1, or explicitly set allow_remote=True.",
        )
    if not is_loopback and scheme != "https":
        raise ClaudeMemError(
            f"Non-loopback worker_url host {hostname!r} requires https://.",
            hint="Use an https:// URL for remote workers, or use a loopback worker.",
        )
    if parsed.path not in ("", "/"):
        raise ClaudeMemError(
            f"worker_url must not include a non-empty path ({parsed.path!r}).",
            hint=f"Use a root worker URL such as {DEFAULT_WORKER_URL!r}.",
        )
    return f"{scheme}://{parsed.netloc}"


def _is_loopback_host(hostname: str) -> bool:
    if not hostname or "%" in hostname:
        return False
    lowered = hostname.lower()
    if lowered in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        addr = ipaddress.ip_address(lowered)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def resolve_project(
    project: str | None = None,
    *,
    project_dir: str | Path | None = None,
) -> str:
    """Resolve and validate a non-empty project identifier, or derive a path-hashed one."""
    if project is not None:
        _reject_control_chars(project, "project")
        stripped = project.strip()
        if not stripped:
            raise ClaudeMemError(
                "project must be non-empty and cannot be whitespace-only.",
                hint="Provide an explicit project name or pass project_dir.",
            )
        return stripped
    if project_dir is not None:
        resolved = str(Path(project_dir).resolve())
        _reject_control_chars(resolved, "project_dir")
        base = Path(resolved).name or "workspace"
        digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:8]
        return f"{base}-{digest}"
    raise ClaudeMemError(
        "project is required (fail-closed project isolation).",
        hint="Pass project='my-project' or project_dir=Path.cwd() before querying or saving.",
    )


def _pop_tail_back_to_lt(out: list[str]) -> str:
    """Pop up to ``_PRIVATE_BACKTRACK_WINDOW`` trailing chars back to the rightmost ``<``."""
    if not out:
        return ""
    pulled: list[str] = []
    total = 0
    while out and total < _PRIVATE_BACKTRACK_WINDOW:
        chunk = out.pop()
        pulled.append(chunk)
        total += len(chunk)
    tail = "".join(reversed(pulled))
    search_start = max(0, len(tail) - _PRIVATE_BACKTRACK_WINDOW)
    lt = tail.rfind("<", search_start)
    if lt == -1:
        out.append(tail)
        return ""
    if lt > 0:
        out.append(tail[:lt])
    return tail[lt:]


def _pop_frame_tail_back_to_lt(frame_tails: list[str]) -> str:
    tail = frame_tails[-1]
    lt = tail.rfind("<")
    if lt == -1:
        return ""
    frame_tails[-1] = tail[:lt]
    return tail[lt:]


def _append_frame_tail(frame_tails: list[str], chunk: str) -> None:
    if not chunk:
        return
    if len(chunk) >= _PRIVATE_BACKTRACK_WINDOW:
        frame_tails[-1] = chunk[-_PRIVATE_BACKTRACK_WINDOW:]
    else:
        combined = frame_tails[-1] + chunk
        frame_tails[-1] = combined[-_PRIVATE_BACKTRACK_WINDOW:]


def _scan_private_tag_end(
    pending: str,
    text: str,
    pos: int,
    start_offset: int,
    *,
    allow_quotes: bool,
) -> tuple[str, int, bool]:
    """Scan virtual stream ``pending + text[pos:]`` from ``start_offset`` for ``>``."""
    plen = len(pending)
    n = len(text)
    total_len = plen + (n - pos)
    j = start_offset
    quote: str | None = None
    prev_ch = ""
    while j < total_len:
        ch = pending[j] if j < plen else text[pos + (j - plen)]
        if quote is not None:
            if ch == quote:
                quote = None
        else:
            if ch == ">":
                return "closed", j + 1, (allow_quotes and prev_ch == "/")
            if ch == "<":
                return "lt", j, False
            if allow_quotes and ch in ('"', "'"):
                quote = ch
        prev_ch = ch
        j += 1
    return "eof", total_len, False


def _consume_virtual(pending: str, pos: int, count: int) -> tuple[str, int]:
    plen = len(pending)
    if count <= plen:
        return pending[count:], pos
    return "", pos + (count - plen)


def _slice_virtual(pending: str, text: str, pos: int, count: int) -> str:
    plen = len(pending)
    if count <= plen:
        return pending[:count]
    return pending + text[pos : pos + (count - plen)]


def redact_private_tags(
    text: str,
    *,
    max_scan_chars: int = DEFAULT_MAX_SCAN_CHARS,
    max_scan_ops: int = DEFAULT_MAX_SCAN_OPS,
) -> str:
    """Strip nested, reconstructed, stray-closing, and unclosed ``<private>`` tags in O(N) time."""
    n = len(text)
    if n > max_scan_chars:
        raise _ScrubCapExceededError(
            f"Input length {n} exceeds max_scan_chars={max_scan_chars}; failing closed."
        )
    out: list[str] = []
    frame_tails: list[str] = []
    frame_reconstructed: list[bool] = []
    pending = ""
    reconstructed_len = 0
    pos = 0
    ops = 0

    while pending or pos < n:
        ops += 1
        if ops > max_scan_ops:
            raise _ScrubCapExceededError(
                f"Private-tag scan exceeded max_scan_ops={max_scan_ops}; failing closed."
            )
        if not pending:
            idx = text.find("<", pos)
            if idx == -1:
                if not frame_tails and pos < n:
                    out.append(text[pos:])
                break
            if idx > pos:
                if not frame_tails:
                    out.append(text[pos:idx])
                else:
                    _append_frame_tail(
                        frame_tails, text[max(pos, idx - _PRIVATE_BACKTRACK_WINDOW) : idx]
                    )
                pos = idx
        elif pending[0] != "<":
            lt = pending.find("<")
            if lt == -1:
                if not frame_tails:
                    out.append(pending)
                else:
                    _append_frame_tail(frame_tails, pending)
                pending = ""
                reconstructed_len = 0
                continue
            if not frame_tails:
                out.append(pending[:lt])
            else:
                _append_frame_tail(frame_tails, pending[:lt])
            pending = pending[lt:]
            reconstructed_len = max(0, reconstructed_len - lt)

        head = _slice_virtual(pending, text, pos, 10)
        head_len = len(head)
        tag_is_reconstructed = reconstructed_len > 0

        if (
            head_len >= 8
            and head[:8].isascii()
            and head[:8].lower() == "<private"
            and (
                head_len == 8
                or head[8].isspace()
                or head[8] == ">"
                or (head[8] == "/" and head_len >= 10 and head[9] == ">")
            )
        ):
            if head_len == 8:
                break
            if head[8] == ">":
                status, consumed, self_closing = "closed", 9, False
            elif head[8] == "/":
                status, consumed, self_closing = "closed", 10, True
            else:
                status, consumed, self_closing = _scan_private_tag_end(
                    pending, text, pos, 9, allow_quotes=True
                )
            if status == "closed":
                old_plen = len(pending)
                pending, pos = _consume_virtual(pending, pos, consumed)
                reconstructed_len = max(0, reconstructed_len - min(old_plen, consumed))
                if self_closing:
                    back = (
                        _pop_frame_tail_back_to_lt(frame_tails)
                        if frame_tails
                        else _pop_tail_back_to_lt(out)
                    )
                    if back:
                        pending = back + pending
                        reconstructed_len += len(back)
                else:
                    frame_tails.append("")
                    frame_reconstructed.append(tag_is_reconstructed)
                continue
            if status == "eof":
                break
            chunk = _slice_virtual(pending, text, pos, consumed)
            if not frame_tails:
                out.append(chunk)
            else:
                _append_frame_tail(frame_tails, chunk)
            old_plen = len(pending)
            pending, pos = _consume_virtual(pending, pos, consumed)
            reconstructed_len = max(0, reconstructed_len - min(old_plen, consumed))
            continue

        if (
            head_len >= 9
            and head[:9].isascii()
            and head[:9].lower() == "</private"
            and head_len > 9
            and (head[9].isspace() or head[9] == ">")
        ):
            if head[9] == ">":
                status, consumed, _ = "closed", 10, False
            else:
                status, consumed, _ = _scan_private_tag_end(
                    pending, text, pos, 10, allow_quotes=False
                )
            if status == "closed":
                old_plen = len(pending)
                pending, pos = _consume_virtual(pending, pos, consumed)
                reconstructed_len = max(0, reconstructed_len - min(old_plen, consumed))
                if frame_tails:
                    if tag_is_reconstructed and not frame_reconstructed[-1]:
                        # Keep reconstructed closers from terminating an original private scope.
                        continue
                    frame_tails.pop()
                    frame_reconstructed.pop()
                back = (
                    _pop_frame_tail_back_to_lt(frame_tails)
                    if frame_tails
                    else _pop_tail_back_to_lt(out)
                )
                if back:
                    pending = back + pending
                    reconstructed_len += len(back)
                continue
            chunk = _slice_virtual(pending, text, pos, consumed)
            if not frame_tails:
                out.append(chunk)
            else:
                _append_frame_tail(frame_tails, chunk)
            old_plen = len(pending)
            pending, pos = _consume_virtual(pending, pos, consumed)
            reconstructed_len = max(0, reconstructed_len - min(old_plen, consumed))
            continue

        if not frame_tails:
            out.append("<")
        else:
            _append_frame_tail(frame_tails, "<")
        old_plen = len(pending)
        pending, pos = _consume_virtual(pending, pos, 1)
        reconstructed_len = max(0, reconstructed_len - min(old_plen, 1))

    result = "".join(out)
    unclosed = _UNCLOSED_PRIVATE_RE.search(result)
    if unclosed is not None:
        result = result[: unclosed.start()]
    return result


def _redact_pem_blocks(text: str) -> str:
    """Redact PEM private-key blocks (closed or unclosed) in O(N) time."""
    out: list[str] = []
    pos = 0
    while True:
        begin = _PEM_BEGIN_RE.search(text, pos)
        if begin is None:
            out.append(text[pos:])
            break
        out.append(text[pos : begin.start()])
        out.append(REDACTED_PRIVATE_KEY_MARKER)
        end = _PEM_END_RE.search(text, begin.end())
        if end is None:
            break
        pos = end.end()
    return "".join(out)


def redact_secrets(
    text: str,
    *,
    max_scan_chars: int = DEFAULT_MAX_SCAN_CHARS,
) -> str:
    """Scrub Bearer tokens, known API key prefixes, and PEM private keys."""
    if len(text) > max_scan_chars:
        raise _ScrubCapExceededError(
            f"Input length {len(text)} exceeds max_scan_chars={max_scan_chars}; failing closed."
        )
    current = _redact_pem_blocks(text)
    for pattern in _SECRET_PATTERNS:
        current = pattern.sub(REDACTED_MARKER, current)
    return current


def redact_text(
    text: str,
    *,
    max_scan_chars: int = DEFAULT_MAX_SCAN_CHARS,
    max_scan_ops: int = DEFAULT_MAX_SCAN_OPS,
    max_scrub_passes: int = DEFAULT_MAX_SCRUB_PASSES,
) -> str:
    """Strip <private> blocks and scrub secrets from text with finite scan caps."""
    if len(text) > max_scan_chars:
        raise _ScrubCapExceededError(
            f"Input length {len(text)} exceeds max_scan_chars={max_scan_chars}; failing closed."
        )
    current = text
    for _pass_idx in range(max_scrub_passes):
        nxt = redact_secrets(
            redact_private_tags(
                current,
                max_scan_chars=max_scan_chars,
                max_scan_ops=max_scan_ops,
            ),
            max_scan_chars=max_scan_chars,
        )
        if nxt == current or "<private" not in nxt.lower():
            return nxt
        current = nxt
    raise _ScrubCapExceededError(
        f"Redaction exceeded max_scrub_passes={max_scrub_passes}; failing closed."
    )


def redact_payload(
    value: Any,
    *,
    max_scan_chars: int = DEFAULT_MAX_SCAN_CHARS,
    max_total_chars: int = DEFAULT_MAX_METADATA_CHARS,
    max_scan_ops: int = DEFAULT_MAX_SCAN_OPS,
    max_scrub_passes: int = DEFAULT_MAX_SCRUB_PASSES,
    max_nodes: int = DEFAULT_MAX_PAYLOAD_NODES,
    max_depth: int = DEFAULT_MAX_PAYLOAD_DEPTH,
) -> Any:
    """Recursively redact strings, lists, tuples, and mapping keys/values with finite caps."""
    state = {"chars": 0, "nodes": 0}

    def _walk(item: Any, depth: int) -> Any:
        if depth > max_depth:
            raise _ScrubCapExceededError(
                f"Metadata nesting depth exceeds max_depth={max_depth}; failing closed."
            )
        state["nodes"] += 1
        if state["nodes"] > max_nodes:
            raise _ScrubCapExceededError(
                f"Metadata node count exceeds max_nodes={max_nodes}; failing closed."
            )
        if isinstance(item, str):
            state["chars"] += len(item)
            if state["chars"] > max_total_chars:
                raise _ScrubCapExceededError(
                    f"Metadata cumulative length exceeds {max_total_chars} chars; failing closed."
                )
            return redact_text(
                item,
                max_scan_chars=max_scan_chars,
                max_scan_ops=max_scan_ops,
                max_scrub_passes=max_scrub_passes,
            )
        if isinstance(item, Mapping):
            out_map: dict[Any, Any] = {}
            for k, v in item.items():
                red_k = _walk(k, depth + 1) if isinstance(k, str) else k
                out_map[red_k] = _walk(v, depth + 1)
            return out_map
        if isinstance(item, list):
            return [_walk(sub, depth + 1) for sub in item]
        if isinstance(item, tuple):
            return [_walk(sub, depth + 1) for sub in item]
        return item

    return _walk(value, 0)


def _item_matches_project(item: Any, project: str) -> bool:
    if not isinstance(item, Mapping):
        return False
    item_project = item.get("project")
    if not isinstance(item_project, str) or item_project.strip() != project:
        return False
    return True


def _extract_text_blocks(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, Mapping):
        content = payload.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif isinstance(block, str):
                    parts.append(block)
            return "\n".join(parts)
        if isinstance(payload.get("text"), str):
            return str(payload["text"])
    return ""


def _normalize_record_id(raw_id: Any, *, max_digits: int = MAX_ID_DIGITS) -> str | None:
    """Return a clean non-empty ID string for valid int/str record IDs, else None."""
    if raw_id is None or isinstance(raw_id, bool):
        return None
    if isinstance(raw_id, int):
        if raw_id <= 0:
            return None
        sid = str(raw_id)
        return sid if len(sid) <= max_digits else None
    if isinstance(raw_id, str):
        cleaned = raw_id.strip()
        if not cleaned or cleaned.startswith(("+", "-")):
            return None
        if cleaned.isascii() and cleaned.isdigit():
            norm = cleaned.lstrip("0") or "0"
            if norm == "0" or len(norm) > max_digits:
                return None
            return cleaned
        return cleaned
    return None


def _normalize_positive_numeric_id(raw_id: Any, *, max_digits: int = MAX_ID_DIGITS) -> str | None:
    """Normalize a strictly positive integer ID (int or ASCII digit string) within max_digits."""
    if raw_id is None or isinstance(raw_id, bool):
        return None
    if isinstance(raw_id, int):
        if raw_id <= 0:
            return None
        sid = str(raw_id)
        return sid if len(sid) <= max_digits else None
    if isinstance(raw_id, str):
        cleaned = raw_id.strip()
        if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
            return None
        norm = cleaned.lstrip("0") or "0"
        if norm == "0" or len(norm) > max_digits:
            return None
        return cleaned
    return None


def _payload_refusal_error(payload: Any, *, check_saved: bool = False) -> str | None:
    """Return an error string if a 2xx JSON payload indicates worker refusal."""
    if not isinstance(payload, Mapping):
        return None
    refused = (
        payload.get("isError") is True
        or payload.get("ok") is False
        or payload.get("success") is False
        or (check_saved and payload.get("saved") is False)
    )
    if not refused:
        return None
    text_err = _extract_text_blocks(payload)
    if text_err:
        return text_err
    for key in ("error", "message", "reason"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return "Worker returned an error payload"


def _quote_delta(line: str) -> int:
    count = 0
    escaped = False
    for ch in line:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            count += 1
    return count % 2


def _is_worker_timeline_table_header(stripped_line: str) -> int | None:
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    header_idx = next(
        (idx for idx, cell in enumerate(cells) if cell.lower() in {"id", "#"}),
        None,
    )
    if header_idx is not None and any(c.lower() in _WORKER_TABLE_META_COLS for c in cells):
        return header_idx
    return None


def _is_full_worker_obs_table_header(stripped_line: str) -> tuple[int, int] | None:
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip().lower() for c in stripped_line.strip("|").split("|")]
    if tuple(cells) in _WORKER_OBS_TABLE_HEADERS:
        return 0, len(cells)
    return None


def _is_matching_table_separator(stripped_line: str, expected_cols: int) -> bool:
    if not _TABLE_SEP_RE.match(stripped_line):
        return False
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    return len(cells) == expected_cols


def _is_prompt_section_break_heading(stripped: str) -> bool:
    return stripped.startswith("### ") or stripped.startswith("**🎯 #S")


def _is_worker_file_heading(stripped: str) -> bool:
    if not (stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4):
        return False
    if stripped.startswith("**Anchor:") or stripped.startswith("**Window:") or stripped.startswith("**🎯 #S"):
        return False
    return True


def _mask_timeline_query_echo(text: str, query: str | None) -> str:
    """Mask an exact echoed timeline query only in the response preamble."""
    if not text or not isinstance(query, str) or not query:
        return text
    stripped_lead = text.lstrip()
    lead_ws = text[: len(text) - len(stripped_lead)]
    notice = ""
    notice_match = _KEYWORD_FALLBACK_NOTICE_RE.match(stripped_lead)
    if notice_match is not None:
        notice = notice_match.group(0)
        stripped_lead = stripped_lead[len(notice) :]
    for heading_prefix in ("", "# ", "## ", "### "):
        for prefix in _QUERY_ECHO_PREFIXES:
            quoted = f'{heading_prefix}{prefix}"{query}"'
            if stripped_lead.startswith(quoted):
                return f'{lead_ws}{notice}{heading_prefix}{prefix}""{stripped_lead[len(quoted) :]}'
            plain = f"{heading_prefix}{prefix}{query}"
            if stripped_lead.startswith(plain):
                return f"{lead_ws}{notice}{heading_prefix}{prefix.rstrip()}{stripped_lead[len(plain) :]}"
    return text


def extract_timeline_ids(
    payload: Any,
    *,
    project: str | None = None,
    query: str | None = None,
) -> tuple[bool, list[str], str]:
    """Extract observation IDs from /api/timeline responses.

    Checks refusal flags first (never parsing IDs from error text), filters
    structured items by ``project``, and extracts structural observation IDs only
    (ignoring ``User Prompt #<n>`` headings, bold prompt headers, and inline prose ``#<n>``).
    """
    refusal = _payload_refusal_error(payload)
    if refusal is not None:
        return True, [], refusal

    seen: set[str] = set()
    ids: list[str] = []

    def add_id(raw_id: Any, *, numeric_only: bool = False) -> None:
        sid = (
            _normalize_positive_numeric_id(raw_id) if numeric_only else _normalize_record_id(raw_id)
        )
        if sid is not None and sid not in seen:
            seen.add(sid)
            ids.append(sid)

    if isinstance(payload, Mapping):
        for key in ("observations", "items", "results", "timeline"):
            entries = payload.get(key)
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, Mapping):
                        if project is not None and not _item_matches_project(entry, project):
                            continue
                        if str(entry.get("type", "")).lower() in {"prompt", "user_prompt"}:
                            continue
                        raw_entry_id = (
                            entry.get("id")
                            if entry.get("id") is not None
                            else entry.get("observation_id")
                        )
                        add_id(raw_entry_id)
                    elif project is None and isinstance(entry, int | str):
                        add_id(entry)
    elif isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, Mapping):
                if project is not None and not _item_matches_project(entry, project):
                    continue
                if str(entry.get("type", "")).lower() in {"prompt", "user_prompt"}:
                    continue
                raw_entry_id = (
                    entry.get("id") if entry.get("id") is not None else entry.get("observation_id")
                )
                add_id(raw_entry_id)
            elif project is None and isinstance(entry, int | str):
                add_id(entry)

    text_body = _mask_timeline_query_echo(_extract_text_blocks(payload), query)
    if text_body:
        in_fence = False
        in_preamble = True
        in_user_prompt = False
        saw_prompt_break = False
        saw_file_heading = False
        in_query_echo = False
        query_echo_quotes = 0
        pending_obs_header: tuple[int, int] | None = None
        table_id_col: int | None = None
        for line in text_body.splitlines():
            stripped_line = line.strip()
            if stripped_line.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if in_query_echo:
                if pending_obs_header is not None:
                    id_col, expected_cols = pending_obs_header
                    if _is_matching_table_separator(stripped_line, expected_cols):
                        in_query_echo = False
                        in_preamble = False
                        table_id_col = id_col
                        pending_obs_header = None
                        continue
                    pending_obs_header = None
                full_header = _is_full_worker_obs_table_header(stripped_line)
                if full_header is not None:
                    pending_obs_header = full_header
                    continue
                query_echo_quotes += stripped_line.count('"')
                if _QUERY_ECHO_NO_MATCH_END_RE.search(stripped_line) or _QUERY_ECHO_NO_CTX_END_RE.search(stripped_line):
                    in_query_echo = False
                    continue
                if stripped_line.endswith('"') and query_echo_quotes % 2 == 0:
                    in_query_echo = False
                    continue
                if stripped_line.startswith("**Anchor:** Observation #") or stripped_line.startswith("**Window:** "):
                    in_query_echo = False
                continue
            if _USER_PROMPT_HEADING_RE.match(line):
                in_preamble = False
                in_user_prompt = True
                saw_prompt_break = False
                saw_file_heading = False
                pending_obs_header = None
                table_id_col = None
                continue
            if in_user_prompt:
                if not stripped_line:
                    saw_prompt_break = True
                    saw_file_heading = False
                    pending_obs_header = None
                    continue
                if pending_obs_header is not None:
                    id_col, expected_cols = pending_obs_header
                    if _is_matching_table_separator(stripped_line, expected_cols):
                        in_user_prompt = False
                        saw_prompt_break = False
                        saw_file_heading = False
                        table_id_col = id_col
                        pending_obs_header = None
                        continue
                    pending_obs_header = None
                    saw_prompt_break = False
                    saw_file_heading = False
                    continue
                if saw_file_heading:
                    full_header = _is_full_worker_obs_table_header(stripped_line)
                    if full_header is not None:
                        pending_obs_header = full_header
                        continue
                    saw_file_heading = False
                    saw_prompt_break = False
                    continue
                if saw_prompt_break:
                    if _is_worker_file_heading(stripped_line):
                        saw_file_heading = True
                        continue
                    if _is_prompt_section_break_heading(stripped_line):
                        continue
                    saw_prompt_break = False
                continue
            if in_preamble:
                echo_match = _QUERY_ECHO_OPEN_RE.match(line)
                if echo_match is not None:
                    rest = echo_match.group(1)
                    rest_lstrip = rest.lstrip()
                    rest_rstrip = rest.rstrip()
                    if rest_lstrip.startswith('"'):
                        quote_count = rest_rstrip.count('"')
                        if (
                            _QUERY_ECHO_NO_MATCH_END_RE.search(rest_rstrip)
                            or _QUERY_ECHO_NO_CTX_END_RE.search(rest_rstrip)
                            or (rest_rstrip.endswith('"') and quote_count >= 2 and quote_count % 2 == 0)
                        ):
                            continue
                        in_query_echo = True
                        query_echo_quotes = quote_count
                        pending_obs_header = None
                        table_id_col = None
                        continue
                    continue
            if not stripped_line:
                table_id_col = None
                continue
            if stripped_line.startswith("|"):
                in_preamble = False
                if _TABLE_SEP_RE.match(stripped_line):
                    continue
                cells = [c.strip() for c in stripped_line.strip("|").split("|")]
                header_idx = _is_worker_timeline_table_header(stripped_line)
                if header_idx is not None:
                    table_id_col = header_idx
                    continue
                if table_id_col is not None and table_id_col < len(cells):
                    cell_match = _TABLE_CELL_ID_RE.match(cells[table_id_col])
                    if cell_match is not None:
                        add_id(cell_match.group(1), numeric_only=True)
                    continue
                for idx in range(min(2, len(cells))):
                    cell_match = _TABLE_CELL_ID_RE.match(cells[idx])
                    if cell_match is not None:
                        add_id(cell_match.group(1), numeric_only=True)
                        break
                continue
            table_id_col = None
            if _is_prompt_section_break_heading(stripped_line) or _is_worker_file_heading(stripped_line):
                in_preamble = False
                continue
            if stripped_line.startswith(">"):
                continue
            if _USER_PROMPT_LINE_RE.search(line):
                continue
            match = _STRUCTURAL_ID_RE.match(line)
            if match:
                in_preamble = False
                candidate = match.group(1) or match.group(2)
                if candidate:
                    add_id(candidate, numeric_only=True)
                continue
            exp = _EXPLICIT_OBS_ID_RE.match(line)
            if exp:
                in_preamble = False
                add_id(exp.group(1), numeric_only=True)

    return False, ids, ""


class ClaudeMemConfig(BaseModel):
    """Configuration for the opt-in Claude-Mem worker client."""

    model_config = ConfigDict(extra="forbid")

    worker_url: str = Field(default=DEFAULT_WORKER_URL)
    project: str | None = Field(default=None)
    project_dir: str | Path | None = Field(default=None)
    token: str | None = Field(default=None, repr=False)
    allow_remote: bool = Field(default=False)
    allow_save: bool = Field(default=False)
    timeout_seconds: float = Field(default=DEFAULT_TIMEOUT_SECONDS, gt=0.0, le=60.0)
    max_response_bytes: int = Field(
        default=DEFAULT_MAX_RESPONSE_BYTES,
        ge=1024,
        le=MAX_ALLOWED_RESPONSE_BYTES,
    )

    @model_validator(mode="after")
    def _validate_fields(self) -> ClaudeMemConfig:
        if self.token is not None:
            _reject_control_chars(self.token, "token")
            self.token = self.token.strip() or None
        self.worker_url = validate_worker_url(
            self.worker_url,
            allow_remote=self.allow_remote,
            has_credentials=self.token is not None,
        )
        if self.project is not None or self.project_dir is not None:
            self.project = resolve_project(self.project, project_dir=self.project_dir)
        return self


class ClaudeMemObservation(BaseModel):
    """Normalized Claude-Mem observation, session, or prompt item."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str = ""
    text: str = ""
    obs_type: str = ""
    record_kind: str = "observation"
    project: str | None = None
    created_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClaudeMemHealth(ToolResult):
    """Result of ``GET /api/health``."""

    ok: bool
    status: str
    offline: bool = False
    error: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    def _preamble(self) -> list[str]:
        state = "offline" if self.offline else self.status
        line = f"Claude-Mem health: {state} (ok={self.ok})"
        if self.error:
            line += f" — {self.error}"
        return [line]


def _bounded_semantic_sections(
    preamble: list[str],
    sections: list[tuple[str, list[str]]],
    *,
    max_chars: int,
    weights: dict[str, int] | None = None,
) -> list[tuple[str, list[str]]]:
    """Truncate a large Semantic Context item to fit its ``_render`` section budget."""
    if max_chars < 1:
        return sections
    semantic_idx = next(
        (i for i, (header, items) in enumerate(sections) if header == "Semantic Context" and items),
        None,
    )
    if semantic_idx is None:
        return sections
    ctx_items = sections[semantic_idx][1]
    if len(ctx_items) != 1:
        return sections

    # Mirror _render()'s preamble and fair-share loop up to Semantic Context so
    # an earlier large section (e.g. Memories) leaves the exact mixed-section budget.
    used = 0
    has_lines = False
    for line in preamble:
        cost = len(line) + (1 if has_lines else 0)
        if used + cost > max_chars:
            return sections
        used += cost
        has_lines = True

    non_empty = [(i, h, items) for i, (h, items) in enumerate(sections) if items]
    sizes = [len(h) + 8 + sum(len(item) + 1 for item in items) for _, h, items in non_empty]
    shares = [(weights or {}).get(h, 1) for _, h, _ in non_empty]
    cut = False
    for pos, (orig_idx, header, items) in enumerate(non_empty):
        header_line = f"{header} ({len(items)}):"
        full_marker = _omitted(len(items))
        minimum = len(header_line) + 1 + len(full_marker) + 1
        limit = used + max(_fair_share(sizes[pos:], max_chars - used, shares[pos:]), minimum)
        limit = min(limit, max_chars)
        if orig_idx == semantic_idx:
            if used + minimum > limit:
                return sections
            cost_header = len(header_line) + (1 if has_lines else 0)
            available = limit - (used + cost_header) - 1
            if available < 16 or len(ctx_items[0]) <= available:
                return sections
            excerpt = _snippet(ctx_items[0], available)
            updated = list(sections)
            updated[semantic_idx] = ("Semantic Context", [excerpt])
            return updated

        if used + minimum > limit:
            summary = f"{header}: {_ELLIPSIS}({len(items)} omitted)"
            summary_cost = len(summary) + (1 if has_lines else 0)
            if used + summary_cost <= limit:
                used += summary_cost
                has_lines = True
                cut = True
            elif not cut:
                ell_cost = len(_ELLIPSIS) + (1 if has_lines else 0)
                if used + ell_cost <= limit:
                    used += ell_cost
                    has_lines = True
                    cut = True
            continue

        used += len(header_line) + (1 if has_lines else 0)
        has_lines = True
        fits = used + sum(len(item) + 1 for item in items) <= limit
        for idx, item in enumerate(items):
            marker = _omitted(len(items) - idx)
            reserve = (len(marker) + 1) if idx < len(items) - 1 and not fits else 0
            if used + len(item) + 1 + reserve <= limit:
                used += len(item) + (1 if has_lines else 0)
                has_lines = True
            else:
                marker_cost = len(marker) + (1 if has_lines else 0)
                if used + marker_cost <= limit:
                    used += marker_cost
                    has_lines = True
                    cut = True
                break
    return sections


class ClaudeMemSearchResult(ToolResult):
    """Result of ``GET /api/search?format=json`` or ``POST /api/context/semantic``."""

    ok: bool
    offline: bool = False
    project: str
    query: str = ""
    items: list[ClaudeMemObservation] = Field(default_factory=list)
    context: str = ""
    observation_ids: list[str] = Field(default_factory=list)
    used_semantic: bool = False
    error: str | None = None

    def _preamble(self) -> list[str]:
        if self.offline:
            return [f"Claude-Mem offline ({self.project}): {self.error or 'unreachable'}"]
        if not self.ok:
            return [f"Claude-Mem search error ({self.project}): {self.error or 'failed'}"]
        mode = "semantic" if self.used_semantic else "search"
        if not self.items and self.context:
            return [
                f"Claude-Mem {mode} for {self.project!r}: "
                f"{len(self.observation_ids)} id(s) in semantic context"
            ]
        return [f"Claude-Mem {mode} for {self.project!r}: {len(self.items)} item(s)"]

    def _sections(self) -> list[tuple[str, list[str]]]:
        rows = [
            f"- [{obs.id}] {obs.title or obs.obs_type or 'note'}: {_snippet(obs.text, 180)}"
            for obs in self.items
        ]
        if rows:
            return [("Observations", rows)]
        if self.context.strip():
            return [("Semantic Context", [self.context.strip()])]
        return []

    def to_llm_text(self, *, max_chars: int = 8000) -> str:
        preamble = self._preamble()
        weights = self._weights()
        sections = _bounded_semantic_sections(
            preamble, self._sections(), max_chars=max_chars, weights=weights
        )
        return _render(preamble, sections, max_chars=max_chars, weights=weights)


class ClaudeMemTimelineResult(ToolResult):
    """Result of ``GET /api/timeline``."""

    ok: bool
    offline: bool = False
    project: str
    observation_ids: list[str] = Field(default_factory=list)
    items: list[dict[str, Any]] = Field(default_factory=list)
    raw_text: str = ""
    error: str | None = None

    def _preamble(self) -> list[str]:
        if self.offline:
            return [f"Claude-Mem offline ({self.project}): {self.error or 'unreachable'}"]
        if not self.ok:
            return [f"Claude-Mem timeline error ({self.project}): {self.error or 'failed'}"]
        return [f"Claude-Mem timeline ({self.project}): {len(self.observation_ids)} id(s)"]

    def _sections(self) -> list[tuple[str, list[str]]]:
        if not self.observation_ids:
            return []
        return [("Observation IDs", [f"- #{oid}" for oid in self.observation_ids])]


class ClaudeMemSaveResult(ToolResult):
    """Result of ``POST /api/memory/save``."""

    ok: bool
    saved: bool = False
    skipped: bool = False
    offline: bool = False
    project: str = ""
    id: str | None = None
    reason: str | None = None
    error: str | None = None

    def _preamble(self) -> list[str]:
        if self.saved:
            return [f"Claude-Mem saved memory in {self.project!r} (id={self.id or 'unknown'})."]
        if self.skipped:
            return [f"Claude-Mem save skipped: {self.reason or 'skipped'}."]
        if self.offline:
            return [f"Claude-Mem offline: {self.error or 'unreachable'}."]
        return [f"Claude-Mem save failed: {self.error or self.reason or 'refused'}."]


class ClaudeMemRecallResult(ToolResult):
    """Combined 3-step progressive-disclosure recall result."""

    ok: bool
    offline: bool = False
    degraded: bool = False
    project: str
    query: str
    observations: list[ClaudeMemObservation] = Field(default_factory=list)
    timeline_ids: list[str] = Field(default_factory=list)
    semantic_context: str = ""
    used_semantic: bool = False
    error: str | None = None

    def _preamble(self) -> list[str]:
        if self.degraded and (self.observations or self.semantic_context):
            return [
                f"Claude-Mem recall ({self.project}) for {_snippet(self.query, 80)!r}: "
                f"{len(self.observations)} observation(s) "
                f"(degraded: {self.error or 'partial failure'})"
            ]
        if self.offline:
            return [f"Claude-Mem offline ({self.project}): {self.error or 'unreachable'}"]
        if not self.ok:
            return [f"Claude-Mem recall error ({self.project}): {self.error or 'failed'}"]
        if not self.observations and self.semantic_context:
            return [
                f"Claude-Mem recall ({self.project}) for {_snippet(self.query, 80)!r}: "
                "semantic context returned"
            ]
        return [
            f"Claude-Mem recall ({self.project}) for {_snippet(self.query, 80)!r}: "
            f"{len(self.observations)} observation(s)"
        ]

    def _sections(self) -> list[tuple[str, list[str]]]:
        rows: list[str] = []
        for obs in self.observations:
            label = f"[{obs.obs_type}] " if obs.obs_type else ""
            head = obs.title or f"Observation #{obs.id}"
            body = _snippet(obs.text, 240) if obs.text else ""
            rows.append(
                f"- #{obs.id} {label}{head}: {body}" if body else f"- #{obs.id} {label}{head}"
            )
        sections: list[tuple[str, list[str]]] = []
        if rows:
            sections.append(("Memories", rows))
        if self.semantic_context.strip():
            sections.append(("Semantic Context", [self.semantic_context.strip()]))
        return sections

    def to_llm_text(self, *, max_chars: int = 8000) -> str:
        preamble = self._preamble()
        weights = self._weights()
        sections = _bounded_semantic_sections(
            preamble, self._sections(), max_chars=max_chars, weights=weights
        )
        return _render(preamble, sections, max_chars=max_chars, weights=weights)


def _normalize_record_kind(item: Mapping[str, Any], default_kind: str) -> str:
    raw_kind = item.get("record_kind") or item.get("kind")
    if isinstance(raw_kind, str):
        lowered = raw_kind.strip().lower()
        if lowered in {"observation", "observations"}:
            return "observation"
        if lowered in {"session", "sessions"}:
            return "session"
        if lowered in {"prompt", "prompts", "user_prompt"}:
            return "prompt"
    if default_kind == "observation":
        raw_type = str(item.get("type") or "").strip().lower()
        if raw_type in {"session", "sessions"}:
            return "session"
        if raw_type in {"prompt", "prompts", "user_prompt"}:
            return "prompt"
    return default_kind


def _coerce_observation(
    item: Mapping[str, Any],
    *,
    default_kind: str = "observation",
) -> ClaudeMemObservation:
    raw_id = item.get("id") if item.get("id") is not None else item.get("observation_id")
    norm_id = _normalize_record_id(raw_id) or ""
    title = str(item.get("title") or item.get("subtitle") or "")
    text = str(
        item.get("text")
        or item.get("narrative")
        or item.get("content")
        or item.get("facts")
        or item.get("summary")
        or ""
    )
    obs_type = str(item.get("obs_type") or item.get("type") or "")
    record_kind = _normalize_record_kind(item, default_kind)
    project_val = item.get("project")
    project_str = str(project_val) if project_val not in (None, "") else None
    created = item.get("created_at") or item.get("createdAt")
    created_str = str(created) if created not in (None, "") else None
    known_keys = {
        "id",
        "observation_id",
        "title",
        "subtitle",
        "text",
        "narrative",
        "content",
        "facts",
        "summary",
        "obs_type",
        "type",
        "record_kind",
        "kind",
        "project",
        "created_at",
        "createdAt",
    }
    metadata = {str(k): v for k, v in item.items() if k not in known_keys}
    return ClaudeMemObservation(
        id=norm_id,
        title=title,
        text=text,
        obs_type=obs_type,
        record_kind=record_kind,
        project=project_str,
        created_at=created_str,
        metadata=metadata,
    )


def _extract_observations(payload: Any, *, project: str) -> list[ClaudeMemObservation]:
    raw_items: list[tuple[Mapping[str, Any], str]] = []
    if isinstance(payload, list):
        raw_items.extend((x, "observation") for x in payload if isinstance(x, Mapping))
    elif isinstance(payload, Mapping):
        bucket_kinds = (
            ("observations", "observation"),
            ("results", "observation"),
            ("items", "observation"),
            ("sessions", "session"),
            ("prompts", "prompt"),
        )
        for key, kind in bucket_kinds:
            bucket = payload.get(key)
            if isinstance(bucket, list):
                raw_items.extend((x, kind) for x in bucket if isinstance(x, Mapping))
    return [
        _coerce_observation(item, default_kind=kind)
        for item, kind in raw_items
        if _item_matches_project(item, project)
        and _normalize_record_id(
            item.get("id") if item.get("id") is not None else item.get("observation_id")
        )
        is not None
    ]


def _normalize_filter(value: str | Sequence[str] | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    parts = [str(v).strip() for v in value if str(v).strip()]
    return ",".join(parts) if parts else None


def _parse_content_length_headers(headers: Any) -> tuple[int | None, str | None]:
    """Validate Content-Length headers, rejecting signs, duplicates, and >20-digit values."""
    if not headers:
        return None, None
    if hasattr(headers, "get_all"):
        raw_values = list(headers.get_all("Content-Length") or [])
    else:
        single = headers.get("Content-Length")
        raw_values = [single] if single is not None else []
    if not raw_values:
        return None, None
    if len(raw_values) > 1:
        return None, "Duplicate or conflicting Content-Length headers"
    raw_cl = raw_values[0]
    if not isinstance(raw_cl, str):
        return None, "Invalid Content-Length header"
    stripped = raw_cl.strip()
    if not stripped or not stripped.isascii() or not stripped.isdigit():
        return None, f"Invalid Content-Length: {raw_cl!r}"
    norm = stripped.lstrip("0") or "0"
    if len(norm) > MAX_ID_DIGITS:
        return None, f"Invalid Content-Length: {raw_cl!r}"
    return int(norm), None


def _bounded_parse_int(raw: str) -> int:
    digits = raw[1:] if raw.startswith("-") else raw
    norm = digits.lstrip("0") or "0"
    if len(digits) > MAX_JSON_INT_DIGITS or len(norm) > MAX_JSON_INT_DIGITS:
        raise ValueError(
            f"JSON integer exceeds {MAX_JSON_INT_DIGITS}-digit limit ({len(digits)} digits)"
        )
    return int(raw)


def _check_json_depth(text: str, max_depth: int = MAX_JSON_DEPTH) -> None:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds {max_depth} limit")
        elif ch in "}]" and depth > 0:
            depth -= 1


def _validate_timeline_anchor(anchor: Any) -> str | int:
    if isinstance(anchor, bool):
        raise ClaudeMemError(
            "anchor cannot be a boolean.",
            hint="Provide a positive integer observation ID or use query instead.",
        )
    if isinstance(anchor, int):
        if anchor <= 0 or len(str(anchor)) > MAX_ID_DIGITS:
            raise ClaudeMemError(
                "anchor must be a positive integer observation ID.",
                hint="Provide a positive integer observation ID or use query instead.",
            )
        return anchor
    if not isinstance(anchor, str):
        raise ClaudeMemError(
            "anchor must be a positive integer ID string or int.",
            hint="Provide a positive integer observation ID or use query instead.",
        )
    _reject_control_chars(anchor, "anchor")
    cleaned = anchor.strip()
    if not cleaned:
        raise ClaudeMemError(
            "anchor cannot be empty or whitespace-only.",
            hint="Provide a non-empty anchor ID or use query instead.",
        )
    norm_id = _normalize_positive_numeric_id(cleaned)
    if norm_id is None:
        raise ClaudeMemError(
            f"Invalid timeline anchor {anchor!r}; expected a positive integer ID.",
            hint="Provide a positive integer observation ID or use query instead.",
        )
    return norm_id


class ClaudeMemClient:
    """Opt-in client for the local Claude-Mem ``:37777`` worker API.

    All public operations are async-first (non-blocking via ``asyncio.to_thread``),
    with matching ``*_sync`` helpers for synchronous callers.
    """

    def __init__(self, config: ClaudeMemConfig | None = None, **kwargs: Any) -> None:
        if config is not None and kwargs:
            raise ClaudeMemError(
                "Pass either config or keyword arguments to ClaudeMemClient, not both."
            )
        self.config = config if config is not None else ClaudeMemConfig(**kwargs)
        self._opener = urllib.request.build_opener(
            _NoRedirectHandler(),
            urllib.request.ProxyHandler({}),
        )

    def _require_project(self, project: str | None) -> str:
        if project is not None:
            return resolve_project(project)
        if self.config.project is not None:
            return resolve_project(self.config.project)
        if self.config.project_dir is not None:
            return resolve_project(project_dir=self.config.project_dir)
        raise ClaudeMemError(
            "project is required before calling Claude-Mem routes.",
            hint="Set project on ClaudeMemConfig/ClaudeMemClient or pass project=... per call.",
        )

    def _build_headers(
        self,
        *,
        include_auth: bool,
        has_body: bool,
        token: Any = _UNSET,
    ) -> dict[str, str]:
        headers: dict[str, str] = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }
        if has_body:
            headers["Content-Type"] = "application/json; charset=utf-8"
        effective_token = self.config.token if token is _UNSET else token
        if include_auth and effective_token:
            clean_token = _reject_control_chars(str(effective_token), "token")
            headers["X-Claude-Mem-Token"] = clean_token
            headers["Authorization"] = f"Bearer {clean_token}"
        return headers

    def _request_json_sync(
        self,
        method: str,
        path: str,
        *,
        query_params: Mapping[str, str | int] | None = None,
        json_body: Mapping[str, Any] | None = None,
        include_auth: bool = True,
    ) -> tuple[bool, bool, int | None, Any, str | None]:
        """Execute a bounded, no-redirect, no-proxy JSON HTTP request.

        Returns ``(ok, offline, status_code, parsed_json, error_message)``.
        """
        needs_auth = include_auth and path != "/api/health"
        live_token: str | None = None
        if self.config.token is not None:
            _reject_control_chars(self.config.token, "token")
            live_token = self.config.token.strip() or None
        live_url = validate_worker_url(
            self.config.worker_url,
            allow_remote=self.config.allow_remote,
            has_credentials=needs_auth and live_token is not None,
        )
        url = f"{live_url}{path}"
        if query_params:
            encoded = urllib.parse.urlencode(
                [(k, str(v)) for k, v in query_params.items() if v is not None]
            )
            if encoded:
                url = f"{url}?{encoded}"

        body_bytes = (
            json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            if json_body is not None
            else None
        )
        headers = self._build_headers(
            include_auth=needs_auth,
            has_body=body_bytes is not None,
            token=live_token,
        )
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method=method)

        try:
            with self._opener.open(req, timeout=self.config.timeout_seconds) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                max_bytes = self.config.max_response_bytes
                expected_length, cl_err = _parse_content_length_headers(resp.headers)
                if cl_err is not None:
                    return False, False, status, None, cl_err
                if expected_length is not None and expected_length > max_bytes:
                    return (
                        False,
                        False,
                        status,
                        None,
                        f"Response exceeded {max_bytes} byte limit",
                    )

                raw_enc = (resp.headers.get("Content-Encoding") or "").strip().lower()
                if raw_enc in {"", "identity"}:
                    encoding = None
                elif raw_enc in {"gzip", "x-gzip"}:
                    encoding = "gzip"
                elif raw_enc == "deflate":
                    encoding = "deflate"
                else:
                    return False, False, status, None, f"Unsupported Content-Encoding: {raw_enc}"

                wire_total = 0
                decoded = bytearray()
                decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
                deflate_eof = False
                gzip_eof = False
                deflate_buffered = bytearray()

                while True:
                    chunk = resp.read(min(65536, max_bytes + 1 - wire_total))
                    if not chunk:
                        break
                    wire_total += len(chunk)
                    if wire_total > max_bytes:
                        return False, False, status, None, f"Response exceeded {max_bytes} byte limit"
                    if encoding is None:
                        decoded.extend(chunk)
                        if len(decoded) > max_bytes:
                            return False, False, status, None, f"Response exceeded {max_bytes} byte limit"
                    elif encoding == "deflate":
                        if deflate_eof:
                            return False, False, status, None, "Trailing data after deflate stream"
                        if decompressor is None:
                            deflate_buffered.extend(chunk)
                            if len(deflate_buffered) < 2:
                                continue
                            pending = bytes(deflate_buffered)
                            deflate_buffered.clear()
                            try:
                                decompressor = zlib.decompressobj(zlib.MAX_WBITS)
                                out = decompressor.decompress(pending, max_bytes - len(decoded) + 1)
                            except zlib.error:
                                decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                                out = decompressor.decompress(pending, max_bytes - len(decoded) + 1)
                        else:
                            out = decompressor.decompress(chunk, max_bytes - len(decoded) + 1)
                        decoded.extend(out)
                        if len(decoded) > max_bytes or decompressor.unconsumed_tail:
                            return False, False, status, None, f"Response exceeded {max_bytes} byte limit"
                        if decompressor.eof:
                            decoded.extend(decompressor.flush(max_bytes - len(decoded) + 1))
                            if len(decoded) > max_bytes:
                                return False, False, status, None, f"Response exceeded {max_bytes} byte limit"
                            if decompressor.unused_data:
                                return False, False, status, None, "Trailing data after deflate stream"
                            deflate_eof = True
                    else:
                        pending = chunk
                        while pending:
                            if decompressor is None:
                                decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                                gzip_eof = False
                            out = decompressor.decompress(pending, max_bytes - len(decoded) + 1)
                            decoded.extend(out)
                            if len(decoded) > max_bytes or decompressor.unconsumed_tail:
                                return False, False, status, None, f"Response exceeded {max_bytes} byte limit"
                            if decompressor.eof:
                                decoded.extend(decompressor.flush(max_bytes - len(decoded) + 1))
                                if len(decoded) > max_bytes:
                                    return False, False, status, None, f"Response exceeded {max_bytes} byte limit"
                                gzip_eof = True
                                pending = decompressor.unused_data
                                decompressor = None
                            else:
                                gzip_eof = False
                                pending = b""

                if expected_length is not None and wire_total != expected_length:
                    return False, True, status, None, "Incomplete response from Claude-Mem worker"
                if encoding == "deflate":
                    if deflate_buffered:
                        pending = bytes(deflate_buffered)
                        try:
                            decompressor = zlib.decompressobj(zlib.MAX_WBITS)
                            out = decompressor.decompress(pending, max_bytes - len(decoded) + 1)
                        except zlib.error:
                            decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                            out = decompressor.decompress(pending, max_bytes - len(decoded) + 1)
                        decoded.extend(out)
                        if len(decoded) > max_bytes or decompressor.unconsumed_tail:
                            return False, False, status, None, f"Response exceeded {max_bytes} byte limit"
                        if decompressor.eof:
                            deflate_eof = True
                            if decompressor.unused_data:
                                return False, False, status, None, "Trailing data after deflate stream"
                    if decompressor is None or not deflate_eof:
                        return False, False, status, None, "Truncated deflate stream"
                elif encoding == "gzip":
                    if decompressor is not None and not gzip_eof:
                        return False, False, status, None, "Truncated gzip stream"
                raw = bytes(decoded)
        except urllib.error.HTTPError as exc:
            status = exc.code
            if 300 <= status < 400:
                return False, False, status, None, f"Redirect refused (HTTP {status})"
            return False, False, status, None, f"HTTP {status}: {exc.reason}"
        except http.client.IncompleteRead:
            return False, True, None, None, "Incomplete response from Claude-Mem worker"
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            return False, True, None, None, f"Claude-Mem worker unreachable: {exc}"
        except zlib.error as exc:
            return False, False, status, None, f"Invalid compressed response: {exc}"

        if status < 200 or status >= 300:
            return False, False, status, None, f"Unexpected HTTP status {status}"
        if not raw.strip():
            return True, False, status, {}, None
        try:
            text = raw.decode("utf-8")
            _check_json_depth(text)
            def _reject_non_finite(val: str) -> Any:
                raise ValueError(f"Non-finite JSON constant not permitted: {val}")
            parsed = json.loads(
                text,
                parse_int=_bounded_parse_int,
                parse_constant=_reject_non_finite,
            )
        except (UnicodeDecodeError, ValueError, RecursionError) as exc:
            return False, False, status, None, f"Invalid JSON response: {exc}"
        return True, False, status, parsed, None

    # ── Sync API ─────────────────────────────────────────────────

    def health_sync(self) -> ClaudeMemHealth:
        """Check ``GET /api/health`` without sending auth headers."""
        ok, offline, _status, payload, err = self._request_json_sync(
            "GET",
            "/api/health",
            include_auth=False,
        )
        if not ok:
            return ClaudeMemHealth(
                ok=False,
                status="offline" if offline else "error",
                offline=offline,
                error=err,
            )
        if not isinstance(payload, Mapping):
            return ClaudeMemHealth(
                ok=False,
                status="error",
                offline=False,
                error="malformed_response: expected JSON object from /api/health",
            )
        details = dict(payload)
        raw_status = details.get("status")
        status_str = str(raw_status) if isinstance(raw_status, str) and raw_status.strip() else ""
        refusal_err = _payload_refusal_error(payload)
        positive = (
            details.get("ok") is True
            or details.get("healthy") is True
            or status_str.strip().lower() in _POSITIVE_HEALTH_STATUSES
        )
        if refusal_err is not None or details.get("healthy") is False or not positive:
            return ClaudeMemHealth(
                ok=False,
                status=status_str or "error",
                offline=False,
                error=refusal_err or "Worker /api/health did not confirm healthy status",
                details=details,
            )
        return ClaudeMemHealth(
            ok=True,
            status=status_str or "ok",
            offline=False,
            details=details,
        )

    def search_sync(
        self,
        query: str = "",
        *,
        project: str | None = None,
        obs_type: str | Sequence[str] | None = None,
        result_type: str | None = None,
        limit: int = 10,
    ) -> ClaudeMemSearchResult:
        """Query ``GET /api/search?format=json`` with project isolation."""
        resolved_project = self._require_project(project)
        params: dict[str, str | int] = {
            "format": "json",
            "project": resolved_project,
        }
        if query:
            params["query"] = query
        if limit > 0:
            params["limit"] = limit
        norm_obs = _normalize_filter(obs_type)
        if norm_obs is not None:
            params["obs_type"] = norm_obs
        norm_type = _normalize_filter(result_type)
        if norm_type is not None:
            params["type"] = norm_type

        ok, offline, _status, payload, err = self._request_json_sync(
            "GET",
            "/api/search",
            query_params=params,
        )
        if not ok:
            return ClaudeMemSearchResult(
                ok=False,
                offline=offline,
                project=resolved_project,
                query=query,
                error=err,
            )
        refusal_err = _payload_refusal_error(payload)
        if refusal_err is not None:
            return ClaudeMemSearchResult(
                ok=False,
                offline=False,
                project=resolved_project,
                query=query,
                error=refusal_err,
            )
        if not isinstance(payload, list | Mapping) or (
            isinstance(payload, Mapping)
            and not any(
                isinstance(payload.get(k), list)
                for k in ("observations", "results", "items", "sessions", "prompts")
            )
        ):
            return ClaudeMemSearchResult(
                ok=False,
                offline=False,
                project=resolved_project,
                query=query,
                error=(
                    "malformed_response: expected JSON array or observations "
                    "object from /api/search"
                ),
            )
        items = _extract_observations(payload, project=resolved_project)
        return ClaudeMemSearchResult(
            ok=True,
            offline=False,
            project=resolved_project,
            query=query,
            items=items,
        )

    def semantic_context_sync(
        self,
        query: str,
        *,
        project: str | None = None,
        obs_type: str | Sequence[str] | None = None,
        limit: int = 10,
        fallback_to_search: bool = True,
    ) -> ClaudeMemSearchResult:
        """Query ``POST /api/context/semantic`` when ``len(query.strip()) >= 20``.

        Queries with 1–19 characters after stripping leading and trailing whitespace
        never call ``/api/context/semantic``; when ``fallback_to_search`` is ``True``
        they fall back to ``GET /api/search?format=json``, and when
        ``fallback_to_search`` is ``False`` (or the query is blank) this returns an
        empty success result without making an HTTP request.

        Note: On ``claude-mem v17.18.1``, ``POST /api/context/semantic`` does not
        filter by request-level ``obs_type`` (the worker reads only
        ``CLAUDE_MEM_SEMANTIC_INJECT_OBSERVATION_TYPES``). When ``obs_type`` is
        provided, ``recall_sync()`` and ``recall()`` bypass this route and use
        lexical ``GET /api/search?format=json`` instead.
        """
        resolved_project = self._require_project(project)
        stripped = query.strip()
        if len(stripped) < 20:
            if fallback_to_search and stripped:
                return self.search_sync(
                    stripped,
                    project=resolved_project,
                    obs_type=obs_type,
                    limit=limit,
                )
            return ClaudeMemSearchResult(
                ok=True,
                offline=False,
                project=resolved_project,
                query=query,
                items=[],
                used_semantic=False,
            )

        body: dict[str, Any] = {
            "q": stripped,
            "project": resolved_project,
            "limit": limit,
        }
        norm_obs = _normalize_filter(obs_type)
        if norm_obs is not None:
            body["obs_type"] = norm_obs

        ok, offline, _status, payload, err = self._request_json_sync(
            "POST",
            "/api/context/semantic",
            json_body=body,
        )
        if not ok:
            return ClaudeMemSearchResult(
                ok=False,
                offline=offline,
                project=resolved_project,
                query=query,
                used_semantic=True,
                error=err,
            )
        refusal_err = _payload_refusal_error(payload)
        if refusal_err is not None:
            return ClaudeMemSearchResult(
                ok=False,
                offline=False,
                project=resolved_project,
                query=query,
                used_semantic=True,
                error=refusal_err,
            )
        if not isinstance(payload, list | Mapping) or (
            isinstance(payload, Mapping)
            and not any(
                isinstance(payload.get(k), list)
                for k in ("observations", "results", "items", "sessions", "prompts")
            )
            and not isinstance(payload.get("context"), str)
        ):
            return ClaudeMemSearchResult(
                ok=False,
                offline=False,
                project=resolved_project,
                query=query,
                used_semantic=True,
                error=(
                    "malformed_response: expected JSON object or array from /api/context/semantic"
                ),
            )
        items = _extract_observations(payload, project=resolved_project)
        context_text = ""
        obs_ids: list[str] = []
        if isinstance(payload, Mapping):
            raw_ctx = payload.get("context")
            if isinstance(raw_ctx, str):
                context_text = raw_ctx
                if context_text.strip():
                    _, obs_ids, _ = extract_timeline_ids(
                        {"content": context_text}, project=resolved_project, query=stripped
                    )
        return ClaudeMemSearchResult(
            ok=True,
            offline=False,
            project=resolved_project,
            query=query,
            items=items,
            context=context_text,
            observation_ids=obs_ids,
            used_semantic=True,
        )

    def timeline_sync(
        self,
        *,
        anchor: str | int | None = None,
        query: str | None = None,
        project: str | None = None,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> ClaudeMemTimelineResult:
        """Query ``GET /api/timeline`` enforcing ``anchor`` XOR ``query``."""
        resolved_project = self._require_project(project)
        if (anchor is not None) == (query is not None):
            raise ClaudeMemError(
                "timeline requires exactly one of 'anchor' or 'query' (mutually exclusive).",
                hint="Pass either anchor=... or query=..., never both or neither.",
            )
        validated_anchor: str | int | None = None
        if anchor is not None:
            validated_anchor = _validate_timeline_anchor(anchor)
        if query is not None:
            if not isinstance(query, str):
                raise ClaudeMemError("query must be a non-empty string.")
            _reject_control_chars(query, "query")
            if not query.strip():
                raise ClaudeMemError(
                    "query cannot be empty or whitespace-only.",
                    hint="Provide a non-empty query or use anchor instead.",
                )

        params: dict[str, str | int] = {
            "project": resolved_project,
            "depth_before": depth_before,
            "depth_after": depth_after,
        }
        if validated_anchor is not None:
            params["anchor"] = validated_anchor
        else:
            assert query is not None
            params["query"] = query

        ok, offline, _status, payload, err = self._request_json_sync(
            "GET",
            "/api/timeline",
            query_params=params,
        )
        if not ok:
            return ClaudeMemTimelineResult(
                ok=False,
                offline=offline,
                project=resolved_project,
                error=err,
            )

        if not isinstance(payload, list | Mapping) or (
            isinstance(payload, Mapping)
            and _payload_refusal_error(payload) is None
            and not any(
                isinstance(payload.get(k), list)
                for k in ("observations", "items", "results", "timeline")
            )
            and not isinstance(payload.get("content"), str | list)
            and not isinstance(payload.get("text"), str)
        ):
            return ClaudeMemTimelineResult(
                ok=False,
                offline=False,
                project=resolved_project,
                observation_ids=[],
                items=[],
                raw_text="",
                error="malformed_response: expected timeline payload",
            )

        is_error, ids, err_msg = extract_timeline_ids(payload, project=resolved_project, query=query)
        if is_error:
            return ClaudeMemTimelineResult(
                ok=False,
                offline=False,
                project=resolved_project,
                observation_ids=[],
                items=[],
                raw_text="",
                error=err_msg,
            )

        items: list[dict[str, Any]] = []
        if isinstance(payload, Mapping):
            for key in ("observations", "items", "results"):
                bucket = payload.get(key)
                if isinstance(bucket, list):
                    for entry in bucket:
                        if isinstance(entry, Mapping) and _item_matches_project(
                            entry, resolved_project
                        ):
                            items.append(dict(entry))
        return ClaudeMemTimelineResult(
            ok=True,
            offline=False,
            project=resolved_project,
            observation_ids=ids,
            items=items,
            raw_text=_extract_text_blocks(payload),
        )

    def _get_observations_batch_result_sync(
        self,
        ids: Sequence[str | int],
        *,
        project: str,
    ) -> tuple[bool, bool, list[ClaudeMemObservation], str | None]:
        clean_ids = [item for item in ids if item is not None and str(item).strip()]
        if not clean_ids:
            return True, False, [], None

        ok, offline, _status, payload, err = self._request_json_sync(
            "POST",
            "/api/observations/batch",
            json_body={
                "ids": clean_ids,
                "countAccess": False,
                "project": project,
            },
        )
        if not ok:
            return False, offline, [], err
        refusal_err = _payload_refusal_error(payload)
        if refusal_err is not None:
            return False, False, [], refusal_err
        if not isinstance(payload, list | Mapping) or (
            isinstance(payload, Mapping)
            and not any(
                isinstance(payload.get(k), list) for k in ("observations", "results", "items")
            )
        ):
            return (
                False,
                False,
                [],
                "malformed_response: expected JSON array or observations object",
            )
        return True, False, _extract_observations(payload, project=project), None

    def get_observations_batch_sync(
        self,
        ids: Sequence[str | int],
        *,
        project: str | None = None,
    ) -> list[ClaudeMemObservation]:
        """Fetch full observations via ``POST /api/observations/batch`` with ``countAccess: false``.

        Supports both raw JSON array ``[...]`` and ``{"observations": [...]}`` shapes and
        defensively filters items by ``project``.
        """
        resolved_project = self._require_project(project)
        ok, _offline, observations, _err = self._get_observations_batch_result_sync(
            ids, project=resolved_project
        )
        return observations if ok else []

    def recall_sync(
        self,
        query: str,
        *,
        project: str | None = None,
        obs_type: str | Sequence[str] | None = None,
        result_type: str | None = None,
        limit: int = 8,
        use_semantic: bool = False,
        include_timeline: bool = True,
        depth_before: int = 2,
        depth_after: int = 2,
    ) -> ClaudeMemRecallResult:
        """Execute 3-step progressive disclosure: search -> timeline -> batch observations.

        Note: ``POST /api/context/semantic`` in ``claude-mem v17.18.1`` does not
        filter by ``obs_type``. When ``obs_type`` is provided, ``recall_sync()``
        bypasses the semantic route and uses lexical ``GET /api/search?format=json``
        even when ``use_semantic=True`` so excluded observation types cannot leak
        into ``semantic_context`` or ``to_llm_text()``.
        """
        resolved_project = self._require_project(project)
        norm_obs_type = _normalize_filter(obs_type)
        allowed_obs_types: set[str] | None = (
            {t.strip().lower() for t in norm_obs_type.split(",") if t.strip()}
            if norm_obs_type
            else None
        )
        if use_semantic and allowed_obs_types is None and len(query.strip()) >= 20:
            search_res = self.semantic_context_sync(
                query,
                project=resolved_project,
                obs_type=obs_type,
                limit=limit,
            )
        else:
            search_res = self.search_sync(
                query,
                project=resolved_project,
                obs_type=obs_type,
                result_type=result_type,
                limit=limit,
            )

        if not search_res.ok:
            return ClaudeMemRecallResult(
                ok=False,
                offline=search_res.offline,
                project=resolved_project,
                query=query,
                used_semantic=search_res.used_semantic,
                error=search_res.error,
            )

        obs_search_items = [item for item in search_res.items if item.record_kind == "observation"]
        if allowed_obs_types is not None:
            obs_search_items = [
                item
                for item in obs_search_items
                if item.obs_type.strip().lower() in allowed_obs_types
            ]
        non_obs_search_items = [
            item for item in search_res.items if item.record_kind != "observation"
        ]
        candidate_ids: list[str] = []
        candidate_seen: set[str] = set()
        for item in obs_search_items:
            if item.id and item.id not in candidate_seen:
                candidate_seen.add(item.id)
                candidate_ids.append(item.id)
        for sem_id in search_res.observation_ids:
            if sem_id and sem_id not in candidate_seen:
                candidate_seen.add(sem_id)
                candidate_ids.append(sem_id)

        errors: list[str] = []
        any_offline = False
        timeline_ids: list[str] = []
        norm_result_type = _normalize_filter(result_type)
        if include_timeline and norm_result_type not in {"sessions", "prompts"}:
            valid_anchor_id = next(
                (cid for cid in candidate_ids if _normalize_positive_numeric_id(cid) is not None),
                None,
            )
            if valid_anchor_id is not None:
                tl = self.timeline_sync(
                    anchor=valid_anchor_id,
                    project=resolved_project,
                    depth_before=depth_before,
                    depth_after=depth_after,
                )
            elif query.strip() and allowed_obs_types is None:
                tl = self.timeline_sync(
                    query=query.strip(),
                    project=resolved_project,
                    depth_before=depth_before,
                    depth_after=depth_after,
                )
            else:
                tl = ClaudeMemTimelineResult(ok=True, project=resolved_project)
            if tl.ok:
                timeline_ids = tl.observation_ids
            else:
                any_offline = any_offline or tl.offline
                errors.append(f"timeline: {tl.error or 'failed'}")

        merged_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in [*candidate_ids, *timeline_ids]:
            if raw_id and raw_id not in seen:
                seen.add(raw_id)
                merged_ids.append(raw_id)

        max_items = max(limit, 1)
        bounded_ids = merged_ids[:max_items]
        observations: list[ClaudeMemObservation] = []
        if bounded_ids:
            batch_ok, batch_offline, batch_obs, batch_err = (
                self._get_observations_batch_result_sync(bounded_ids, project=resolved_project)
            )
            if batch_ok:
                if allowed_obs_types is not None:
                    observations = [
                        obs
                        for obs in batch_obs
                        if obs.obs_type.strip().lower() in allowed_obs_types
                    ]
                else:
                    observations = batch_obs
            else:
                any_offline = any_offline or batch_offline
                errors.append(f"batch: {batch_err or 'failed'}")

        if not observations and obs_search_items:
            observations = obs_search_items[:max_items]

        if non_obs_search_items and allowed_obs_types is None and len(observations) < max_items:
            remaining = max_items - len(observations)
            observations = [*observations, *non_obs_search_items[:remaining]]

        degraded = bool(errors)
        return ClaudeMemRecallResult(
            ok=not degraded,
            offline=any_offline,
            degraded=degraded,
            project=resolved_project,
            query=query,
            observations=observations,
            timeline_ids=timeline_ids,
            semantic_context=search_res.context,
            used_semantic=search_res.used_semantic,
            error="; ".join(errors) if errors else None,
        )

    def save_memory_sync(
        self,
        text: str,
        *,
        title: str = "",
        project: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaudeMemSaveResult:
        """Save an observation via ``POST /api/memory/save`` (opt-in only, redacted).

        Note: On ``claude-mem@17.18.1``, ``POST /api/memory/save`` accepts only
        ``text``, ``title``, ``project``, ``metadata``, and ``cwd``, and always
        stores saved memories with ``type='discovery'``. Pass custom tags via
        ``metadata``.
        """
        if not self.config.allow_save:
            raw_proj = project if project is not None else (self.config.project or "")
            return ClaudeMemSaveResult(
                ok=False,
                saved=False,
                skipped=True,
                project=raw_proj.strip() if isinstance(raw_proj, str) else "",
                reason="Saving is disabled by default (set allow_save=True to opt in).",
            )
        resolved_project = self._require_project(project)

        try:
            redacted_text = redact_text(text)
        except _ScrubCapExceededError as exc:
            return ClaudeMemSaveResult(
                ok=False,
                saved=False,
                skipped=True,
                project=resolved_project,
                reason=str(exc),
                error=str(exc),
            )
        if not redacted_text.strip():
            return ClaudeMemSaveResult(
                ok=True,
                saved=False,
                skipped=True,
                project=resolved_project,
                reason="Skipped save because redacted text is empty.",
            )

        try:
            meta_budget = DEFAULT_MAX_METADATA_CHARS
            redacted_title = ""
            if title:
                if len(title) > meta_budget:
                    raise _ScrubCapExceededError(
                        f"Title length {len(title)} exceeds metadata scan cap {meta_budget}."
                    )
                meta_budget -= len(title)
                redacted_title = redact_text(title)
            redacted_meta = (
                redact_payload(dict(metadata), max_total_chars=meta_budget)
                if metadata is not None
                else {}
            )
        except _ScrubCapExceededError as exc:
            return ClaudeMemSaveResult(
                ok=False,
                saved=False,
                skipped=True,
                project=resolved_project,
                reason=str(exc),
                error=str(exc),
            )

        body: dict[str, Any] = {
            "text": redacted_text,
            "project": resolved_project,
        }
        if redacted_title:
            body["title"] = redacted_title
        if redacted_meta:
            body["metadata"] = redacted_meta

        ok, offline, _status, payload, err = self._request_json_sync(
            "POST",
            "/api/memory/save",
            json_body=body,
        )
        if not ok:
            return ClaudeMemSaveResult(
                ok=False,
                saved=False,
                offline=offline,
                project=resolved_project,
                error=err,
            )

        if isinstance(payload, Mapping):
            refusal_err = _payload_refusal_error(payload, check_saved=True)
            if refusal_err is not None:
                return ClaudeMemSaveResult(
                    ok=False,
                    saved=False,
                    offline=False,
                    project=resolved_project,
                    error=refusal_err,
                    reason=refusal_err,
                )
            saved_id = payload.get("id") or payload.get("observation_id")
            return ClaudeMemSaveResult(
                ok=True,
                saved=True,
                offline=False,
                project=resolved_project,
                id=str(saved_id) if saved_id is not None else None,
            )

        return ClaudeMemSaveResult(
            ok=True,
            saved=True,
            offline=False,
            project=resolved_project,
        )

    # ── Async-first API ──────────────────────────────────────────

    async def health(self) -> ClaudeMemHealth:
        """Async ``GET /api/health`` (never sends auth headers)."""
        return await asyncio.to_thread(self.health_sync)

    async def search(
        self,
        query: str = "",
        *,
        project: str | None = None,
        obs_type: str | Sequence[str] | None = None,
        result_type: str | None = None,
        limit: int = 10,
    ) -> ClaudeMemSearchResult:
        """Async ``GET /api/search?format=json`` with project isolation."""
        return await asyncio.to_thread(
            self.search_sync,
            query,
            project=project,
            obs_type=obs_type,
            result_type=result_type,
            limit=limit,
        )

    async def semantic_context(
        self,
        query: str,
        *,
        project: str | None = None,
        obs_type: str | Sequence[str] | None = None,
        limit: int = 10,
        fallback_to_search: bool = True,
    ) -> ClaudeMemSearchResult:
        """Async ``POST /api/context/semantic`` when ``len(query.strip()) >= 20``.

        Queries with 1–19 characters after stripping leading and trailing whitespace
        fall back to ``GET /api/search?format=json`` when ``fallback_to_search=True``,
        or return an empty success result with zero HTTP requests when
        ``fallback_to_search=False`` (or blank).

        Note: ``POST /api/context/semantic`` in ``claude-mem v17.18.1`` does not
        filter by request-level ``obs_type``; ``recall()`` uses lexical
        ``GET /api/search?format=json`` whenever ``obs_type`` is provided.
        """
        return await asyncio.to_thread(
            self.semantic_context_sync,
            query,
            project=project,
            obs_type=obs_type,
            limit=limit,
            fallback_to_search=fallback_to_search,
        )

    async def timeline(
        self,
        *,
        anchor: str | int | None = None,
        query: str | None = None,
        project: str | None = None,
        depth_before: int = 3,
        depth_after: int = 3,
    ) -> ClaudeMemTimelineResult:
        """Async ``GET /api/timeline`` enforcing ``anchor`` XOR ``query``."""
        return await asyncio.to_thread(
            self.timeline_sync,
            anchor=anchor,
            query=query,
            project=project,
            depth_before=depth_before,
            depth_after=depth_after,
        )

    async def get_observations_batch(
        self,
        ids: Sequence[str | int],
        *,
        project: str | None = None,
    ) -> list[ClaudeMemObservation]:
        """Async ``POST /api/observations/batch`` with ``countAccess: false``."""
        return await asyncio.to_thread(
            self.get_observations_batch_sync,
            ids,
            project=project,
        )

    async def recall(
        self,
        query: str,
        *,
        project: str | None = None,
        obs_type: str | Sequence[str] | None = None,
        result_type: str | None = None,
        limit: int = 8,
        use_semantic: bool = False,
        include_timeline: bool = True,
        depth_before: int = 2,
        depth_after: int = 2,
    ) -> ClaudeMemRecallResult:
        """Async 3-step progressive disclosure: search -> timeline -> batch.

        Because ``POST /api/context/semantic`` in ``claude-mem v17.18.1`` does not
        filter by ``obs_type``, providing ``obs_type`` routes directly through
        lexical ``GET /api/search?format=json`` even when ``use_semantic=True``.
        """
        return await asyncio.to_thread(
            self.recall_sync,
            query,
            project=project,
            obs_type=obs_type,
            result_type=result_type,
            limit=limit,
            use_semantic=use_semantic,
            include_timeline=include_timeline,
            depth_before=depth_before,
            depth_after=depth_after,
        )

    async def save_memory(
        self,
        text: str,
        *,
        title: str = "",
        project: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaudeMemSaveResult:
        """Async ``POST /api/memory/save`` (opt-in only, redacted).

        Saved memories are indexed as ``type='discovery'`` on ``claude-mem@17.18.1``;
        pass custom tags via ``metadata``.
        """
        return await asyncio.to_thread(
            self.save_memory_sync,
            text,
            title=title,
            project=project,
            metadata=metadata,
        )


class ClaudeMemMemory:
    """High-level opt-in session memory helper for GraphRAG agents and workflows."""

    def __init__(self, client: ClaudeMemClient | None = None, **kwargs: Any) -> None:
        if client is not None and kwargs:
            raise ClaudeMemError(
                "Pass either client or ClaudeMemConfig keyword arguments, not both."
            )
        self.client = client if client is not None else ClaudeMemClient(**kwargs)

    def recall_context_sync(
        self,
        query: str,
        *,
        project: str | None = None,
        limit: int = 6,
        max_chars: int = 4000,
        use_semantic: bool = False,
    ) -> str:
        """Recall compact bounded context for GraphRAG prompts, or ``""`` if offline/empty."""
        res = self.client.recall_sync(
            query,
            project=project,
            limit=limit,
            use_semantic=use_semantic,
        )
        if (not res.ok and not res.degraded) or (
            not res.observations and not res.semantic_context.strip()
        ):
            return ""
        return res.to_llm_text(max_chars=max_chars)

    async def recall_context(
        self,
        query: str,
        *,
        project: str | None = None,
        limit: int = 6,
        max_chars: int = 4000,
        use_semantic: bool = False,
    ) -> str:
        """Async recall of compact bounded context for GraphRAG prompts."""
        return await asyncio.to_thread(
            self.recall_context_sync,
            query,
            project=project,
            limit=limit,
            max_chars=max_chars,
            use_semantic=use_semantic,
        )

    def remember_sync(
        self,
        text: str,
        *,
        title: str = "",
        project: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaudeMemSaveResult:
        """Persist a redacted observation when ``allow_save=True``.

        On ``claude-mem@17.18.1``, ``POST /api/memory/save`` stores all saved
        memories with ``type='discovery'``; pass custom tags via ``metadata``.
        """
        return self.client.save_memory_sync(
            text,
            title=title,
            project=project,
            metadata=metadata,
        )

    async def remember(
        self,
        text: str,
        *,
        title: str = "",
        project: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ClaudeMemSaveResult:
        """Async persist of a redacted observation when ``allow_save=True``.

        On ``claude-mem@17.18.1``, ``POST /api/memory/save`` stores all saved
        memories with ``type='discovery'``; pass custom tags via ``metadata``.
        """
        return await asyncio.to_thread(
            self.remember_sync,
            text,
            title=title,
            project=project,
            metadata=metadata,
        )


__all__ = [
    "CLAUDE_MEM_HOSTED_HTTP_MCP",
    "CLAUDE_MEM_LOCAL_STDIO_MCP",
    "CLAUDE_MEM_MCP_PRESETS",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_TIMEOUT_SECONDS",
    "DEFAULT_WORKER_URL",
    "MAX_ALLOWED_RESPONSE_BYTES",
    "REDACTED_MARKER",
    "REDACTED_PRIVATE_KEY_MARKER",
    "USER_AGENT",
    "ClaudeMemClient",
    "ClaudeMemConfig",
    "ClaudeMemError",
    "ClaudeMemHealth",
    "ClaudeMemMemory",
    "ClaudeMemObservation",
    "ClaudeMemRecallResult",
    "ClaudeMemSaveResult",
    "ClaudeMemSearchResult",
    "ClaudeMemTimelineResult",
    "extract_timeline_ids",
    "redact_payload",
    "redact_private_tags",
    "redact_secrets",
    "redact_text",
    "resolve_project",
    "validate_worker_url",
]
