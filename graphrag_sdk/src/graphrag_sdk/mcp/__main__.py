# GraphRAG SDK — MCP server CLI
# Usage:
#   python -m graphrag_sdk.mcp --transport stdio --files-root ./docs
#   GRAPHRAG_MCP_TOKEN=... python -m graphrag_sdk.mcp --transport sse --host 0.0.0.0 \
#       --ssl-certfile cert.pem --ssl-keyfile key.pem
#
# Connection and model are read from environment variables / CLI flags so
# the server can be launched by an MCP client without code:
#   FALKOR_HOST / FALKOR_PORT / FALKOR_USERNAME / FALKOR_PASSWORD, GRAPHRAG_GRAPH,
#   GRAPHRAG_MODEL, GRAPHRAG_EMBED_MODEL, GRAPHRAG_EMBED_DIM,
#   GRAPHRAG_EMBED_SEND_DIMENSIONS, GRAPHRAG_MCP_TOKEN, GRAPHRAG_MCP_READ_ONLY,
#   GRAPHRAG_MCP_FILES_ROOT, GRAPHRAG_MCP_SSL_CERTFILE, GRAPHRAG_MCP_SSL_KEYFILE,
#   GRAPHRAG_MCP_MAX_CONNECTIONS, GRAPHRAG_MCP_MAX_CONCURRENT_CALLS.

from __future__ import annotations

import argparse
import asyncio
import logging
import os

_TRUE_VALUES = {"1", "true", "t", "yes", "y", "on"}


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in _TRUE_VALUES


def _limit(text: str) -> int:
    """A limit from the command line or the environment: a whole number, 0 for none."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is negative; 0 sets no limit")
    return value


def _quiet_litellm() -> None:
    """Stop litellm printing help banners to stdout, the stdio transport's channel."""
    try:
        import litellm
    except ImportError:  # pragma: no cover - litellm comes with the extra
        return
    litellm.suppress_debug_info = True


def _build_rag() -> object:
    from graphrag_sdk.api.main import GraphRAG
    from graphrag_sdk.core.connection import ConnectionConfig
    from graphrag_sdk.core.providers import LiteLLM, LiteLLMEmbedder

    config = ConnectionConfig(
        host=os.getenv("FALKOR_HOST", "localhost"),
        port=int(os.getenv("FALKOR_PORT", "6379")),
        username=os.getenv("FALKOR_USERNAME") or None,
        password=os.getenv("FALKOR_PASSWORD") or None,
        graph_name=os.getenv("GRAPHRAG_GRAPH", "graphrag"),
    )
    model = os.getenv("GRAPHRAG_MODEL")
    if model is None:
        llm = LiteLLM(
            model="openai/gpt-6-luna",
            reasoning_effort="none",
            # Older supported LiteLLM versions do not list this option for Luna.
            allowed_openai_params=["reasoning_effort"],
        )
    else:
        llm = LiteLLM(model=model)
    # The dimension must match the embedding model (1536 for
    # text-embedding-3-small, 3072 for -large); the facade's default (256)
    # would not. A set GRAPHRAG_EMBED_DIM is also asked of text-embedding-3
    # models, so the vectors fit it; older models reject a "dimensions"
    # argument. GRAPHRAG_EMBED_SEND_DIMENSIONS sends it to any model (an
    # Azure deployment name or other alias of a text-embedding-3 model).
    dim_env = os.getenv("GRAPHRAG_EMBED_DIM", "").strip()
    embed_model = os.getenv("GRAPHRAG_EMBED_MODEL", "text-embedding-3-small")
    native = 3072 if "text-embedding-3-large" in embed_model else 1536
    dimension = int(dim_env) if dim_env else native
    send_dimensions = (dim_env and "text-embedding-3" in embed_model) or _env_flag(
        "GRAPHRAG_EMBED_SEND_DIMENSIONS"
    )
    embed_kwargs = {"dimensions": dimension} if send_dimensions else {}
    embedder = LiteLLMEmbedder(model=embed_model, **embed_kwargs)
    return GraphRAG(connection=config, llm=llm, embedder=embedder, embedding_dimension=dimension)


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphRAG SDK MCP server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse"],
        default="stdio",
        help="Transport to serve over (default: stdio).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="SSE bind host.")
    parser.add_argument("--port", type=int, default=8080, help="SSE bind port.")
    parser.add_argument(
        "--token",
        default=os.getenv("GRAPHRAG_MCP_TOKEN") or None,
        help="SSE bearer token (default: $GRAPHRAG_MCP_TOKEN). Required off localhost.",
    )
    parser.add_argument(
        "--ssl-certfile",
        default=os.getenv("GRAPHRAG_MCP_SSL_CERTFILE") or None,
        help=(
            "SSE: serve HTTPS with this PEM certificate (default: "
            "$GRAPHRAG_MCP_SSL_CERTFILE). Off localhost, plain HTTP sends the "
            "bearer token unencrypted."
        ),
    )
    parser.add_argument(
        "--ssl-keyfile",
        default=os.getenv("GRAPHRAG_MCP_SSL_KEYFILE") or None,
        help=(
            "SSE: the certificate's PEM private key (default: "
            "$GRAPHRAG_MCP_SSL_KEYFILE); not needed when the certificate file holds it."
        ),
    )
    parser.add_argument(
        "--read-only",
        action=argparse.BooleanOptionalAction,
        default=_env_flag("GRAPHRAG_MCP_READ_ONLY"),
        help=(
            "Serve only the read tools (no ingestion tools). Default: "
            "$GRAPHRAG_MCP_READ_ONLY; --no-read-only overrides it."
        ),
    )
    parser.add_argument(
        "--files-root",
        default=os.getenv("GRAPHRAG_MCP_FILES_ROOT") or None,
        help=(
            "Folder the agent may read and ingest files from (preview_files, "
            "ingest(files=...)); nothing outside it is read. Default: "
            "$GRAPHRAG_MCP_FILES_ROOT, else none (text ingestion only). The "
            "filesystem root and the home folder are refused."
        ),
    )
    parser.add_argument(
        "--max-connections",
        type=_limit,
        default=os.getenv("GRAPHRAG_MCP_MAX_CONNECTIONS") or None,
        help=(
            "SSE: most connections served at once; one more is answered 503. "
            "Default: $GRAPHRAG_MCP_MAX_CONNECTIONS, else 32; 0 sets no limit."
        ),
    )
    parser.add_argument(
        "--max-concurrent-calls",
        type=_limit,
        default=os.getenv("GRAPHRAG_MCP_MAX_CONCURRENT_CALLS") or None,
        help=(
            "Most tool calls run at once across all clients; one more gets a "
            "'busy' error to retry. Default: $GRAPHRAG_MCP_MAX_CONCURRENT_CALLS, "
            "else 16; 0 sets no limit."
        ),
    )
    parser.add_argument(
        "--max-message-bytes",
        type=_limit,
        default=os.getenv("GRAPHRAG_MCP_MAX_MESSAGE_BYTES") or None,
        help=(
            "SSE: most bytes of one message POST; a larger one is answered 413. "
            "Default: $GRAPHRAG_MCP_MAX_MESSAGE_BYTES, else 4 MiB; 0 sets no limit."
        ),
    )
    parser.add_argument(
        "--max-pending-messages",
        type=_limit,
        default=os.getenv("GRAPHRAG_MCP_MAX_PENDING_MESSAGES") or None,
        help=(
            "SSE: most message POSTs read at once; one more is answered 503. "
            "Default: $GRAPHRAG_MCP_MAX_PENDING_MESSAGES, else 64; 0 sets no limit."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ...).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    try:
        from graphrag_sdk.mcp.server import GraphRAGMCPServer
    except ImportError as exc:
        raise SystemExit(
            "The MCP server requires extra dependencies. "
            "Install them with: pip install 'graphrag-sdk[mcp]'"
        ) from exc

    if args.transport == "sse":
        from graphrag_sdk.mcp.server import check_sse_binding, check_sse_tls

        try:
            check_sse_binding(args.host, args.token)
            check_sse_tls(args.ssl_certfile, args.ssl_keyfile)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    _quiet_litellm()

    files_root = args.files_root
    if files_root is not None:
        from graphrag_sdk.tools.files import resolve_root

        try:
            resolve_root(files_root)
        except ValueError as exc:
            raise SystemExit(f"--files-root: {exc}.") from exc

    # A limit left unset keeps the server's default; 0 lifts it.
    limits = {
        name: value or None
        for name, value in (
            ("max_connections", args.max_connections),
            ("max_concurrent_calls", args.max_concurrent_calls),
            ("max_message_bytes", args.max_message_bytes),
            ("max_pending_messages", args.max_pending_messages),
        )
        if value is not None
    }
    rag = _build_rag()
    server = GraphRAGMCPServer(
        rag, auth_token=args.token, read_only=args.read_only, files_root=files_root, **limits
    )

    async def _serve() -> None:
        async with rag:  # type: ignore[attr-defined]
            if args.transport == "sse":
                await server.run(
                    "sse",
                    host=args.host,
                    port=args.port,
                    ssl_certfile=args.ssl_certfile,
                    ssl_keyfile=args.ssl_keyfile,
                )
            else:
                await server.run("stdio")

    try:
        asyncio.run(_serve())
    except ImportError as exc:
        raise SystemExit(
            "The MCP server requires extra dependencies. "
            "Install them with: pip install 'graphrag-sdk[mcp]'"
        ) from exc


if __name__ == "__main__":
    main()
