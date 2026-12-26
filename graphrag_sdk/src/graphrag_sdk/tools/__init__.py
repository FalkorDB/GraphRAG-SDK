"""Graph tools for an outside agent (MCP clients, agent frameworks).

The agent plans and answers; the toolkit runs each tool call bounded and
read-only, numbers the evidence it returns, and checks the agent's [n]
citations against it.

Canonical import: ``from graphrag_sdk.tools import GraphRAGToolkit``.
"""

from __future__ import annotations

from graphrag_sdk.core.exceptions import ReadOnlyViolation
from graphrag_sdk.tools.claude_mem import (
    CLAUDE_MEM_MCP_PRESETS,
    ClaudeMemClient,
    ClaudeMemConfig,
    ClaudeMemError,
    ClaudeMemHealth,
    ClaudeMemMemory,
    ClaudeMemObservation,
    ClaudeMemRecallResult,
    ClaudeMemSaveResult,
    ClaudeMemSearchResult,
    ClaudeMemTimelineResult,
)
from graphrag_sdk.tools.errors import ToolError
from graphrag_sdk.tools.evidence import (
    Evidence,
    EvidenceLedger,
    GroundedAnswer,
    UnsupportedClaim,
    ground_answer,
)
from graphrag_sdk.tools.models import (
    ChunkRef,
    CitationCheckResult,
    ClaimCheck,
    DocSample,
    DocumentRef,
    EntityCard,
    EntityTypeInfo,
    EvidenceRef,
    Fact,
    FinalizeReport,
    IncompleteWrites,
    IngestedDocument,
    IngestResult,
    OntologyResult,
    PreviewFilesResult,
    PrunedTypes,
    RelationTriple,
    RelationTypeInfo,
    RetrieveResult,
    StatusResult,
    ToolResult,
)
from graphrag_sdk.tools.specs import TOOL_NAMES, ToolSpec
from graphrag_sdk.tools.toolkit import FinalizePolicy, GraphRAGToolkit

__all__ = [
    "CLAUDE_MEM_MCP_PRESETS",
    "TOOL_NAMES",
    "ChunkRef",
    "CitationCheckResult",
    "ClaimCheck",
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
    "DocSample",
    "DocumentRef",
    "EntityCard",
    "EntityTypeInfo",
    "Evidence",
    "EvidenceLedger",
    "EvidenceRef",
    "Fact",
    "FinalizePolicy",
    "FinalizeReport",
    "GraphRAGToolkit",
    "GroundedAnswer",
    "IncompleteWrites",
    "IngestResult",
    "IngestedDocument",
    "OntologyResult",
    "PrunedTypes",
    "ReadOnlyViolation",
    "RelationTriple",
    "RelationTypeInfo",
    "RetrieveResult",
    "PreviewFilesResult",
    "StatusResult",
    "ToolError",
    "ToolResult",
    "ToolSpec",
    "UnsupportedClaim",
    "ground_answer",
]
