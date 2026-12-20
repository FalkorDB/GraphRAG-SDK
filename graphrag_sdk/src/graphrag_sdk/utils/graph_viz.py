# GraphRAG SDK — Utils: Graph Visualization
# Debugging and visualization utilities for the knowledge graph.

from __future__ import annotations

import logging
from typing import Any

from graphrag_sdk.utils.cypher import sanitize_cypher_label

logger = logging.getLogger(__name__)


class GraphVisualizer:
    """Graph visualization and debugging utility.

    Generates human-readable representations of the knowledge graph
    for debugging and development purposes.

    Args:
        connection: FalkorDB connection instance.
    """

    def __init__(self, connection: Any) -> None:
        self._conn = connection

    async def get_stats(self) -> dict[str, Any]:
        """Get basic graph statistics.

        Returns:
            Dict with node_count, relationship_count, labels, and relationship_types.
        """
        stats: dict[str, Any] = {}

        try:
            # Node count
            result = await self._conn.query("MATCH (n) RETURN count(n)")
            stats["node_count"] = result.result_set[0][0] if result.result_set else 0

            # Relationship count
            result = await self._conn.query("MATCH ()-[r]->() RETURN count(r)")
            stats["relationship_count"] = result.result_set[0][0] if result.result_set else 0

            # Labels: one row per label, so a node that carries two labels counts
            # in both. Grouping by labels(n) instead put such a node in a bucket of
            # its own and undercounted each label it carries.
            result = await self._conn.query(
                "MATCH (n) UNWIND labels(n) AS lbl RETURN lbl, count(*) AS cnt"
            )
            stats["labels"] = {str(row[0]): row[1] for row in (result.result_set or [])}

            # Relationship types
            result = await self._conn.query(
                "MATCH ()-[r]->() RETURN DISTINCT type(r) AS t, count(r) AS cnt"
            )
            stats["relationship_types"] = {row[0]: row[1] for row in (result.result_set or [])}

        except Exception as exc:
            logger.warning(f"Failed to get graph stats: {exc}")

        return stats

    async def describe(self) -> str:
        """Generate a human-readable description of the graph.

        Returns:
            Multi-line string describing the graph contents.
        """
        stats = await self.get_stats()

        lines = [
            "=== Knowledge Graph Summary ===",
            f"Nodes:         {stats.get('node_count', '?')}",
            f"Relationships: {stats.get('relationship_count', '?')}",
            "",
            "Labels:",
        ]
        for label, count in stats.get("labels", {}).items():
            lines.append(f"  {label}: {count}")

        lines.append("")
        lines.append("Relationship Types:")
        for rel_type, count in stats.get("relationship_types", {}).items():
            lines.append(f"  {rel_type}: {count}")

        return "\n".join(lines)

    async def sample_nodes(self, label: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
        """Sample nodes from the graph for inspection.

        Args:
            label: Optional label filter.
            limit: Maximum number of nodes to return.

        Returns:
            List of node dicts.
        """
        if label:
            safe_label = sanitize_cypher_label(label)
            query = f"MATCH (n:`{safe_label}`) RETURN n ORDER BY n.id, id(n) LIMIT $limit"
        else:
            # Unordered, the sample was the newest nodes on FalkorDB 4.x and the
            # oldest on 6.0.x. Internal ids alone do not settle it: 4.x numbers
            # the nodes of one UNWIND ... MERGE batch in reverse.
            query = "MATCH (n) RETURN n ORDER BY n.id, id(n) LIMIT $limit"

        try:
            result = await self._conn.query(query, {"limit": limit})
            return [{"node": row[0]} for row in (result.result_set or [])]
        except Exception as exc:
            logger.warning(f"Failed to sample nodes: {exc}")
            return []
