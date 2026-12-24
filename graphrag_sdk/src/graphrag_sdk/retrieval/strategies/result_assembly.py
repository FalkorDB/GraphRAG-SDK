# GraphRAG SDK — Retrieval: Result Assembly
# Cosine reranking, question-type detection, and structured result assembly.

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.exceptions import LatencyBudgetExceededError
from graphrag_sdk.core.models import RawSearchResult
from graphrag_sdk.core.providers import Embedder
from graphrag_sdk.core.tables import RESERVED_PROPERTY_NAMES

logger = logging.getLogger(__name__)


# Merged entities carry every member's description joined with " | "; a few
# hundred characters say who the entity is without crowding out the passages.
_MAX_ENTITY_DESCRIPTION_CHARS = 400

# Ingestion stores ``fact`` as "(src, TYPE, tgt): description". The line
# below already names both ends and the type, so only the text after the
# triple is kept.
# One level of nested parentheses is allowed: "Python (language)".
_FACT_TRIPLE_PREFIX_RE = re.compile(r"^\((?:[^()]|\([^()]*\))*\)(?::\s*)?")


# Properties the SDK writes for itself on an entity: the reserved keys, plus
# dedup and description bookkeeping. Everything else is the application's
# data (a table's ``employees__salary``, an extracted ``born``) and is shown.
INTERNAL_ENTITY_PROPS = RESERVED_PROPERTY_NAMES | {
    "descriptions",
    "aliases",
    "merged_labels",
    "mention_edge_count",
    "description_summarised",
}
DROPPED_SUFFIX = "__dropped"

# Longest attribute list shown for one entity or relation line.
_MAX_ATTRIBUTES_CHARS = 200


def alias_list(var: str) -> str:
    """Cypher: entity ``var``'s aliases as a list of strings.

    Dedup writes ``aliases`` as a list, but it is not a reserved name: an
    ontology can declare a STRING attribute called ``aliases``, and one such
    node would make ``coalesce(e.aliases, [])`` fail the whole query with a
    type mismatch. A string counts as one alias; any other value as none.
    """
    return (
        f"[a IN CASE typeOf({var}.aliases) WHEN 'List' THEN {var}.aliases "
        f"WHEN 'String' THEN [{var}.aliases] ELSE [] END | toString(a)]"
    )


def shown_attributes(props: dict[str, Any], hidden: frozenset[str] | set[str] = frozenset()):
    """``(key, value)`` pairs of an entity's or edge's own data, by key.

    Scalars only, leaving out the SDK's bookkeeping (``hidden`` adds keys)
    and the values a merge set aside (``<key>__dropped``).
    """
    return [
        (key, value)
        for key, value in sorted(props.items())
        if key not in INTERNAL_ENTITY_PROPS
        and key not in hidden
        and not key.endswith(DROPPED_SUFFIX)
        and isinstance(value, (str, int, float, bool))
        and value != ""
    ]


def attributes_text(pairs: list[tuple[str, Any]]) -> str:
    """``key: value; key: value``, cut at a pair boundary near 200 characters.

    A single pair longer than the budget (a free-text column) is cut to it, so
    the first pair is bounded too.
    """
    out: list[str] = []
    size = 0
    for key, value in pairs:
        part = f"{key}: {value}"
        if len(part) > _MAX_ATTRIBUTES_CHARS:
            part = part[: _MAX_ATTRIBUTES_CHARS - 1].rstrip() + "…"
        if out and size + len(part) + 2 > _MAX_ATTRIBUTES_CHARS:
            out.append("…")
            break
        out.append(part)
        size += len(part) + 2
    return "; ".join(out)


def format_relation_line(
    src: str,
    rel_type: str,
    tgt: str,
    description: str = "",
    fact: str = "",
    attributes: list[tuple[str, Any]] | None = None,
) -> str:
    """``src —[TYPE]→ tgt: text [key: value]``, the one format for every relation line.

    ``description`` is the edge's evidence text; ``fact`` is used when an
    edge has none (older graphs), with its leading "(src, TYPE, tgt)" removed.
    ``attributes`` are the edge's own values, such as the signed columns a
    relationship table writes (whose ``fact`` is only a template).
    """
    text = (description or "").strip()
    if not text:
        text = (fact or "").strip()
        # Only an ingestion triple is removed; "(2024 estimate) ..." is text.
        prefix = _FACT_TRIPLE_PREFIX_RE.match(text)
        if prefix and f", {rel_type}, " in prefix.group(0):
            text = text[prefix.end() :]
    line = f"{src} —[{rel_type}]→ {tgt}"
    line = f"{line}: {text}" if text else line
    if attributes:
        line += f" [{attributes_text(attributes)}]"
    return line


def cosine_sim(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two float vectors."""
    va, vb = np.array(a), np.array(b)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


# Score of a candidate with no vector (its embedding failed). Below every
# cosine similarity, including -1.0, so such a candidate always ranks last.
_NO_VECTOR_SCORE = float("-inf")


async def rerank_chunks(
    embedder: Embedder,
    query_vector: list[float],
    candidate_chunks: dict[str, str],
    chunk_top_k: int = 15,
    stored_embeddings: dict[str, list[float]] | None = None,
    ctx: Context | None = None,
) -> list[str]:
    """Rank candidates by cosine similarity, take top_k.

    When ``stored_embeddings`` holds any vectors, uses them and embeds only
    the candidates without one (one call, or none when every candidate has a
    vector). Re-embeds every candidate only when there are no stored vectors.

    Returns:
        Top-k chunk texts ranked by cosine similarity to query.
    """
    ranked = await _rerank_chunk_ids(
        embedder, query_vector, candidate_chunks, chunk_top_k, stored_embeddings, ctx
    )
    return [candidate_chunks[cid] for cid in ranked]


async def _rerank_chunk_ids(
    embedder: Embedder,
    query_vector: list[float],
    candidate_chunks: dict[str, str],
    chunk_top_k: int = 15,
    stored_embeddings: dict[str, list[float]] | None = None,
    ctx: Context | None = None,
) -> list[str]:
    """:func:`rerank_chunks`, returning the ids of the top-k chunks."""
    if not candidate_chunks:
        return []

    chunk_ids = list(candidate_chunks.keys())
    chunk_texts = list(candidate_chunks.values())

    # Fast path: use the stored embeddings and embed only the candidates
    # without one. Those are mostly structured-record chunks, which ingestion
    # never embeds; ranking them last regardless of the question would drop a
    # table row even when it is the answer. No coverage threshold: on a graph
    # with tables the unembedded share can be large, and re-embedding every
    # candidate for it would cost far more than embedding the missing ones.
    if stored_embeddings:
        missing = [i for i, cid in enumerate(chunk_ids) if not stored_embeddings.get(cid)]
        fresh: dict[int, list[float]] = {}
        if missing:
            try:
                if ctx is not None:
                    ctx.ensure_budget("chunk reranking embedding")
                vectors = await embedder.aembed_documents(
                    [chunk_texts[i] for i in missing],
                    timeout=(
                        ctx.provider_timeout_seconds("chunk reranking embedding")
                        if ctx is not None
                        else None
                    ),
                )
                fresh = dict(zip(missing, vectors))
            except LatencyBudgetExceededError:
                raise
            except Exception as exc:
                logger.debug("Embedding chunks without a stored vector failed: %s", exc)
        scored = []
        for i, cid in enumerate(chunk_ids):
            vec = stored_embeddings.get(cid) or fresh.get(i)
            # Still no vector (embedding failed): place at end.
            scored.append((i, cosine_sim(query_vector, vec) if vec else _NO_VECTOR_SCORE))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [chunk_ids[i] for i, _ in scored[:chunk_top_k]]

    # Fallback: no stored vectors at all, so embed every candidate.
    try:
        if ctx is not None:
            ctx.ensure_budget("chunk reranking embedding")
        chunk_vectors = await embedder.aembed_documents(
            chunk_texts,
            timeout=(
                ctx.provider_timeout_seconds("chunk reranking embedding")
                if ctx is not None
                else None
            ),
        )
        # A text whose embedding failed comes back as []: place it at the end.
        scored = [
            (i, cosine_sim(query_vector, cvec) if cvec else _NO_VECTOR_SCORE)
            for i, cvec in enumerate(chunk_vectors)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [chunk_ids[i] for i, _ in scored[:chunk_top_k]]
    except LatencyBudgetExceededError:
        raise
    except Exception as exc:
        logger.debug("Chunk reranking failed, returning unranked: %s", exc)
        return chunk_ids[:chunk_top_k]


def filter_facts_by_relevance(
    fact_strings_with_scores: list[tuple[str, float]],
    min_score: float = 0.25,  # Facts below this cosine similarity are noise
    max_facts: int = 12,  # Keeps LLM context focused; ~2K tokens of fact text
    min_keep: int = 3,  # Always keep top-3 regardless of threshold for recall
) -> list[str]:
    """Filter facts by vector similarity score, keeping the most relevant.

    Short structured facts ("A —[REL]→ B: evidence") have higher cosine
    variance than long passages.  A higher threshold filters noise while
    keeping truly relevant graph knowledge.

    Args:
        fact_strings_with_scores: (fact_text, score) pairs from RELATES search.
        min_score: Minimum vector similarity score to keep.
        max_facts: Maximum facts to return.
        min_keep: Always keep at least this many top facts regardless of threshold.

    Returns:
        Filtered and ranked list of fact strings.
    """
    if not fact_strings_with_scores:
        return []
    # Sort by score descending
    ranked = sorted(fact_strings_with_scores, key=lambda x: x[1], reverse=True)
    # Always keep min_keep, then apply threshold for the rest
    result: list[str] = []
    for fact, score in ranked[:max_facts]:
        if len(result) < min_keep or score >= min_score:
            result.append(fact)
    return result


def detect_question_type(query: str) -> str:
    """Detect question type and return an answer-format hint."""
    q = query.strip().lower()
    if q.startswith(
        (
            "is ",
            "are ",
            "was ",
            "were ",
            "did ",
            "does ",
            "do ",
            "has ",
            "had ",
            "have ",
            "can ",
            "could ",
            "will ",
            "would ",
            "should ",
        )
    ):
        return (
            "Answer format: This is a yes/no question — start with Yes or No, then explain briefly."
        )
    if q.startswith("who "):
        return "Answer format: Name the specific person(s) or character(s)."
    if q.startswith("where "):
        return "Answer format: Name the specific place or location."
    if q.startswith("when "):
        return "Answer format: Provide the specific time, date, or period."
    if q.startswith("how many") or q.startswith("how much"):
        return "Answer format: Provide a specific number or quantity."
    return ""


def assemble_raw_result(
    entity_list: list[tuple[str, dict]],
    relationship_strings: list[str],
    fact_strings: list[str],
    source_passages: list[str],
    q_type_hint: str = "",
    cypher_results: list[str] | None = None,
    cypher_question: str = "",
    *,
    max_cypher: int = 20,
    max_entities: int = 25,
    max_relationships: int = 20,
    max_facts: int = 15,
    max_passages: int = 15,
) -> RawSearchResult:
    """Build structured RawSearchResult with section records.

    ``cypher_results`` are placed in their own section and are NOT
    subject to cosine reranking — they go directly to the final LLM.

    ``cypher_question`` names the question the query was generated from. An
    aggregate row carries no scope of its own, so a bare ``average_age: 39.5``
    is unattributable and gets reported as missing context; saying which
    question the rows answer is what makes it usable.

    The ``max_*`` caps bound how much of each section reaches the LLM;
    callers may raise them per query.
    """
    records: list[dict[str, Any]] = []

    # Negative caps would slice from the end; clamp so callers can only ever
    # narrow a section (0 = omit it entirely), never reorder/truncate-from-tail.
    max_cypher = max(0, max_cypher)
    max_entities = max(0, max_entities)
    max_relationships = max(0, max_relationships)
    max_facts = max(0, max_facts)
    max_passages = max(0, max_passages)

    # Question-type hint (prepended so LLM sees it first)
    if q_type_hint:
        records.append(
            {
                "section": "hint",
                "content": q_type_hint,
            }
        )

    # Cypher Query Results (direct to LLM — not reranked)
    capped_cypher = (cypher_results or [])[:max_cypher]
    if capped_cypher:
        heading = "## Graph Query Results"
        if cypher_question:
            heading += (
                f"\nRows a graph query returned for the question: {cypher_question!r}. "
                "Any aggregate below is already scoped to that question."
            )
        records.append(
            {
                "section": "cypher_results",
                "content": heading + "\n" + "\n".join(f"- {r}" for r in capped_cypher),
            }
        )

    # Entity section. Two entities sharing a name (Paris the city, Paris the
    # person, two employees called John Smith) are two lines when they say
    # different things, in their description or their table values; a bare
    # name adds nothing once that name is listed.
    seen: set[tuple[str, str, str]] = set()
    seen_names: set[str] = set()
    # Where a bare name's line sits, so a described entity of the same name
    # that arrives later takes its slot instead of adding a second line.
    bare_slots: dict[str, int] = {}
    entity_lines: list[str] = []
    for _, einfo in entity_list:
        name = einfo.get("name") or ""
        desc = (einfo.get("description", "") or "").strip()
        if len(desc) > _MAX_ENTITY_DESCRIPTION_CHARS:
            cut = desc[:_MAX_ENTITY_DESCRIPTION_CHARS].rsplit(" ", 1)[0]
            desc = (cut or desc[:_MAX_ENTITY_DESCRIPTION_CHARS]) + " …"
        attrs = einfo.get("attributes")
        attrs_line = attributes_text(attrs) if attrs else ""
        key = (name.lower(), desc.lower(), attrs_line)
        bare = not desc and not attrs_line
        if not name or key in seen or (bare and name.lower() in seen_names):
            continue
        seen.add(key)
        seen_names.add(name.lower())
        line = f"- {name}: {desc}" if desc else f"- {name}"
        if attrs_line:
            line += f" ({attrs_line})"
        slot = bare_slots.pop(name.lower(), None)
        if slot is not None:
            entity_lines[slot] = line
            continue
        if bare:
            bare_slots[name.lower()] = len(entity_lines)
        entity_lines.append(line)
    capped_entities = entity_lines[:max_entities]
    if capped_entities:
        records.append(
            {
                "section": "entities",
                "content": "## Key Entities\n" + "\n".join(capped_entities),
            }
        )

    # Relationship section
    capped_relationships = relationship_strings[:max_relationships]
    if capped_relationships:
        records.append(
            {
                "section": "relationships",
                "content": "## Entity Relationships\n"
                + "\n".join(f"- {r}" for r in capped_relationships),
            }
        )

    # Knowledge Graph Facts section (from RELATES edge vector search)
    capped_facts = fact_strings[:max_facts]
    if capped_facts:
        records.append(
            {
                "section": "facts",
                "content": "## Knowledge Graph Facts\n" + "\n".join(f"- {f}" for f in capped_facts),
            }
        )

    # Passages section
    capped_passages = source_passages[:max_passages]
    if capped_passages:
        records.append(
            {
                "section": "passages",
                "content": "## Source Document Passages\n" + "\n---\n".join(capped_passages),
            }
        )

    return RawSearchResult(
        records=records,
        metadata={"strategy": "multi_path"},
    )
