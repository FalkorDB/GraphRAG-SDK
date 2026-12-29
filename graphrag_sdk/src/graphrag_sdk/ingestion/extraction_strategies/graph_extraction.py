# GraphRAG SDK — Ingestion: Two-Step Extraction Strategy
# Composable 2-step extraction: pluggable entity NER (step 1) +
# LLM verify/enrich/relationship extraction (step 2).

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
from datetime import date, datetime
from typing import Any

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.descriptions import description_piece, set_description
from graphrag_sdk.core.exceptions import ModelLoadError
from graphrag_sdk.core.models import (
    _SDK_MANAGED_ATTRIBUTE_NAMES,
    SAID_ENTRY_KEY,
    Attribute,
    EntityMention,
    ExtractedEntity,
    ExtractedRelation,
    GraphData,
    GraphNode,
    GraphRelationship,
    Ontology,
    Relation,
    TextChunks,
    is_prose_attribute_name,
    reject_reserved_labels,
)
from graphrag_sdk.core.providers import LLMInterface
from graphrag_sdk.ingestion.evidence import (
    evidence_text,
    find_spans,
    flat_spans,
    is_whole_word,
)
from graphrag_sdk.ingestion.extraction_strategies.base import ExtractionStrategy
from graphrag_sdk.ingestion.extraction_strategies.coref_resolvers import CorefResolver
from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import (
    DEFAULT_ENTITY_TYPES,
    NER_PROMPT,
    EntityExtractor,
    GLiNERExtractor,
    LLMExtractor,
    _build_spans,
    _json_text,
    _json_type_name,
    _strip_markdown_fences,
    compute_entity_id,
    is_valid_entity_name,
    label_for_type,
)

logger = logging.getLogger(__name__)

# Default relation vocabulary — the missing counterpart to DEFAULT_ENTITY_TYPES.
#
# Entity extraction has always shipped a default type list, so the LLM is told
# what kinds of things to look for. Relations shipped nothing: with no ontology
# the prompt said "use a descriptive label in UPPER_SNAKE_CASE", and the model
# invented a fresh name for almost every edge. Measured on an 11-document
# corpus: 447 distinct relation labels against 30 in the gold annotation, 68.2%
# of them used exactly once, and only 17.3% of edges carrying a label the gold
# data also uses. Two of gold's most common predicates (``contains``, 123
# triples; ``authored``, 54) were emitted zero times.
#
# Supplying any fixed list doubles exact triple F1 (0.0725 -> 0.1490, +2.06x),
# and a list written *without* reference to the gold vocabulary scored as well
# as the gold vocabulary itself (0.1490 vs 0.1456). The gain comes from being
# consistent, not from guessing the right words — which is what makes a shipped
# default worth having.
#
# This list is deliberately domain-neutral and pairs with DEFAULT_ENTITY_TYPES.
# It is *guidance*, not a filter, and the prompt says so: on this path the
# model is told to *prefer* a label from the list and to fall back to a
# descriptive UPPER_SNAKE_CASE label when none fits, and nothing downstream
# rejects an off-list label. The hard-filtering path is ``Ontology.relations``:
# there the prompt says MUST and ``IngestionPipeline._prune`` drops
# non-conforming edges. Users who want that stricter behaviour should declare
# an ontology; users who want none of it can pass ``relation_types=[]``.
#
# Labels are UPPER_SNAKE_CASE because that is the ``rel_type`` convention
# everywhere else (``Relation`` docstring, docs/graph-schema, the discovery
# prompt, and the open-vocabulary instruction below). ``rel_type`` is compared
# case-sensitively in Cypher and in ``_prune``, so a lower-case default would
# have made ``relation_types=[]`` and the default disagree on casing for the
# same predicate.
DEFAULT_RELATION_TYPES: list[str] = [
    # structure / place
    "LOCATED_IN",
    "PART_OF",
    "CONTAINS",
    "OCCURRED_IN",
    # affiliation
    "MEMBER_OF",
    "EMPLOYED_AT",
    "FOUNDED",
    "OWNS",
    "SUBSIDIARY_OF",
    # creation & production
    "CREATED",
    "AUTHORED",
    "DESIGNED_BY",
    "DEVELOPED_BY",
    "MANUFACTURED",
    "PUBLISHED_IN",
    "SUPPLIED_TO",
    # people
    "BORN_IN",
    "DIED_IN",
    "MARRIED_TO",
    "CHILD_OF",
    "SIBLING_OF",
    "STUDENT_OF",
    "COLLEAGUE_OF",
    # activity & influence
    "PARTICIPATED_IN",
    "DIRECTED",
    "AWARDED",
    "NAMED_AFTER",
    "SUCCEEDED_BY",
    "INFLUENCED",
    # technical
    "USES",
    "BASED_ON",
]

# This prompt asks for entity verification AND descriptions AND relations.
# Removing the verification job was tried and REVERTED: without it the LLM
# emitted 813 entities instead of 719 and entity precision fell 0.645 -> 0.551
# (RESULTS.md P2.12). The instruction is doing real work, even though a
# dedicated call built to do the same job scored no better than random
# (P2.10). Do not remove it again without re-running that measurement.
VERIFY_EXTRACT_RELS_PROMPT = (
    "You are an expert knowledge graph builder.\n"
    "Given the text and pre-extracted entities below, do two things:\n"
    "1. VERIFY the entities: remove any that are not actually in the text, "
    "fix any naming errors, and add any missed entities.\n"
    "2. EXTRACT all relationships between the verified entities.\n\n"
    "## Entity Types\n"
    "{entity_types}\n\n"
    "{relation_patterns}"
    "{attribute_block}"
    "## Pre-extracted Entities\n"
    "{entities_json}\n\n"
    "## Text\n"
    "{text}\n\n"
    "## Instructions\n\n"
    "### Entities\n"
    "- REMOVE any entity that is not a real named thing in the text: an "
    "operator or symbol token, a generic shell or system abbreviation, or a "
    "short token that is not a widely-recognised name or acronym.\n"
    "- For each verified entity provide a concise 1-2 sentence description "
    "capturing key attributes and roles from the text. This description is "
    "embedded for semantic search and later used to decide whether two "
    "entities from different documents are the same, so:\n"
    "  - Use only facts the text states about THIS entity. If the text also "
    "mentions a similarly named but different entity, do not borrow its facts; "
    "instead include the fact that tells them apart (role, place, date, "
    "epithet) when the text gives one.\n"
    "  - If the same name refers to more than one thing in the text, describe "
    "only the one this entity denotes.\n\n"
    "### Relationships\n"
    "- Extract ALL factual connections stated or implied in the text.\n"
    # "verified", not "above": the list above is the pre-extracted input, which
    # the model may prune or extend in step 1. Endpoints that are not in the
    # returned entities have no node and are dropped downstream.
    "- source and target must be entity names from the verified entity list "
    "you return, not from the pre-extracted list.\n"
    # Measured (P5.6): "ALL" above is not enough on its own -- the model treats
    # the task as a summary, returns ~12 relations per chunk and stops while
    # using 2.5k of a 16k reply budget.  Giving it twice the text grew the reply
    # 1.3%; the three lines below grew it 15.5% for +4% ingest time, and beat a
    # second "what did you miss?" LLM call that cost 4.7x the ingest time.
    # Do not extend this with a per-entity walkthrough instruction: measured at
    # 4.6x ingest time and a worse graph than changing nothing.
    "- This is an EXHAUSTIVE extraction task, NOT a summary. Do not stop after "
    "the most important or most obvious connections.\n"
    "- There is no maximum. A dense paragraph often yields 20 or more "
    "relationships. A long list is correct, not a mistake.\n"
    "- Never end the list early. Never leave connections out because you have "
    "already written several.\n"
    "{relationship_type_instruction}"
    "- description: one sentence describing the relationship as a "
    "standalone fact. This is embedded for semantic search — it must be "
    "self-contained and understandable without the original text.\n"
    "- span_start: the character offset in the text where the evidence "
    "sentence for this relationship starts.\n"
    "- span_end: the character offset where the evidence sentence ends.\n\n"
    "Return ONLY a JSON object with two arrays:\n"
    "{json_example}\n\n"
    "Return ONLY valid JSON, nothing else."
)

# Substituted as a ``.format()`` value, so braces are literal (not escaped).
_DEFAULT_JSON_EXAMPLE = (
    '{"entities": [{"name": "...", "type": "...", "description": "..."}], '
    '"relationships": [{"source": "...", "target": "...", "type": "...", '
    '"description": "...", "span_start": 0, "span_end": 50}]}'
)

_JSON_EXAMPLE_WITH_ATTRS = (
    '{"entities": [{"name": "...", "type": "...", "description": "...", '
    '"attributes": {}}], '
    '"relationships": [{"source": "...", "target": "...", "type": "...", '
    '"description": "...", "span_start": 0, "span_end": 50, '
    '"attributes": {}}]}'
)


# ── Backfill prompts (LLM-driven ontology evolution) ────────────────
#
# These are NARROWER than VERIFY_EXTRACT_RELS_PROMPT — each focuses on a
# single new piece of structure (one attribute, one entity label, one
# relation pattern) so the LLM doesn't have to juggle the whole ontology
# while doing a corrective pass. Used by GraphRAG.backfill_* methods via
# BackfillExecutor; see ingestion/backfill.py.

BACKFILL_ATTRIBUTE_PROMPT = (
    "You are extracting a SINGLE new attribute for already-known entities.\n\n"
    "## Entity type: {owner_label}\n"
    "## New attribute\n"
    "- name: {attr_name}\n"
    "- type: {attr_type}\n"
    "{attr_description}\n\n"
    "## Entities mentioned in this chunk\n"
    "{entities_block}\n\n"
    "## Chunk text\n"
    "{chunk_text}\n\n"
    "## Instructions\n"
    "For each entity above, decide whether the chunk states or strongly implies "
    "a value for the new attribute. If yes, return the value (typed to match the "
    "attribute's declared type). If no, return null — do not guess.\n\n"
    "Return ONLY a JSON object mapping entity name → value or null:\n"
    '{{"results": {{"Entity Name": "value or null", ...}}}}\n\n'
    "Return ONLY valid JSON, nothing else."
)

BACKFILL_ENTITY_PROMPT = (
    "You are extracting entities of a SINGLE new label from text that has "
    "already been processed for other labels.\n\n"
    "## Target entity type\n"
    "- label: {target_label}\n"
    "{target_description}\n"
    "## Declared attributes (extract when present)\n"
    "{attribute_block}\n\n"
    "## Chunk text\n"
    "{chunk_text}\n\n"
    "## Instructions\n"
    "Find every distinct entity of the target type in the chunk. For each,\n"
    "provide its name as it appears in the text plus any declared attributes "
    "that the chunk states.\n\n"
    "Return ONLY a JSON object:\n"
    '{{"entities": [{{"name": "...", "description": "...", "attributes": {{}}}}, ...]}}\n\n'
    "Return ONLY valid JSON, nothing else."
)

BACKFILL_RELATION_PATTERN_PROMPT = (
    "You are extracting a SINGLE new relation pattern between already-known "
    "entities.\n\n"
    "## Relation\n"
    "- type: {rel_label}\n"
    "- pattern: ({src_label}) -[{rel_label}]-> ({tgt_label})\n"
    "{rel_description}\n\n"
    "## Candidate entity pairs in this chunk\n"
    "{pairs_block}\n\n"
    "## Chunk text\n"
    "{chunk_text}\n\n"
    "## Instructions\n"
    "For each candidate pair, decide whether the chunk states a relationship "
    "of the target type from source to target. Return only the pairs that ARE "
    "linked. Skip uncertain or absent cases — false positives are worse than "
    "misses.\n\n"
    "Return ONLY a JSON object:\n"
    '{{"links": [{{"src": "Source Name", "tgt": "Target Name", '
    '"description": "..."}}, ...]}}\n\n'
    "Return ONLY valid JSON, nothing else."
)


def _format_property_for_prompt(prop: Attribute) -> str:
    desc = f" — {prop.description}" if prop.description else ""
    return f"    - {prop.name} ({prop.type}){desc}"


def _prose_extractable(prop: Attribute) -> bool:
    """Whether the prose extractor should be asked to fill ``prop``.

    Two kinds of attribute are declared in the schema but never extracted from
    text. The SDK-managed ``name`` comes from the top-level entity object.
    ``structured`` attributes are owned by the table that declared them:
    ``employees__age`` is what ``employees.csv`` says, and a PDF stating an age
    must not be written under that name, because the node is upserted with
    ``SET n += props`` and the table's value would be replaced by a prose
    reading. A document contributes an unsigned ``age`` when the schema declares
    one, and the two stay distinguishable on the node.
    """
    return prop.name not in _SDK_MANAGED_ATTRIBUTE_NAMES and not prop.structured


def _render_attribute_block(ontology: Ontology) -> str:
    """Return the prompt block listing declared entity/relation attributes.

    Returns ``""`` when no entity or relation type declares any property — this
    keeps the prompt identical to today for property-less schemas (no token
    drift, no quality regression for the existing extraction path).

    SDK-managed attribute names (see ``_SDK_MANAGED_ATTRIBUTE_NAMES`` in
    ``core/models.py``) are filtered out of per-entity properties: the
    schema may declare them for documentation honesty, but the LLM is
    not asked to extract them as attributes because they come through
    on the top-level entity object (set from the GLiNER span / step-1
    NER) and storage would otherwise overwrite the canonical value.
    """
    ent_lines: list[str] = []
    for et in ontology.entities:
        # Drop SDK-managed names — they are documented in the schema but
        # populated by step-1 NER, not by per-entity attribute extraction.
        # The variable name reflects what *remains* after filtering: the
        # properties the LLM should extract per entity.
        extractable_props = [p for p in et.properties if _prose_extractable(p)]
        if not extractable_props:
            continue
        ent_lines.append(f"- {et.label}:")
        ent_lines.extend(_format_property_for_prompt(p) for p in extractable_props)

    rel_lines: list[str] = []
    for rt in ontology.relations:
        extractable_rel_props = [p for p in rt.properties if _prose_extractable(p)]
        if not extractable_rel_props:
            continue
        rel_lines.append(f"- {rt.label}:")
        rel_lines.extend(_format_property_for_prompt(p) for p in extractable_rel_props)

    if not ent_lines and not rel_lines:
        return ""

    parts = [
        "## Attribute extraction",
        "For each verified entity and each extracted relationship, also extract any "
        "of the declared properties below. Use null when the property is not stated "
        "in the text. Coerce to the declared type (INTEGER, FLOAT, BOOLEAN, DATE in "
        "ISO 8601, STRING, LIST). Place extracted values inside an `attributes` "
        "object on each entity / relationship.",
    ]
    if ent_lines:
        parts.append("### Entity attributes")
        parts.extend(ent_lines)
    if rel_lines:
        parts.append("### Relation attributes")
        parts.extend(rel_lines)
    return "\n".join(parts) + "\n\n"


def _ontology_has_attributes(ontology: Ontology) -> bool:
    """True iff the ontology has at least one *extractable* attribute.

    SDK-managed names (filtered by ``_render_attribute_block``) do not
    count — a schema where every entity declares only ``name`` should
    behave like a property-less schema for prompt-routing purposes.
    """
    has_entity_attrs = any(
        any(_prose_extractable(p) for p in et.properties) for et in ontology.entities
    )
    has_relation_attrs = any(
        any(_prose_extractable(p) for p in rt.properties) for rt in ontology.relations
    )
    return has_entity_attrs or has_relation_attrs


def _json_list(data: dict[str, Any], key: str) -> tuple[list[Any], bool]:
    """``(items, malformed)`` for ``data[key]``.

    ``data.get(key, [])`` only covers a missing key. A model that answers
    ``"relationships": null`` made the loop raise ``TypeError`` and abort the
    ingest (#422), and a string would be walked one character at a time.

    A JSON array comes back as itself, and a missing key as ``[]`` (nothing
    was claimed). Any other value is ``[]`` with ``malformed=True``, so the
    caller can report the field as incomplete instead of as a valid empty
    result: an empty array and a broken field must not look alike.
    """
    if key not in data:
        return [], False
    value = data[key]
    if isinstance(value, list):
        return value, False
    return [], True


#: What FalkorDB can store as an integer.
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def _to_integer(value: Any) -> int:
    """``value`` as an int, exact for ints and integer strings.

    Only other values (``30.0``, ``"30.5"``) go through ``float``, which cannot
    hold every integer above 2**53. Raises ``ValueError`` or ``OverflowError``
    when there is no such integer, or FalkorDB could not store it.
    """
    try:
        number = value if isinstance(value, int) else int(str(value))
    except ValueError:
        # int() of inf raises OverflowError, which used to fail the whole
        # ingest (#421); NaN raises ValueError.
        number = int(float(value))
    if not _INT64_MIN <= number <= _INT64_MAX:
        raise OverflowError("outside the signed 64-bit range")
    return number


def _coerce_attribute_value(value: Any, prop_type: str) -> tuple[bool, Any]:
    """Coerce ``value`` to ``prop_type``. Returns ``(ok, coerced)``.

    ``ok=False`` means the value should be dropped (incl. ``None``).
    """
    if value is None:
        return False, None
    pt = prop_type.upper()
    try:
        if pt == "STRING":
            s = str(value).strip()
            return (True, s) if s else (False, None)
        if pt == "INTEGER":
            if isinstance(value, bool):
                return False, None
            return True, _to_integer(value)
        if pt == "FLOAT":
            if isinstance(value, bool):
                return False, None
            number = float(value)
            # "NaN" and "inf" parse as floats but are not values (#436).
            if not math.isfinite(number):
                return False, None
            return True, number
        if pt == "BOOLEAN":
            if isinstance(value, bool):
                return True, value
            if isinstance(value, (int, float)):
                # Only 0 and 1 mean false and true, as for the strings
                # "0" and "1"; bool() would read 2 or -1 as true.
                if value in (0, 1):
                    return True, bool(value)
                return False, None
            if isinstance(value, str):
                v = value.strip().lower()
                if v in {"true", "yes", "y", "1"}:
                    return True, True
                if v in {"false", "no", "n", "0"}:
                    return True, False
            return False, None
        if pt == "DATE":
            if isinstance(value, (date, datetime)):
                return True, (value.date() if isinstance(value, datetime) else value).isoformat()
            if isinstance(value, str):
                v = value.strip()
                if not v:
                    return False, None
                # Accept either pure date or full ISO 8601
                try:
                    parsed = date.fromisoformat(v)
                    return True, parsed.isoformat()
                except ValueError:
                    try:
                        parsed_dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
                        return True, parsed_dt.date().isoformat()
                    except ValueError:
                        return False, None
            return False, None
        if pt == "LIST":
            if isinstance(value, dict):
                return False, None
            if isinstance(value, (list, tuple, set)):
                return True, list(value)
            return True, [value]
    except (TypeError, ValueError, OverflowError):
        return False, None
    return False, None


def _coerce_attributes(
    raw: dict[str, Any] | None,
    declared: dict[str, Attribute],
) -> dict[str, Any]:
    """Apply per-type coercion against declared properties.

    Every declared property name appears in the result. Values that are absent
    from ``raw`` or fail to coerce are recorded as ``None`` — never drop the
    enclosing record. Downstream storage strips ``None`` before writing, so
    these turn into "key missing" on the graph node, which is the right
    behavior for retrieval (``WHERE p.age > N`` naturally excludes them).
    """
    coerced: dict[str, Any] = {}
    raw = raw or {}
    for prop_name, prop in declared.items():
        if prop_name not in raw or raw[prop_name] is None:
            coerced[prop_name] = None
            continue
        ok, val = _coerce_attribute_value(raw[prop_name], prop.type)
        coerced[prop_name] = val if ok else None
    return coerced


def _optional_extras(obj: Any) -> dict[str, Any]:
    """Extract optional spans/confidence from a Pydantic extra-allow object."""
    extra: dict[str, Any] = {}
    spans = getattr(obj, "spans", None)
    if spans:
        extra["spans"] = dict(spans)
    conf = getattr(obj, "confidence", None)
    if conf is not None:
        extra["confidence"] = conf
    return extra


def _reject_reserved_labels(types: list[str]) -> list[str]:
    """Reject ``Document``/``Chunk`` as entity types; see ``reject_reserved_labels``.

    The primary guard lives in ``OntologyStore.register`` (so a reserved label
    is refused before it is persisted) and in discovery's proposal validator.
    This is the extractor-level backstop for ``entity_types`` passed directly
    to the constructor and for ontologies handed to ``extract`` without going
    through the store.
    """
    return reject_reserved_labels(types)


def _clean_relation_labels(types: list[str]) -> list[str]:
    """Strip ``relation_types`` and refuse blank labels.

    The counterpart of ``_reject_reserved_labels`` for ``entity_types``: a
    blank or whitespace-only label would otherwise render as a bare ``- ``
    bullet in the prompt's relationship list.
    """
    cleaned: list[str] = []
    for t in types:
        label = str(t).strip()
        if not label:
            raise ValueError(
                "relation_types must not contain blank labels; "
                "pass relation_types=[] for open-vocabulary extraction"
            )
        cleaned.append(label)
    return cleaned


def _format_entity_types(types: list[str], descs: dict[str, str] | None = None) -> str:
    """Format entity types for prompt injection.

    When descriptions are available, each type is rendered on its own line
    with a separate ``Description:`` sub-line so the LLM doesn't confuse
    the description text with the canonical label.
    """
    if not descs:
        return ", ".join(types)
    parts = []
    for t in types:
        d = descs.get(t)
        if d:
            parts.append(f"{t}\n  Description: {d}")
        else:
            parts.append(t)
    return "\n".join(parts)


def _format_relation_patterns(relations: list[Relation], *, strict: bool = True) -> str:
    """Format the relationship vocabulary for prompt injection.

    Returns an empty string when no relations are defined (open ontology),
    so the prompt section collapses cleanly.  Relations without declared
    patterns render as ``- LABEL: description`` — the directional list is
    only emitted when the ontology actually constrains it, so we don't burn
    prompt tokens on ``(any)`` noise.

    ``strict`` selects the heading: a declared ontology is enforced downstream
    by ``IngestionPipeline._prune`` and is headed *Allowed*; the
    ``relation_types`` default only steers the model and is headed
    *Preferred*, so the prompt does not claim a restriction nothing enforces.
    """
    if not relations:
        return ""
    lines: list[str] = []
    for rt in relations:
        if rt.patterns:
            pairs = ", ".join(f"{s} \u2192 {t}" for s, t in rt.patterns)
            desc = f": {rt.description}" if rt.description else ""
            lines.append(f"- {rt.label} ({pairs}){desc}")
        else:
            desc = f": {rt.description}" if rt.description else ""
            lines.append(f"- {rt.label}{desc}")
    heading = "## Allowed Relationships" if strict else "## Preferred Relationships"
    return f"{heading}\n" + "\n".join(lines) + "\n\n"


def _relationship_type_instruction(relations: list[Relation], *, strict: bool = True) -> str:
    """Return the type instruction line for the relationships section.

    Three cases: a declared ontology (``strict``) restricts the LLM to the
    listed types, which ``_prune`` then enforces; the ``relation_types``
    default (not ``strict``) asks it to prefer the listed types and fall back
    to a descriptive label, matching the fact that nothing prunes off-list
    edges on that path; no relations at all leaves the vocabulary open.
    """
    if relations and strict:
        return (
            "- type: MUST be one of the relationship types listed in "
            "the Allowed Relationships section above.\n"
        )
    if relations:
        return (
            "- type: prefer one of the relationship types listed in the "
            "Preferred Relationships section above. If none fits, use a "
            "descriptive relationship label in UPPER_SNAKE_CASE.\n"
        )
    return (
        "- type: a descriptive relationship label in UPPER_SNAKE_CASE "
        "(e.g. WORKS_AT, MARRIED_TO, LOCATED_IN, CREATED_BY, PART_OF).\n"
    )


class GraphExtraction(ExtractionStrategy):
    """Composable 2-step extraction with pluggable entity NER.

    **Step 1** — Entity extraction via a pluggable ``EntityExtractor``.
    Default: ``GLiNERExtractor`` (local, no API calls).
    Alternative: ``LLMExtractor`` or any custom ``EntityExtractor`` subclass.

    **Step 2** — LLM verification + relationship extraction. The LLM
    receives the pre-extracted entities and original text, verifies
    entities, and extracts relationships.

    Optionally applies coreference resolution to each chunk before
    extraction (requires a ``CorefResolver`` instance).

    Args:
        llm: LLM provider for step 2 (verify + relationship extraction).
        entity_extractor: Step 1 NER backend. Default: ``GLiNERExtractor()``.
            Pass ``LLMExtractor(llm)`` to use LLM for step 1 instead.
        coref_resolver: Optional coreference resolver applied per-chunk.
        entity_types: Entity type labels. Default: DEFAULT_ENTITY_TYPES.
            Overridden by ontology.entities if present.
        relation_types: Relation labels offered to the LLM. Default:
            DEFAULT_RELATION_TYPES. This is the exact counterpart of
            ``entity_types`` — guidance for the prompt, not a filter: the
            model is asked to *prefer* these labels and to fall back to a
            descriptive UPPER_SNAKE_CASE label when none fits, and a relation
            labelled outside the list is still kept. Blank labels are
            rejected. Overridden by ``ontology.relations`` when one is
            declared, and that path *does* restrict the prompt and prune
            non-conforming edges. Pass ``[]`` to restore the old
            open-vocabulary behaviour where the model invents every label.
        max_concurrency: Maximum parallel LLM calls. ``None`` uses the
            default; a value below 1 is rejected.
    """

    def __init__(
        self,
        llm: LLMInterface,
        *,
        entity_extractor: EntityExtractor | None = None,
        coref_resolver: CorefResolver | None = None,
        entity_types: list[str] | None = None,
        relation_types: list[str] | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        self.llm = llm
        self.entity_extractor = entity_extractor or GLiNERExtractor()
        self.coref_resolver = coref_resolver
        self.entity_types = _reject_reserved_labels(entity_types or list(DEFAULT_ENTITY_TYPES))
        # `is None` rather than falsy: relation_types=[] is a meaningful request
        # for open-vocabulary mode, not an omission.
        self.relation_types = _clean_relation_labels(
            list(DEFAULT_RELATION_TYPES) if relation_types is None else list(relation_types)
        )
        if max_concurrency is not None and max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self._max_concurrency = max_concurrency

    async def prepare(self) -> None:
        # Loads a local NER model (GLiNER, spaCy) before the document is
        # written; an LLMExtractor has nothing to load.
        # A custom extractor that does not subclass EntityExtractor may lack it.
        ready = getattr(self.entity_extractor, "ensure_ready", lambda: None)()
        if inspect.isawaitable(ready):
            await ready

    async def extract(
        self,
        chunks: TextChunks,
        ontology: Ontology,
        ctx: Context,
    ) -> GraphData:
        # Resolve entity types: ontology overrides instance default
        if ontology.entities:
            # Ontology labels bypass the constructor. OntologyStore.register
            # already refuses reserved labels, but ``extract`` can be handed an
            # ontology that never went through the store, so re-check here.
            entity_types = _reject_reserved_labels([e.label for e in ontology.entities])
            entity_type_descs: dict[str, str] = {
                e.label: e.description for e in ontology.entities if e.description
            }
        else:
            entity_types = list(self.entity_types)
            entity_type_descs = {}

        # Relation vocabulary. A declared ontology wins, and that path also
        # prunes non-conforming edges downstream, so the prompt says MUST.
        # Otherwise fall back to the instance default, which only steers the
        # prompt — nothing is pruned, so the prompt says "prefer".
        strict_relations = bool(ontology.relations)
        if strict_relations:
            prompt_relations = list(ontology.relations)
        else:
            prompt_relations = [Relation(label=lbl) for lbl in self.relation_types]

        ctx.log(
            f"Extracting from {len(chunks.chunks)} chunks (hybrid, "
            f"extractor={self.entity_extractor.__class__.__name__}, "
            f"coref={'on' if self.coref_resolver else 'off'})"
        )

        # Budget-aware chunk filtering
        active_chunks = []
        for chunk in chunks.chunks:
            if ctx.budget_exceeded:
                ctx.log("Latency budget exceeded, stopping extraction", logging.WARNING)
                break
            active_chunks.append(chunk)

        # Chunks the budget cut off were never attempted. Reported separately
        # so a 40-chunk document truncated to 3 does not look like a healthy
        # 3-chunk document.
        chunks_skipped = len(chunks.chunks) - len(active_chunks)

        if not active_chunks:
            return GraphData(nodes=[], relationships=[], chunks_skipped=chunks_skipped)

        # Chunks whose step 1 (entity extraction) failed: they contributed no
        # entities. Tracked so the caller can tell an empty document from a
        # broken one, and retry just these uids.
        failed_chunk_uids: set[str] = set()
        # Chunks whose step 1 succeeded but step 2 (relations) failed: their
        # entities are in the graph, their edges are not. Kept apart from
        # ``failed_chunk_uids`` so ``extraction_failed`` stays honest.
        relation_failed_chunk_uids: set[str] = set()

        # ── Optional: Coreference resolution per chunk ──
        # The models read the resolved text, but the chunk node stores
        # ``chunk.text``: spans written to the graph index that.
        chunk_texts: list[str] = []
        if self.coref_resolver is not None:
            for chunk in active_chunks:
                try:
                    resolved = await self.coref_resolver.resolve(chunk.text)
                    chunk_texts.append(resolved)
                except Exception as exc:
                    logger.warning("Coref failed for chunk %s: %s", chunk.uid, exc)
                    chunk_texts.append(chunk.text)
        else:
            chunk_texts = [chunk.text for chunk in active_chunks]

        # ── Step 1: Entity extraction (pluggable) ──
        chunk_entities: list[list[ExtractedEntity]] = []

        if isinstance(self.entity_extractor, LLMExtractor):
            # LLM mode: batch all NER prompts via abatch_invoke
            ner_prompts = [
                NER_PROMPT.format(
                    entity_types=_format_entity_types(entity_types, entity_type_descs),
                    text=text,
                )
                for text in chunk_texts
            ]
            batch_kw: dict[str, Any] = {}
            if self._max_concurrency is not None:
                batch_kw["max_concurrency"] = self._max_concurrency

            step1_results = await self.entity_extractor._llm.abatch_invoke(ner_prompts, **batch_kw)
            for item in step1_results:
                chunk = active_chunks[item.index]
                if not item.ok:
                    ctx.log(
                        f"Step 1 NER failed for chunk {chunk.index}: {item.error}",
                        logging.WARNING,
                    )
                    failed_chunk_uids.add(chunk.uid)
                    chunk_entities.append([])
                elif item.response is None:
                    ctx.log(
                        f"Step 1 NER returned no response for chunk {chunk.index}",
                        logging.WARNING,
                    )
                    failed_chunk_uids.add(chunk.uid)
                    chunk_entities.append([])
                else:
                    try:
                        data = LLMExtractor._load_response_json(item.response.content)
                    except ValueError as exc:
                        # Malformed or cut off: as lost as a failed call, not
                        # a chunk with no entities.
                        ctx.log(
                            f"Step 1 NER failed for chunk {chunk.index}: unusable reply, {exc}",
                            logging.WARNING,
                        )
                        failed_chunk_uids.add(chunk.uid)
                        chunk_entities.append([])
                        continue
                    chunk_entities.append(
                        LLMExtractor._parse_entities_data(
                            data, entity_types, chunk.uid, self.entity_extractor._threshold
                        )
                    )
        else:
            # Local extractors (GLiNER, custom): use asyncio.gather
            sem = asyncio.Semaphore(self._max_concurrency or 12)

            async def _step1(text: str, chunk_uid: str) -> list[ExtractedEntity]:
                async with sem:
                    return await self.entity_extractor.extract_entities(
                        text, entity_types, chunk_uid
                    )

            tasks = [
                asyncio.ensure_future(_step1(text, chunk.uid))
                for text, chunk in zip(chunk_texts, active_chunks)
            ]
            # A model that could not load (e.g. GLiNER without protobuf) fails
            # every chunk the same way. Raise it as soon as one chunk reports
            # it, cancelling the chunks still running, rather than warning per
            # chunk and carrying on LLM-only; other errors stay per chunk.
            try:
                for done in asyncio.as_completed(tasks):
                    try:
                        await done
                    except ModelLoadError:
                        raise
                    except Exception:
                        pass  # handled per chunk below
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            results = [t.exception() or t.result() for t in tasks]
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    ctx.log(
                        f"Step 1 NER failed for chunk {active_chunks[i].index}: {result}",
                        logging.WARNING,
                    )
                    failed_chunk_uids.add(active_chunks[i].uid)
                    chunk_entities.append([])
                else:
                    chunk_entities.append(result)

        # Extractors filter names without knowing the ontology (their label
        # list is not always one: grounded discovery passes NER anchors), so
        # the ontology-dependent rules -- currently the specific-date gate --
        # are applied here, where ``entity_types`` really is the ontology.
        # Step 2 re-applies them to the LLM's output; this pass covers the
        # step-1 entities that survive a step-2 failure unverified.
        chunk_entities = [
            [e for e in ents if is_valid_entity_name(e.name, entity_types)]
            for ents in chunk_entities
        ]

        # ── Step 2: LLM verify + relationship extraction ──
        step2_prompts: list[str] = []
        step2_indices: list[int] = []  # maps prompt index -> active_chunk index

        for i, (text, ents) in enumerate(zip(chunk_texts, chunk_entities)):
            entities_json = json.dumps(
                [{"name": e.name, "type": e.type, "description": e.description} for e in ents]
            )
            has_attrs = _ontology_has_attributes(ontology)
            prompt = VERIFY_EXTRACT_RELS_PROMPT.format(
                entity_types=_format_entity_types(entity_types, entity_type_descs),
                relation_patterns=_format_relation_patterns(
                    prompt_relations, strict=strict_relations
                ),
                attribute_block=_render_attribute_block(ontology),
                relationship_type_instruction=_relationship_type_instruction(
                    prompt_relations, strict=strict_relations
                ),
                entities_json=entities_json,
                text=text,
                json_example=_JSON_EXAMPLE_WITH_ATTRS if has_attrs else _DEFAULT_JSON_EXAMPLE,
            )
            step2_prompts.append(prompt)
            step2_indices.append(i)

        batch_kw2: dict[str, Any] = {}
        if self._max_concurrency is not None:
            batch_kw2["max_concurrency"] = self._max_concurrency

        all_entities: list[ExtractedEntity] = []
        all_relations: list[ExtractedRelation] = []

        if step2_prompts:
            step2_results = await self.llm.abatch_invoke(step2_prompts, **batch_kw2)

            for item in step2_results:
                chunk_idx = step2_indices[item.index]
                chunk = active_chunks[chunk_idx]
                data: dict[str, Any] | None = None
                error: object = item.error
                if item.ok:
                    assert item.response is not None
                    try:
                        data = self._load_step2_json(item.response.content)
                    except ValueError as exc:
                        # Malformed or cut off: as lost as a failed call, not
                        # a chunk with no relations.
                        error = f"unusable reply, {exc}"
                if data is None:
                    ctx.log(
                        f"Step 2 verify+rels failed for chunk {chunk.index}: {error}",
                        logging.WARNING,
                    )
                    # Step 1 entities survive but this chunk's relations are
                    # lost. Report it as a relation failure — not as a failed
                    # chunk, which would claim it produced no entities. A
                    # chunk that already failed step 1 is not double-counted.
                    if chunk.uid not in failed_chunk_uids:
                        relation_failed_chunk_uids.add(chunk.uid)
                    # Fall back to step 1 entities only. One without a
                    # description gets the sentence around its spans on its
                    # mention edge.
                    self._record_mentions(
                        chunk_entities[chunk_idx],
                        chunk.text,
                        chunk.uid,
                        read_text=chunk_texts[chunk_idx],
                    )
                    all_entities.extend(chunk_entities[chunk_idx])
                    continue

                verified_ents, rels, step2_malformed = self._parse_step2_data(
                    data, entity_types, chunk.uid, ontology
                )
                if step2_malformed:
                    # The valid field's records are kept below. The broken one
                    # is reported, not read as a valid empty array. A chunk
                    # that already failed step 1 is not double-counted.
                    bad = "; ".join(
                        f'"{key}" is a JSON {_json_type_name(data[key])}, not an array'
                        for key in ("entities", "relationships")
                        if key in data and not isinstance(data[key], list)
                    )
                    ctx.log(
                        f"Step 2 verify+rels returned a malformed field for chunk "
                        f"{chunk.index}: {bad}",
                        logging.WARNING,
                    )
                    if chunk.uid not in failed_chunk_uids:
                        relation_failed_chunk_uids.add(chunk.uid)
                if chunk_texts[chunk_idx] != chunk.text:
                    # The model's evidence offsets index the resolved text it
                    # read, not the stored chunk, and cannot be moved onto it.
                    for rel in rels:
                        rel.spans = {}  # type: ignore[attr-defined]
                if verified_ents:
                    # Carry over spans/confidence from step 1 entities
                    step1_ents = chunk_entities[chunk_idx]
                    self._merge_step1_metadata(
                        verified_ents,
                        step1_ents,
                        chunk_texts[chunk_idx],
                        chunk.uid,
                    )
                else:
                    # LLM returned no entities — use step 1 entities
                    verified_ents = chunk_entities[chunk_idx]
                self._record_mentions(
                    verified_ents, chunk.text, chunk.uid, read_text=chunk_texts[chunk_idx]
                )
                all_entities.extend(verified_ents)
                all_relations.extend(rels)

        # ── Aggregate across chunks ──
        merged_entities = self._aggregate_entities(all_entities)
        merged_relations = self._aggregate_relations(all_relations)

        # ── Generate mentions ──
        # The aggregated entity holds the latest value, not what each chunk said.
        chunk_attributes: dict[tuple[str, str], list[tuple[str, Any]]] = {}
        for ent in all_entities:
            attributes = [
                (name, value)
                for name, value in ent.attributes.items()
                if value is not None and is_prose_attribute_name(name)
            ]
            if attributes:
                ent_id = compute_entity_id(ent.name, ent.type)
                for chunk_id in ent.source_chunk_ids:
                    chunk_attributes.setdefault((ent_id, chunk_id), []).extend(attributes)

        all_mentions: list[EntityMention] = []
        for ent in merged_entities:
            ent_id = compute_entity_id(ent.name, ent.type)
            ent_spans = getattr(ent, "spans", None) or {}
            chunk_descriptions = getattr(ent, "chunk_descriptions", None) or {}
            for chunk_id in ent.source_chunk_ids:
                all_mentions.append(
                    EntityMention(
                        chunk_id=chunk_id,
                        entity_id=ent_id,
                        spans=flat_spans(
                            (o["start"], o["end"]) for o in ent_spans.get(chunk_id, [])
                        ),
                        descriptions=list(chunk_descriptions.get(chunk_id, [])),
                        attributes=chunk_attributes.get((ent_id, chunk_id), []),
                        attributes_recorded=(
                            chunk_id not in failed_chunk_uids
                            and chunk_id not in relation_failed_chunk_uids
                        ),
                    )
                )

        # ── Build entity type map for relationship endpoint resolution ──
        entity_type_map: dict[str, str] = {}
        for ent in merged_entities:
            entity_type_map[ent.name.strip().lower()] = ent.type

        # ── Convert to GraphData ──
        nodes = self._entities_to_nodes(merged_entities)
        relationships = self._relations_to_relationships(merged_relations, entity_type_map)

        graph_data = GraphData(
            nodes=nodes,
            relationships=relationships,
            mentions=all_mentions,
            extracted_entities=merged_entities,
            extracted_relations=merged_relations,
            chunks_attempted=len(active_chunks),
            chunks_skipped=chunks_skipped,
            failed_chunks=sorted(failed_chunk_uids),
            relation_failed_chunks=sorted(relation_failed_chunk_uids),
        )

        ctx.log(
            f"Extracted {len(nodes)} nodes, {len(relationships)} relationships, "
            f"{len(all_mentions)} mentions"
        )
        # Escalate: an INFO summary saying "0 nodes" reads as an empty
        # document. Say plainly what was lost, and from which step.
        if failed_chunk_uids:
            ctx.log(
                f"{len(failed_chunk_uids)} of {len(active_chunks)} chunks failed "
                f"entity extraction and contributed no entities to the graph",
                logging.WARNING,
            )
        if relation_failed_chunk_uids:
            ctx.log(
                f"{len(relation_failed_chunk_uids)} of {len(active_chunks)} chunks failed "
                f"relationship extraction; their entities were kept but their "
                f"relationships were lost",
                logging.WARNING,
            )
        if chunks_skipped:
            ctx.log(
                f"{chunks_skipped} of {len(chunks.chunks)} chunks were never attempted "
                f"because the latency budget ran out",
                logging.WARNING,
            )
        return graph_data

    @staticmethod
    def _record_mentions(
        entities: list[ExtractedEntity],
        chunk_text: str,
        chunk_id: str,
        *,
        read_text: str | None = None,
    ) -> None:
        """Record, per chunk, where it names each entity and what it says the
        entity is, for that entity's mention edge.

        The spans are every place the chunk names the entity (the step-1 spans
        when its name is not found verbatim). What the chunk says it is: the
        model's description, or the sentence around its spans when the model
        gave none. The mention edge keeps both, so the entity's description can
        be rebuilt from its edges after a merge or a delete.

        ``chunk_text`` is the text the chunk node stores, and the spans index
        it. ``read_text`` is the text the models read when coreference
        resolution rewrote it ("He" -> "Alice Smith" moves every later
        offset): the step-1 spans index that text, so they are kept only when
        it is the stored text, and the sentence around a mention is cut from
        it, where the pronouns are already resolved.
        """
        read = chunk_text if read_text is None else read_text
        same_text = read == chunk_text
        for ent in entities:
            # A model's own offsets can land inside a word ("US" in
            # "business"); only whole words stand in for a name not found.
            step1 = [
                (o["start"], o["end"])
                for o in (getattr(ent, "spans", None) or {}).get(chunk_id, [])
                if is_whole_word(read, o["start"], o["end"])
            ]
            spans = find_spans(chunk_text, ent.name) or (step1 if same_text else [])
            read_spans = spans if same_text else (find_spans(read, ent.name) or step1)
            ent.spans = {chunk_id: [{"start": s, "end": e} for s, e in spans]}  # type: ignore[attr-defined]
            # One piece: a "|" in it (a table row's evidence) must not split
            # it once it is joined with what other chunks said.
            text = description_piece(ent.description.strip() or evidence_text(read, read_spans))
            ent.chunk_descriptions = {chunk_id: [text]} if text else {}  # type: ignore[attr-defined]
            ent.description = text

    @staticmethod
    def _merge_step1_metadata(
        verified: list[ExtractedEntity],
        step1: list[ExtractedEntity],
        chunk_text: str,
        source_chunk_id: str,
    ) -> None:
        """Carry over spans and confidence from step 1 entities into step 2 verified entities.

        Matches by normalized name. Step 1 spans (from GLiNER2) are used
        directly. For entities the LLM discovered (not in step 1), spans
        are where the chunk text names them as a whole name
        (:func:`find_spans`).

        ``chunk_text`` is the text the models read (coreference-resolved when
        a resolver is set), so these spans index it; ``_record_mentions``
        decides which of them may index the stored chunk.
        """
        # Build lookup: normalized name → step 1 entity
        s1_lookup: dict[str, ExtractedEntity] = {}
        for ent in step1:
            key = ent.name.strip().lower()
            if key not in s1_lookup:
                s1_lookup[key] = ent

        for ent in verified:
            s1 = s1_lookup.get(ent.name.strip().lower())
            if s1 is not None:
                # Step 1 match — use GLiNER2 spans (more precise)
                s1_spans = getattr(s1, "spans", None)
                if s1_spans:
                    ent.spans = s1_spans  # type: ignore[attr-defined]
                s1_conf = getattr(s1, "confidence", None)
                if s1_conf is not None:
                    ent.confidence = s1_conf  # type: ignore[attr-defined]
            else:
                # Entity is new from step 2 — where the text names it
                found = find_spans(chunk_text, ent.name)
                if found:
                    ent.spans = {  # type: ignore[attr-defined]
                        source_chunk_id: [{"start": s, "end": e} for s, e in found]
                    }

    # ── Step 2 Response Parsing ──────────────────────────────────

    @staticmethod
    def _load_step2_json(content: str) -> dict[str, Any]:
        """The step 2 reply as a JSON object.

        Raises ``ValueError`` when it is not one: malformed, cut off at the
        output limit (no provider reports why a reply ended, and a cut-off
        object does not parse), or another JSON type. Such a reply is lost; it
        does not mean the chunk has no entities or relations. An object whose
        ``entities`` or ``relationships`` is not an array is returned: its
        other field still counts (see :meth:`_parse_step2_data`).
        """
        try:
            data = json.loads(_strip_markdown_fences(content))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON ({exc.msg} at char {exc.pos})") from exc
        if not isinstance(data, dict):
            raise ValueError(f"a JSON {_json_type_name(data)}, not an object")
        return data

    @staticmethod
    def _parse_step2_response(
        content: str,
        entity_types: list[str],
        source_chunk_id: str,
        ontology: Ontology | None = None,
    ) -> tuple[list[ExtractedEntity], list[ExtractedRelation]]:
        """Parse the step 2 LLM response (verified entities + relationships).

        An unusable reply gives ``([], [])``. ``extract()`` does not use this:
        it tells such a reply apart (:meth:`_load_step2_json`) and reports the
        chunk in ``relation_failed_chunks``, as it does one whose ``entities``
        or ``relationships`` is not an array (see :meth:`_parse_step2_data`).
        """
        try:
            data = GraphExtraction._load_step2_json(content)
        except ValueError as exc:
            logger.warning("Step 2 returned %s for chunk %s", exc, source_chunk_id)
            return [], []
        entities, relations, _ = GraphExtraction._parse_step2_data(
            data, entity_types, source_chunk_id, ontology
        )
        return entities, relations

    @staticmethod
    def _parse_step2(
        content: str,
        entity_types: list[str],
        source_chunk_id: str,
        ontology: Ontology | None = None,
    ) -> tuple[list[ExtractedEntity], list[ExtractedRelation], bool]:
        """:meth:`_parse_step2_response` with :meth:`_parse_step2_data`'s
        malformed-field flag. A reply that is not a JSON object gives
        ``([], [], False)``."""
        try:
            data = GraphExtraction._load_step2_json(content)
        except ValueError as exc:
            logger.warning("Step 2 returned %s for chunk %s", exc, source_chunk_id)
            return [], [], False
        return GraphExtraction._parse_step2_data(data, entity_types, source_chunk_id, ontology)

    @staticmethod
    def _parse_step2_data(
        data: dict[str, Any],
        entity_types: list[str],
        source_chunk_id: str,
        ontology: Ontology | None = None,
    ) -> tuple[list[ExtractedEntity], list[ExtractedRelation], bool]:
        """Read the verified entities and relationships out of a step 2 reply.

        The third element is ``True`` when ``entities`` or ``relationships``
        is present but not a JSON array (``null``, a number, a string). The
        valid field's records are still returned, so the caller can keep
        them and report the chunk's step 2 as incomplete.

        When ``ontology`` declares attributes for an entity / relation type, every
        prose-extractable declared attribute (see :func:`_prose_extractable`)
        appears in the record's ``attributes`` dict, with ``None`` for values the
        LLM didn't supply or couldn't coerce. Records
        are never dropped — downstream storage strips ``None`` so the graph
        sees "key missing" for the unfilled slots.
        """
        ent_props_by_label: dict[str, dict[str, Attribute]] = {}
        rel_props_by_label: dict[str, dict[str, Attribute]] = {}
        if ontology is not None:
            # Only what the prompt asked for. A model handed the structured
            # names anyway would otherwise have them coerced and written.
            for et in ontology.entities:
                declared_props = {p.name: p for p in et.properties if _prose_extractable(p)}
                if declared_props:
                    ent_props_by_label[et.label] = declared_props
            for rt in ontology.relations:
                declared_props = {p.name: p for p in rt.properties if _prose_extractable(p)}
                if declared_props:
                    rel_props_by_label[rt.label] = declared_props

        # Parse entities
        entities: list[ExtractedEntity] = []
        entity_items, entities_malformed = _json_list(data, "entities")
        for item in entity_items:
            if not isinstance(item, dict):
                continue
            name = _json_text(item, "name")
            if not is_valid_entity_name(name, entity_types):
                continue
            raw_type = _json_text(item, "type")
            if "/" in raw_type or "(" in raw_type or ")" in raw_type:
                continue
            etype = label_for_type(raw_type, entity_types)
            description = _json_text(item, "description")

            declared = ent_props_by_label.get(etype, {})
            attributes: dict[str, Any] = {}
            if declared:
                _raw = item.get("attributes")
                raw_attrs = _raw if isinstance(_raw, dict) else {}
                attributes = _coerce_attributes(raw_attrs, declared)

            entities.append(
                ExtractedEntity(
                    name=name,
                    type=etype,
                    description=description,
                    source_chunk_ids=[source_chunk_id],
                    attributes=attributes,
                )
            )

        # Parse relationships
        relations: list[ExtractedRelation] = []
        relation_items, relations_malformed = _json_list(data, "relationships")
        for item in relation_items:
            if not isinstance(item, dict):
                continue
            source = _json_text(item, "source")
            target = _json_text(item, "target")
            rel_type = _json_text(item, "type")
            if not source or not target or not rel_type:
                continue
            if not is_valid_entity_name(source, entity_types) or not is_valid_entity_name(
                target, entity_types
            ):
                continue

            description = _json_text(item, "description")

            extra: dict[str, Any] = {}
            spans = _build_spans(item, source_chunk_id, "span_start", "span_end")
            if spans:
                extra["spans"] = spans

            declared_rel = rel_props_by_label.get(rel_type, {})
            attributes_rel: dict[str, Any] = {}
            if declared_rel:
                _raw = item.get("attributes")
                raw_attrs = _raw if isinstance(_raw, dict) else {}
                attributes_rel = _coerce_attributes(raw_attrs, declared_rel)

            relations.append(
                ExtractedRelation(
                    source=source,
                    target=target,
                    type=rel_type,
                    description=description,
                    source_chunk_ids=[source_chunk_id],
                    attributes=attributes_rel,
                    **extra,
                )
            )

        return entities, relations, entities_malformed or relations_malformed

    # ── Aggregation ──────────────────────────────────────────────

    @staticmethod
    def _aggregate_entities(
        entities: list[ExtractedEntity],
    ) -> list[ExtractedEntity]:
        """Deduplicate entities by (normalized name, type), keeping what each
        chunk said (``chunk_descriptions``) and the longer description.

        Merges ``spans`` dicts across chunks so the final entity carries
        character offsets from every chunk it appeared in.
        """
        seen: dict[tuple[str, str], ExtractedEntity] = {}
        for ent in entities:
            name_key = ent.name.strip().lower()
            if not name_key:
                continue
            key = (name_key, ent.type.strip().lower())
            if key in seen:
                existing = seen[key]
                if ent.name[0].isupper() and not existing.name[0].isupper():
                    existing.name = ent.name
                if len(ent.description) > len(existing.description):
                    existing.description = ent.description
                for cid in ent.source_chunk_ids:
                    if cid not in existing.source_chunk_ids:
                        existing.source_chunk_ids.append(cid)
                # Per chunk, every distinct description: the same entity named
                # twice in one chunk keeps what both said.
                chunk_descriptions = getattr(ent, "chunk_descriptions", None) or {}
                if chunk_descriptions:
                    held = getattr(existing, "chunk_descriptions", None) or {}
                    for chunk_id, texts in chunk_descriptions.items():
                        have = held.setdefault(chunk_id, [])
                        for text in texts:
                            if text not in have:
                                have.append(text)
                    existing.chunk_descriptions = held  # type: ignore[attr-defined]
                # Merge spans: {chunk_id: [{start, end}, ...]}
                ent_spans = getattr(ent, "spans", None) or {}
                if ent_spans:
                    existing_spans = getattr(existing, "spans", None) or {}
                    for chunk_id, offsets in ent_spans.items():
                        existing_spans.setdefault(chunk_id, []).extend(offsets)
                    existing.spans = existing_spans  # type: ignore[attr-defined]
                # Missing or invalid values in one chunk must not erase a
                # value extracted from another chunk.
                if ent.attributes:
                    existing.attributes.update(
                        {key: value for key, value in ent.attributes.items() if value is not None}
                    )
            else:
                seen[key] = ExtractedEntity(
                    name=ent.name,
                    type=ent.type,
                    description=ent.description,
                    source_chunk_ids=list(ent.source_chunk_ids),
                    attributes=dict(ent.attributes),
                    **_optional_extras(ent),
                )
                chunk_descriptions = getattr(ent, "chunk_descriptions", None)
                if chunk_descriptions:
                    seen[key].chunk_descriptions = {  # type: ignore[attr-defined]
                        chunk_id: list(texts) for chunk_id, texts in chunk_descriptions.items()
                    }
        return list(seen.values())

    @staticmethod
    def _aggregate_relations(
        relations: list[ExtractedRelation],
    ) -> list[ExtractedRelation]:
        """Deduplicate relations by (source, type, target).

        Merges ``spans`` across chunks for provenance tracking.
        """
        seen: dict[tuple[str, str, str], ExtractedRelation] = {}
        for rel in relations:
            key = (
                rel.source.strip().lower(),
                rel.type.strip().lower(),
                rel.target.strip().lower(),
            )
            if key in seen:
                existing = seen[key]
                for cid in rel.source_chunk_ids:
                    if cid not in existing.source_chunk_ids:
                        existing.source_chunk_ids.append(cid)
                if len(rel.description) > len(existing.description):
                    existing.description = rel.description
                # Per chunk, the longer description it said: the edge keeps
                # one chunk's text, but each chunk records its own.
                held = getattr(existing, "chunk_descriptions", None) or {}
                for cid in rel.source_chunk_ids:
                    if cid not in held or len(rel.description) > len(held[cid]):
                        held[cid] = rel.description
                existing.chunk_descriptions = held  # type: ignore[attr-defined]
                # Merge spans
                rel_spans = getattr(rel, "spans", None) or {}
                if rel_spans:
                    existing_spans = getattr(existing, "spans", None) or {}
                    for chunk_id, offsets in rel_spans.items():
                        existing_spans.setdefault(chunk_id, []).extend(offsets)
                    existing.spans = existing_spans  # type: ignore[attr-defined]
                if rel.attributes:
                    existing.attributes.update(
                        {key: value for key, value in rel.attributes.items() if value is not None}
                    )
            else:
                seen[key] = ExtractedRelation(
                    source=rel.source,
                    target=rel.target,
                    type=rel.type,
                    description=rel.description,
                    source_chunk_ids=list(rel.source_chunk_ids),
                    attributes=dict(rel.attributes),
                    **_optional_extras(rel),
                )
                seen[key].chunk_descriptions = {  # type: ignore[attr-defined]
                    cid: rel.description for cid in rel.source_chunk_ids
                }
        return list(seen.values())

    # ── GraphData Conversion ─────────────────────────────────────

    @staticmethod
    def _entities_to_nodes(
        entities: list[ExtractedEntity],
    ) -> list[GraphNode]:
        nodes: list[GraphNode] = []
        for ent in entities:
            node_id = compute_entity_id(ent.name, ent.type)
            if not node_id:
                continue
            # What each chunk that named it said, in chunk order; the store
            # joins them onto what the node already holds and bounds the total.
            chunk_descriptions = getattr(ent, "chunk_descriptions", None) or {}
            members: list[str] = []
            for chunk_id in ent.source_chunk_ids:
                for text in chunk_descriptions.get(chunk_id, []):
                    if text not in members:
                        members.append(text)
            if not members and ent.description:
                members = [ent.description]
            props: dict[str, Any] = {
                "name": ent.name,
                "type": ent.type,
                "source_chunk_ids": ent.source_chunk_ids,
            }
            # Spans live on the MENTIONED_IN edges (one per chunk), not here.
            # Merge ontology-declared attributes, but don't let an absent or
            # invalid value shadow a system property such as description.
            if ent.attributes:
                props.update(
                    {key: value for key, value in ent.attributes.items() if value is not None}
                )
            # Every piece in the one string, a piece never holding "|", with
            # its count; set after the attributes, so one named "description"
            # cannot replace what the chunks said (their edges record it). It
            # stands in only where the chunks said nothing.
            if not set_description(props, members or [props.get("description")]):
                props["description"] = ""
            nodes.append(
                GraphNode(
                    id=node_id,
                    label=ent.type,
                    properties=props,
                )
            )
        return nodes

    @staticmethod
    def _relations_to_relationships(
        relations: list[ExtractedRelation],
        entity_type_map: dict[str, str] | None = None,
    ) -> list[GraphRelationship]:
        entity_type_map = entity_type_map or {}
        relationships: list[GraphRelationship] = []
        for rel in relations:
            head = f"({rel.source}, {rel.type}, {rel.target})"
            fact = f"{head}: {rel.description}" if rel.description else head
            src_type = entity_type_map.get(rel.source.strip().lower(), "")
            tgt_type = entity_type_map.get(rel.target.strip().lower(), "")
            props: dict[str, Any] = {
                "rel_type": rel.type,
                "fact": fact,
                "description": rel.description or "",
                "source_chunk_ids": rel.source_chunk_ids,
                "src_name": rel.source,
                "tgt_name": rel.target,
            }
            # Chunks that said different text each record their own: the
            # edge keeps the longest, which a delete of its chunk takes off.
            chunk_descriptions = getattr(rel, "chunk_descriptions", None) or {}
            if len(set(chunk_descriptions.values())) > 1:
                props[SAID_ENTRY_KEY] = [
                    [cid, f"{head}: {text}" if text else head, text, 0]
                    for cid in rel.source_chunk_ids
                    for text in (chunk_descriptions.get(cid, rel.description),)
                ]
            spans = getattr(rel, "spans", None)
            if spans:
                props["spans"] = spans
            if rel.attributes:
                props.update(
                    {key: value for key, value in rel.attributes.items() if value is not None}
                )
            relationships.append(
                GraphRelationship(
                    start_node_id=compute_entity_id(rel.source, src_type),
                    end_node_id=compute_entity_id(rel.target, tgt_type),
                    type="RELATES",
                    properties=props,
                )
            )
        return relationships
