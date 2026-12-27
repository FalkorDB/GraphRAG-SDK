# GraphRAG SDK — Core: per-chunk provenance for prose-extracted entity attributes
#
# Prose-extracted ontology attributes are written onto the entity node directly
# (unlike structured table columns, which carry a table signature and are
# retracted by ``_retract_table``). To clear or restore those attributes when a
# document is deleted or updated, each ``MENTIONED_IN`` edge records the
# attribute values its chunk supplied as a flat list of canonical JSON
# ``[name, value]`` strings.
#
# Storing a flat ``list[str]`` keeps the edge property native to FalkorDB (no
# nested maps) and lets Cypher union two edges on upsert or dedup merge without
# parsing JSON — the same list-union idiom used for ``source_chunk_ids`` and
# ``structured_sources``. JSON encoding preserves exact scalar and list types
# (so ``True`` stays distinct from ``1`` and values containing delimiters need
# no escaping).

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

#: Property on a ``MENTIONED_IN`` edge holding canonical JSON ``[name, value]`` pairs.
MENTION_ATTRS_KEY = "attributes"

#: On a ``MENTIONED_IN`` edge: set when the edge is created by a version that
#: records prose-extracted attributes, so a cleanup knows whether missing
#: entries mean "the chunk stated none" versus "written by an earlier version".
ATTRS_VERSION_KEY = "attrs_version"
ATTRS_VERSION = 1

#: Relative tolerance matching ``storage.merge_query.DECIMAL_TOLERANCE``:
#: FalkorDB rounds floats to 15 significant digits on client round-trip.
DECIMAL_TOLERANCE = 1e-12

#: System-written node properties that prose attribute cleanup must never touch.
#: Kept in sync with ``core.models._RESERVED_ATTRIBUTE_NAMES`` plus ``type``.
_UNTRACKED_ATTRIBUTE_NAMES: frozenset[str] = frozenset(
    {
        "name",
        "type",
        "description",
        "source_chunk_ids",
        "spans",
        "rel_type",
        "fact",
        "src_name",
        "tgt_name",
        "id",
        "label",
        "description_summarised",
        "description_piece_count",
        "descriptions",
    }
)


def is_trackable_attribute(name: str) -> bool:
    """Return True when ``name`` is a prose attribute safe to record and retract."""
    return bool(name) and name not in _UNTRACKED_ATTRIBUTE_NAMES


def _sanitize_text(value: str) -> str:
    """Strip control chars matching ``GraphStore._sanitize_string``."""
    return "".join(ch for ch in value if ch in "\t\n\r" or unicodedata.category(ch) != "Cc")


def clean_attribute_value(value: Any) -> Any:
    """Normalise an attribute value to match what ``GraphStore._clean_properties`` stores.

    Returns ``None`` when the value is not stored (``None``, non-finite float,
    or a list that becomes empty after filtering to primitives).
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return _sanitize_text(value)
    if isinstance(value, list):
        filtered: list[str | int | float | bool] = []
        for item in value:
            if isinstance(item, bool):
                filtered.append(item)
            elif isinstance(item, int):
                filtered.append(item)
            elif isinstance(item, float):
                if math.isfinite(item):
                    filtered.append(item)
            elif isinstance(item, str):
                filtered.append(_sanitize_text(item))
        return filtered or None
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return _sanitize_text(str(value))


def _canonical_pair(name: str, value: Any) -> str:
    return json.dumps([name, value], sort_keys=True, separators=(",", ":"))


def _exact_value_token(value: Any) -> str:
    """Canonical JSON token for exact deduplication (``True`` != ``1``)."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def attribute_values_match(a: Any, b: Any, *, tolerance: float = DECIMAL_TOLERANCE) -> bool:
    """Return True when two stored/recorded attribute values match.

    Distinguishes booleans from numbers (Python treats ``True == 1``) while
    allowing FalkorDB's 15-significant-digit float rounding.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return (
            math.isfinite(a)
            and math.isfinite(b)
            and math.isclose(a, b, rel_tol=tolerance, abs_tol=0.0)
        )
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            attribute_values_match(x, y, tolerance=tolerance) for x, y in zip(a, b)
        )
    return type(a) is type(b) and a == b


def has_float(value: Any) -> bool:
    """Return True if ``value`` is a float or a list containing a float."""
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return True
    return isinstance(value, list) and any(
        isinstance(item, float) and not isinstance(item, bool) for item in value
    )


def merge_attribute_maps(
    *maps: Mapping[str, Iterable[Any]] | None,
) -> dict[str, list[Any]]:
    """Merge ``{attr_name: [values...]}`` maps, keeping each distinct value once in order."""
    merged: dict[str, list[Any]] = {}
    seen: dict[str, set[str]] = {}
    for mapping in maps:
        if not mapping:
            continue
        for name, values in mapping.items():
            if not is_trackable_attribute(name) or values is None:
                continue
            items = values if isinstance(values, list | tuple | set) else [values]
            for raw in items:
                cleaned = clean_attribute_value(raw)
                if cleaned is None:
                    continue
                token = _exact_value_token(cleaned)
                bucket_seen = seen.setdefault(name, set())
                if token not in bucket_seen:
                    bucket_seen.add(token)
                    merged.setdefault(name, []).append(cleaned)
    return merged


def encode_mention_attributes(attrs: Mapping[str, Iterable[Any]] | None) -> list[str]:
    """Encode ``{attr_name: [values...]}`` into flat canonical JSON strings for storage."""
    merged = merge_attribute_maps(attrs)
    encoded: list[str] = []
    seen: set[str] = set()
    for name, values in merged.items():
        for value in values:
            pair = _canonical_pair(name, value)
            if pair not in seen:
                seen.add(pair)
                encoded.append(pair)
    return encoded


def decode_mention_attributes(raw: Any) -> dict[str, list[Any]]:
    """Decode a stored ``MENTIONED_IN.attributes`` list back into ``{name: [values...]}``."""
    if not isinstance(raw, list):
        return {}
    out: dict[str, list[Any]] = {}
    seen: dict[str, set[str]] = {}
    for entry in raw:
        if not isinstance(entry, str):
            continue
        try:
            parsed = json.loads(entry)
        except (TypeError, ValueError):
            continue
        if not isinstance(parsed, list) or len(parsed) != 2:
            continue
        name, value = parsed
        if not isinstance(name, str) or not is_trackable_attribute(name) or value is None:
            continue
        token = _exact_value_token(value)
        bucket_seen = seen.setdefault(name, set())
        if token not in bucket_seen:
            bucket_seen.add(token)
            out.setdefault(name, []).append(value)
    return out


def fold_encoded_attributes(old: Any, new: Any) -> list[str]:
    """Union two raw encoded attribute lists, preserving order and skipping non-lists."""
    out: list[str] = []
    seen: set[str] = set()
    for side in (old, new):
        if not isinstance(side, list):
            continue
        for entry in side:
            if isinstance(entry, str) and entry not in seen:
                seen.add(entry)
                out.append(entry)
    return out
