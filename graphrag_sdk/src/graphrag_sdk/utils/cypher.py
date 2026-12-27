# GraphRAG SDK — Utils: Cypher Sanitization
# Prevents Cypher injection via label/type interpolation.

from typing import Any


def sanitize_cypher_label(label: str) -> str:
    """Strip backticks to prevent Cypher injection in label/type positions.

    Labels and relationship types are interpolated into Cypher queries
    inside backtick-quoted identifiers (e.g. ``:`Label```). A malicious
    label containing backticks could break out of the identifier and
    inject arbitrary Cypher.

    Args:
        label: The raw label or relationship type string.

    Returns:
        Cleaned label safe for backtick-quoted interpolation.

    Raises:
        ValueError: If the label is empty or whitespace-only after cleaning.
    """
    cleaned = label.strip().replace("`", "")
    if not cleaned:
        raise ValueError(f"Invalid Cypher label: {label!r}")
    return cleaned


def merge_key_value(value: Any) -> Any:
    """A MERGE key value, compared the way FalkorDB compares it.

    Numbers are equal by value (``5`` and ``5.0`` are one key, as are
    ``0`` and ``-0.0``), a boolean is never equal to a number, and a string
    is never equal to either. Python's ``==`` and ``hash`` already treat
    numbers that way, so tagging the kind keeps ``True`` apart from ``1``
    and ``"5"`` apart from ``5`` without splitting ``5`` from ``5.0``.
    Lists and dicts apply the same rules to every item, and dict key order
    does not matter.
    """
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int | float):
        return ("number", value)
    if isinstance(value, str):
        return ("string", value)
    if value is None:
        return ("null",)
    if isinstance(value, dict):
        pairs = [(merge_key_value(k), merge_key_value(v)) for k, v in value.items()]
        return ("dict", tuple(sorted(pairs, key=lambda pair: repr(pair[0]))))
    if isinstance(value, list | tuple):
        return ("list", tuple(merge_key_value(v) for v in value))
    return ("other", str(value))


def not_a_vector(value: str) -> str:
    """Cypher that is true when ``value`` holds no ``Vectorf32``.

    True for a missing embedding and for one written as a list or string: a
    client that reads ``properties(r)`` gets a vector back as a list, and
    writing that back stores a list.
    """
    return f"typeOf({value}) <> 'Vectorf32'"


def cosine_distance(value: str, query_param: str, missing: float) -> str:
    """Cypher for the cosine distance from ``value`` to ``$query_param``.

    ``missing`` when ``value`` is not a vector (see :func:`not_a_vector`):
    ``vec.cosineDistance`` rejects a list or string, and one such row fails
    the whole query. The guard is inside the call, not around it: the 4.x
    engine evaluates every branch of a CASE, so
    ``CASE WHEN <not a vector> THEN missing ELSE vec.cosineDistance(...) END``
    still fails there (measured on 4.22.2; 6.0 skips the branch). A vector of
    another dimension still fails: Cypher cannot read a vector's dimension.
    """
    return (
        f"coalesce(vec.cosineDistance(CASE WHEN typeOf({value}) = 'Vectorf32' "
        f"THEN {value} END, vecf32(${query_param})), {float(missing)})"
    )
