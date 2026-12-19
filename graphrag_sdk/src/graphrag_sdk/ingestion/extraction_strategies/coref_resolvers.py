# GraphRAG SDK — Extraction: Pluggable Coreference Resolvers
# ABC + concrete implementations for coreference resolution
# as an optional pre-processing step in GraphExtraction.

from __future__ import annotations

import asyncio
import logging
import re
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class CorefResolver(ABC):
    """Abstract base for pluggable coreference resolution backends."""

    @abstractmethod
    async def resolve(self, text: str) -> str:
        """Resolve coreferences in text, replacing pronouns with their referents.

        Args:
            text: Input text with potential pronoun references.

        Returns:
            Text with pronouns replaced by their canonical mentions.
        """
        ...


# Pronouns eligible for replacement
_COREF_PRONOUNS: set[str] = {
    "he",
    "she",
    "it",
    "they",
    "we",
    "i",
    "me",
    "him",
    "her",
    "us",
    "them",
    "his",
    "hers",
    "its",
    "their",
    "our",
    "my",
    "this",
    "that",
    "these",
    "those",
    "which",
    "who",
    "whom",
    "what",
}

# Possessive pronouns that need 's appended to replacement
_POSSESSIVE_PRONOUNS: set[str] = {
    "his",
    "her",
    "its",
    "their",
    "our",
    "my",
    "hers",
}

# "her" is a possessive only before a noun. At the end of a sentence or clause
# ("Bob thanked her.") it is the object pronoun and takes no 's.
_AT_CLAUSE_END = re.compile(r"\s*(?:$|[.,;:!?)\]}\u201d\u2019]|[\"'](?!\w))")
# A bracketed aside ends the clause only when a clause end follows it, so
# "thanked her (again)." is an object while "met her (late) sister" keeps the
# possessive. Nested brackets are skipped by counting, not by a regex, so
# "thanked her (see note (1))." is an object too.
_BRACKET_OPENERS = {"(": ")", "[": "]"}


def _after_bracket_group(text: str, start: int) -> int | None:
    """Index just past the balanced bracket group that starts at ``start``."""
    opener = text[start]
    closer = _BRACKET_OPENERS[opener]
    depth = 0
    for pos in range(start, len(text)):
        char = text[pos]
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return pos + 1
    return None


def _ends_clause(text: str, end: int) -> bool:
    """True when a clause end starts at ``end``, a bracketed aside included."""
    if _AT_CLAUSE_END.match(text, end):
        return True
    pos = end
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos < len(text) and text[pos] in _BRACKET_OPENERS:
        after = _after_bracket_group(text, pos)
        if after is not None:
            return _ends_clause(text, after)
    return False


class FastCorefResolver(CorefResolver):
    """Coreference resolution via fastcoref (LingMessCoref).

    Requires: ``pip install graphrag-sdk[fastcoref]``

    Uses character-offset-based replacement (not str.replace) for
    correctness. Processes spans right-to-left to preserve offsets.
    Handles possessive pronoun conversion (e.g. "her" -> "Voss's").
    """

    def __init__(self, model_name: str = "biu-nlp/lingmess-coref") -> None:
        self._model_name = model_name
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from fastcoref import LingMessCoref  # noqa: F811
        except ImportError:
            raise ImportError(
                "fastcoref is required for FastCorefResolver. "
                "Install with: pip install graphrag-sdk[fastcoref]"
            )

        # Longformer compatibility patch for transformers >= 5.0
        try:
            import transformers

            _orig_sdpa = getattr(transformers.LongformerModel, "_sdpa_can_dispatch", None)
            if _orig_sdpa is not None:
                transformers.LongformerModel._sdpa_can_dispatch = lambda self, *a, **k: False
            self._model = LingMessCoref(self._model_name)
            if _orig_sdpa is not None:
                transformers.LongformerModel._sdpa_can_dispatch = _orig_sdpa
        except Exception:
            # Fallback without patching (SDPA dispatch override not supported)
            logger.debug("LongformerModel SDPA patch failed, loading without patch", exc_info=True)
            self._model = LingMessCoref(self._model_name)

        return self._model

    def _resolve_sync(self, text: str) -> str:
        model = self._load_model()
        preds = model.predict(texts=[text])

        clusters = preds[0].get_clusters(as_strings=False)
        if not clusters:
            return text

        # Build list of (start, end, replacement) for pronoun spans
        replacements: list[tuple[int, int, str]] = []

        for cluster in clusters:
            # Find canonical mention: longest non-pronoun span
            canonical = None
            for start, end in cluster:
                mention = text[start:end]
                if mention.lower().strip() not in _COREF_PRONOUNS:
                    if canonical is None or (end - start) > (canonical[1] - canonical[0]):
                        canonical = (start, end)

            if canonical is None:
                continue

            canonical_text = text[canonical[0] : canonical[1]]

            for start, end in cluster:
                mention = text[start:end]
                mention_lower = mention.lower().strip()

                # Only replace pronouns, skip noun phrases
                if mention_lower not in _COREF_PRONOUNS:
                    continue

                # Handle possessive: "her" -> "Voss's"
                if mention_lower in _POSSESSIVE_PRONOUNS and not (
                    mention_lower == "her" and _ends_clause(text, end)
                ):
                    if canonical_text.endswith("s"):
                        replacement = f"{canonical_text}'"
                    else:
                        replacement = f"{canonical_text}'s"
                else:
                    replacement = canonical_text

                replacements.append((start, end, replacement))

        if not replacements:
            return text

        # Sort right-to-left to preserve earlier offsets
        replacements.sort(key=lambda x: x[0], reverse=True)

        result = text
        for start, end, replacement in replacements:
            result = result[:start] + replacement + result[end:]

        return result

    async def resolve(self, text: str) -> str:
        return await asyncio.to_thread(self._resolve_sync, text)
