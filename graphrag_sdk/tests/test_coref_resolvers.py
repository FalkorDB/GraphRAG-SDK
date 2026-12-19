"""Tests for coref_resolvers.py — pluggable coreference resolution."""

from __future__ import annotations

import pytest

from graphrag_sdk.ingestion.extraction_strategies.coref_resolvers import (
    CorefResolver,
    FastCorefResolver,
    _COREF_PRONOUNS,
    _POSSESSIVE_PRONOUNS,
)


class TestCorefResolverABC:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            CorefResolver()  # type: ignore[abstract]


class TestCorefPronounSets:
    def test_common_pronouns_present(self):
        for p in ["he", "she", "it", "they", "him", "her", "them"]:
            assert p in _COREF_PRONOUNS

    def test_possessives_are_subset_of_pronouns(self):
        assert _POSSESSIVE_PRONOUNS.issubset(_COREF_PRONOUNS)


class TestFastCorefResolver:
    async def test_import_error_message(self):
        """FastCorefResolver raises clear ImportError if fastcoref not installed."""
        try:
            import fastcoref  # noqa: F401

            pytest.skip("fastcoref is installed")
        except ImportError:
            resolver = FastCorefResolver()
            with pytest.raises(ImportError, match="fastcoref"):
                await resolver.resolve("She went to the store.")

    def test_constructor_accepts_model_name(self):
        resolver = FastCorefResolver(model_name="custom-model")
        assert resolver._model_name == "custom-model"


class _FakePrediction:
    def __init__(self, clusters):
        self._clusters = clusters

    def get_clusters(self, as_strings=False):
        return self._clusters


class _FakeModel:
    def __init__(self, clusters):
        self._clusters = clusters

    def predict(self, texts):
        return [_FakePrediction(self._clusters)]


def _resolve(text, mention, pronoun):
    """Resolve `text` with a model that clusters `mention` with `pronoun`."""
    m = text.index(mention)
    p = text.index(pronoun, m + len(mention))
    resolver = FastCorefResolver()
    resolver._model = _FakeModel([[(m, m + len(mention)), (p, p + len(pronoun))]])
    return resolver._resolve_sync(text)


class TestHerPronoun:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Alice arrived. Bob thanked her.", "Alice arrived. Bob thanked Alice."),
            (
                "Alice arrived. Bob thanked her, then left.",
                "Alice arrived. Bob thanked Alice, then left.",
            ),
            ("Alice arrived. Bob thanked her", "Alice arrived. Bob thanked Alice"),
            (
                "Alice arrived. Bob said 'I thanked her'.",
                "Alice arrived. Bob said 'I thanked Alice'.",
            ),
        ],
    )
    def test_object_her_takes_no_possessive(self, text, expected):
        assert _resolve(text, "Alice", "her") == expected

    def test_possessive_her_before_an_opening_quote(self):
        text = 'Alice arrived. Bob met her "best friend".'
        assert (
            _resolve(text, "Alice", "her")
            == 'Alice arrived. Bob met Alice\'s "best friend".'
        )

    def test_closing_double_quote_after_her_takes_no_possessive(self):
        text = 'Alice arrived. Bob thanked her".'
        assert _resolve(text, "Alice", "her") == 'Alice arrived. Bob thanked Alice".'

    @pytest.mark.parametrize(
        "text,expected",
        [
            (
                "Alice arrived. Bob thanked her (again).",
                "Alice arrived. Bob thanked Alice (again).",
            ),
            (
                "Alice arrived. Bob thanked her [twice].",
                "Alice arrived. Bob thanked Alice [twice].",
            ),
            (
                "Alice arrived. Bob thanked her (see note (1)).",
                "Alice arrived. Bob thanked Alice (see note (1)).",
            ),
        ],
    )
    def test_object_her_before_an_opening_bracket(self, text, expected):
        assert _resolve(text, "Alice", "her") == expected

    def test_possessive_her_before_a_parenthetical_noun(self):
        text = "Alice arrived. Bob met her (late) sister."
        assert (
            _resolve(text, "Alice", "her")
            == "Alice arrived. Bob met Alice's (late) sister."
        )

    def test_possessive_her_keeps_possessive(self):
        text = "Alice arrived. Bob met her sister."
        assert _resolve(text, "Alice", "her") == "Alice arrived. Bob met Alice's sister."

    def test_possessive_her_after_name_ending_in_s(self):
        text = "Voss arrived. Bob met her sister."
        assert _resolve(text, "Voss", "her") == "Voss arrived. Bob met Voss' sister."

    def test_hers_stays_possessive_at_clause_end(self):
        text = "Alice arrived. The book is hers."
        assert _resolve(text, "Alice", "hers") == "Alice arrived. The book is Alice's."
