"""Tests for coref_resolvers.py — pluggable coreference resolution."""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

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


class TestLongformerPatch:
    """The SDPA override on LongformerModel lasts only while the model loads (#461)."""

    @staticmethod
    def _install(monkeypatch, *, failures: int) -> tuple[type, list[bool]]:
        """Stub transformers and fastcoref; the first ``failures`` loads raise.

        Returns the Longformer stub and, for each load attempt, whether SDPA
        dispatch was allowed while it ran.
        """

        class LongformerModel:
            def _sdpa_can_dispatch(self, *args: Any, **kwargs: Any) -> bool:
                return True

        attempts: list[bool] = []

        def ling_mess_coref(model_name: str) -> str:
            longformer = sys.modules["transformers"].LongformerModel
            attempts.append(longformer()._sdpa_can_dispatch())
            if len(attempts) <= failures:
                raise RuntimeError(f"load {len(attempts)} failed")
            return f"loaded {model_name}"

        monkeypatch.setitem(
            sys.modules, "transformers", SimpleNamespace(LongformerModel=LongformerModel)
        )
        monkeypatch.setitem(
            sys.modules, "fastcoref", SimpleNamespace(LingMessCoref=ling_mess_coref)
        )
        return LongformerModel, attempts

    def test_patch_is_removed_after_a_successful_load(self, monkeypatch):
        longformer, attempts = self._install(monkeypatch, failures=0)
        original = longformer._sdpa_can_dispatch

        assert FastCorefResolver("m")._load_model() == "loaded m"

        assert attempts == [False]
        assert longformer._sdpa_can_dispatch is original

    def test_fallback_load_runs_without_the_patch(self, monkeypatch):
        longformer, attempts = self._install(monkeypatch, failures=1)
        original = longformer._sdpa_can_dispatch

        assert FastCorefResolver("m")._load_model() == "loaded m"

        assert attempts == [False, True]
        assert longformer._sdpa_can_dispatch is original

    def test_patch_is_removed_when_every_load_fails(self, monkeypatch):
        longformer, attempts = self._install(monkeypatch, failures=2)
        original = longformer._sdpa_can_dispatch

        with pytest.raises(RuntimeError, match="load 2 failed"):
            FastCorefResolver("m")._load_model()

        assert attempts == [False, True]
        assert longformer._sdpa_can_dispatch is original

    def test_inherited_method_is_not_left_on_the_class(self, monkeypatch):
        """Newer transformers define the method on a base class."""
        base, attempts = self._install(monkeypatch, failures=0)
        child = type("LongformerModel", (base,), {})
        sys.modules["transformers"].LongformerModel = child

        FastCorefResolver("m")._load_model()

        assert attempts == [False]
        assert "_sdpa_can_dispatch" not in vars(child)
        assert child._sdpa_can_dispatch is base._sdpa_can_dispatch

    @pytest.mark.parametrize("shared, loads", [(True, 1), (False, 4)])
    def test_concurrent_loads_run_one_at_a_time(self, monkeypatch, shared, loads):
        """Overlapping loads would remove or restore each other's override."""
        longformer, _ = self._install(monkeypatch, failures=0)
        original = longformer._sdpa_can_dispatch
        dispatch_allowed: list[bool] = []
        active = peak = 0

        def slow_load(model_name: str) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            dispatch_allowed.append(longformer()._sdpa_can_dispatch())
            time.sleep(0.05)
            active -= 1
            return f"loaded {model_name}"

        sys.modules["fastcoref"].LingMessCoref = slow_load
        resolver = FastCorefResolver("m")
        start = threading.Barrier(4)

        def load(_: int) -> str:
            start.wait()
            return (resolver if shared else FastCorefResolver("m"))._load_model()

        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(load, range(4))) == ["loaded m"] * 4

        assert peak == 1
        assert dispatch_allowed == [False] * loads
        assert longformer._sdpa_can_dispatch is original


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
