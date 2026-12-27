"""Tests for retrieval/strategies/path_router.py and MultiPath path gating."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from graphrag_sdk.core.exceptions import LatencyBudgetExceededError
from graphrag_sdk.retrieval.strategies import multi_path as mp_module
from graphrag_sdk.retrieval.strategies.multi_path import MultiPathRetrieval
from graphrag_sdk.retrieval.strategies.path_router import (
    RETRIEVAL_PATHS,
    HeuristicPathRouter,
    LLMPathRouter,
    all_paths,
    parse_paths,
)

from .conftest import MockEmbedder, MockLLM

# -- parse_paths / all_paths --


class TestParsePaths:
    def test_parses_comma_separated(self):
        assert parse_paths("relates, chunks") == {"relates", "chunks"}

    def test_parses_mixed_separators_and_case(self):
        assert parse_paths("RELATES\nexpansion  chunks") == {
            "relates",
            "expansion",
            "chunks",
        }

    def test_drops_unknown_tokens(self):
        assert parse_paths("relates, bogus, foo") == {"relates"}

    def test_strips_punctuation(self):
        assert parse_paths("relates, expansion.") == {"relates", "expansion"}
        assert parse_paths("relates; chunks") == {"relates", "chunks"}
        assert parse_paths("[entity_cypher|entity_fulltext]") == {
            "entity_cypher",
            "entity_fulltext",
        }

    def test_empty_input_returns_empty_set(self):
        assert parse_paths("") == set()
        assert parse_paths("   ") == set()

    def test_all_paths_is_full_set(self):
        assert all_paths() == set(RETRIEVAL_PATHS)
        assert len(RETRIEVAL_PATHS) == 5


# -- LLMPathRouter --


class TestLLMPathRouter:
    async def test_returns_parsed_subset(self):
        router = LLMPathRouter(MockLLM(responses=["relates, expansion"]))
        plan = await router.plan("How are Alice and Bob connected?")
        assert plan == {"relates", "expansion"}

    async def test_empty_response_falls_back_to_all(self):
        router = LLMPathRouter(MockLLM(responses=[""]))
        plan = await router.plan("Who is Alice?")
        assert plan == all_paths()

    async def test_garbage_response_falls_back_to_all(self):
        router = LLMPathRouter(MockLLM(responses=["banana, foo, bar"]))
        plan = await router.plan("Who is Alice?")
        assert plan == all_paths()

    async def test_llm_exception_falls_back_to_all(self):
        llm = MagicMock()
        llm.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))
        router = LLMPathRouter(llm)
        plan = await router.plan("Who is Alice?")
        assert plan == all_paths()

    async def test_latency_budget_exceeded_propagates(self):
        llm = MagicMock()
        llm.ainvoke = AsyncMock(side_effect=LatencyBudgetExceededError("slow"))
        router = LLMPathRouter(llm)
        with pytest.raises(LatencyBudgetExceededError):
            await router.plan("Who is Alice?")


# -- HeuristicPathRouter --


class TestHeuristicPathRouter:
    async def test_always_includes_relates_and_chunks(self):
        plan = await HeuristicPathRouter().plan("xyz")
        assert {"relates", "chunks"} <= plan

    async def test_connection_query_adds_expansion(self):
        plan = await HeuristicPathRouter().plan("how are Alice and Bob connected?")
        assert "expansion" in plan

    async def test_none_query_is_tolerated(self):
        plan = await HeuristicPathRouter().plan(None)  # type: ignore[arg-type]
        assert {"relates", "chunks"} <= plan

    async def test_proper_noun_adds_entity_paths(self):
        plan = await HeuristicPathRouter().plan("Tell me about Alice")
        assert {"entity_cypher", "entity_fulltext"} <= plan

    @pytest.mark.parametrize(
        "name", ["José", "Łódź", "Øresund", "Straße", "Đorđe", "Ærø", "Москва", "Αθήνα"]
    )
    async def test_non_ascii_name_adds_entity_paths(self, name):
        """A name is recognized by Unicode case, so letters outside ASCII
        (with or without a decomposition) route like an ASCII name."""
        plan = await HeuristicPathRouter().plan(f"Tell me about {name}")
        assert {"entity_cypher", "entity_fulltext"} <= plan

    @pytest.mark.parametrize("first", ["José", "Łódź"])
    async def test_non_ascii_first_word_is_treated_as_a_name(self, first):
        plan = await HeuristicPathRouter().plan(f"{first} wrote the foreword")
        assert {"entity_cypher", "entity_fulltext"} <= plan

    async def test_accented_question_word_is_not_a_name(self):
        plan = await HeuristicPathRouter().plan("Où est la gare?")
        assert not {"entity_cypher", "entity_fulltext"} & plan


# -- MultiPath gating --


def _make_strategy(router=None):
    graph = MagicMock()
    graph.query_raw = AsyncMock(return_value=MagicMock(result_set=[]))
    vector = MagicMock()
    vector.search_chunks = AsyncMock(return_value=[])
    vector.search_entities = AsyncMock(return_value=[])
    vector.search_relationships = AsyncMock(return_value=[])
    vector.fulltext_search_chunks = AsyncMock(return_value=[])
    vector.fulltext_search_entities = AsyncMock(return_value=[])
    return MultiPathRetrieval(
        graph_store=graph,
        vector_store=vector,
        embedder=MockEmbedder(dimension=8),
        llm=MockLLM(responses=["Alice"]),
        router=router,
    )


class _FixedRouter:
    def __init__(self, paths):
        self._paths = set(paths)

    async def plan(self, query, ctx=None):
        return self._paths


def _record_paths(monkeypatch) -> dict[str, dict]:
    """Replace the four path functions; return {path: kwargs of its call}."""
    called: dict[str, dict] = {}

    async def _relates(*a, **k):
        called["relates"] = k
        return [], {}

    async def _discover(*a, **k):
        called["discover"] = k
        return {}, {}

    async def _expand(*a, **k):
        called["expand"] = k
        return []

    async def _chunks(*a, **k):
        called["chunks"] = k
        return {}, {}, {}

    monkeypatch.setattr(mp_module, "search_relates_edges", _relates)
    monkeypatch.setattr(mp_module, "discover_entities", _discover)
    monkeypatch.setattr(mp_module, "expand_relationships", _expand)
    monkeypatch.setattr(mp_module, "retrieve_chunks", _chunks)
    return called


class TestMultiPathGating:
    async def test_router_prunes_paths(self, monkeypatch):
        calls = {}
        for name in (
            "search_relates_edges",
            "discover_entities",
            "expand_relationships",
            "retrieve_chunks",
        ):
            calls[name] = MagicMock()

        async def _relates(*a, **k):
            calls["search_relates_edges"]()
            return [], {}

        async def _discover(*a, **k):
            calls["discover_entities"]()
            return {}, {}

        async def _expand(*a, **k):
            calls["expand_relationships"]()
            return []

        async def _chunks(*a, **k):
            calls["retrieve_chunks"]()
            return {}, {}, {}

        monkeypatch.setattr(mp_module, "search_relates_edges", _relates)
        monkeypatch.setattr(mp_module, "discover_entities", _discover)
        monkeypatch.setattr(mp_module, "expand_relationships", _expand)
        monkeypatch.setattr(mp_module, "retrieve_chunks", _chunks)

        strategy = _make_strategy(router=_FixedRouter({"relates"}))
        await strategy.search("Who is Alice?")

        assert calls["search_relates_edges"].called
        assert not calls["discover_entities"].called
        assert not calls["expand_relationships"].called
        assert not calls["retrieve_chunks"].called

    async def test_no_router_runs_all_paths(self, monkeypatch):
        called = set()

        async def _relates(*a, **k):
            called.add("relates")
            return [], {}

        async def _discover(*a, **k):
            called.add("discover")
            return {}, {}

        async def _expand(*a, **k):
            called.add("expand")
            return []

        async def _chunks(*a, **k):
            called.add("chunks")
            return {}, {}, {}

        monkeypatch.setattr(mp_module, "search_relates_edges", _relates)
        monkeypatch.setattr(mp_module, "discover_entities", _discover)
        monkeypatch.setattr(mp_module, "expand_relationships", _expand)
        monkeypatch.setattr(mp_module, "retrieve_chunks", _chunks)

        strategy = _make_strategy(router=None)
        await strategy.search("Who is Alice?")

        assert called == {"relates", "discover", "expand", "chunks"}

    async def test_router_failure_falls_back_to_all_paths(self, monkeypatch):
        called = set()

        async def _relates(*a, **k):
            called.add("relates")
            return [], {}

        async def _discover(*a, **k):
            called.add("discover")
            return {}, {}

        async def _expand(*a, **k):
            called.add("expand")
            return []

        async def _chunks(*a, **k):
            called.add("chunks")
            return {}, {}, {}

        monkeypatch.setattr(mp_module, "search_relates_edges", _relates)
        monkeypatch.setattr(mp_module, "discover_entities", _discover)
        monkeypatch.setattr(mp_module, "expand_relationships", _expand)
        monkeypatch.setattr(mp_module, "retrieve_chunks", _chunks)

        class _BoomRouter:
            async def plan(self, query, ctx=None):
                raise RuntimeError("router down")

        strategy = _make_strategy(router=_BoomRouter())
        await strategy.search("Who is Alice?")

        assert called == {"relates", "discover", "expand", "chunks"}

    @pytest.mark.parametrize("paths", [{"bogus"}, set()])
    async def test_unknown_or_empty_plan_runs_all_paths(self, monkeypatch, paths):
        called = _record_paths(monkeypatch)
        await _make_strategy(router=_FixedRouter(paths)).search("Who is Alice?")
        assert set(called) == {"relates", "discover", "expand", "chunks"}
        assert called["discover"]["use_cypher"] and called["discover"]["use_fulltext"]

    async def test_expansion_only_plan_gets_every_entity_seed_path(self, monkeypatch):
        # Cypher discovery matches only LLM-extracted names; fulltext also
        # uses the plain keywords, so expansion still gets seeds when name
        # extraction returns nothing.
        called = _record_paths(monkeypatch)
        await _make_strategy(router=_FixedRouter({"expansion"})).search("Who is Alice?")
        assert set(called) == {"discover", "expand"}
        assert called["discover"]["use_cypher"] is True
        assert called["discover"]["use_fulltext"] is True

    async def test_router_budget_error_propagates(self, monkeypatch):
        called = _record_paths(monkeypatch)

        class _OutOfTimeRouter:
            async def plan(self, query, ctx=None):
                raise LatencyBudgetExceededError("router out of time")

        strategy = _make_strategy(router=_OutOfTimeRouter())
        with pytest.raises(LatencyBudgetExceededError):
            await strategy.search("Who is Alice?")
        assert called == {}


class TestHeuristicRelationshipStems:
    @pytest.mark.parametrize(
        "question",
        [
            "Who is connected to Alice?",
            "List the relationships of Acme",
            "What is linked to the incident?",
            "Show the neighbours of Bob",
            "Which paths lead to Berlin?",
        ],
    )
    async def test_inflected_relationship_words_select_expansion(self, question):
        plan = await HeuristicPathRouter().plan(question)
        assert "expansion" in plan

    async def test_unrelated_question_does_not(self):
        assert "expansion" not in await HeuristicPathRouter().plan("what colour is the sky")


# ── Entity detection ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("question", "entity"),
    [
        ("Who founded IBM?", True),
        ("Microsoft acquired which companies?", True),
        ("who makes the iPhone", True),
        ('find "acme corp" details', True),
        ("tell me about 'big co'", True),
        ("Tell me about Alice", True),
        ("Amazon's revenue", True),
        ("Amazon’s revenue", True),
        ("OpenAI products", True),
        ("who founded GitHub", True),
        ("what's the revenue of acme", False),
        ("What colour is the sky?", False),
        ("How many people work there?", False),
        ("WHAT is weather?", False),
        ("HOW many people?", False),
    ],
)
async def test_router_entity_detection(question, entity):
    plan = await HeuristicPathRouter().plan(question)
    assert ({"entity_cypher", "entity_fulltext"} <= plan) is entity
