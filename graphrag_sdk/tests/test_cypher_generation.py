"""Tests for cypher_generation module."""

from __future__ import annotations

import time

import pytest

from graphrag_sdk.retrieval.strategies.cypher_generation import (
    extract_cypher,
    validate_cypher,
    _sanitize_cypher,
)


# ── extract_cypher ────────────────────────────────────────────────


class TestExtractCypher:
    def test_extracts_from_labeled_code_block(self):
        text = "```cypher\nMATCH (n) RETURN n\n```"
        assert extract_cypher(text) == "MATCH (n) RETURN n"

    def test_extracts_from_unlabeled_code_block(self):
        text = "```\nMATCH (n) RETURN n\n```"
        assert extract_cypher(text) == "MATCH (n) RETURN n"

    def test_extracts_raw_cypher(self):
        text = "MATCH (n:Person) RETURN n.name LIMIT 10"
        assert extract_cypher(text) == text

    def test_returns_empty_for_non_cypher(self):
        assert extract_cypher("Just some plain text") == ""

    def test_returns_empty_for_empty_input(self):
        assert extract_cypher("") == ""
        assert extract_cypher(None) == ""

    def test_extracts_from_block_with_surrounding_text(self):
        text = "Here is the query:\n```cypher\nMATCH (p:Person) RETURN p.name\n```\nDone."
        assert extract_cypher(text) == "MATCH (p:Person) RETURN p.name"


# ── validate_cypher ───────────────────────────────────────────────


class TestValidateCypher:
    def test_valid_query_passes(self):
        assert validate_cypher("MATCH (n:Person) RETURN n.name LIMIT 10") == []

    def test_rejects_empty(self):
        errors = validate_cypher("")
        assert any("Empty" in e for e in errors)

    def test_rejects_write_operations(self):
        for keyword in ["CREATE", "DELETE", "SET", "MERGE", "REMOVE"]:
            cypher = f"MATCH (n) {keyword} (m) RETURN n"
            errors = validate_cypher(cypher)
            assert any("Write" in e or "read-only" in e.lower() for e in errors), (
                f"{keyword} should be rejected"
            )

    def test_rejects_missing_return(self):
        errors = validate_cypher("MATCH (n:Person) WHERE n.name = 'Alice'")
        assert any("RETURN" in e for e in errors)

    def test_rejects_unknown_labels(self):
        errors = validate_cypher("MATCH (n:Spaceship) RETURN n.name")
        assert any("Unknown label: Spaceship" in e for e in errors)

    def test_accepts_known_labels(self):
        for label in [
            "Person",
            "Organization",
            "Technology",
            "Location",
            "__Entity__",
            "Chunk",
            "Document",
        ]:
            assert validate_cypher(f"MATCH (n:{label}) RETURN n.name") == []

    def test_rejects_call_procedures(self):
        errors = validate_cypher("CALL db.labels() YIELD label RETURN label")
        assert any("CALL" in e for e in errors)

    def test_rejects_load_csv(self):
        errors = validate_cypher("LOAD CSV FROM 'file:///data.csv' AS row RETURN row")
        assert any("LOAD CSV" in e for e in errors)

    def test_rejects_multi_statement(self):
        errors = validate_cypher("MATCH (n) RETURN n; MATCH (m) DELETE m")
        assert any("Multiple" in e or "statement" in e.lower() for e in errors)

    def test_must_start_with_read_keyword(self):
        errors = validate_cypher("CREATE (n:Person) RETURN n")
        assert any("must start with" in e.lower() for e in errors)

    def test_strips_comments_before_validation(self):
        # Write keyword hidden in a comment should not trigger rejection
        cypher = "// CREATE is not allowed\nMATCH (n:Person) RETURN n.name"
        assert validate_cypher(cypher) == []

    @pytest.mark.parametrize(
        "cypher",
        [
            "MATCH (n) SET/**/n.name = 'x' RETURN count(n)",
            "MATCH (n) REMOVE/**/n.name RETURN count(n)",
            "MATCH (n) DETACH/**/DELETE/**/n RETURN count(n)",
            # '//' in a string is no comment: FalkorDB runs the SET after it.
            "MATCH (n) WHERE n.name <> '//' SET n.name = 'x'\nRETURN count(n)",
            "MATCH (n) WHERE n.name = 'it\\'s //' SET n.name = 'x'\nRETURN count(n)",
        ],
    )
    def test_rejects_writes_hidden_by_comments_or_strings(self, cypher):
        assert any("Write" in e for e in validate_cypher(cypher))

    def test_text_in_strings_is_not_read_as_cypher(self):
        cypher = (
            "MATCH (n:Person) WHERE n.name IN ['a;b', 'CALL x', '/* (m:Spaceship)'] RETURN n.name"
        )
        assert validate_cypher(cypher) == []

    @pytest.mark.parametrize(
        "cypher",
        [
            "MATCH (n) RETURN n, ' SET n.x = 1",
            'MATCH (n) RETURN n, "x',
            "MATCH (n) WHERE n.name = 'a\\' RETURN n",
            "MATCH (n) RETURN n.`a b",
            "MATCH (n) RETURN n /* note",
        ],
    )
    def test_reports_an_unclosed_string_name_or_comment(self, cypher):
        assert "Unclosed string, backticked name or /* comment" in validate_cypher(cypher)

    def test_closed_ones_are_not_reported(self):
        cypher = "MATCH (n) WHERE n.name = 'it\\'s' AND n.p = 'a\\\\' RETURN n.`a b` // '"
        assert validate_cypher(cypher) == []

    def test_an_unclosed_string_is_read_in_linear_time(self):
        # Each escaped quote used to be a new start for the string pattern:
        # 31 KB of them took about 2 s, and 200 KB would take over a minute.
        import time

        cypher = "WITH '" + "\\'" * 100_000 + " AS v RETURN v"
        start = time.perf_counter()
        errors = validate_cypher(cypher)
        assert time.perf_counter() - start < 1.0
        assert "Unclosed string, backticked name or /* comment" in errors

    def test_optional_match_allowed(self):
        cypher = "OPTIONAL MATCH (n:Person)-[:RELATES]-(m) RETURN n.name, m.name"
        assert validate_cypher(cypher) == []

    def test_unwind_allowed(self):
        cypher = "UNWIND [1,2,3] AS x MATCH (n) WHERE id(n)=x RETURN n"
        assert validate_cypher(cypher) == []

    def test_with_allowed(self):
        cypher = "WITH 'Alice' AS name MATCH (n:Person) WHERE n.name = name RETURN n"
        assert validate_cypher(cypher) == []


# ── _sanitize_cypher ──────────────────────────────────────────────


class TestSanitizeCypher:
    def test_adds_limit_when_missing(self):
        result = _sanitize_cypher("MATCH (n) RETURN n")
        assert "LIMIT" in result

    def test_keeps_existing_limit(self):
        cypher = "MATCH (n) RETURN n LIMIT 10"
        result = _sanitize_cypher(cypher)
        assert result.count("LIMIT") == 1

    def test_removes_shortest_path(self):
        cypher = "MATCH path = shortestPath((a)-[*]-(b)) RETURN path"
        result = _sanitize_cypher(cypher)
        assert "shortestPath" not in result

    def test_removes_all_shortest_paths(self):
        cypher = "MATCH p = allShortestPaths((a)-[*]-(b)) RETURN p"
        result = _sanitize_cypher(cypher)
        assert "allShortestPaths" not in result

    def test_removes_path_assignment(self):
        cypher = "MATCH path = (a)-[:RELATES]->(b) RETURN a, b"
        result = _sanitize_cypher(cypher)
        assert "path =" not in result and "path=" not in result

    def test_strings_and_comments_are_kept_as_written(self):
        cypher = (
            "MATCH (n:Person) WHERE n.name = 'CALL shortestPath(' "
            'AND n.motto = "path = joy" RETURN n.name // shortestPath('
        )
        assert _sanitize_cypher(cypher) == cypher + "\nLIMIT 25"

    def test_a_property_named_path_is_kept(self):
        cypher = "MATCH (d:Document) WHERE d.path = 'a.md' RETURN d.path LIMIT 5"
        assert _sanitize_cypher(cypher) == cypher

    @pytest.mark.parametrize(
        ("cypher", "expected"),
        [
            ("MATCH (n) RETURN n;", "MATCH (n) RETURN n"),
            ("MATCH (n) RETURN n ; ;\n", "MATCH (n) RETURN n"),
            ("MATCH (n) RETURN n; // LIMIT requested", "MATCH (n) RETURN n // LIMIT requested"),
            ("MATCH (n) RETURN n; /* a; */ // b;", "MATCH (n) RETURN n /* a; */ // b;"),
            ("MATCH (n) RETURN n.`a;`; // x", "MATCH (n) RETURN n.`a;` // x"),
            ("MATCH (n) RETURN 'a;' // x", "MATCH (n) RETURN 'a;' // x"),
        ],
    )
    def test_a_final_semicolon_goes_before_limit_is_added(self, cypher, expected):
        assert _sanitize_cypher(cypher) == expected + "\nLIMIT 25"

    def test_limit_in_a_string_or_comment_is_no_limit(self):
        cypher = "MATCH (n:Person) WHERE n.note = 'no LIMIT' RETURN n.name // LIMIT"
        assert _sanitize_cypher(cypher) == cypher + "\nLIMIT 25"

    def test_an_alias_named_limit_is_no_limit(self):
        cypher = "MATCH (n:Person) RETURN n.name AS `LIMIT`"
        assert _sanitize_cypher(cypher) == cypher + "\nLIMIT 25"

    @pytest.mark.parametrize(
        "cypher",
        [
            "MATCH (n:Person) RETURN n.limit AS cap",
            "MATCH (n:Person) RETURN n . limit AS cap",
            "MATCH (n:Person) RETURN n {.limit} AS m",
            "MATCH (n:Person) RETURN {limit: n.name} AS m",
            "MATCH (n:Limit) RETURN n.name AS name",
            "MATCH (n:Person)-[:LIMIT]->(m) RETURN m.name AS name",
            "MATCH (n:Person)-[:KNOWS|LIMIT]->(m) RETURN m.name AS name",
            "MATCH (n:Person)-[:KNOWS | LIMIT]->(m) RETURN m.name AS name",
        ],
    )
    def test_a_name_spelled_limit_is_no_limit(self, cypher):
        assert _sanitize_cypher(cypher) == cypher + "\nLIMIT 25"

    @pytest.mark.parametrize(
        "cypher",
        [
            "MATCH (n) RETURN n.`name` LIMIT 900",
            "MATCH (n) RETURN n.`name`LIMIT 900",
            "MATCH (n) WHERE n.x = 'a' RETURN n.x LIMIT 900",
        ],
    )
    def test_a_limit_after_a_quoted_name_or_string_is_capped(self, cypher):
        assert _sanitize_cypher(cypher) == cypher.replace("900", "25")

    def test_a_property_named_limit_leaves_the_final_limit_capped(self):
        cypher = "MATCH (n) RETURN n.limit AS cap ORDER BY n.limit LIMIT 900"
        assert _sanitize_cypher(cypher) == cypher.replace("900", "25")

    @pytest.mark.parametrize(
        ("cypher", "expected"),
        [
            ("MATCH (n) RETURN n LIMIT 1000000", "MATCH (n) RETURN n LIMIT 25"),
            (
                "MATCH (n) RETURN n SKIP 5 LIMIT 500 // all",
                "MATCH (n) RETURN n SKIP 5 LIMIT 25 // all",
            ),
            ("MATCH (n) RETURN n\nlimit\n99;", "MATCH (n) RETURN n\nlimit\n25;"),
            ("MATCH (n) RETURN n LIMIT 25", "MATCH (n) RETURN n LIMIT 25"),
            ("MATCH (n) RETURN n LIMIT 3", "MATCH (n) RETURN n LIMIT 3"),
        ],
    )
    def test_a_final_limit_above_the_cap_is_lowered(self, cypher, expected):
        assert _sanitize_cypher(cypher) == expected

    def test_an_inner_limit_does_not_limit_the_rows_returned(self):
        cypher = "MATCH (n) WITH n LIMIT 5 MATCH (n)--(m) RETURN m.name AS name"
        assert _sanitize_cypher(cypher) == cypher + "\nLIMIT 25"

    def test_the_cap_can_be_raised(self):
        assert _sanitize_cypher("MATCH (n) RETURN n LIMIT 80", 50) == "MATCH (n) RETURN n LIMIT 50"
        assert _sanitize_cypher("MATCH (n) RETURN n", 50) == "MATCH (n) RETURN n\nLIMIT 50"


class TestBoundedQueries:
    """validate_cypher refuses a query whose work can't be bounded before it
    runs, so the model is asked again."""

    @pytest.mark.parametrize(
        "limit",
        [
            "LIMIT $n",
            "LIMIT toInteger('5')",
            "LIMIT 10 * 1000",
            "LIMIT 2 + 3",
            "LIMIT 10.5",
            "LIMIT",
        ],
    )
    def test_a_limit_must_be_a_whole_number(self, limit):
        errors = validate_cypher(f"MATCH (n:Person) RETURN n.name AS name {limit}")
        assert any("whole number" in e for e in errors)

    def test_an_alias_named_limit_is_not_a_limit(self):
        assert validate_cypher("MATCH (n:Person) RETURN n.name AS `LIMIT`") == []

    @pytest.mark.parametrize(
        "cypher",
        [
            "MATCH (n:Person) RETURN n.limit AS cap LIMIT 10",
            "MATCH (n:Person) WHERE n.limit > 3 RETURN n {.limit} AS m",
            "MATCH (n:Person) RETURN {limit: n.name, union: 1} AS m",
            "MATCH (n:Person) WHERE n.union = 'x' RETURN n.name AS name",
            "MATCH (n:Person)-[:KNOWS|LIMIT]->(m:Person) RETURN m.name AS name",
            "MATCH (n:Person)-[:KNOWS | UNION]->(m:Person) RETURN m.name AS name",
            "MATCH (n:Person)-[r:KNOWS|WITH]->(m:Person) RETURN m.name AS name LIMIT 5",
        ],
    )
    def test_a_property_or_key_spelled_like_a_clause_is_allowed(self, cypher):
        assert validate_cypher(cypher) == []

    @pytest.mark.parametrize(
        "cypher",
        [
            "MATCH (n:Person) RETURN n.`name` UNION ALL MATCH (m:Person) RETURN m.`name` LIMIT 25",
            "MATCH (n:Person) RETURN n.`name`UNION MATCH (m:Person) RETURN m.name LIMIT 25",
            "MATCH (n:Person) WHERE n.x = 'a' RETURN 'b' UNION MATCH (m:Person) RETURN 'c'",
        ],
    )
    def test_a_union_after_a_quoted_name_or_string_is_refused(self, cypher):
        assert any("UNION" in e for e in validate_cypher(cypher))

    @pytest.mark.parametrize("union", ["UNION", "UNION ALL", "union all"])
    def test_a_union_is_refused(self, union):
        # Its final LIMIT would bound only the last part.
        cypher = (
            f"MATCH (n:Person) RETURN n.name AS name {union} "
            "MATCH (m:Organization) RETURN m.name AS name LIMIT 25"
        )
        assert any("UNION" in e for e in validate_cypher(cypher))

    @pytest.mark.parametrize(
        "pattern",
        [
            "-[*]-",
            "-[:RELATES*]->",
            "<-[r*2..]-",
            "-[*1..9]-",
            "-[*6]-",
            "-[ * ]-",
            "-[r:RELATES|MENTIONED_IN *1..9]-",
            "-[:`RELATES`*]-",
            "-[r:RELATES*1..9 {k: [1]}]->",
            "-[r*]-(c:Person)-[s*1..3]-",
            "-[r * 9]-",
            "-[ r : RELATES * 1 .. 9 ]->",
            "-[r*1..9{k: 1}]-",
            "-[r* ]-",
            "-[r*1 .. ]-",
            "-[r$x*1..9]->",  # a name FalkorDB 4.x accepts
            "-[*1..0x9]->",  # bounds the check cannot read are refused
            "-[*0x2]->",
            "-[*..$n]->",
            "-[*1..07]->",
            "-[r:RELATES* {k: {x: 1}}]->",  # a map in the properties
            "-[*1..9 { k : 1 } ]-",
        ],
    )
    def test_a_path_needs_a_small_upper_bound(self, pattern):
        errors = validate_cypher(f"MATCH (a:Person){pattern}(b:Person) RETURN b.name AS name")
        assert any("upper bound" in e for e in errors)

    @pytest.mark.parametrize("pattern", ["-[*1..3]-", "-[*3]-", "-[:RELATES*..5]->", "-[r]-"])
    def test_a_bounded_path_is_allowed(self, pattern):
        cypher = f"MATCH (a:Person){pattern}(b:Person) RETURN b.name AS name"
        assert validate_cypher(cypher) == []

    @pytest.mark.parametrize(
        "cypher",
        [
            "MATCH (n:Person) RETURN n.total - [x IN n.vals | x * 10][0] AS d",
            "MATCH (n:Person) RETURN size(n.vals) -[x IN n.vals | x * 9][0] AS d",
            "MATCH (a:Person)-[r:RELATES {w: 2 * 9}]->(b:Person) RETURN b.name AS name",
            "MATCH (n:Person) WITH n, 3 AS k RETURN n.total -[k * 9][0] AS d",
            # A map is an operand: its "}" is not followed by the "]-" of properties.
            "MATCH (n:Person) RETURN n.total - [n.w * {k: 2}.k][0] AS d",
            "MATCH (n:Person) RETURN n.total -[n.w * {a: {b: 9}}.a.b][0] AS d",
            "MATCH (n:Person) RETURN n.total - [n.w * {k: [1]}.k[0]][0] AS d",
        ],
    )
    def test_arithmetic_in_brackets_is_not_a_path(self, cypher):
        assert validate_cypher(cypher) == []

    @pytest.mark.parametrize("pattern", ["-[r$x*1..3]->", "-[*1..04]->", "-[r:A|B *2]->"])
    def test_a_short_path_with_any_name_is_allowed(self, pattern):
        cypher = f"MATCH (a:Person){pattern}(b:Person) RETURN b.name AS name"
        assert validate_cypher(cypher) == []

    @pytest.mark.parametrize("marker", ["*", "*1..9", "*7"])
    def test_a_path_in_a_pattern_comprehension_needs_a_bound(self, marker):
        cypher = f"MATCH (a:Person) RETURN 1 - [(a)-[{marker}]->(b) | 1][0] AS n"
        errors = validate_cypher(cypher)
        assert any(f"pattern -[{marker}] needs an upper bound" in e for e in errors), errors
        assert validate_cypher(cypher.replace(marker, "*1..3")) == []

    def test_the_refused_pattern_is_quoted_as_written(self):
        cypher = "MATCH (a:Person)-[:`RELATES`*1..9 {k: 1}]-(b:Person) RETURN b.name AS name"
        assert any("pattern -[:`RELATES`*1..9] needs" in e for e in validate_cypher(cypher))

    @pytest.mark.parametrize(
        "tail",
        [
            "-[" + " " * 50_000 + "x]-(b:Person)",  # a long run in one pair
            "-[" * 25_000,  # brackets never closed
            "-[r*" + " " * 50_000 + "x]-(b:Person)",  # whitespace after the star
            "-[r*1" + " " * 50_000 + "x]-(b:Person)",
            "-[r*1.." + " " * 50_000 + "x]-(b:Person)",
            "-[:A" + " " * 50_000 + "x]-(b:Person)",
            "- [(a)" * 10_000,  # comprehensions never closed
            "-[x*{" * 20_000,  # maps never closed
            "-[x*{" * 20_000 + "}" * 20_000,  # each closing at the end
        ],
    )
    def test_relationship_brackets_are_read_in_linear_time(self, tail):
        start = time.perf_counter()
        validate_cypher(f"MATCH (a:Person){tail} RETURN a.name AS name")
        assert time.perf_counter() - start < 2  # seconds to hours when not linear

    def test_a_star_outside_a_relationship_is_not_a_path(self):
        cypher = (
            "MATCH (a:Person) WHERE a.note = '-[*]-' "
            "RETURN [x IN range(1, 3) | x * 2] AS xs, count(*) AS n"
        )
        assert validate_cypher(cypher) == []


# ── execute_cypher_retrieval ──────────────────────────────────────


class TestExecuteCypherRetrieval:
    async def test_budget_exhaustion_propagates_before_generation(self):
        """Latency budget exhaustion should not be swallowed as generation failure."""
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.core.context import Context
        from graphrag_sdk.core.exceptions import LatencyBudgetExceededError
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock()
        mock_graph = MagicMock()

        with pytest.raises(LatencyBudgetExceededError, match="Cypher generation LLM call"):
            await execute_cypher_retrieval(
                mock_graph,
                mock_llm,
                "test?",
                ctx=Context(latency_budget_ms=0.0),
            )
        mock_llm.ainvoke.assert_not_awaited()

    async def test_budget_exhaustion_propagates_before_execution(self):
        """Budget expiry during generation should block the Cypher DB query."""
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.core.context import Context
        from graphrag_sdk.core.exceptions import LatencyBudgetExceededError
        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        ctx = Context(latency_budget_ms=1000.0)

        async def generate_and_exhaust(*args, **kwargs):
            ctx.latency_budget_ms = 0.0
            return LLMResponse(content="```cypher\nMATCH (n:Person) RETURN n.name LIMIT 10\n```")

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(side_effect=generate_and_exhaust)
        mock_graph = MagicMock()
        mock_graph.query_raw = AsyncMock()

        with pytest.raises(LatencyBudgetExceededError, match="Cypher execution"):
            await execute_cypher_retrieval(mock_graph, mock_llm, "test?", ctx=ctx)
        mock_graph.query_raw.assert_not_awaited()

    async def test_returns_empty_on_generation_failure(self):
        """When LLM returns garbage, should return empty results."""
        from unittest.mock import AsyncMock, MagicMock
        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(return_value=LLMResponse(content="I don't know"))
        mock_graph = MagicMock()

        facts, entities = await execute_cypher_retrieval(mock_graph, mock_llm, "test?")
        assert facts == []
        assert entities == {}

    async def test_returns_empty_on_execution_error(self):
        """When Cypher execution fails, should return empty results."""
        from unittest.mock import AsyncMock, MagicMock
        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=LLMResponse(content="```cypher\nMATCH (n:Person) RETURN n.name\n```")
        )
        mock_graph = MagicMock()
        mock_graph.query_raw = AsyncMock(side_effect=Exception("connection error"))

        facts, entities = await execute_cypher_retrieval(mock_graph, mock_llm, "test?")
        assert facts == []
        assert entities == {}

    async def test_generated_query_runs_read_only(self):
        """FalkorDB, not the text check, refuses a write the model wrote."""
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=LLMResponse(content="```cypher\nMATCH (n:Person) RETURN n.name\n```")
        )
        mock_graph = MagicMock()
        mock_graph.query_raw = AsyncMock(return_value=MagicMock(result_set=[]))

        await execute_cypher_retrieval(mock_graph, mock_llm, "test?")
        assert mock_graph.query_raw.await_args.kwargs == {"read_only": True, "timeout": 10_000}

    @pytest.mark.parametrize(
        ("own", "expected"), [(3_000, 3_000), (None, 10_000), (60_000, 10_000), (0, 10_000)]
    )
    async def test_a_generated_query_runs_for_at_most_ten_seconds(self, own, expected):
        """The connection's own timeout, capped: also when it sets none."""
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        llm = MagicMock()
        llm.ainvoke = AsyncMock(
            return_value=LLMResponse(content="MATCH (n:Person) RETURN n.name AS name")
        )
        graph = SimpleNamespace(
            _conn=SimpleNamespace(config=SimpleNamespace(query_timeout_ms=own)),
            query_raw=AsyncMock(return_value=MagicMock(result_set=[])),
        )
        await execute_cypher_retrieval(graph, llm, "Who?")
        assert graph.query_raw.await_args.kwargs["timeout"] == expected

    async def test_max_rows_reaches_the_query(self):
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        llm = MagicMock()
        llm.ainvoke = AsyncMock(
            return_value=LLMResponse(content="MATCH (n:Person) RETURN n.name AS name LIMIT 900")
        )
        graph = MagicMock()
        graph.query_raw = AsyncMock(return_value=MagicMock(result_set=[]))
        await execute_cypher_retrieval(graph, llm, "Who?", max_rows=60)
        assert graph.query_raw.await_args.args[0].endswith("LIMIT 60")

    async def test_a_generated_query_keeps_its_string_values(self):
        """A value that looks like Cypher is searched for as the model wrote it."""
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.retrieval.strategies.cypher_generation import generate_cypher

        cypher = "MATCH (n:Person) WHERE n.name = 'CALL shortestPath(' RETURN n.name"
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(return_value=LLMResponse(content=f"```cypher\n{cypher}\n```"))

        assert await generate_cypher(mock_llm, "q") == cypher + "\nLIMIT 25"

    async def test_parses_result_rows(self):
        """Successful execution should parse rows into facts and entities."""
        from unittest.mock import AsyncMock, MagicMock
        from graphrag_sdk.core.models import LLMResponse
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=LLMResponse(content="```cypher\nMATCH (n:Person) RETURN n.name\n```")
        )
        result_mock = MagicMock()
        result_mock.result_set = [["Alice"], ["Bob"]]
        resolved = MagicMock()
        # Only Alice is an entity in the graph; names resolve to real ids.
        resolved.result_set = [["alice__person", "Alice", "An engineer."]]
        mock_graph = MagicMock()
        mock_graph.query_raw = AsyncMock(side_effect=[result_mock, resolved])

        facts, entities = await execute_cypher_retrieval(mock_graph, mock_llm, "test?")
        assert len(facts) == 2
        assert "Alice" in facts[0]
        assert entities == {"alice__person": {"name": "Alice", "description": "An engineer."}}
        resolve_cypher, resolve_params = mock_graph.query_raw.call_args_list[1][0]
        assert "e.aliases" in resolve_cypher
        assert resolve_params == {"names": ["Alice", "Bob"]}


# ── Schema-aware prompt + validator ──────────────────────────────


class TestRenderSchemaBlock:
    def test_open_schema_falls_back_to_historic_labels(self):
        from graphrag_sdk.core.models import Ontology
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            render_ontology_block,
        )

        block = render_ontology_block(Ontology())
        assert "- Person" in block
        assert "name (STRING)" in block
        assert "rel_type (STRING)" in block

    def test_schema_block_includes_declared_attributes(self):
        from graphrag_sdk.core.models import (
            Entity,
            Ontology,
            Attribute,
            Relation,
        )
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            render_ontology_block,
        )

        s = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[Attribute(name="age", type="INTEGER", description="years")],
                ),
                Entity(label="Company"),
            ],
            relations=[
                Relation(
                    label="WORKS_AT",
                    patterns=[("Person", "Company")],
                    properties=[Attribute(name="since", type="DATE")],
                ),
            ],
        )
        block = render_ontology_block(s)
        assert "age (INTEGER)" in block
        assert "since (DATE)" in block
        assert "WORKS_AT" in block

    def test_a_relation_shows_the_labels_it_connects(self):
        # Every edge is RELATES, so without its declared patterns the model
        # guesses the far label, and a valid query returns no rows (#412).
        from graphrag_sdk.core.models import Entity, Ontology, Relation
        from graphrag_sdk.retrieval.strategies.cypher_generation import render_ontology_block

        s = Ontology(
            entities=[Entity(label="Person"), Entity(label="Department"), Entity(label="Team")],
            relations=[
                Relation(label="HAS_ROLE", patterns=[("Person", "Department"), ("Person", "Team")]),
                Relation(label="KNOWS"),
            ],
        )
        block = render_ontology_block(s)
        assert "      - HAS_ROLE: (:Person)->(:Department), (:Person)->(:Team)\n" in block
        assert "      - KNOWS\n" in block  # no patterns: any labels
        assert (
            "For example: `MATCH (a:Person)-[r:RELATES]->(b:Department) "
            "WHERE r.rel_type = 'HAS_ROLE'`"
        ) in block

    def test_a_label_that_is_no_plain_identifier_is_quoted(self):
        # Labels are not restricted, and the SDK writes them backtick-quoted:
        # `(:Sales Team)` would teach invalid syntax. The example, itself in
        # backticks with the relation as a string literal, takes a pattern
        # that needs no quoting, and is left out when there is none.
        from graphrag_sdk.core.models import Entity, Ontology, Relation
        from graphrag_sdk.retrieval.strategies.cypher_generation import render_ontology_block

        people = [Entity(label="Person"), Entity(label="Sales Team")]
        block = render_ontology_block(
            Ontology(
                entities=people,
                relations=[
                    Relation(label="MEMBER_OF", patterns=[("Person", "Sales Team")]),
                    Relation(label="KNOWS", patterns=[("Person", "Person")]),
                ],
            )
        )
        assert "      - MEMBER_OF: (:Person)->(:`Sales Team`)\n" in block
        assert "For example: `MATCH (a:Person)-[r:RELATES]->(b:Person) " in block

        block = render_ontology_block(
            Ontology(
                entities=people,
                relations=[Relation(label="MEMBER_OF", patterns=[("Person", "Sales Team")])],
            )
        )
        assert "(:Person)->(:`Sales Team`)" in block
        assert "For example" not in block

    def test_a_pattern_with_an_endpoint_that_names_no_label_is_left_out(self):
        # Relation accepts a blank endpoint or one of only backticks; quoting
        # either would raise and fail the whole prompt, so only the valid
        # patterns are shown.
        from graphrag_sdk.core.models import Entity, Ontology, Relation
        from graphrag_sdk.retrieval.strategies.cypher_generation import build_ontology_prompt

        prompt = build_ontology_prompt(
            Ontology(
                entities=[Entity(label="Person"), Entity(label="Sales Team")],
                relations=[
                    Relation(
                        label="MEMBER_OF", patterns=[(" ", "Person"), ("Person", "Sales Team")]
                    ),
                    Relation(label="KNOWS", patterns=[("", "Person"), ("Person", "``")]),
                ],
            ),
            "List every person.",
        )
        assert "      - MEMBER_OF: (:Person)->(:`Sales Team`)\n" in prompt
        assert "      - KNOWS\n" in prompt

    def test_relations_without_patterns_keep_the_one_line_list(self):
        from graphrag_sdk.core.models import Entity, Ontology, Relation
        from graphrag_sdk.retrieval.strategies.cypher_generation import render_ontology_block

        s = Ontology(
            entities=[Entity(label="Person")],
            relations=[Relation(label="KNOWS"), Relation(label="LIKES")],
        )
        block = render_ontology_block(s)
        assert "Allowed `rel_type` values: KNOWS, LIKES" in block
        assert "For example" not in block


class TestBuildSchemaPrompt:
    def test_includes_question_and_schema(self):
        from graphrag_sdk.core.models import (
            Entity,
            Ontology,
            Attribute,
        )
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            build_ontology_prompt,
        )

        s = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[Attribute(name="age", type="INTEGER")],
                )
            ]
        )
        prompt = build_ontology_prompt(s, "Who is older than 30?")
        assert "Who is older than 30?" in prompt
        assert "age (INTEGER)" in prompt
        assert ".age" in prompt  # synthesized numeric-filter example

    def test_rows_are_not_steered_to_the_entity_description(self):
        # An entity's description sums up every passage that mentions it, so
        # a lookup row carrying it reads as off-topic evidence (issue #414).
        # The prompt asks for it only when the question asks what the entity
        # is, and no example returns it.
        import re

        from graphrag_sdk.retrieval.strategies.cypher_generation import build_ontology_prompt

        prompt = build_ontology_prompt(None, "List every person in the finance team.")
        assert "`description` only when the question asks what the entity is" in prompt
        assert not re.findall(r"RETURN[^\n`]*\b\w+\.description\b", prompt)

    def test_the_query_bounds_are_stated_before_the_first_attempt(self):
        # validate_cypher refuses a query past them: stated up front, the model
        # does not spend a retry learning them, and no example breaks them.
        import re

        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            MAX_GENERATED_HOPS,
            build_ontology_prompt,
        )

        prompt = build_ontology_prompt(None, "Who works with Alice?")
        flat = " ".join(prompt.split())
        assert "A LIMIT must be a whole number, never a parameter or an expression" in flat
        assert "Do not use UNION" in flat
        assert f"upper bound of at most {MAX_GENERATED_HOPS} hops" in flat
        examples = re.findall(r"```cypher\n(.*?)```", prompt, re.DOTALL)
        assert examples
        for example in examples:
            assert validate_cypher(example) == [], example


class TestValidateCypherWithSchema:
    def test_unknown_label_flagged_when_schema_provided(self):
        from graphrag_sdk.core.models import Entity, Ontology

        s = Ontology(entities=[Entity(label="Person")])
        errors = validate_cypher("MATCH (x:Bogus) RETURN x LIMIT 10", s)
        assert any("Unknown label: Bogus" in e for e in errors)

    def test_declared_label_accepted(self):
        from graphrag_sdk.core.models import Entity, Ontology

        s = Ontology(entities=[Entity(label="Customer")])
        errors = validate_cypher("MATCH (c:Customer) RETURN c.name LIMIT 10", s)
        assert errors == []

    def test_no_schema_falls_back_to_historic_labels(self):
        errors = validate_cypher("MATCH (p:Person) RETURN p LIMIT 10")
        assert errors == []


class TestCypherResultsAreInterpretable:
    """A row reaches the answering LLM as text, so it has to say what it is.

    An aggregate is the case that breaks: ``RETURN avg(p.age)`` produces a single
    number, and a bare "39.5" in the context is something the final model cannot
    attribute to anything. Measured before this: the query returned 39.5 and the
    answer was "the context does not provide enough information".
    """

    @staticmethod
    def _graph(header, rows):
        from unittest.mock import AsyncMock, MagicMock

        result = MagicMock()
        result.header = header
        result.result_set = rows
        graph = MagicMock()
        graph.query_raw = AsyncMock(return_value=result)
        return graph

    @staticmethod
    def _llm(cypher):
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.core.models import LLMResponse

        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=LLMResponse(content=f"```cypher\n{cypher}\n```"))
        return llm

    async def test_a_scalar_aggregate_is_labelled_with_its_column(self):
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        facts, _ = await execute_cypher_retrieval(
            self._graph([[1, "average_age"]], [[39.5]]),
            self._llm("MATCH (p:Person) RETURN avg(p.age) AS average_age LIMIT 25"),
            "What is the average age of employees at Acme Corp?",
        )
        assert facts == ["average_age: 39.5"]

    async def test_every_column_in_a_multi_column_row_is_labelled(self):
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        facts, _ = await execute_cypher_retrieval(
            self._graph(
                [[1, "person"], [1, "age"]],
                [["Alice Smith", 34], ["Bob Jones", 45]],
            ),
            self._llm("MATCH (p:Person) RETURN p.name AS person, p.age AS age LIMIT 25"),
            "List the people and their ages.",
        )
        assert facts == ["person: Alice Smith | age: 34", "person: Bob Jones | age: 45"]

    async def test_entity_names_are_still_collected_for_the_entity_section(self):
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        graph = self._graph([[1, "person"]], [["Alice Smith"]])
        rows = graph.query_raw.return_value
        resolved = MagicMock()
        resolved.result_set = [["alice_smith__person", "Alice Smith", ""]]
        graph.query_raw = AsyncMock(side_effect=[rows, resolved])
        _, entities = await execute_cypher_retrieval(
            graph,
            self._llm("MATCH (p:Person) RETURN p.name AS person LIMIT 25"),
            "Who is there?",
        )
        assert entities["alice_smith__person"]["name"] == "Alice Smith"

    async def test_relation_columns_are_not_taken_for_entities(self):
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        graph = self._graph([[1, "name"], [1, "relation"]], [["Acme", "LOCATED_IN"]])
        rows = graph.query_raw.return_value
        resolved = MagicMock()
        resolved.result_set = []
        graph.query_raw = AsyncMock(side_effect=[rows, resolved])
        await execute_cypher_retrieval(
            graph,
            self._llm("MATCH (e:__Entity__)-[r:RELATES]-() RETURN e.name AS name LIMIT 25"),
            "What?",
        )
        # The relation column is never looked up.
        assert graph.query_raw.call_args_list[1][0][1] == {"names": ["Acme"]}

    async def test_an_underscore_entity_name_is_looked_up(self):
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        graph = self._graph([[1, "name"]], [["GPT_4"]])
        rows = graph.query_raw.return_value
        resolved = MagicMock()
        resolved.result_set = [["gpt_4__technology", "GPT_4", "A language model."]]
        graph.query_raw = AsyncMock(side_effect=[rows, resolved])
        _, entities = await execute_cypher_retrieval(
            graph,
            self._llm("MATCH (e:Technology) RETURN e.name AS name LIMIT 25"),
            "Which model?",
        )
        assert graph.query_raw.call_args_list[1][0][1] == {"names": ["GPT_4"]}
        assert "gpt_4__technology" in entities

    async def test_names_keep_first_seen_order_before_the_cap(self):
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.retrieval.strategies.cypher_generation import _resolve_entities

        graph = MagicMock()
        graph.query_raw = AsyncMock(return_value=MagicMock(result_set=[]))
        names = [f"zeta {i}" for i in range(50)] + ["alpha"]
        await _resolve_entities(graph, names, None)
        wanted = graph.query_raw.call_args[0][1]["names"]
        assert len(wanted) == 50
        assert wanted[0] == "zeta 0" and "alpha" not in wanted

    async def test_a_returned_node_shows_name_and_description_only(self):
        from unittest.mock import AsyncMock, MagicMock

        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        class Node:  # the shape of falkordb.Node
            labels = ["Person"]
            properties = {
                "name": "Alice",
                "description": "An engineer.",
                "embedding": [0.123, 0.456],
                "merged_labels": "Person",
            }

        graph = self._graph([[1, "e"]], [[Node()]])
        rows = graph.query_raw.return_value
        resolved = MagicMock()
        resolved.result_set = [["alice__person", "Alice", "An engineer."]]
        graph.query_raw = AsyncMock(side_effect=[rows, resolved])
        facts, entities = await execute_cypher_retrieval(
            graph, self._llm("MATCH (e:Person) RETURN e LIMIT 25"), "Who?"
        )
        assert facts == ["e: Alice: An engineer."]
        assert "0.123" not in facts[0]
        assert list(entities) == ["alice__person"]

    async def test_a_missing_header_degrades_to_unlabelled_rows(self):
        """A header is never essential, and a driver that omits it must not fail
        the retrieval."""
        from graphrag_sdk.retrieval.strategies.cypher_generation import (
            execute_cypher_retrieval,
        )

        facts, _ = await execute_cypher_retrieval(
            self._graph(None, [["Alice Smith", 34]]),
            self._llm("MATCH (p:Person) RETURN p.name, p.age LIMIT 25"),
            "Who is there?",
        )
        assert facts == ["Alice Smith | 34"]


class TestUnknownLabel:
    def test_the_schema_prompt_names_the_unknown_label(self):
        from graphrag_sdk.core.models import Entity, Ontology
        from graphrag_sdk.retrieval.strategies.cypher_generation import render_ontology_block

        block = render_ontology_block(Ontology(entities=[Entity(label="Person")]))
        assert "- Unknown: an entity extraction found but could not type" in block

    def test_a_query_on_unknown_entities_is_valid(self):
        from graphrag_sdk.core.models import Entity, Ontology
        from graphrag_sdk.retrieval.strategies.cypher_generation import validate_cypher

        errors = validate_cypher(
            "MATCH (e:Unknown) RETURN e.name AS name LIMIT 25",
            Ontology(entities=[Entity(label="Person")]),
        )
        assert errors == []


class TestGeneratedQueryTimeout:
    """A server whose TIMEOUT_MAX is below the cap refuses the cap."""

    REFUSED = (
        "The query TIMEOUT parameter value cannot exceed the TIMEOUT_MAX "
        "configuration parameter value"
    )

    def store(self, own, server_max, error=None):
        from types import SimpleNamespace

        from graphrag_sdk.core.exceptions import DatabaseError

        calls = []

        async def query_raw(cypher, params=None, *, read_only=False, timeout=None):
            calls.append((read_only, timeout))
            if error is not None:
                raise DatabaseError(error)
            if timeout is not None and timeout > server_max:
                raise DatabaseError(self.REFUSED)
            return SimpleNamespace(result_set=[[1]])

        config = SimpleNamespace(query_timeout_ms=own)
        return SimpleNamespace(query_raw=query_raw, _conn=SimpleNamespace(config=config)), calls

    @pytest.mark.parametrize("own", [None, 0])  # 0 sets no timeout, as for its own queries
    async def test_with_no_timeout_of_its_own_the_query_runs_under_the_server_max(self, own):
        from graphrag_sdk.retrieval.strategies.cypher_generation import _run_generated_query

        store, calls = self.store(own=own, server_max=5_000)
        assert (await _run_generated_query(store, "RETURN 1")).result_set == [[1]]
        assert calls == [(True, 10_000), (True, None)]  # no TIMEOUT: TIMEOUT_MAX bounds it

    async def test_a_server_that_allows_the_cap_is_asked_once(self):
        from graphrag_sdk.retrieval.strategies.cypher_generation import _run_generated_query

        store, calls = self.store(own=None, server_max=0x7FFFFFFF)
        await _run_generated_query(store, "RETURN 1")
        assert calls == [(True, 10_000)]

    @pytest.mark.parametrize(
        ("own", "error"), [(20_000, None), (None, "Query timed out"), (None, "bad query")]
    )
    async def test_other_refusals_are_not_retried(self, own, error):
        from graphrag_sdk.core.exceptions import DatabaseError
        from graphrag_sdk.retrieval.strategies.cypher_generation import _run_generated_query

        # With a timeout of its own the connection would send it again.
        store, calls = self.store(own=own, server_max=5_000, error=error)
        with pytest.raises(DatabaseError):
            await _run_generated_query(store, "RETURN 1")
        assert calls == [(True, 10_000)]
