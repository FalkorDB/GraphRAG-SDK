"""Unit tests for the agent ingestion tools: root-confined file helpers, the
rule planner, the pipeline's drop report and the toolkit's preview_files /
set_ontology / ingest(files=...) over a fake GraphRAG. The same flow runs
against a real FalkorDB in test_tools_integration.py."""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from graphrag_sdk.api import main as main_mod
from graphrag_sdk.api.main import GraphRAG
from graphrag_sdk.core.exceptions import (
    IngestionError,
    LLMError,
    LoaderError,
    ReadOnlyViolation,
)
from graphrag_sdk.core.models import (
    DocumentInfo,
    DocumentRecord,
    Entity,
    FinalizeResult,
    GraphData,
    GraphNode,
    GraphRelationship,
    IngestionResult,
    Ontology,
    Relation,
    UpdateResult,
)
from graphrag_sdk.ingestion import ingestion_planner as planner_mod
from graphrag_sdk.ingestion.ingestion_planner import (
    CHEAP_PLAN_LIMITS,
    PlanRule,
    RuleBasedIngestionPlanner,
    match_path,
)
from graphrag_sdk.ingestion.pipeline import IngestionPipeline
from graphrag_sdk.mcp.server import GUIDE, INGEST_GUIDE, TEXT_INGEST_GUIDE, guide_for
from graphrag_sdk.tools import GraphRAGToolkit, ToolError
from graphrag_sdk.tools import files as fs
from graphrag_sdk.tools import graph_ops as ops
from graphrag_sdk.tools.models import IngestResult, PrunedTypes

# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture
def corpus(tmp_path):
    """A small folder: two Markdown notes, a text file, a hidden file,
    an unsupported file and a nested folder."""
    root = tmp_path / "docs"
    (root / "notes").mkdir(parents=True)
    (root / "reports" / "2024").mkdir(parents=True)
    (root / ".git").mkdir()
    (root / "notes" / "a.md").write_text("# Alpha\n\n" + "alpha words " * 300)
    (root / "notes" / "b.md").write_text("# Beta\n\nBeta body.")
    (root / "reports" / "2024" / "q1.txt").write_text("Q1 report text. " * 50)
    (root / "readme.rst").write_text("Readme")
    (root / ".secret.md").write_text("hidden")
    (root / ".git" / "config.md").write_text("hidden folder")
    (root / "data.csv").write_text("a,b\n1,2\n")
    (tmp_path / "outside.md").write_text("outside the root")
    return root


# ── files.py ─────────────────────────────────────────────────────────


class TestFiles:
    def test_root_and_home_are_refused(self, monkeypatch, tmp_path):
        with pytest.raises(ValueError, match="filesystem root or the home folder"):
            fs.resolve_root("/")
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        with pytest.raises(ValueError, match="filesystem root or the home folder"):
            fs.resolve_root("~")
        (tmp_path / "docs").mkdir()
        assert fs.resolve_root(tmp_path / "docs") == (tmp_path / "docs").resolve()
        home = tmp_path / "users" / "me"
        home.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        with pytest.raises(ValueError, match="filesystem root or the home folder"):
            fs.resolve_root(tmp_path / "users")

    def test_listing_is_capped(self, corpus):
        root = fs.resolve_root(corpus)
        with pytest.raises(ToolError, match="more than 3 entries"):
            fs.list_files(root, max_entries=3)

    def test_folder_patterns_match_at_any_depth_with_disk_casing(self, tmp_path):
        root = tmp_path / "root"
        (root / "reports").mkdir(parents=True)
        (root / "archive" / "reports").mkdir(parents=True)
        (root / "reports" / "a.md").write_text("A.")
        (root / "archive" / "reports" / "b.md").write_text("B.")
        root = fs.resolve_root(root)
        expected = ["archive/reports/b.md", "reports/a.md"]
        assert fs.list_files(root, "reports/*.md") == expected
        assert fs.list_files(root, "Reports/*.md") == expected

    def test_literal_names_with_glob_characters(self, corpus):
        root = fs.resolve_root(corpus)
        (corpus / "notes" / "draft [v2].md").write_text("Draft.")
        assert fs.resolve_files(root, ["notes/draft [v2].md"]) == ["notes/draft [v2].md"]

    def test_listed_names_with_surrounding_spaces_are_taken_as_given(self, tmp_path):
        folder = tmp_path / "root"
        folder.mkdir()
        (folder / "report.txt").write_text("Plain.")
        (folder / " report.txt").write_text("Spaced.")
        root = fs.resolve_root(folder)
        assert fs.list_files(root) == [" report.txt", "report.txt"]
        assert fs.resolve_files(root, [" report.txt"]) == [" report.txt"]
        assert fs.read_confined(root, " report.txt") == b"Spaced."
        (folder / " report.txt").unlink()
        with pytest.raises(ToolError, match="No file"):
            fs.resolve_files(root, [" report.txt"])

    def test_globs_keep_surrounding_spaces(self, tmp_path):
        folder = tmp_path / "root"
        folder.mkdir()
        (folder / "report.txt").write_text("Plain.")
        (folder / " report.txt").write_text("Spaced.")
        root = fs.resolve_root(folder)
        assert fs.list_files(root, " report*.txt") == [" report.txt"]
        assert fs.resolve_files(root, [" report*.txt"]) == [" report.txt"]
        (folder / " report.txt").unlink()
        with pytest.raises(ToolError, match="No supported file matches"):
            fs.resolve_files(root, [" report*.txt"])

    def test_resolve_root(self, corpus, tmp_path):
        assert fs.resolve_root(corpus) == corpus.resolve()
        with pytest.raises(ValueError, match="not a directory"):
            fs.resolve_root(corpus / "readme.rst")
        with pytest.raises(ValueError):
            fs.resolve_root(tmp_path / "missing")

    def test_list_files_skips_hidden_unsupported_and_sorts(self, corpus):
        root = fs.resolve_root(corpus)
        assert fs.list_files(root) == [
            "notes/a.md",
            "notes/b.md",
            "readme.rst",
            "reports/2024/q1.txt",
        ]
        assert fs.list_files(root, "*.md") == ["notes/a.md", "notes/b.md"]
        assert fs.list_files(root, "reports/*") == ["reports/2024/q1.txt"]
        assert fs.list_files(root, "./notes/b.md") == ["notes/b.md"]
        assert fs.list_files(root, "*.pdf") == []

    @pytest.mark.parametrize("bad", ["/etc/passwd", "../outside.md", "notes/../../x", "C:/x.md"])
    def test_paths_outside_the_root_are_refused(self, corpus, bad):
        root = fs.resolve_root(corpus)
        with pytest.raises(ToolError, match="outside the files root"):
            fs.list_files(root, bad)
        with pytest.raises(ToolError, match="outside the files root"):
            fs.resolve_files(root, [bad])

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    def test_symlinks_leaving_the_root_are_ignored(self, corpus, tmp_path):
        (corpus / "link.md").symlink_to(tmp_path / "outside.md")
        (corpus / "linkdir").symlink_to(tmp_path, target_is_directory=True)
        root = fs.resolve_root(corpus)
        listed = fs.list_files(root)
        assert "link.md" not in listed
        assert not any(p.startswith("linkdir/") for p in listed)
        with pytest.raises(ToolError, match="No file"):
            fs.resolve_files(root, ["link.md"])

    def test_resolve_files_expands_globs_and_dedups(self, corpus):
        root = fs.resolve_root(corpus)
        got = fs.resolve_files(root, ["notes/b.md", "*.md", "readme.rst"])
        assert got == ["notes/b.md", "notes/a.md", "readme.rst"]

    def test_case_variants_of_one_file_are_one_path(self, corpus):
        if not (corpus / "NOTES" / "A.MD").exists():
            pytest.skip("case-sensitive filesystem")
        root = fs.resolve_root(corpus)
        got = fs.resolve_files(root, ["NOTES/A.MD", "notes/a.md", "Notes/a.MD"])
        assert got == ["notes/a.md"]
        assert fs.resolve_root(str(corpus).upper()) == root  # the root is respelled too

    def test_folder_listings_are_cached_as_sets(self, corpus):
        # A set: a big flat folder costs one lookup per name, not a scan.
        root = fs.resolve_root(corpus)
        listings: dict = {}
        assert fs._respell(root, ["notes", "a.md"], listings) == ["notes", "a.md"]
        assert listings and all(isinstance(v, set) for v in listings.values())
        assert "a.md" in listings[root / "notes"]

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    def test_links_to_one_file_are_one_path(self, corpus):
        os.link(corpus / "notes" / "a.md", corpus / "hard.md")
        (corpus / "soft.md").symlink_to(corpus / "notes" / "b.md")
        root = fs.resolve_root(corpus)
        assert fs.resolve_files(root, ["notes/a.md", "hard.md"]) == ["notes/a.md"]
        # A symlink is stored under its target's path, so both spellings are one id.
        assert fs.resolve_files(root, ["soft.md", "notes/b.md"]) == ["notes/b.md"]
        assert fs.resolve_files(root, ["*.md"]) == ["hard.md", "notes/b.md"]

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    def test_links_to_hidden_or_unsupported_files_are_refused(self, corpus):
        (corpus / "peek.md").symlink_to(corpus / ".secret.md")
        (corpus / "table.md").symlink_to(corpus / "data.csv")
        root = fs.resolve_root(corpus)
        with pytest.raises(ToolError, match="hidden or outside"):
            fs.resolve_files(root, ["peek.md"])
        with pytest.raises(ToolError, match="unsupported file type"):
            fs.resolve_files(root, ["table.md"])

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    def test_a_link_pointed_at_a_hidden_file_after_listing_is_refused(self, corpus):
        (corpus / "peek.md").symlink_to(corpus / "notes" / "b.md")
        root = fs.resolve_root(corpus)
        assert "peek.md" in fs.list_files(root)
        (corpus / "peek.md").unlink()
        (corpus / "peek.md").symlink_to(corpus / ".secret.md")
        with pytest.raises(ToolError, match="hidden or not a supported type"):
            fs.canonical_file(root, "peek.md")

    def test_a_file_that_grows_past_the_cap_is_not_read_whole(self, corpus, monkeypatch):
        import contextlib
        import io

        root = fs.resolve_root(corpus)
        # The size check passed, then the file grew: the read itself is capped.
        monkeypatch.setattr(
            fs, "open_confined", lambda *a, **k: contextlib.closing(io.BytesIO(b"x" * 100))
        )
        with pytest.raises(ToolError, match="larger than max_file_bytes"):
            fs.read_confined(root, "notes/b.md", 10)
        assert fs.read_confined(root, "notes/b.md", 100) == b"x" * 100
        assert fs.read_confined(root, "notes/b.md") == b"x" * 100

    def test_a_pdf_that_grows_past_the_cap_is_not_previewed(self, corpus, tmp_path, monkeypatch):
        # The size check passed, then the file grew: its reader refuses it.
        root = fs.resolve_root(corpus)
        grown = tmp_path / "grown.pdf"
        grown.write_bytes(b"%PDF-1.4" + b"x" * 92)
        monkeypatch.setattr(fs, "open_confined", lambda *a, **k: grown.open("rb"))
        with pytest.raises(ToolError, match="larger than max_file_bytes"):
            fs.sample_confined(root, "grown.pdf", 1000, 10)

    def test_a_small_text_file_that_grew_is_sampled_from_its_window(self):
        import io

        fh = io.BytesIO(b"word " * 1_000_000)
        text, chars, estimated = fs._sample_open(fh, False, 10, 100)
        assert fh.tell() < 1_000_000 and len(text) <= 100

    def test_resolve_files_errors(self, corpus):
        root = fs.resolve_root(corpus)
        with pytest.raises(ToolError, match="No supported file matches"):
            fs.resolve_files(root, ["*.pdf"])
        with pytest.raises(ToolError, match="No file"):
            fs.resolve_files(root, ["notes/missing.md"])
        with pytest.raises(ToolError, match="hidden"):
            fs.resolve_files(root, [".secret.md"])
        with pytest.raises(ToolError, match="hidden"):
            fs.resolve_files(root, [".git/config.md"])
        with pytest.raises(ToolError, match="not a supported file type"):
            fs.resolve_files(root, ["data.csv"])
        with pytest.raises(ToolError, match="empty path"):
            fs.resolve_files(root, ["  "])
        with pytest.raises(ToolError, match="at most 2"):
            fs.resolve_files(root, ["**/*"], max_files=2)

    def test_too_many_files_stops_at_the_first_one_over(self, corpus, monkeypatch):
        root = fs.resolve_root(corpus)
        globs = set()
        match_path = fs.match_path

        def counting(pattern, path):
            globs.add(pattern)
            return match_path(pattern, path)

        monkeypatch.setattr(fs, "match_path", counting)
        with pytest.raises(ToolError, match="at most 2"):
            fs.resolve_files(root, ["**/*", "notes/*"], max_files=2)
        assert globs == {"**/*"}  # the second glob is never matched

    def test_the_root_is_walked_once_per_call(self, corpus, monkeypatch):
        """200 copies of one glob, or many different globs, walk the files
        root once, not once per glob."""
        root = fs.resolve_root(corpus)
        walks = []
        real_walk = fs.os.walk

        def counting(*args, **kwargs):
            walks.append(args[0])
            return real_walk(*args, **kwargs)

        monkeypatch.setattr(fs.os, "walk", counting)
        once = fs.resolve_files(root, ["**/*.md"])
        assert len(walks) == 1
        walks.clear()
        assert fs.resolve_files(root, ["**/*.md"] * 200) == once
        assert len(walks) == 1
        walks.clear()
        fs.resolve_files(root, ["**/*.md", "notes/*", "*.TXT", "**/*.MD"], max_files=50)
        assert len(walks) == 1

    def test_a_repeated_entry_is_read_once(self, corpus, monkeypatch):
        root = fs.resolve_root(corpus)
        calls = []
        match_path = fs.match_path

        def counting(pattern, path):
            calls.append(pattern)
            return match_path(pattern, path)

        monkeypatch.setattr(fs, "match_path", counting)
        fs.resolve_files(root, ["**/*.md"])
        one = len(calls)
        calls.clear()
        fs.resolve_files(root, ["**/*.md", "**/*.MD", "**\\*.md"] * 60)
        assert len(calls) == one

    def test_too_many_globs_over_a_big_root_are_refused(self, corpus, monkeypatch):
        root = fs.resolve_root(corpus)
        files = len(fs.list_files(root))
        monkeypatch.setattr(fs, "MAX_GLOB_CHECKS", files * 2)
        fs.resolve_files(root, ["**/*.md", "notes/*"], max_files=50)
        with pytest.raises(ToolError, match="3 globs over the .* too many"):
            fs.resolve_files(root, ["**/*.md", "notes/*", "*.txt"], max_files=50)

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    def test_links_to_hidden_or_unsupported_files_are_not_listed(self, corpus):
        root = fs.resolve_root(corpus)
        (root / ".private").mkdir()
        (root / ".private" / "secret.txt").write_text("hidden text")
        (root / "public.md").symlink_to(".private/secret.txt")
        (root / "table.md").symlink_to("data.csv")
        (root / "alias.md").symlink_to("notes/b.md")
        listed = fs.list_files(root)
        assert "public.md" not in listed and "table.md" not in listed
        assert "alias.md" in listed
        # One such link no longer fails the whole glob.
        assert sorted(fs.resolve_files(root, ["*.md"])) == ["notes/a.md", "notes/b.md"]
        with pytest.raises(ToolError, match="hidden"):
            fs.resolve_files(root, ["public.md"])

    def test_sample_of_text_without_whitespace(self, tmp_path):
        p = tmp_path / "big.txt"
        p.write_text("a" * 20000)
        sample, chars, estimated = fs.sample_file(p, 1000)
        assert sample == "a" * 1000 and estimated and chars == 20000

    def test_middle_sample(self):
        assert fs.middle_sample("  a \n b  ", 100) == "a b"
        text = " ".join(f"w{i}" for i in range(1000))
        sample = fs.middle_sample(text, 200)
        assert len(sample) <= 200
        assert "w0 " not in sample and "w999" not in sample
        assert sample.split()[0] in text.split() and sample.split()[-1] in text.split()


# ── Rule planner ─────────────────────────────────────────────────────


class TestRulePlanner:
    @pytest.mark.parametrize(
        ("pattern", "path", "expected"),
        [
            ("*.md", "a.md", True),
            ("*.md", "notes/a.md", True),
            ("*.MD", "Notes/A.md", True),
            ("**/*.md", "a.md", True),
            # "**/" stands for no folder too, not only for some folder.
            ("docs/**/*.md", "docs/a.md", True),
            ("docs/**/*.md", "docs/x/a.md", True),
            ("sub/**/x.md", "sub/x.md", True),
            ("sub/**/x.md", "sub/a/x.md", True),
            ("a/**/**/b.md", "a/b.md", True),
            ("docs/**/*.md", "other/a.md", False),
            # An unclosed "[" is a literal and does not hide a later "**/".
            ("docs/[abc/**/*.md", "docs/[abc/a.md", True),
            ("docs/[abc/**/*.md", "docs/[abc/s/a.md", True),
            ("notes/*", "notes/deep/a.md", True),
            ("notes/*", "other/a.md", False),
            ("*.pdf", "a.md", False),
            ("", "a.md", False),
            ("a.md", "notes/a.md", True),
        ],
    )
    def test_match_path(self, pattern, path, expected):
        assert match_path(pattern, path) is expected

    def test_every_double_star_dropped_is_always_tried(self):
        """The no-folder form survives a pattern with many ``**/`` segments."""
        pattern = "a/" + "".join(f"**/{name}/" for name in "bcdefgh") + "**/i.md"
        assert match_path(pattern, "a/" + "/".join("bcdefgh") + "/i.md")

    @pytest.mark.parametrize("names", ["bcdefg", "bcdefgh"])
    def test_each_double_star_matches_no_folder_or_one(self, names):
        """Every mix of empty and non-empty ``**/`` matches, at 7 and 8 segments."""
        pattern = "a/" + "".join(f"**/{name}/" for name in names) + "**/z.md"
        for mask in itertools.product((False, True), repeat=len(names) + 1):
            extra = ["q/" if add else "" for add in mask]
            path = "a/" + "".join(e + n + "/" for e, n in zip(extra, names)) + extra[-1] + "z.md"
            assert match_path(pattern, path), path

    @pytest.mark.parametrize(
        "pattern",
        [
            "/".join(["**"] * 40) + "/" + "*a" * 10 + ".md",
            "**/a/" * 40 + "z.md",
            "**/*a*/" * 40 + "q",
        ],
    )
    def test_many_double_stars_match_fast(self, pattern):
        start = time.perf_counter()
        for _ in range(200):
            assert match_path(pattern, "a/" * 60 + "b" * 30 + ".md") is False
        assert time.perf_counter() - start < 2

    def test_file_name_fallback_is_prepared_once_per_pattern(self):
        from graphrag_sdk.ingestion import ingestion_planner

        ingestion_planner._compile_name_glob.cache_clear()
        for path in ("docs/a.pdf", "docs/b.pdf", "docs/c.pdf"):
            assert match_path("**/*.md", path) is False
        info = ingestion_planner._compile_name_glob.cache_info()
        assert (info.misses, info.hits) == (1, 2)

    def test_double_star_inside_a_bracket_is_not_a_segment(self):
        """``[!/**/]`` is a character class: dropping its ``**/`` would widen it."""
        assert match_path("docs/[!/**/]a.md", "docs/*a.md") is False
        assert match_path("docs/[!/**/]a.md", "docs/xa.md") is True

    def test_plan_rule_from_dict(self):
        rule = PlanRule.from_dict({"match": "*.md", "chunker": "structural", "reason": "headings"})
        assert rule.match == "*.md" and rule.plan.chunker == "structural"
        assert rule.plan.extractor == planner_mod.DEFAULT_EXTRACTOR
        assert PlanRule.from_dict({}).match == "*"
        assert PlanRule.from_dict({"match": " *.md "}).match == "*.md"
        with pytest.raises(ValueError, match="unknown plan rule key"):
            PlanRule.from_dict({"match": "*", "chunk": "fixed"})
        with pytest.raises(ValueError, match="unknown chunker"):
            PlanRule.from_dict({"chunker": "semantic"})

    async def test_first_matching_rule_wins_and_default_otherwise(self):
        planner = RuleBasedIngestionPlanner(
            [
                {"match": "*.md", "chunker": "structural"},
                {"match": "*", "chunker": "fixed", "chunker_params": {"chunk_size": 1500}},
            ]
        )
        md = await planner.plan(None, source="x/a.md")
        assert md.chunker == "structural" and md.reason == "rule '*.md'"
        txt = await planner.plan(None, source="x/a.txt")
        assert txt.chunker == "fixed" and txt.chunker_params["chunk_size"] == 1500
        none = await RuleBasedIngestionPlanner([{"match": "*.md"}]).plan(None, source="a.txt")
        assert none.reason == "default: no rule matched"

    async def test_root_relative_matching(self, tmp_path):
        root = tmp_path / "notes" / "corpus"
        root.mkdir(parents=True)
        planner = RuleBasedIngestionPlanner([{"match": "notes/*", "chunker": "fixed"}], root=root)
        # "notes" is above the root, so the rule must not match.
        assert (await planner.plan(None, source=str(root / "a.md"))).chunker != "fixed"
        (root / "notes").mkdir()
        assert (await planner.plan(None, source=str(root / "notes" / "a.md"))).chunker == "fixed"
        # Outside the root: matched as given.
        assert planner.rule_for("notes/x.md") is not None

    async def test_cheap_limits_restrict_the_plan(self):
        planner = RuleBasedIngestionPlanner(
            [
                {
                    "match": "*",
                    "chunker": "contextual",
                    "extractor": "llm",
                    "resolver": "llm_verified",
                }
            ],
            **CHEAP_PLAN_LIMITS,
        )
        plan = await planner.plan(None, source="a.md")
        assert plan.chunker in CHEAP_PLAN_LIMITS["chunkers"]
        assert plan.extractor == "gliner" and plan.resolver == "exact"
        assert "restricted" in plan.reason

    def test_invalid_limits_raise(self):
        with pytest.raises(ValueError):
            RuleBasedIngestionPlanner(chunkers=("semantic",))
        with pytest.raises(ValueError, match="llm_verified"):
            RuleBasedIngestionPlanner(resolvers=("llm_verified",), max_llm_pairs=0)


# ── Pipeline drop report ──────────────────────────────────────────────


class TestDropReport:
    def _pipeline(self) -> IngestionPipeline:
        return IngestionPipeline(
            loader=MagicMock(),
            chunker=MagicMock(),
            extractor=MagicMock(),
            resolver=MagicMock(),
            graph_store=MagicMock(),
            vector_store=MagicMock(),
        )

    def test_report_counts_each_kind_of_drop(self):
        ontology = Ontology(
            entities=[Entity(label="Drug"), Entity(label="Disease")],
            relations=[Relation(label="TREATS", patterns=[("Drug", "Disease")])],
        )
        data = GraphData(
            nodes=[
                GraphNode(id="d", label="Drug"),
                GraphNode(id="x", label="Disease"),
                GraphNode(id="g", label="Gene"),
                GraphNode(id="g2", label="Gene"),
            ],
            relationships=[
                GraphRelationship(start_node_id="d", end_node_id="x", type="TREATS"),
                GraphRelationship(start_node_id="x", end_node_id="d", type="TREATS"),
                GraphRelationship(start_node_id="d", end_node_id="x", type="CAUSES"),
                GraphRelationship(start_node_id="d", end_node_id="g", type="TARGETS"),
            ],
        )
        pruned, report = self._pipeline()._prune_with_report(data, ontology)
        assert {n.id for n in pruned.nodes} == {"d", "x"}
        assert len(pruned.relationships) == 1
        assert report == {
            "entities": {"Gene": 2},
            "relations": {"CAUSES": 1},
            "pattern_mismatches": {"TREATS": {"Disease->Drug": 1}},
            "pattern_examples": {"TREATS": {"Disease->Drug": "x -> d"}},
            "dangling": 1,
        }

    def test_unknown_entities_are_kept_and_counted(self):
        ontology = Ontology(entities=[Entity(label="Drug")])
        data = GraphData(
            nodes=[GraphNode(id="d", label="Drug"), GraphNode(id="u", label="Unknown")],
            relationships=[],
        )
        pruned, report = self._pipeline()._prune_with_report(data, ontology)
        assert len(pruned.nodes) == 2 and report == {"unknown": 1}
        # Open ontology: nothing is checked, so nothing is reported.
        assert self._pipeline()._prune_with_report(data, Ontology())[1] == {}

    def test_nothing_dropped_is_an_empty_report(self):
        ontology = Ontology(entities=[Entity(label="Drug")])
        data = GraphData(nodes=[GraphNode(id="d", label="Drug")], relationships=[])
        assert self._pipeline()._prune_with_report(data, ontology)[1] == {}
        assert self._pipeline()._prune_with_report(data, Ontology())[1] == {}


class TestPrunedTypes:
    def test_from_report_add_and_summary(self):
        assert PrunedTypes.from_report({}) is None
        assert PrunedTypes.from_report(None) is None
        a = PrunedTypes.from_report({"entities": {"Gene": 2}, "dangling": 1})
        b = PrunedTypes.from_report(
            {"entities": {"Gene": 1}, "pattern_mismatches": {"TREATS": {"Disease->Drug": 3}}}
        )
        a.add(b)
        assert a.entities == {"Gene": 3} and a.dangling == 1
        assert a.pattern_mismatches == {"TREATS": {"Disease->Drug": 3}}
        assert a.missing_types
        assert "Gene (3)" in a.summary() and "TREATS Disease->Drug (3)" in a.summary()
        assert not PrunedTypes(dangling=2).missing_types
        unknown = PrunedTypes.from_report({"unknown": 2})
        unknown.add(PrunedTypes(unknown=1))
        assert unknown.unknown == 3 and unknown.missing_types
        assert "3 entities with an unresolved type" in unknown.summary()
        ends = PrunedTypes.from_report({"unknown_endpoints": {"WORKS_AT": 2}})
        ends.add(PrunedTypes(unknown_endpoints={"WORKS_AT": 1, "OWNS": 1}))
        assert ends.unknown_endpoints == {"WORKS_AT": 3, "OWNS": 1} and ends.missing_types
        assert "relations to Unknown entities WORKS_AT (3), OWNS (1)" in ends.summary()

    def test_ingest_result_text(self):
        result = IngestResult(
            chunks_indexed=3,
            documents=[],
            pruned=PrunedTypes(entities={"Gene": 2}),
            hint="Call finalize.",
        )
        text = result.to_llm_text()
        assert "Gene (2)" in text and "Call finalize." in text


# ── Toolkit over a fake GraphRAG ──────────────────────────────────────


class FakeOntologyStore:
    def __init__(self, ontology: Ontology | None = None):
        self.ontology = ontology or Ontology()

    async def load(self) -> Ontology:
        return self.ontology


class FakeRAG:
    """Just enough of GraphRAG for the ingestion tools."""

    def __init__(self, stored: Ontology | None = None, ontology: Ontology | None = None):
        self._graph_store = MagicMock()
        self.records: dict[str, DocumentRecord] = {}  # stored documents by id
        self._graph_store.get_document_record = AsyncMock(side_effect=self.records.get)
        self._conn = SimpleNamespace(topology_version=1)
        self._ontology_store = FakeOntologyStore(stored)
        self.ontology = ontology or Ontology()
        self._ontology_initialized = True
        self.llm = None
        self.embedder = None
        self.calls: list[tuple[str, Any]] = []
        self.finalized = 0
        self.pruned: dict[str, dict] = {}  # file name -> drop report
        self.fail: set[str] = set()
        self.unchanged: set[str] = set()
        self.new: set[str] = set()  # update() finds no stored document
        self.reject_ontology: str | None = None

    # ontology
    async def _ensure_ontology_initialized(self) -> None:
        self.calls.append(("register_pending", self.ontology))
        self._ontology_store.ontology = self.ontology
        self._ontology_initialized = True

    async def _refresh_global_ontology(self) -> Ontology:
        self.ontology = self._ontology_store.ontology
        return self.ontology

    async def set_ontology(self, ontology: Ontology) -> Ontology:
        if self.reject_ontology:
            raise ValueError(self.reject_ontology)
        self.calls.append(("set_ontology", ontology))
        self.ontology = ontology
        self._ontology_store.ontology = ontology
        return ontology

    async def set_entity_description(self, label: str, description: str) -> Ontology:
        self.calls.append(("entity_description", (label, description)))
        ents = [
            e.model_copy(update={"description": description}) if e.label == label else e
            for e in self.ontology.entities
        ]
        self.ontology = self.ontology.model_copy(update={"entities": ents})
        self._ontology_store.ontology = self.ontology
        return self.ontology

    async def set_relation_description(self, label: str, description: str) -> Ontology:
        self.calls.append(("relation_description", (label, description)))
        return self.ontology

    async def add_relation_pattern(self, rel: str, src: str, tgt: str) -> Ontology:
        self.calls.append(("add_pattern", (rel, src, tgt)))
        rels = [
            r.model_copy(update={"patterns": [*r.patterns, (src, tgt)]}) if r.label == rel else r
            for r in self.ontology.relations
        ]
        self.ontology = self.ontology.model_copy(update={"relations": rels})
        self._ontology_store.ontology = self.ontology
        return self.ontology

    def _ontology_entity_types(self) -> list[str] | None:
        return [e.label for e in self.ontology.entities] or None

    # Re-extraction plans with the real GraphRAG helper, like a first ingest.
    _plan_ingestion_strategies = GraphRAG._plan_ingestion_strategies
    _markdown_elements = staticmethod(GraphRAG._markdown_elements)
    _chunk_budget = staticmethod(GraphRAG._chunk_budget)

    # ingest
    def _result(self, path: str, plan: dict | None, uid: str | None = None) -> IngestionResult:
        name = os.path.basename(path)
        meta: dict[str, Any] = {"pruned": self.pruned.get(name, {})}
        if plan is not None:
            meta["plan"] = {"planner": "RuleBasedIngestionPlanner", "plan": plan}
        if name in self.unchanged:
            meta["skipped_unchanged"] = True
        return IngestionResult(
            document_info=DocumentInfo(uid=uid or path),
            nodes_created=0 if name in self.unchanged else 2,
            relationships_created=0 if name in self.unchanged else 1,
            chunks_indexed=0 if name in self.unchanged else 1,
            metadata=meta,
        )

    async def ingest(self, source=None, *, text=None, document_id=None, planner=None, **kw):
        if text is not None:
            self.calls.append(("ingest_text", (text, document_id)))
            res = self._result(document_id or "doc", None)
            res.metadata["pruned"] = self.pruned.get("text", {})
            return res
        self.calls.append(("ingest_file", (source, document_id)))
        if os.path.basename(source) in self.fail:
            raise LoaderError(f"cannot read {source}")
        p = await planner.plan(None, source=source)
        plan = {"chunker": p.chunker, "extractor": p.extractor, "resolver": p.resolver}
        return self._result(source, {**plan, "reason": p.reason}, document_id)

    async def update(
        self,
        source=None,
        *,
        text=None,
        document_id=None,
        force,
        if_missing,
        loader=None,
        chunker=None,
        extractor=None,
        resolver=None,
        ctx,
    ):
        key = source if source is not None else document_id
        self.calls.append(("update", (key, force, if_missing)))
        self.update_strategies = (loader, chunker, extractor, resolver)
        if os.path.basename(key) in self.fail:
            raise RuntimeError("update failed")
        base = self._result(key, None, document_id)
        if text is not None:
            base.metadata["pruned"] = self.pruned.get("text", {})
        no_op = not force and os.path.basename(key) in self.unchanged
        return UpdateResult(
            **base.model_dump(exclude={"metadata"}),
            metadata=base.metadata,
            replaced_existing=os.path.basename(key) not in self.new,
            no_op=no_op,
        )

    async def finalize(self) -> FinalizeResult:
        self.finalized += 1
        return FinalizeResult()


@pytest.fixture(autouse=True)
def _no_live_counts(monkeypatch):
    async def counts(store):
        return {}, {}

    monkeypatch.setattr(ops, "schema_counts", counts)


@pytest.fixture
def fake_strategies(monkeypatch):
    """Records ``[chunker name, extraction entity types]`` per planned file."""
    built: list[list[Any]] = []

    def chunker(name, *, llm=None, params=None):
        built.append([name, None])
        return f"{name} chunker"

    def extractor(name, *, llm, entity_types=None, params=None):
        built[-1][1] = entity_types  # built right after its chunker, with no await between
        return f"{name} extractor"

    monkeypatch.setattr(main_mod, "build_chunker", chunker)
    monkeypatch.setattr(main_mod, "build_extractor", extractor)
    monkeypatch.setattr(main_mod, "build_resolver", lambda name, **kw: f"{name} resolver")
    return built


def toolkit(rag: FakeRAG, root=None, **kw) -> GraphRAGToolkit:
    return GraphRAGToolkit(rag, files_root=root, **kw)  # type: ignore[arg-type]


class TestToolkitConfig:
    def test_files_root_enables_preview_files(self, corpus):
        rag = FakeRAG()
        assert "preview_files" not in [s.name for s in toolkit(rag).tool_specs()]
        tk = toolkit(rag, corpus)
        assert tk.files_root == corpus.resolve()
        names = [s.name for s in tk.tool_specs()]
        assert names[-4:] == ["preview_files", "set_ontology", "ingest", "finalize"]

    def test_bad_root_and_limits_fail_at_construction(self, corpus):
        with pytest.raises(ValueError, match="not a directory"):
            toolkit(FakeRAG(), corpus / "readme.rst")
        with pytest.raises(ValueError):
            toolkit(FakeRAG(), plan_limits={"chunkers": ("semantic",)})

    def test_partial_plan_limits_keep_the_cheap_rest(self):
        tk = toolkit(
            FakeRAG(),
            plan_limits={"chunkers": ("sentence", "contextual"), "extractors": ("gliner", "llm")},
        )
        assert tk._plan_limits == {
            **CHEAP_PLAN_LIMITS,
            "chunkers": ("sentence", "contextual"),
            "extractors": ("gliner", "llm"),
        }
        assert tk._plan_limits["resolvers"] == ("exact",)
        assert tk._plan_limits["max_llm_pairs"] == 0

    def test_llm_verified_without_a_pair_budget_gets_the_default(self):
        tk = toolkit(FakeRAG(), plan_limits={"resolvers": ("exact", "llm_verified")})
        assert tk._plan_limits["max_llm_pairs"] == 500
        tk = toolkit(FakeRAG(), plan_limits={"resolvers": ("llm_verified",), "max_llm_pairs": 50})
        assert tk._plan_limits["max_llm_pairs"] == 50

    async def test_read_only_refuses_every_ingestion_tool(self, corpus):
        tk = toolkit(FakeRAG(), corpus, read_only=True)
        assert {"preview_files", "set_ontology", "ingest"}.isdisjoint(
            s.name for s in tk.tool_specs()
        )
        for name, args in (
            ("preview_files", {}),
            ("set_ontology", {"entities": [{"label": "Drug"}]}),
            ("ingest", {"files": ["*.md"]}),
        ):
            with pytest.raises(ReadOnlyViolation):
                await tk.call(name, args)
        with pytest.raises(ReadOnlyViolation):
            await tk.preview_files()

    async def test_preview_files_without_a_root_says_so(self):
        tk = toolkit(FakeRAG())
        with pytest.raises(ToolError, match="not enabled") as exc:
            await tk.call("preview_files", {})
        assert "No files root" in (exc.value.hint or "")
        with pytest.raises(ToolError, match="needs a files root"):
            await tk.ingest(files=["a.md"])


class TestPreviewFiles:
    async def test_pages_with_middle_samples(self, corpus):
        tk = toolkit(FakeRAG(), corpus)
        first = await tk.call("preview_files", {"limit": 3, "max_chars": 200})
        assert first.total == 4 and first.next_offset == 3
        assert first.types == {"md": 2, "rst": 1, "txt": 1}
        assert [f.path for f in first.files] == ["notes/a.md", "notes/b.md", "readme.rst"]
        a = first.files[0]
        assert a.type == "md" and a.chars > 3000 and 0 < len(a.sample) <= 200
        assert a.sample.startswith("alpha") or a.sample.startswith("words")
        assert "Keep paging" in (first.hint or "")
        rest = await tk.preview_files(offset=first.next_offset, limit=3)
        assert [f.path for f in rest.files] == ["reports/2024/q1.txt"]
        assert rest.next_offset is None and rest.hint is None
        assert len(tk.ledger) == 0  # samples are not evidence

    async def test_budget_is_split_across_the_page(self, corpus, monkeypatch):
        import graphrag_sdk.tools.toolkit as tk_mod

        monkeypatch.setattr(tk_mod, "SAMPLE_BUDGET_CHARS", 400)
        tk = toolkit(FakeRAG(), corpus)
        result = await tk.preview_files(limit=4, max_chars=4000)
        assert all(len(f.sample) <= 100 for f in result.files)

    async def test_pattern_and_errors(self, corpus):
        tk = toolkit(FakeRAG(), corpus)
        none = await tk.preview_files("*.pdf")
        assert none.total == 0 and "No supported files" in (none.hint or "")
        (corpus / "broken.pdf").write_bytes(b"not a pdf")
        bad = await tk.preview_files("*.pdf")
        assert bad.total == 1 and bad.files[0].error
        assert bad.files[0].size_bytes == len(b"not a pdf")  # known even when sampling fails
        with pytest.raises(ToolError, match="outside"):
            await tk.preview_files("../*")


def _text_pdf(path, pages: int) -> None:
    """A PDF whose page i reads 'pageI words here'."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    for i in range(pages):
        page = writer.add_blank_page(612, 792)
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 72 712 Td (page{i} words here) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
    with open(path, "wb") as fh:
        writer.write(fh)


class _ReadCounter:
    """Counts the bytes read through every Path.open of the test."""

    def __init__(self, monkeypatch):
        from pathlib import Path

        self.bytes = 0
        original = Path.open
        counter = self

        class Handle:
            def __init__(self, fh):
                self._fh = fh

            def read(self, *args):
                data = self._fh.read(*args)
                counter.bytes += len(data)
                return data

            def __getattr__(self, name):
                return getattr(self._fh, name)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self._fh.close()

        monkeypatch.setattr(Path, "open", lambda p, *a, **k: Handle(original(p, *a, **k)))


class TestBoundedPreview:
    async def test_a_large_text_file_is_read_only_around_its_middle(self, tmp_path, monkeypatch):
        root = tmp_path / "big"
        root.mkdir()
        half = "début " * 400_000  # ~2.8 MB of two-byte characters each side
        (root / "big.txt").write_text(half + "MIDDLE_MARK " + "fin " * 700_000)
        size = (root / "big.txt").stat().st_size
        counter = _ReadCounter(monkeypatch)
        result = await toolkit(FakeRAG(), root).preview_files(max_chars=200)
        f = result.files[0]
        assert counter.bytes <= 4096  # the window, not the ~5.6 MB file
        assert f.size_bytes == size and f.chars_estimated
        assert abs(f.chars - (size - 400_000)) < size * 0.05  # 'é' is 2 bytes, 1 char
        assert 0 < len(f.sample) <= 200 and "\ufffd" not in f.sample
        assert f"(~{f.chars} chars)" in result.to_llm_text()

    def test_middle_window_is_cut_at_words(self, tmp_path):
        path = tmp_path / "a.txt"
        path.write_text(" ".join(f"w{i}" for i in range(20_000)))
        sample, chars, estimated = fs.sample_file(path, 100)
        words = sample.split()
        assert estimated and chars == path.stat().st_size
        assert all(w.startswith("w") and w[1:].isdigit() for w in words)
        middle = [int(w[1:]) for w in words]
        assert middle == list(range(middle[0], middle[0] + len(middle)))  # contiguous
        assert 9_000 < middle[0] < 11_000

    def test_a_small_file_is_read_whole_and_counted_exactly(self, tmp_path):
        path = tmp_path / "a.md"
        path.write_text("# Title\n\nshort body")
        assert fs.sample_file(path, 1000) == ("# Title short body", 19, False)

    def test_a_small_files_byte_order_mark_is_not_sampled(self, tmp_path):
        path = tmp_path / "a.md"
        path.write_bytes(b"\xef\xbb\xbf# Title\n\nshort body")
        assert fs.sample_file(path, 1000) == ("# Title short body", 19, False)

    async def test_a_pdf_parses_only_its_middle_pages(self, tmp_path, monkeypatch):
        pytest.importorskip("pypdf")
        root = tmp_path / "pdfs"
        root.mkdir()
        _text_pdf(root / "r.pdf", 9)
        result = await toolkit(FakeRAG(), root).preview_files()
        f = result.files[0]
        assert f.error is None and f.chars_estimated
        assert f.sample.startswith("page4") and "page0" not in f.sample
        assert "page8" not in f.sample  # stopped after a few pages

    def test_a_sample_estimates_the_chars_of_all_pages(self):
        # Two middle pages of 100 read (the reader stops once they fill the sample).
        _, chars, estimated = fs._pages_sample(["x" * 400, "x" * 400], [400, 400], 100, 500)
        assert estimated and chars == 40_100  # (800 + 2) / 2 pages * 100
        assert fs._pages_sample(["ab", "cd"], [2, 2], 2, 500) == ("ab cd", 6, False)
        # A page cut by the reader counts at its length before the cut.
        _, chars, _ = fs._pages_sample(["x" * 500], [5_000_000], 100, 500)
        assert chars == 500_000_000

    def test_a_pdf_sample_holds_at_most_twice_max_chars_here(
        self, tmp_path, monkeypatch, fake_pdf_library
    ):
        """A middle page that expands is cut in the reader, before this
        process holds it; the estimate still counts all of it."""
        fake_pdf_library(
            fitz="""
            class _Page:
                def get_text(self, sort=False):
                    return "y" * 5_000_000

            class _Doc:
                def __len__(self):
                    return 10

                def __getitem__(self, i):
                    return _Page()

            def open(*args, **kwargs):
                return _Doc()
            """
        )
        held = []
        real = fs.middle_sample
        monkeypatch.setattr(
            fs, "middle_sample", lambda text, n: held.append(len(text)) or real(text, n)
        )
        path = tmp_path / "bomb.pdf"
        path.write_bytes(b"%PDF-1.4")
        sample, chars, estimated = fs.sample_file(path, 1000)
        assert sample == "y" * 1000 and held == [1000]
        assert estimated and chars == 50_000_000

    async def test_preview_and_ingest_read_pdfs_in_a_child_process(self, tmp_path, monkeypatch):
        """Both read a PDF in a child process (``sample_pdf_isolated``,
        ``read_pdf_isolated``), never in this process."""
        pytest.importorskip("pypdf")
        from graphrag_sdk.ingestion.loaders import pdf_loader

        calls = []

        def recording(name):
            real = getattr(pdf_loader, name)

            def call(data, **kwargs):
                calls.append((name, kwargs))
                return real(data, **kwargs)

            return call

        for name in ("read_pdf_isolated", "sample_pdf_isolated"):
            monkeypatch.setattr(fs, name, recording(name))
        root = tmp_path / "pdfs"
        root.mkdir()
        _text_pdf(root / "r.pdf", 9)
        result = await toolkit(FakeRAG(), root).preview_files()
        assert result.files[0].sample.startswith("page4")
        # max_chars: the preview default; max_bytes: max_file_bytes.
        assert calls == [
            (
                "sample_pdf_isolated",
                {"name": "r.pdf", "max_chars": 1000, "pages": 3, "max_bytes": 50 * 1024 * 1024},
            )
        ]
        calls.clear()
        doc = fs.document_from_bytes("r.pdf", (root / "r.pdf").read_bytes())
        assert "page8" in doc.text and calls == [("read_pdf_isolated", {"name": "r.pdf"})]

    async def test_a_pdf_whose_reader_hangs_is_an_error_not_a_hang(
        self, tmp_path, monkeypatch, fake_pdf_library
    ):
        from graphrag_sdk.ingestion.loaders import pdf_loader

        fake_pdf_library(
            fitz="""
            import time

            def open(*args, **kwargs):
                time.sleep(120)
            """
        )
        monkeypatch.setattr(pdf_loader, "PDF_SAMPLE_SECONDS", 1)
        monkeypatch.setattr(pdf_loader, "PDF_PARSE_SECONDS", 1)
        root = tmp_path / "pdfs"
        root.mkdir()
        (root / "slow.pdf").write_bytes(b"%PDF-1.4 slow")
        result = await toolkit(FakeRAG(), root).preview_files()
        assert "took more than 1 s to read" in (result.files[0].error or "")
        with pytest.raises(LoaderError, match="took more than 1 s to read"):
            fs.document_from_bytes("slow.pdf", b"%PDF-1.4 slow")


class TestFileSizeCap:
    async def test_an_oversize_file_is_refused_with_a_hint(self, corpus):
        rag = FakeRAG()
        tk = toolkit(rag, corpus, max_file_bytes=1000)
        with pytest.raises(ToolError, match="larger than max_file_bytes") as exc:
            await tk.ingest(files=["notes/*.md"])
        assert "notes/a.md" in str(exc.value) and "notes/b.md" not in str(exc.value)
        assert "Split the file or raise max_file_bytes" in (exc.value.hint or "")
        assert rag.calls == []  # nothing ingested
        await tk.ingest(files=["notes/b.md"])  # a small one still goes through

    def test_default_and_validation(self, corpus):
        assert toolkit(FakeRAG(), corpus)._max_file_bytes == 50 * 1024 * 1024
        assert toolkit(FakeRAG(), corpus, max_file_bytes=None)._max_file_bytes is None
        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="max_file_bytes"):
                toolkit(FakeRAG(), corpus, max_file_bytes=bad)

    async def test_files_are_ingested_through_the_confined_loader(self, corpus):
        rag = FakeRAG()
        seen = []
        original = rag.ingest

        async def ingest(source=None, **kw):
            seen.append(kw.get("loader"))
            return await original(source, **kw)

        rag.ingest = ingest
        await toolkit(rag, corpus).ingest(files=["notes/b.md"])
        assert type(seen[0]).__name__ == "_ConfinedLoader"


class TestConfinedLoader:
    async def test_loads_the_file_by_its_real_path(self, corpus):
        from graphrag_sdk.core.context import Context
        from graphrag_sdk.tools.toolkit import _ConfinedLoader

        loader = _ConfinedLoader(corpus, None)
        doc = await loader.load(str(corpus / "notes" / "b.md"), Context())
        assert doc.text.startswith("# Beta") and doc.elements  # Markdown loader
        assert doc.document_info.path == str(corpus / "notes" / "b.md")

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    async def test_a_symlink_swapped_in_after_validation_is_refused(self, corpus, tmp_path):
        from graphrag_sdk.core.context import Context
        from graphrag_sdk.tools.toolkit import _ConfinedLoader

        target = corpus / "notes" / "b.md"
        target.unlink()
        target.symlink_to(tmp_path / "outside.md")  # after resolve_files accepted it
        with pytest.raises(ToolError, match="no longer a file under the files root"):
            await _ConfinedLoader(corpus, None).load(str(target), Context())

    async def test_a_file_that_grew_past_the_cap_is_refused(self, corpus):
        from graphrag_sdk.core.context import Context
        from graphrag_sdk.tools.toolkit import _ConfinedLoader

        with pytest.raises(ToolError, match="larger than max_file_bytes"):
            await _ConfinedLoader(corpus, 100).load(str(corpus / "notes" / "a.md"), Context())


class TestSetOntology:
    async def test_first_declaration_writes_once_without_defaults(self):
        rag = FakeRAG()
        tk = toolkit(rag)
        result = await tk.call(
            "set_ontology",
            {
                "entities": [
                    {"label": "Drug", "description": "A medicine"},
                    {"label": "Disease"},
                ],
                "relations": [{"label": "TREATS", "patterns": [["Drug", "Disease"]]}],
            },
        )
        assert [c[0] for c in rag.calls] == ["set_ontology"]
        declared = rag.calls[0][1]
        assert [e.label for e in declared.entities] == ["Drug", "Disease"]
        assert declared.relations[0].patterns == [("Drug", "Disease")]
        assert {t.label for t in result.entity_types} == {"Drug", "Disease"}

    async def test_unpersisted_constructor_ontology_is_merged(self):
        rag = FakeRAG(ontology=Ontology(entities=[Entity(label="Person")]))
        await toolkit(rag).set_ontology(entities=[{"label": "Company"}])
        assert [e.label for e in rag.calls[0][1].entities] == ["Person", "Company"]

    async def test_existing_types_get_descriptions_and_patterns(self):
        stored = Ontology(
            entities=[Entity(label="Drug"), Entity(label="Disease")],
            relations=[Relation(label="TREATS", patterns=[("Drug", "Disease")])],
        )
        rag = FakeRAG(stored=stored, ontology=stored)
        await toolkit(rag).set_ontology(
            entities=[{"label": "Drug", "description": "A medicine"}, {"label": "Gene"}],
            relations=[
                {"label": "TREATS", "patterns": [["Drug", "Disease"], ["Drug", "Gene"]]},
                {"label": "TARGETS", "patterns": [["Drug", "Gene"]]},
            ],
        )
        kinds = [c[0] for c in rag.calls]
        assert kinds == ["set_ontology", "entity_description", "add_pattern"]
        merged = rag.calls[0][1]
        assert [e.label for e in merged.entities] == ["Drug", "Disease", "Gene"]
        # The existing relation keeps its stored patterns in the declaration;
        # the new pattern is added on its own.
        treats = next(r for r in merged.relations if r.label == "TREATS")
        assert treats.patterns == [("Drug", "Disease")]
        assert rag.calls[2][1] == ("TREATS", "Drug", "Gene")

    async def test_nothing_new_writes_nothing(self):
        stored = Ontology(entities=[Entity(label="Drug", description="x")])
        rag = FakeRAG(stored=stored, ontology=stored)
        await toolkit(rag).set_ontology(entities=[{"label": "Drug"}])
        assert rag.calls == []

    async def test_rejections(self):
        rag = FakeRAG()
        tk = toolkit(rag)
        with pytest.raises(ToolError, match="at least one"):
            await tk.set_ontology()
        with pytest.raises(ToolError, match="undeclared entity types: Gene"):
            await tk.set_ontology(
                entities=[{"label": "Drug"}],
                relations=[{"label": "R", "patterns": [["Drug", "Gene"]]}],
            )
        for label in ("A|B", "Bad`Label"):
            with pytest.raises(ToolError, match="not a usable type name"):
                await tk.set_ontology(entities=[{"label": label}])
        rag.reject_ontology = "contradiction"
        with pytest.raises(ToolError, match="not accepted: contradiction"):
            await tk.set_ontology(entities=[{"label": "Drug"}])
        assert rag.calls == []

    async def test_a_blank_label_is_a_tool_error_with_a_hint(self):
        tk = toolkit(FakeRAG())
        for args in ({"entities": [{"label": "   "}]}, {"relations": [{"label": "\t"}]}):
            with pytest.raises(ToolError, match="not a usable type name") as err:
                await tk.call("set_ontology", args)
            assert "letters, digits, spaces" in err.value.hint

    @pytest.mark.parametrize(
        "label", ["Drug:Name", "a\nb", "tab\there", "zero\u200bwidth", "__Entity__", "__X__"]
    )
    async def test_labels_that_break_or_shadow_the_graph_are_refused(self, label):
        rag = FakeRAG()
        with pytest.raises(ToolError, match="not a usable type name") as err:
            await toolkit(rag).set_ontology(entities=[{"label": label}])
        assert "':'" in err.value.hint and "__X__" in err.value.hint
        with pytest.raises(ToolError, match="not a usable type name"):
            await toolkit(rag).set_ontology(relations=[{"label": label}])
        assert rag.calls == []

    async def test_spaces_hyphens_and_unicode_letters_are_fine(self):
        rag = FakeRAG()
        labels = ["Drug Brand", "Side-effect", "Médicament", "製品", "_private", "Gene__X"]
        await toolkit(rag).set_ontology(entities=[{"label": label} for label in labels])
        assert [e.label for e in rag.ontology.entities] == labels

    @pytest.mark.parametrize("label", ["Chunk", "Document", "Unknown"])
    async def test_reserved_labels_get_their_own_hint(self, label):
        rag = FakeRAG()
        with pytest.raises(ToolError, match=f"'{label}' is reserved by the SDK") as err:
            await toolkit(rag).set_ontology(entities=[{"label": label}])
        assert "choose another name" in err.value.hint
        assert "Existing types cannot change" not in err.value.hint
        assert rag.calls == []


class TestFileErrorsAreRedacted:
    SECRET = "Incorrect API key provided: sk-SECRET123456 (api_key=hunter2)"

    async def test_ingest(self, corpus):
        rag = FakeRAG()
        secret = self.SECRET

        async def ingest(source=None, **kw):
            raise RuntimeError(f"Pipeline failed: {secret}")

        rag.ingest = ingest
        result = await toolkit(rag, corpus).ingest(files=["notes/b.md"])
        dumped = result.model_dump_json()
        assert "SECRET" not in dumped and "hunter2" not in dumped
        assert result.documents[0].status == "failed"
        assert "RuntimeError" in result.documents[0].error

    @pytest.mark.parametrize(
        "error",
        [LLMError("Incorrect API key provided"), RuntimeError("Incorrect API key provided")],
    )
    async def test_a_message_redact_cannot_mask_is_withheld(self, corpus, error):
        # redact() masks key-shaped text only; the MCP server withholds such messages.
        rag = FakeRAG()

        async def ingest(source=None, **kw):
            raise error

        rag.ingest = ingest
        result = await toolkit(rag, corpus).ingest(files=["notes/b.md"])
        assert "Incorrect API key" not in result.model_dump_json()
        assert type(error).__name__ in result.documents[0].error
        assert "withheld" in result.documents[0].error

    async def test_the_sdk_messages_about_the_file_are_kept_masked(self, corpus):
        rag = FakeRAG()
        secret = self.SECRET
        budget = planner_mod.ChunkBudgetExceededError("The document makes 900 chunks")

        async def ingest(source=None, **kw):
            raise budget if source.endswith("b.md") else LoaderError(f"Failed to read {secret}")

        rag.ingest = ingest
        result = await toolkit(rag, corpus).ingest(files=["notes/a.md", "notes/b.md"])
        errors = [d.error for d in result.documents]
        assert "SECRET" not in result.model_dump_json()
        assert errors[0].startswith("Failed to read") and "sk-***" in errors[0]
        assert errors[1] == "The document makes 900 chunks"

    async def test_reextract(self, corpus, fake_strategies):
        rag = FakeRAG()
        secret = self.SECRET

        async def update(*a, **kw):
            raise RuntimeError(secret)

        rag.update = update
        result = await toolkit(rag, corpus).ingest(files=["notes/b.md"], reextract=True)
        assert "SECRET" not in result.model_dump_json()
        assert result.documents[0].status == "failed"

    async def test_preview(self, corpus, monkeypatch):
        secret = self.SECRET

        def broken(root, rel, max_chars, max_bytes):
            raise RuntimeError(secret)

        monkeypatch.setattr(fs, "sample_confined", broken)
        result = await toolkit(FakeRAG(), corpus).preview_files("notes/b.md")
        assert result.files[0].error and "SECRET" not in result.model_dump_json()


class TestIngestFiles:
    async def test_text_mode_reports_pruned(self):
        rag = FakeRAG()
        rag.pruned["text"] = {"entities": {"Gene": 2}}
        result = await toolkit(rag).ingest("Aspirin treats headache.", document_id="d1")
        assert result.document_id == "d1" and result.pruned.entities == {"Gene": 2}
        assert "set_ontology" in result.hint and "finalize" in result.hint
        approval = result.hint.index("Unless you designed the ontology")
        assert approval < result.hint.index("add them with set_ontology")
        assert "tell the user what you added" in result.hint

    async def test_hint_leaves_out_set_ontology_when_it_is_not_served(self):
        rag = FakeRAG()
        rag.pruned["text"] = {
            "entities": {"Gene": 2},
            "pattern_mismatches": {"SUPPLIES": {"Company->Event": 2}},
        }
        tk = toolkit(rag, include=["ingest", "finalize", "get_ontology"])
        result = await tk.ingest("Aspirin treats headache.", document_id="d1")
        assert "set_ontology" not in result.hint
        assert "only the server operator can add them" in result.hint

    async def test_unknown_only_hint_without_set_ontology_does_not_report_a_drop(self):
        rag = FakeRAG()
        rag.pruned["text"] = {"unknown": 3}
        tk = toolkit(rag, include=["ingest", "finalize", "get_ontology"])
        result = await tk.ingest("Aspirin treats headache.", document_id="d1")
        assert "set_ontology" not in result.hint
        assert "dropped" not in result.hint
        assert "does not declare" not in result.hint
        assert "3 entities have an unresolved type (stored as Unknown)" in result.hint
        assert "a declared type the extractor classified with low confidence" in result.hint
        assert "only the server operator can add them" in result.hint

    async def test_files_with_plan_rules(self, corpus):
        rag = FakeRAG()
        rag.pruned["a.md"] = {"entities": {"Gene": 2}, "dangling": 1}
        tk = toolkit(rag, corpus)
        result = await tk.call(
            "ingest",
            {
                "files": ["notes/*.md", "reports/2024/q1.txt"],
                "plan": [
                    {"match": "notes/*", "chunker": "structural"},
                    {"match": "*.txt", "chunker": "fixed", "extractor": "llm"},
                ],
            },
        )
        wanted = ("notes/a.md", "notes/b.md", "reports/2024/q1.txt")
        # Document ids are "file:" and the path relative to the files root.
        assert rag.calls == [("ingest_file", (p, f"file:{p}")) for p in wanted]
        docs = {d.path: d for d in result.documents}
        assert [d.document_id for d in result.documents] == [f"file:{p}" for p in wanted]
        assert docs["notes/a.md"].plan["chunker"] == "structural"
        # extractor "llm" is outside the cheap limits, so it was restricted.
        assert docs["reports/2024/q1.txt"].plan["extractor"] == "gliner"
        assert "restricted" in docs["reports/2024/q1.txt"].plan["reason"]
        assert all(d.status == "ingested" for d in result.documents)
        assert result.nodes_created == 6 and result.chunks_indexed == 3
        assert result.pruned.entities == {"Gene": 2} and result.pruned.dangling == 1
        assert "ingest(files=['notes/a.md'], reextract=true)" in result.hint
        assert rag.finalized == 0 and "finalize" in result.hint

    async def test_unknown_entities_point_at_status(self, corpus):
        rag = FakeRAG()
        rag.pruned["b.md"] = {"unknown": 3}
        result = await toolkit(rag, corpus).ingest(files=["notes/*"])
        assert result.pruned.unknown == 3
        assert "status shows the total" in result.hint
        # Unknown may be a declared type classified with low confidence.
        assert "3 entities have an unresolved type" in result.hint
        assert "a declared type the extractor classified with low confidence" in result.hint
        # No tool lists those entities, so the hint does not ask to check them.
        assert "check them" not in result.hint
        assert "types the ontology does not declare" not in result.hint
        assert "ingest(files=['notes/b.md'], reextract=true)" in result.hint

    async def test_relations_to_unknown_entities_hint_at_the_entity_type(self, corpus):
        rag = FakeRAG()
        rag.pruned["a.md"] = {"unknown": 2, "unknown_endpoints": {"WORKS_AT": 3}}
        result = await toolkit(rag, corpus).ingest(files=["notes/*"])
        assert result.pruned.unknown_endpoints == {"WORKS_AT": 3}
        assert result.pruned.pattern_mismatches == {}
        hint = result.hint
        assert "3 relation(s) (WORKS_AT) were dropped because an endpoint's type was not " in hint
        assert "resolved (stored as Unknown)" in hint and "is not declared" not in hint
        assert "classified with low confidence. Only if those entities" in hint
        assert "Only if those entities are of a type the ontology lacks, declare it with" in hint
        assert "set_ontology(entities=[...])" in hint
        assert 'Unknown"]' not in hint and "'Unknown']" not in hint
        assert "ingest(files=['notes/a.md'], reextract=true)" in hint

    async def test_dropped_patterns_say_how_to_keep_them(self, corpus):
        rag = FakeRAG()
        rag.pruned["a.md"] = {
            "pattern_mismatches": {
                "MANAGES": {"Person->Company": 2},
                "TREATS": {"Disease->Drug": 3, "Drug->Symptom": 1},
            },
            "pattern_examples": {"MANAGES": {"Person->Company": "Ann -> Acme: Ann runs Acme"}},
        }
        result = await toolkit(rag, corpus).ingest(files=["notes/*"])
        assert result.pruned.pattern_examples == {
            "MANAGES": {"Person->Company": "Ann -> Acme: Ann runs Acme"}
        }
        hint = result.hint
        assert hint.startswith("Unless you designed the ontology in this conversation")
        assert "6 extracted relation(s) were dropped only because" in hint
        assert "Dropped, e.g.: MANAGES Person->Company: Ann -> Acme: Ann runs Acme." in hint
        assert (
            'set_ontology(relations=[{"label": "TREATS", "patterns": [["Disease", "Drug"], '
            '["Drug", "Symptom"]]}, {"label": "MANAGES", "patterns": [["Person", "Company"]]}])'
        ) in hint
        assert "ingest(files=['notes/a.md'], reextract=true), then finalize" in hint
        assert "Keep only the pairs whose facts the relation's meaning fits" in hint
        assert "types the ontology does not declare" not in hint

    async def test_failed_and_unchanged_files(self, corpus):
        rag = FakeRAG()
        rag.fail.add("b.md")
        rag.unchanged.add("a.md")
        result = await toolkit(rag, corpus).ingest(files=["notes/a.md", "notes/b.md"])
        statuses = {d.path: d.status for d in result.documents}
        assert statuses == {"notes/a.md": "unchanged", "notes/b.md": "failed"}
        assert result.failed == 1 and "cannot read" in result.documents[1].error
        assert "1 file(s) failed" in result.hint

        rag.fail.clear()
        again = await toolkit(rag, corpus).ingest(files=["notes/a.md"])
        assert "reextract=true" in again.hint

    async def test_reextract_updates_in_place(self, corpus, fake_strategies):
        rag = FakeRAG(ontology=Ontology(entities=[Entity(label="Drug")]))
        tk = toolkit(rag, corpus)
        result = await tk.ingest(
            files=["notes/a.md"], plan=[{"match": "*.md", "chunker": "structural"}], reextract=True
        )
        assert rag.calls == [("update", ("notes/a.md", True, "ingest"))]
        doc = result.documents[0]
        assert doc.status == "reextracted" and doc.plan["chunker"] == "structural"
        assert fake_strategies[0][1] == ["Drug"]  # extraction told the ontology's types

    async def test_reextract_keeps_the_last_plan(self, corpus, fake_strategies):
        rag = FakeRAG()
        tk = toolkit(rag, corpus)
        await tk.ingest(files=["notes/*"], plan=[{"match": "a.md", "chunker": "structural"}])
        result = await tk.new_session().ingest(files=["notes/*"], reextract=True)
        plans = {d.path: d.plan for d in result.documents}
        assert plans["notes/a.md"]["chunker"] == "structural"
        assert plans["notes/a.md"]["reason"] == "the plan of this file's last ingest"
        assert plans["notes/b.md"]["chunker"] != "structural"
        built = sorted(name for name, _ in fake_strategies)
        assert built == sorted(["structural", plans["notes/b.md"]["chunker"]])

        given = await tk.ingest(
            files=["notes/a.md"], plan=[{"match": "*", "chunker": "sentence"}], reextract=True
        )
        assert given.documents[0].plan["chunker"] == "sentence"  # a passed plan wins
        again = await tk.ingest(files=["notes/a.md"], reextract=True)
        assert again.documents[0].plan["chunker"] == "sentence"

    async def test_reextract_without_a_remembered_plan_says_so(self, corpus, fake_strategies):
        tk = toolkit(FakeRAG(), corpus)  # a fresh toolkit, as after a restart
        first = await tk.ingest(files=["notes/a.md"], reextract=True)
        reason = first.documents[0].plan["reason"]
        assert "kept in memory only" in reason and "plan=[...]" in reason
        again = await tk.ingest(files=["notes/a.md"], reextract=True)
        assert again.documents[0].plan["reason"] == "the plan of this file's last ingest"
        given = await tk.ingest(
            files=["notes/a.md"], plan=[{"match": "*", "chunker": "sentence"}], reextract=True
        )
        assert "memory" not in given.documents[0].plan["reason"]

    async def test_reextract_parses_markdown_in_a_txt_like_a_first_ingest(
        self, corpus, fake_strategies
    ):
        (corpus / "notes" / "md.txt").write_text("# Intro\n\nAlice works at Acme.\n\n# Later\n")
        rag = FakeRAG()
        structural = [{"match": "*", "chunker": "structural"}]
        result = await toolkit(rag, corpus).ingest(
            files=["notes/md.txt", "reports/2024/q1.txt"], plan=structural, reextract=True
        )
        plans = {d.path: d.plan for d in result.documents}
        assert plans["notes/md.txt"]["chunker"] == "structural"
        # Plain text has no structure: the plan says what really chunks it.
        assert plans["reports/2024/q1.txt"]["chunker"] == "sentence"
        assert sorted(name for name, _ in fake_strategies) == ["sentence", "structural"]

    async def test_reextract_hands_the_parsed_elements_to_update(self, corpus, fake_strategies):
        (corpus / "notes" / "md.txt").write_text("# Intro\n\nAlice works at Acme.\n\n# Later\n")
        rag = FakeRAG()
        await toolkit(rag, corpus).ingest(
            files=["notes/md.txt"], plan=[{"match": "*", "chunker": "structural"}], reextract=True
        )
        document = await rag.update_strategies[0].load("ignored", None)
        assert document.elements and document.document_info.path.endswith("md.txt")

    async def test_reextract_falls_back_slot_by_slot(self, corpus, fake_strategies, monkeypatch):
        def broken(name, **kw):
            raise RuntimeError("no gliner here")

        monkeypatch.setattr(main_mod, "build_extractor", broken)
        rag = FakeRAG()
        result = await toolkit(rag, corpus).ingest(
            files=["notes/a.md"], plan=[{"match": "*", "chunker": "fixed"}], reextract=True
        )
        doc = result.documents[0]
        assert doc.status == "reextracted" and doc.plan["chunker"] == "fixed"
        _, chunker, extractor, resolver = rag.update_strategies
        assert chunker.chunker == "fixed chunker"  # under the default max_chunks budget
        assert extractor is None  # the default extractor
        assert resolver.endswith("resolver")

    async def test_reextract_keeps_the_chunk_budget(self, corpus, fake_strategies):
        from graphrag_sdk.ingestion.ingestion_planner import ChunkBudget

        rag = FakeRAG()
        tk = toolkit(rag, corpus, plan_limits={"max_chunks": 7})
        await tk.ingest(files=["notes/a.md"])
        await tk.ingest(files=["notes/a.md"], reextract=True)  # with the remembered plan
        chunker = rag.update_strategies[1]
        assert isinstance(chunker, ChunkBudget) and chunker.max_chunks == 7

    async def test_reextract_failure_is_per_file(self, corpus, fake_strategies):
        rag = FakeRAG()
        rag.fail.add("a.md")
        result = await toolkit(rag, corpus).ingest(files=["notes/*"], reextract=True)
        assert [d.status for d in result.documents] == ["failed", "reextracted"]

    async def test_reextract_of_a_new_file_is_an_ingest(self, corpus, fake_strategies):
        rag = FakeRAG()
        rag.new.add("b.md")
        result = await toolkit(rag, corpus).ingest(files=["notes/*"], reextract=True)
        assert [d.status for d in result.documents] == ["reextracted", "ingested"]

    async def test_unchanged_text_says_so(self):
        rag = FakeRAG()
        rag.unchanged.add("d1")
        result = await toolkit(rag).ingest("Aspirin treats headache.", document_id="d1")
        assert result.status == "unchanged"
        assert "reextract=true" in result.hint and "'d1'" in result.hint
        assert "already stored unchanged" in result.to_llm_text()

    async def test_text_reextract_updates_in_place(self):
        rag = FakeRAG()
        rag.pruned["text"] = {"entities": {"Gene": 1}}
        tk = toolkit(rag)
        result = await tk.call(
            "ingest", {"text": "Aspirin treats headache.", "document_id": "d1", "reextract": True}
        )
        assert rag.calls == [("update", ("d1", True, "ingest"))]
        assert result.status == "reextracted" and result.document_id == "d1"
        assert "ingest(text=..., document_id='d1', reextract=true)" in result.hint
        with pytest.raises(ToolError, match="document_id"):
            await tk.call("ingest", {"text": "Aspirin.", "reextract": True})
        with pytest.raises(ToolError, match="plan applies to files only"):
            await tk.call("ingest", {"text": "Aspirin.", "plan": [{"chunker": "fixed"}]})

    async def test_on_write_policy_finalizes_once_per_call(self, corpus):
        rag = FakeRAG()
        result = await toolkit(rag, corpus, finalize_policy="on_write").ingest(files=["**/*"])
        assert result.finalized and rag.finalized == 1 and len(result.documents) == 4

    async def test_on_write_policy_skips_finalize_when_nothing_changed(self, corpus):
        rag = FakeRAG()
        rag.unchanged.update({"a.md", "b.md", "d1"})
        tk = toolkit(rag, corpus, finalize_policy="on_write")
        files = await tk.ingest(files=["notes/*"])
        assert {d.status for d in files.documents} == {"unchanged"}
        text = await tk.ingest("Aspirin treats headache.", document_id="d1")
        assert text.status == "unchanged"
        assert rag.finalized == 0 and not files.finalized and not text.finalized
        assert "Not finalized" not in files.to_llm_text() + text.to_llm_text()
        rag.unchanged.discard("b.md")
        partly = await tk.ingest(files=["notes/*"])
        assert partly.finalized and rag.finalized == 1

    async def test_on_write_policy_skips_finalize_when_nothing_was_written(self, corpus):
        rag = FakeRAG()
        rag.fail.add("b.md")
        rag.unchanged.add("a.md")
        tk = toolkit(rag, corpus, finalize_policy="on_write")
        failed = await tk.ingest(files=["notes/b.md"])
        mixed = await tk.ingest(files=["notes/*"])
        assert failed.failed == 1 and mixed.failed == 1
        assert rag.finalized == 0 and not failed.finalized and not mixed.finalized

    async def test_on_write_policy_finalizes_after_a_failure_mid_pipeline(self, corpus):
        rag = FakeRAG()
        rag.unchanged.add("a.md")
        ingest = rag.ingest

        async def failing(source=None, **kw):
            if source.endswith("b.md"):
                raise IngestionError("write failed")
            return await ingest(source, **kw)

        rag.ingest = failing
        result = await toolkit(rag, corpus, finalize_policy="on_write").ingest(files=["notes/*"])
        assert result.failed == 1 and result.finalized and rag.finalized == 1

    async def test_on_write_policy_retries_a_failed_finalize(self, corpus):
        rag = FakeRAG()
        finalize = rag.finalize

        async def broken():
            raise RuntimeError("store down")

        rag.finalize = broken
        tk = toolkit(rag, corpus, finalize_policy="on_write")
        failed = await tk.ingest(files=["notes/a.md"])
        assert not failed.finalized and "the next ingest call retries it" in failed.hint
        assert "call finalize to retry" not in failed.hint
        rag.finalize = finalize
        rag.unchanged.add("a.md")
        retried = await tk.new_session().ingest(files=["notes/a.md"])
        assert retried.documents[0].status == "unchanged"
        assert retried.finalized and rag.finalized == 1
        again = await tk.ingest(files=["notes/a.md"])
        assert not again.finalized and rag.finalized == 1

    async def test_concurrent_retries_run_one_finalize(self, corpus):
        from graphrag_sdk.storage.system_store import DedupRunActiveError

        rag = FakeRAG()
        running = []

        async def broken():
            raise RuntimeError("store down")

        async def one_at_a_time():
            if running:
                raise DedupRunActiveError("a dedup run is already active")
            running.append(True)
            await asyncio.sleep(0.02)
            running.clear()
            rag.finalized += 1

        rag.finalize = broken
        tk = toolkit(rag, corpus, finalize_policy="on_write")
        assert not (await tk.ingest(files=["notes/a.md"])).finalized
        rag.finalize = one_at_a_time
        rag.unchanged.add("a.md")
        both = await asyncio.gather(
            tk.new_session().ingest(files=["notes/a.md"]),
            tk.new_session().ingest(files=["notes/a.md"]),
        )
        assert all(r.finalized for r in both) and rag.finalized == 1
        assert not any("finalize failed" in (r.hint or "") for r in both)

    async def test_toolkit_finalize_retries_a_failed_on_write_finalize(self, corpus):
        rag = FakeRAG()
        finalize = rag.finalize

        async def broken():
            raise RuntimeError("store down")

        rag.finalize = broken
        tk = toolkit(rag, corpus, finalize_policy="on_write")
        assert not (await tk.ingest(files=["notes/a.md"])).finalized
        rag.finalize = finalize
        assert (await tk.finalize()).finalized and rag.finalized == 1
        assert (await tk.finalize()).finalized and rag.finalized == 1

    async def test_bad_file_arguments(self, corpus):
        tk = toolkit(FakeRAG(), corpus)
        with pytest.raises(ToolError, match="outside"):
            await tk.ingest(files=["../outside.md"])
        with pytest.raises(ToolError, match="Invalid arguments"):
            await tk.call("ingest", {"files": ["a.md"], "text": "x"})
        with pytest.raises(ToolError, match="Invalid arguments"):
            await tk.call("ingest", {"files": ["*.md"], "plan": [{"chunker": "semantic"}]})


# ── MCP instructions ──────────────────────────────────────────────────


class TestGuide:
    def test_guide_follows_the_served_tools(self, corpus):
        rag = FakeRAG()
        assert guide_for(toolkit(rag, corpus)) == GUIDE + INGEST_GUIDE
        assert guide_for(toolkit(rag)) == GUIDE + TEXT_INGEST_GUIDE
        assert guide_for(toolkit(rag, corpus, read_only=True)) == GUIDE

    @pytest.mark.parametrize("files", [True, False])
    @pytest.mark.parametrize("policy", ["on_write", "never"])
    def test_guide_leaves_out_finalize_when_it_is_not_served(self, corpus, policy, files):
        tk = toolkit(FakeRAG(), corpus if files else None, finalize_policy=policy)
        assert "finalize" not in {s.name for s in tk.tool_specs()}
        guide = guide_for(tk)
        assert "ingest(" in guide and "set_ontology" in guide
        assert "finalize" not in guide

    @pytest.mark.parametrize("files", [True, False])
    def test_guide_leaves_out_set_ontology_when_it_is_not_served(self, corpus, files):
        include = ["ingest", "finalize", "get_ontology"] + (["preview_files"] if files else [])
        tk = toolkit(FakeRAG(), corpus if files else None, include=include)
        guide = guide_for(tk)
        assert "set_ontology" not in guide
        assert "finalize" in guide and "server operator" in guide
        if files:
            assert "preview_files" in guide and "get_ontology" in guide

    def test_ingest_guide_asks_for_the_users_ontology_first(self):
        assert "Ask the user whether they have an ontology" in INGEST_GUIDE
        assert INGEST_GUIDE.index("set_ontology") < INGEST_GUIDE.index("preview_files")
        for step in ("next_offset", "ONE ontology", "at most 50", "finalize once", "reextract"):
            assert step in INGEST_GUIDE

    def test_guides_ask_before_extending_the_users_ontology(self):
        assert "never add to it without asking" in INGEST_GUIDE
        for guide in (INGEST_GUIDE, TEXT_INGEST_GUIDE):
            assert "Unless you designed" in guide
            assert "tell the user what you added" in guide
        assert "do not call set_ontology until the user approves" in " ".join(INGEST_GUIDE.split())
        assert "call set_ontology yourself" not in " ".join(INGEST_GUIDE.split())
        assert "add only what they" in TEXT_INGEST_GUIDE

    def test_cli_reads_files_only_from_an_explicit_root(self, monkeypatch, corpus):
        pytest.importorskip("mcp")
        import sys

        import graphrag_sdk.mcp.server as server_mod
        from graphrag_sdk.mcp import __main__ as cli

        seen: list[Any] = []

        class Server:
            def __init__(self, rag, **kw):
                seen.append(kw["files_root"])

        monkeypatch.setattr(server_mod, "GraphRAGMCPServer", Server)
        monkeypatch.setattr(cli, "_build_rag", lambda: None)
        monkeypatch.setattr(cli.asyncio, "run", lambda coro: coro.close())
        monkeypatch.delenv("GRAPHRAG_MCP_FILES_ROOT", raising=False)
        monkeypatch.chdir(corpus)
        monkeypatch.setattr(sys, "argv", ["graphrag-mcp"])
        cli.main()
        monkeypatch.setattr(sys, "argv", ["graphrag-mcp", "--files-root", str(corpus)])
        cli.main()
        assert seen == [None, str(corpus)]
        monkeypatch.setattr(sys, "argv", ["graphrag-mcp", "--files-root", "/"])
        with pytest.raises(SystemExit, match="filesystem root"):
            cli.main()

    def test_server_passes_files_root_and_picks_the_guide(self, corpus):
        pytest.importorskip("mcp")
        from graphrag_sdk.mcp.server import GraphRAGMCPServer

        server = GraphRAGMCPServer(FakeRAG(), files_root=corpus)
        assert server.toolkit.files_root == corpus.resolve()
        assert server.instructions == GUIDE + INGEST_GUIDE
        assert "preview_files" in [t["name"] for t in server.tool_dicts()]
        assert GraphRAGMCPServer(FakeRAG(), instructions="x").instructions == "x"
        assert server.toolkit._max_file_bytes == fs.MAX_FILE_BYTES
        capped = GraphRAGMCPServer(FakeRAG(), files_root=corpus, max_file_bytes=10)
        assert capped.toolkit._max_file_bytes == 10


# ── Review fixes (#275) ──────────────────────────────────────────────


class TestOpenConfined:
    def test_reads_a_file_under_the_root(self, corpus):
        assert fs.read_confined(corpus, "notes/b.md") == b"# Beta\n\nBeta body."

    @pytest.mark.parametrize("rel", ["../outside.md", "/etc/hosts", ""])
    def test_paths_outside_the_root_are_refused(self, corpus, rel):
        with pytest.raises(ToolError, match="no longer a file under the files root"):
            fs.open_confined(corpus, rel)

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    def test_a_leaf_swapped_for_a_symlink_is_refused(self, corpus):
        real = fs.canonical_file(corpus, "notes/b.md")
        (corpus / "notes" / "b.md").unlink()
        (corpus / "notes" / "b.md").symlink_to(corpus.parent / "outside.md")
        with pytest.raises(ToolError, match="no longer a file"):
            fs.read_confined(corpus, real)

    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    def test_a_folder_swapped_for_a_symlink_is_refused(self, corpus):
        real = fs.canonical_file(corpus, "notes/b.md")
        elsewhere = corpus.parent / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "b.md").write_text("outside the root")
        (corpus / "notes").rename(corpus / "old_notes")
        (corpus / "notes").symlink_to(elsewhere, target_is_directory=True)
        with pytest.raises(ToolError, match="no longer a file"):
            fs.read_confined(corpus, real)

    @pytest.mark.skipif(os.name == "nt", reason="POSIX-only guarantee; symlinks need privileges")
    def test_a_root_swapped_for_a_symlink_is_refused(self, corpus):
        root = fs.resolve_root(corpus)
        assert fs.read_confined(root, "notes/b.md") == b"# Beta\n\nBeta body."
        outside = corpus.parent / "outside_root"
        (outside / "notes").mkdir(parents=True)
        (outside / "notes" / "b.md").write_text("OUTSIDE SECRET")
        corpus.rename(corpus.parent / "old_docs")
        corpus.symlink_to(outside, target_is_directory=True)
        with pytest.raises(ToolError, match="files root is no longer the folder"):
            fs.read_confined(root, "notes/b.md")

    @pytest.mark.skipif(os.name == "nt", reason="POSIX-only guarantee")
    async def test_a_later_toolkit_does_not_bless_a_replaced_root(self, corpus):
        from graphrag_sdk.core.context import Context

        rag = FakeRAG()
        loaders = []
        original = rag.ingest

        async def ingest(source=None, **kw):
            loaders.append(kw["loader"])
            return await original(source, **kw)

        rag.ingest = ingest
        first = toolkit(rag, corpus)
        corpus.rename(corpus.parent / "old_docs")
        (corpus / "notes").mkdir(parents=True)
        (corpus / "notes" / "a.md").write_text("REPLACED")
        toolkit(rag, corpus)  # a second toolkit on the same path sees the new folder
        await first.ingest(files=["notes/a.md"])
        with pytest.raises(ToolError, match="files root is no longer the folder"):
            await loaders[0].load(str(corpus / "notes" / "a.md"), Context())

    @pytest.mark.skipif(os.name == "nt", reason="POSIX-only guarantee; symlinks need privileges")
    def test_a_folder_above_the_root_swapped_for_a_symlink_is_refused(self, tmp_path):
        (tmp_path / "parent" / "docs").mkdir(parents=True)
        (tmp_path / "parent" / "docs" / "a.md").write_text("inside")
        root = fs.resolve_root(tmp_path / "parent" / "docs")
        (tmp_path / "other" / "docs").mkdir(parents=True)
        (tmp_path / "other" / "docs" / "a.md").write_text("OUTSIDE SECRET")
        (tmp_path / "parent").rename(tmp_path / "old_parent")
        (tmp_path / "parent").symlink_to(tmp_path / "other", target_is_directory=True)
        with pytest.raises(ToolError, match="files root is no longer the folder"):
            fs.read_confined(root, "a.md")

    @pytest.mark.skipif(
        os.name == "nt" or os.geteuid() == 0, reason="root reads any file; no POSIX modes"
    )
    def test_an_unreadable_file_says_permission_denied(self, corpus):
        os.chmod(corpus / "notes" / "b.md", 0)
        try:
            with pytest.raises(ToolError, match="permission denied") as caught:
                fs.read_confined(corpus, "notes/b.md")
            assert "no longer a file" not in str(caught.value)
        finally:
            os.chmod(corpus / "notes" / "b.md", 0o644)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs here")
    def test_a_fifo_is_refused_without_blocking(self, corpus):
        os.mkfifo(corpus / "pipe.md")
        start = time.monotonic()
        with pytest.raises(ToolError, match="no longer a file"):
            fs.open_confined(corpus, "pipe.md")
        assert time.monotonic() - start < 2

    def test_the_size_cap_is_checked_on_the_open_file(self, corpus):
        with pytest.raises(ToolError, match="larger than max_file_bytes"):
            fs.open_confined(corpus, "notes/a.md", max_bytes=100)


def _posix_opened_path(fd: int):
    """What ``files._opened_path`` reads on Windows, read on POSIX: the open
    file's path as the system names it now."""
    import sys
    from pathlib import Path

    if sys.platform == "darwin":
        import fcntl

        raw = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))
        return Path(raw.split(b"\0", 1)[0].decode())
    return Path(os.readlink(f"/proc/self/fd/{fd}"))


@pytest.mark.skipif(os.name == "nt", reason="stands in for Windows on POSIX")
class TestOpenConfinedWithoutDirFd:
    """The Windows path, run on POSIX: the file is opened by name, then its
    own path must be the path that was checked."""

    @pytest.fixture(autouse=True)
    def by_name(self, monkeypatch):
        monkeypatch.setattr(fs, "_FD_WALK", False)
        monkeypatch.setattr(fs, "_opened_path", _posix_opened_path)

    @pytest.fixture
    def root(self, corpus):
        return fs.resolve_root(corpus)

    @staticmethod
    def swap_after_the_check(monkeypatch, swap):
        """Run ``swap`` between the containment check and the open."""
        check = fs._inside

        def checked(root, path):
            inside = check(root, path)
            monkeypatch.setattr(fs, "_inside", check)
            swap()
            return inside

        monkeypatch.setattr(fs, "_inside", checked)

    @staticmethod
    def folder_to(root, target):
        def swap():
            (root / "notes").rename(root / "old_notes")
            (root / "notes").symlink_to(target, target_is_directory=True)

        return swap

    @pytest.fixture
    def elsewhere(self, root):
        folder = root.parent / "elsewhere"
        folder.mkdir()
        (folder / "b.md").write_text("OUTSIDE SECRET")
        return folder

    def test_reads_a_file_under_the_root(self, root):
        assert fs.read_confined(root, "notes/b.md") == b"# Beta\n\nBeta body."

    def test_without_the_check_a_swapped_folder_is_followed(self, root, elsewhere, monkeypatch):
        # What the check is for: opening by name follows the link swapped in.
        monkeypatch.setattr(fs, "_opened_path", lambda fd: None)
        self.swap_after_the_check(monkeypatch, self.folder_to(root, elsewhere))
        assert fs.read_confined(root, "notes/b.md") == b"OUTSIDE SECRET"

    def test_a_folder_swapped_after_the_check_is_refused(self, root, elsewhere, monkeypatch):
        self.swap_after_the_check(monkeypatch, self.folder_to(root, elsewhere))
        with pytest.raises(ToolError, match="no longer a file under the files root"):
            fs.read_confined(root, "notes/b.md")

    def test_a_leaf_swapped_after_the_check_is_refused(self, root, monkeypatch):
        def swap():
            (root / "notes" / "b.md").unlink()
            (root / "notes" / "b.md").symlink_to(root.parent / "outside.md")

        self.swap_after_the_check(monkeypatch, swap)
        with pytest.raises(ToolError, match="no longer a file under the files root"):
            fs.read_confined(root, "notes/b.md")

    def test_a_swap_to_a_hidden_file_inside_the_root_is_refused(self, root, monkeypatch):
        def swap():
            (root / "notes" / "b.md").unlink()
            (root / "notes" / "b.md").symlink_to(root / ".secret.md")

        self.swap_after_the_check(monkeypatch, swap)
        with pytest.raises(ToolError, match="no longer a file under the files root"):
            fs.read_confined(root, "notes/b.md")

    def test_a_link_swapped_in_before_the_open_is_refused(self, root):
        # Swapped after canonical_file() validated the path, before the open:
        # resolving the path now leads to the hidden file, under the root.
        (root / "notes" / "b.md").unlink()
        (root / "notes" / "b.md").symlink_to(root / ".secret.md")
        with pytest.raises(ToolError, match="no longer a file under the files root"):
            fs.read_confined(root, "notes/b.md")

    def test_an_unreadable_open_path_is_refused(self, root, monkeypatch):
        def fail(fd):
            raise OSError("no path")

        monkeypatch.setattr(fs, "_opened_path", fail)
        with pytest.raises(ToolError, match="no longer a file under the files root"):
            fs.read_confined(root, "notes/b.md")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (r"\\?\C:\docs\a.md", r"C:\docs\a.md"),
        (r"\\?\UNC\srv\share\a.md", r"\\srv\share\a.md"),
        (r"C:\docs\a.md", r"C:\docs\a.md"),
        ("/srv/docs/a.md", "/srv/docs/a.md"),
    ],
)
def test_the_extended_length_prefix_is_dropped(path, expected):
    assert fs._strip_extended_prefix(path) == expected


@pytest.mark.skipif(os.name != "nt", reason="GetFinalPathNameByHandleW is Windows-only")
def test_the_opened_path_is_spelled_as_the_validated_path(tmp_path):
    # open_confined requires the opened file's path to be root / rel exactly,
    # with root from resolve_root and rel from canonical_file.
    root = fs.resolve_root(tmp_path)
    (root / "Notes").mkdir()
    (root / "Notes" / "A.md").write_text("x")
    rel = fs.canonical_file(root, "notes/a.md")
    fd = os.open(root / rel, os.O_RDONLY)
    try:
        assert fs._opened_path(fd) == root / rel
    finally:
        os.close(fd)
    assert fs.read_confined(root, rel) == b"x"


class TestDocumentFromBytes:
    def test_markdown_keeps_its_structure(self):
        doc = fs.document_from_bytes("notes/a.md", b"# Title\r\n\nBody text.\r\n")
        assert doc.text == "# Title\n\nBody text.\n"
        assert doc.document_info.metadata["loader"] == "markdown"
        assert doc.elements and doc.document_info.path == "notes/a.md"

    def test_a_byte_order_mark_changes_nothing(self):
        data = b"# Title\n\nBody text.\n"
        doc = fs.document_from_bytes("a.md", b"\xef\xbb\xbf" + data)
        assert doc.text == data.decode()
        assert doc.elements == fs.document_from_bytes("a.md", data).elements

    def test_text(self):
        doc = fs.document_from_bytes("q1.txt", b"plain\rtext")
        assert doc.text == "plain\ntext" and doc.document_info.metadata["loader"] == "text"
        assert not doc.elements

    def test_non_utf8_is_a_loader_error(self):
        with pytest.raises(LoaderError, match="not UTF-8"):
            fs.document_from_bytes("bad.txt", b"\xff\xfe bad")

    def test_a_pdf_is_read_within_the_pdf_limits(self, tmp_path, monkeypatch):
        pytest.importorskip("pypdf")
        from functools import partial

        from graphrag_sdk.ingestion.loaders.pdf_loader import read_pdf_isolated

        _text_pdf(tmp_path / "r.pdf", 3)
        data = (tmp_path / "r.pdf").read_bytes()
        assert "page2" in fs.document_from_bytes("r.pdf", data).text
        monkeypatch.setattr(fs, "read_pdf_isolated", partial(read_pdf_isolated, max_pages=2))
        # Refused as over the limit, not reported as a PDF that failed to parse.
        with pytest.raises(LoaderError, match=r"^PDF 'r.pdf' has 3 pages, over max_pages=2\.$"):
            fs.document_from_bytes("r.pdf", data)
        monkeypatch.setattr(fs, "read_pdf_isolated", partial(read_pdf_isolated, max_chars=20))
        with pytest.raises(LoaderError, match=r"^PDF 'r.pdf' has more than max_chars=20 "):
            fs.document_from_bytes("r.pdf", data)


class TestPreviewConfinement:
    @pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
    async def test_a_symlink_swapped_in_after_the_check_is_not_read(self, corpus, monkeypatch):
        (corpus.parent / "outside.md").write_text("TOP SECRET outside")
        original = fs.canonical_file

        def racing(root, rel):
            real = original(root, rel)
            (root / rel).unlink()
            (root / rel).symlink_to(corpus.parent / "outside.md")
            return real

        monkeypatch.setattr(fs, "canonical_file", racing)
        result = await toolkit(FakeRAG(), corpus).preview_files("notes/b.md")
        assert result.files[0].error and "SECRET" not in result.model_dump_json()


class TestPreviewPaging:
    async def test_pages_fit_the_result_cap_and_cover_every_file_once(self, tmp_path):
        from graphrag_sdk.mcp.server import fit_json

        root = tmp_path / "many"
        root.mkdir()
        names = [f"{i:03d}_" + "n" * 180 + ".md" for i in range(60)]
        for name in names:
            (root / name).write_text("words and more words " * 100)
        tk = toolkit(FakeRAG(), root)
        seen: list[str] = []
        offset: int | None = 0
        sizes: list[int] = []
        while offset is not None:
            page = await tk.preview_files(offset=offset, limit=50, max_chars=1000)
            data = page.model_dump(exclude_none=True)
            assert "truncated" not in json.loads(fit_json(data))  # the MCP cap cuts nothing
            assert page.files and all(f.sample for f in page.files)
            seen += [f.path for f in page.files]
            if page.next_offset is not None:
                # next_offset is the first file this page left out
                assert page.next_offset == offset + len(page.files)
            offset = page.next_offset
            sizes.append(len(page.files))
        assert seen == sorted(names)
        assert sizes[0] < 50  # 50 such files would overflow the cap


class _SlowUpdates(FakeRAG):
    def __init__(self):
        super().__init__()
        self.active = 0
        self.peak = 0

    async def update(self, *args, **kw):
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        try:
            return await super().update(*args, **kw)
        finally:
            self.active -= 1


class TestUpdatesRunOneAtATime:
    async def test_across_files_text_and_sessions(self, corpus, fake_strategies):
        rag = _SlowUpdates()
        tk = toolkit(rag, corpus)
        await asyncio.gather(
            tk.ingest(files=["notes/*", "reports/**/*", "readme.rst"], reextract=True),
            tk.new_session().ingest(files=["notes/*"], reextract=True),
            tk.new_session().ingest(text="Alice works at Acme.", document_id="t", reextract=True),
        )
        assert sum(c[0] == "update" for c in rag.calls) == 7
        assert rag.peak == 1


class _Held(FakeRAG):
    """Ingests and updates wait on ``gates[document_id]`` when one is set."""

    def __init__(self):
        super().__init__()
        self.gates: dict[str, asyncio.Event] = {}
        self.entered: list[str] = []
        self.active = 0
        self.peak = 0

    async def _hold(self, key: str) -> None:
        self.entered.append(key)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if key in self.gates:
                await self.gates[key].wait()
        finally:
            self.active -= 1

    async def ingest(self, source=None, *, document_id=None, **kw):
        await self._hold(document_id)
        return await super().ingest(source, document_id=document_id, **kw)

    async def update(self, source=None, *, document_id=None, **kw):
        await self._hold(document_id)
        return await super().update(source, document_id=document_id, **kw)


async def _settle() -> None:
    # Long enough for a file's load, which runs in a thread, to finish.
    for _ in range(3):
        await asyncio.sleep(0.02)
        for _ in range(20):
            await asyncio.sleep(0)


def _lock_is_free(tk: GraphRAGToolkit) -> bool:
    lock = tk._ingest_lock()
    return lock._ingests == 0 and not lock._updating and lock._updates_waiting == 0


class TestIngestsAndUpdatesDoNotOverlap:
    """An update's orphan cleanup must not run beside an ingest in another session."""

    async def test_an_update_waits_for_a_running_text_ingest(self, corpus):
        rag = _Held()
        rag.gates["a"] = asyncio.Event()
        tk = toolkit(rag, corpus)
        ingest = asyncio.create_task(tk.ingest(text="A", document_id="a"))
        await _settle()
        update = asyncio.create_task(
            tk.new_session().ingest(text="B", document_id="b", reextract=True)
        )
        await _settle()
        assert rag.entered == ["a"]
        rag.gates["a"].set()
        await asyncio.gather(ingest, update)
        assert rag.entered == ["a", "b"] and rag.peak == 1
        assert _lock_is_free(tk)

    async def test_an_update_waits_for_a_new_file(self, corpus, fake_strategies):
        rag = _Held()
        rag.gates["file:notes/b.md"] = asyncio.Event()
        tk = toolkit(rag, corpus)
        ingest = asyncio.create_task(tk.ingest(files=["notes/b.md"]))
        await _settle()
        update = asyncio.create_task(tk.new_session().ingest(files=["notes/a.md"], reextract=True))
        await _settle()
        assert rag.entered == ["file:notes/b.md"]
        rag.gates["file:notes/b.md"].set()
        await asyncio.gather(ingest, update)
        assert rag.entered == ["file:notes/b.md", "file:notes/a.md"]
        assert ("update", ("notes/a.md", True, "ingest")) in rag.calls

    async def test_an_ingest_waits_for_a_running_update(self, corpus, fake_strategies):
        rag = _Held()
        rag.gates["file:notes/a.md"] = asyncio.Event()
        tk = toolkit(rag, corpus)
        update = asyncio.create_task(tk.ingest(files=["notes/a.md"], reextract=True))
        await _settle()
        text = asyncio.create_task(tk.new_session().ingest(text="A", document_id="a"))
        files = asyncio.create_task(tk.new_session().ingest(files=["notes/b.md"]))
        await _settle()
        assert rag.entered == ["file:notes/a.md"]
        rag.gates["file:notes/a.md"].set()
        await asyncio.gather(update, text, files)
        assert rag.entered[0] == "file:notes/a.md"
        assert sorted(rag.entered[1:]) == ["a", "file:notes/b.md"]

    async def test_ingests_run_together(self, corpus, fake_strategies):
        rag = _Held()
        for key in ("a", "c", "file:notes/a.md", "file:notes/b.md"):
            rag.gates[key] = asyncio.Event()
        tk = toolkit(rag, corpus)
        calls = [
            asyncio.create_task(tk.ingest(text="A", document_id="a")),
            asyncio.create_task(tk.new_session().ingest(text="C", document_id="c")),
            asyncio.create_task(tk.new_session().ingest(files=["notes/*"])),
        ]
        await _settle()
        assert rag.active == 4
        for gate in rag.gates.values():
            gate.set()
        await asyncio.gather(*calls)
        assert _lock_is_free(tk)

    async def test_a_waiting_update_goes_before_later_ingests(self, corpus):
        rag = _Held()
        rag.gates["a"] = asyncio.Event()
        rag.gates["b"] = asyncio.Event()
        tk = toolkit(rag, corpus)
        first = asyncio.create_task(tk.ingest(text="A", document_id="a"))
        await _settle()
        update = asyncio.create_task(
            tk.new_session().ingest(text="B", document_id="b", reextract=True)
        )
        await _settle()
        later = asyncio.create_task(tk.new_session().ingest(text="C", document_id="c"))
        await _settle()
        assert rag.entered == ["a"]
        rag.gates["a"].set()
        await _settle()
        assert rag.entered == ["a", "b"]
        rag.gates["b"].set()
        await asyncio.gather(first, update, later)
        assert rag.entered == ["a", "b", "c"]

    async def test_cancelled_holders_give_the_lock_back(self, corpus):
        rag = _Held()
        for key in ("a", "b", "c"):
            rag.gates[key] = asyncio.Event()
        tk = toolkit(rag, corpus)
        # A cancelled ingest lets the update through.
        ingest = asyncio.create_task(tk.ingest(text="A", document_id="a"))
        await _settle()
        update = asyncio.create_task(
            tk.new_session().ingest(text="B", document_id="b", reextract=True)
        )
        await _settle()
        ingest.cancel()
        await _settle()
        assert rag.entered == ["a", "b"]
        # A cancelled update lets the ingest through.
        later = asyncio.create_task(tk.new_session().ingest(text="C", document_id="c"))
        await _settle()
        assert rag.entered == ["a", "b"]
        update.cancel()
        await _settle()
        assert rag.entered == ["a", "b", "c"]
        rag.gates["c"].set()
        await later
        with pytest.raises(asyncio.CancelledError):
            await asyncio.gather(ingest, update)
        assert _lock_is_free(tk)

    async def test_a_cancelled_waiting_update_lets_held_back_ingests_through(self, corpus):
        rag = _Held()
        rag.gates["a"] = asyncio.Event()
        tk = toolkit(rag, corpus)
        running = asyncio.create_task(tk.ingest(text="A", document_id="a"))
        await _settle()
        update = asyncio.create_task(
            tk.new_session().ingest(text="B", document_id="b", reextract=True)
        )
        await _settle()
        later = asyncio.create_task(tk.new_session().ingest(text="C", document_id="c"))
        await _settle()
        assert rag.entered == ["a"]
        update.cancel()
        await later
        assert rag.entered == ["a", "c"]
        rag.gates["a"].set()
        await running
        with pytest.raises(asyncio.CancelledError):
            await update
        assert "b" not in rag.entered and _lock_is_free(tk)

    @pytest.mark.parametrize("document_id", ["b", None])
    async def test_a_plain_text_ingest_of_a_stored_document_holds_the_lock_alone(
        self, corpus, document_id
    ):
        # Changed text under a stored id is replaced through update() by the
        # SDK, so its orphan cleanup must not run beside another ingest. With
        # no id, the id is the one the SDK derives from the text.
        rag = _Held()
        text = "B v2"
        stored_id = GraphRAG._resolve_document_id(None, text, document_id)
        rag.records[stored_id] = DocumentRecord(path=stored_id)
        rag.gates["a"] = asyncio.Event()
        tk = toolkit(rag, corpus)
        running = asyncio.create_task(tk.ingest(text="A", document_id="a"))
        await _settle()
        replace = asyncio.create_task(tk.new_session().ingest(text=text, document_id=document_id))
        await _settle()
        assert rag.entered == ["a"]
        rag.gates["a"].set()
        await asyncio.gather(running, replace)
        assert rag.entered == ["a", document_id] and rag.peak == 1
        assert _lock_is_free(tk)

    async def test_text_stored_by_a_running_write_is_then_replaced_alone(self, corpus):
        # The second write of "b" decides whether "b" is stored only once the
        # first is done, so it sees the document the first one stored.
        rag = _Held()
        rag.gates["b"] = asyncio.Event()
        rag.gates["a"] = asyncio.Event()
        tk = toolkit(rag, corpus)
        creating = asyncio.create_task(tk.ingest(text="B", document_id="b"))
        await _settle()
        other = asyncio.create_task(tk.new_session().ingest(text="A", document_id="a"))
        replacing = asyncio.create_task(tk.new_session().ingest(text="B v2", document_id="b"))
        await _settle()
        assert rag.entered == ["b", "a"]
        rag.records["b"] = DocumentRecord(path="b")
        rag.gates.pop("b").set()
        await _settle()
        assert rag.entered == ["b", "a"]  # waits for "a" to finish
        rag.gates["a"].set()
        await asyncio.gather(creating, other, replacing)
        assert rag.entered == ["b", "a", "b"]
        assert _lock_is_free(tk)

    async def test_a_new_file_stored_by_a_running_write_is_updated(self, corpus, fake_strategies):
        rag = _Held()
        rag.gates["file:notes/a.md"] = asyncio.Event()
        tk = toolkit(rag, corpus)
        creating = asyncio.create_task(tk.ingest(files=["notes/a.md"]))
        await _settle()
        again = asyncio.create_task(tk.new_session().ingest(files=["notes/a.md"]))
        await _settle()
        assert rag.entered == ["file:notes/a.md"]
        rag.records["file:notes/a.md"] = DocumentRecord(path="notes/a.md")
        rag.gates.pop("file:notes/a.md").set()
        first, second = await asyncio.gather(creating, again)
        assert [c[0] for c in rag.calls if c[0] in ("ingest_file", "update")] == [
            "ingest_file",
            "update",
        ]
        assert first.documents[0].status == "ingested"
        assert second.documents[0].status == "updated"
        assert _lock_is_free(tk)


class TestStoredFilesGoThroughUpdate:
    async def test_edited_new_and_unchanged_files(self, corpus, fake_strategies):
        rag = FakeRAG()
        rag.records["file:notes/a.md"] = DocumentRecord(path="notes/a.md", content_hash="old")
        rag.records["file:readme.rst"] = DocumentRecord(path="readme.rst", content_hash="same")
        rag.unchanged = {"readme.rst"}
        result = await toolkit(rag, corpus).ingest(files=["notes/*", "readme.rst"])
        status = {d.path: d.status for d in result.documents}
        assert status == {
            "notes/a.md": "updated",
            "notes/b.md": "ingested",
            "readme.rst": "unchanged",
        }
        updates = sorted(c[1] for c in rag.calls if c[0] == "update")
        assert updates == [("notes/a.md", False, "ingest"), ("readme.rst", False, "ingest")]
        assert ("ingest_file", ("notes/b.md", "file:notes/b.md")) in rag.calls
        ids = {d.path: d.document_id for d in result.documents}
        assert ids["notes/a.md"] == "file:notes/a.md" and ids["readme.rst"] == "file:readme.rst"

    async def test_document_ids_are_file_and_the_path_under_the_root(self, corpus, fake_strategies):
        rag = FakeRAG()
        result = await toolkit(rag, corpus).ingest(files=["reports/2024/q1.txt"])
        doc = result.documents[0]
        assert doc.path == "reports/2024/q1.txt" and doc.document_id == "file:reports/2024/q1.txt"
        assert ("ingest_file", ("reports/2024/q1.txt", "file:reports/2024/q1.txt")) in rag.calls
        rag._graph_store.get_document_record.assert_awaited_with("file:reports/2024/q1.txt")

    async def test_a_file_id_is_accepted_as_its_path(self, corpus, fake_strategies):
        rag = FakeRAG()
        result = await toolkit(rag, corpus).ingest(files=["file:notes/b.md"])
        assert result.documents[0].path == "notes/b.md"
        assert result.documents[0].document_id == "file:notes/b.md"

    @pytest.mark.skipif(os.name == "nt", reason="':' is not allowed in Windows file names")
    async def test_a_real_path_starting_with_file_is_taken_as_given(self, corpus, fake_strategies):
        (corpus / "file:notes.md").write_text("A file whose name starts with file:.")
        rag = FakeRAG()
        result = await toolkit(rag, corpus).ingest(files=["file:notes.md"])
        assert result.documents[0].path == "file:notes.md"
        assert result.documents[0].document_id == "file:file:notes.md"

    async def test_a_failed_file_reports_its_id(self, corpus):
        rag = FakeRAG()
        rag.fail.add("b.md")
        result = await toolkit(rag, corpus).ingest(files=["notes/b.md"])
        assert result.documents[0].status == "failed"
        assert result.documents[0].document_id == "file:notes/b.md"


class TestTextReextractOfAFile:
    @pytest.mark.parametrize(
        "record",
        [
            DocumentRecord(path="/elsewhere/a.md"),  # read by the SDK from a file
            DocumentRecord(path="reports/q1.txt"),  # a path other than its id
            DocumentRecord(path="notes/a.md", kind="structured"),
            # GraphRAG.ingest("notes/a.md") from the corpus folder: path == id
            DocumentRecord(path="notes/a.md", loader="markdown"),
            DocumentRecord(path="notes/a.md", loader="pdf"),
        ],
    )
    @pytest.mark.parametrize("reextract", [True, False])
    async def test_is_refused(self, corpus, record, reextract):
        rag = FakeRAG()
        rag.records["notes/a.md"] = record
        with pytest.raises(ToolError, match="was read from a file") as err:
            await toolkit(rag, corpus).ingest(
                text="replacement", document_id="notes/a.md", reextract=reextract
            )
        assert "ingest(files=[...], reextract=true)" in (err.value.hint or "")
        assert not [c for c in rag.calls if c[0] in ("update", "ingest_text")]

    @pytest.mark.parametrize("root", [True, False])
    @pytest.mark.parametrize("reextract", [True, False])
    async def test_a_file_id_is_refused(self, corpus, root, reextract):
        # Refused whether or not it is stored, and without a files root too.
        rag = FakeRAG()
        with pytest.raises(ToolError, match="starts with 'file:'") as err:
            await toolkit(rag, corpus if root else None).ingest(
                text="replacement", document_id="file:notes/a.md", reextract=reextract
            )
        assert err.value.hint == "To extract a file again, use ingest(files=[...], reextract=true)."
        assert not [c for c in rag.calls if c[0] in ("update", "ingest_text")]
        rag._graph_store.get_document_record.assert_not_awaited()

    async def test_a_text_under_a_files_path_is_its_own_document(self, corpus):
        rag = FakeRAG()
        rag.records["file:notes/a.md"] = DocumentRecord(path="notes/a.md")
        result = await toolkit(rag, corpus).ingest(text="memo", document_id="notes/a.md")
        assert result.status == "ingested" and result.document_id == "notes/a.md"
        assert rag.calls == [("ingest_text", ("memo", "notes/a.md"))]

    @pytest.mark.parametrize("reextract", [True, False])
    async def test_a_stored_document_named_after_a_file_under_the_root_is_refused(
        self, corpus, reextract
    ):
        # A document stored without loader metadata (a custom loader) whose id
        # is the path of a file under the files root.
        rag = FakeRAG()
        rag.records["notes/a.md"] = DocumentRecord(path="notes/a.md")
        with pytest.raises(ToolError, match="was read from a file"):
            await toolkit(rag, corpus).ingest(
                text="replacement", document_id="notes/a.md", reextract=reextract
            )
        assert not [c for c in rag.calls if c[0] in ("update", "ingest_text")]
        # Without a files root nothing says it was a file.
        result = await toolkit(rag).ingest(
            text="replacement", document_id="notes/a.md", reextract=reextract
        )
        assert result.document_id == "notes/a.md"

    async def test_a_path_that_differs_from_the_id_is_refused(self):
        rag = FakeRAG()
        rag.records["doc"] = DocumentRecord(path="reports/q1.txt")
        with pytest.raises(ToolError, match="was read from a file"):
            await toolkit(rag).ingest(text="replacement", document_id="doc", reextract=True)

    async def test_a_file_under_the_id_derived_from_the_text_is_refused(self):
        # A file ingested with an explicit id that a text without one derives.
        rag = FakeRAG()
        derived = GraphRAG._resolve_document_id(None, "replacement", None)
        rag.records[derived] = DocumentRecord(path="/elsewhere/a.md", loader="markdown")
        with pytest.raises(ToolError, match="was read from a file"):
            await toolkit(rag).ingest(text="replacement")
        assert not [c for c in rag.calls if c[0] in ("update", "ingest_text")]

    async def test_a_text_document_is_reextracted(self, corpus):
        rag = FakeRAG()
        rag.records["memo"] = DocumentRecord(path="memo")
        result = await toolkit(rag, corpus).ingest(text="new", document_id="memo", reextract=True)
        assert result.status == "reextracted"


class TestFinalizeFailureKeepsTheResult:
    async def test_on_write(self, corpus):
        rag = FakeRAG()

        async def broken():
            raise RuntimeError("graph is busy")

        rag.finalize = broken
        tk = toolkit(rag, corpus, finalize_policy="on_write")
        result = await tk.ingest(text="Alice works at Acme.", document_id="d")
        assert result.status == "ingested" and result.nodes_created == 2
        assert not result.finalized
        assert result.hint.startswith(
            "The documents were written, but finalize failed (RuntimeError); "
            "the next ingest call retries it"
        )
        assert "graph is busy" not in result.hint


class _SlowStore(FakeOntologyStore):
    async def load(self) -> Ontology:
        await asyncio.sleep(0.01)
        return self.ontology.model_copy(deep=True)


class TestSetOntologyIsAtomic:
    async def test_concurrent_calls_keep_both_types(self):
        rag = FakeRAG()
        rag._ontology_store = _SlowStore()
        tk = toolkit(rag)
        await asyncio.gather(
            tk.set_ontology(entities=[{"label": "Person"}]),
            tk.new_session().set_ontology(entities=[{"label": "Company"}]),
        )
        labels = {e.label for e in rag._ontology_store.ontology.entities}
        assert labels == {"Person", "Company"}

    async def test_a_pending_constructor_ontology_is_registered_first(self):
        rag = FakeRAG(ontology=Ontology(entities=[Entity(label="Drug")]))
        rag._ontology_initialized = False
        await toolkit(rag).set_ontology(entities=[{"label": "Person"}])
        assert rag.calls[0][0] == "register_pending"
        labels = {e.label for e in rag._ontology_store.ontology.entities}
        assert labels == {"Drug", "Person"}

    async def test_the_extractor_ontology_is_refreshed_from_the_store(self):
        rag = FakeRAG(stored=Ontology(entities=[Entity(label="Person")]))
        rag.ontology = Ontology()  # stale

        async def described(label, description):  # writes to the store only
            store = rag._ontology_store
            ents = [
                e.model_copy(update={"description": description}) if e.label == label else e
                for e in store.ontology.entities
            ]
            store.ontology = store.ontology.model_copy(update={"entities": ents})
            return store.ontology

        rag.set_entity_description = described
        await toolkit(rag).set_ontology(entities=[{"label": "Person", "description": "A human"}])
        assert [(e.label, e.description) for e in rag.ontology.entities] == [("Person", "A human")]
