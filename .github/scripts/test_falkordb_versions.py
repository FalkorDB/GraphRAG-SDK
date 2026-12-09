"""Tests for falkordb_versions.py: the matrix each CI trigger gets.

Standard library only, so the resolver job runs them before it resolves:
``python3 -m unittest discover -s .github/scripts``. Docker Hub is never
contacted; ``fetch_tags`` is replaced.
"""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from unittest import mock

import falkordb_versions as fv

HUB_TAGS = [
    "latest",
    "edge",
    "edge-alpine",
    "v4.22.6",
    "v4.22.6-alpine",
    "v4.9.1",
    "6.2.1",
    "6.10.0-rc1",
    "6.0.2",
    "7.0.0",
]


def run_main(*argv: str) -> list[dict[str, str]]:
    """The matrix ``main`` prints for ``argv``, read back from stdout."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        fv.main([*argv, "--json"])
    return json.loads(out.getvalue())


class PinnedMatrix(unittest.TestCase):
    """Pushes, pull requests and an empty manual tag."""

    def test_is_the_pins_one_per_engine_without_edge(self):
        with mock.patch.object(
            fv, "fetch_tags", side_effect=AssertionError("no network")
        ):
            self.assertEqual(
                run_main(),
                [
                    {"engine": "C", "version": fv.PINNED["C"]},
                    {"engine": "Rust", "version": fv.PINNED["Rust"]},
                ],
            )

    def test_prints_the_github_output_line(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            fv.main([])
        self.assertTrue(out.getvalue().startswith("matrix=["))


class NightlyMatrix(unittest.TestCase):
    """``--newest --edge``: what the schedule runs."""

    def test_newest_release_per_engine_then_edge(self):
        with mock.patch.object(fv, "fetch_tags", return_value=HUB_TAGS):
            matrix = run_main("--newest", "--edge")
        self.assertEqual(
            matrix,
            [
                {"engine": "C", "version": "v4.22.6"},
                {"engine": "Rust", "version": "6.2.1"},
                {"engine": "edge", "version": "edge"},
            ],
        )

    def test_edge_stays_when_docker_hub_cannot_be_read(self):
        # Without edge the nightly would pass without testing it.
        with mock.patch.object(fv, "fetch_tags", side_effect=OSError("down")):
            matrix = run_main("--newest", "--edge")
        self.assertEqual(matrix[-1], {"engine": "edge", "version": "edge"})
        self.assertEqual(
            [entry["version"] for entry in matrix[:2]], list(fv.PINNED.values())
        )

    def test_newest_alone_has_no_edge(self):
        with mock.patch.object(fv, "fetch_tags", return_value=HUB_TAGS):
            self.assertNotIn("edge", [e["engine"] for e in run_main("--newest")])


class ManualTag(unittest.TestCase):
    """``--tag``: a workflow_dispatch run with ``falkordb_image_tag`` set."""

    def test_a_release_tag_is_named_by_its_engine(self):
        self.assertEqual(fv.tag_entry("v4.22.2"), {"engine": "C", "version": "v4.22.2"})
        self.assertEqual(fv.tag_entry("4.22.2"), {"engine": "C", "version": "4.22.2"})
        self.assertEqual(fv.tag_entry("6.2.1"), {"engine": "Rust", "version": "6.2.1"})

    def test_any_other_tag_is_named_by_itself(self):
        for tag in ("edge", "latest", "v4.22.6-alpine", "7.0.0", "pr-123_build.4"):
            with self.subTest(tag=tag):
                self.assertEqual(fv.tag_entry(tag), {"engine": tag, "version": tag})

    def test_the_tag_alone_overrides_newest_and_edge(self):
        with mock.patch.object(
            fv, "fetch_tags", side_effect=AssertionError("no network")
        ):
            self.assertEqual(
                run_main("--newest", "--edge", "--tag", "6.2.1"),
                [{"engine": "Rust", "version": "6.2.1"}],
            )

    def test_surrounding_whitespace_is_dropped(self):
        self.assertEqual(
            run_main("--tag", " edge "), [{"engine": "edge", "version": "edge"}]
        )

    def test_128_characters_is_the_longest_tag(self):
        longest = "a" * 128
        self.assertEqual(fv.tag_entry(longest)["version"], longest)
        with self.assertRaises(ValueError):
            fv.tag_entry(longest + "a")

    def test_anything_outside_dockers_tag_grammar_is_refused(self):
        # The tag becomes part of an image reference in the workflow.
        for tag in (
            "",
            ".edge",
            "-edge",
            "edge;rm -rf /",
            "edge latest",
            "a/b",
            "a:b",
            "edge\n",
        ):
            with self.subTest(tag=tag):
                with self.assertRaises(ValueError):
                    fv.tag_entry(tag)


if __name__ == "__main__":
    unittest.main()
