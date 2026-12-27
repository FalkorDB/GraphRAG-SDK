"""Tests for graphrag_sdk.tools.evidence: the evidence ledger and citation checks."""

from __future__ import annotations

import time

import pytest

from graphrag_sdk.tools.evidence import (
    DEFAULT_LEDGER_CAPACITY,
    Evidence,
    EvidenceLedger,
    GroundedAnswer,
    ground_answer,
    states_a_gap,
)


def ledger(n: int, capacity: int = DEFAULT_LEDGER_CAPACITY) -> EvidenceLedger:
    out = EvidenceLedger(capacity=capacity)
    for i in range(n):
        out.add(tool="retrieve", kind="fact", content=f"fact {i + 1}")
    return out


# ── EvidenceLedger ───────────────────────────────────────────────


class TestLedger:
    def test_numbers_run_from_one_across_tools(self):
        led = EvidenceLedger()
        a = led.add(tool="retrieve", kind="passage", content="A", source="hr.pdf")
        b = led.add(tool="get_ontology", kind="passage", content="B", metadata={"row": 0})
        assert (a.n, b.n) == (1, 2)
        assert led.get(1) is a and led.get(2).tool == "get_ontology"
        assert led.get(3) is None
        assert [e.n for e in led.items] == [1, 2]
        assert len(led) == 2
        assert 1 in led and 3 not in led and "1" not in led

    def test_metadata_is_copied(self):
        meta = {"k": 1}
        ev = EvidenceLedger().add(tool="t", kind="k", content="c", metadata=meta)
        meta["k"] = 2
        assert ev.metadata == {"k": 1}

    def test_oldest_items_are_evicted_and_numbers_stay_stable(self):
        led = ledger(5, capacity=3)
        assert len(led) == 3
        assert [e.n for e in led.items] == [3, 4, 5]
        assert 1 not in led and led.get(1) is None
        assert led.get(5).content == "fact 5"
        assert led.add(tool="t", kind="k", content="next").n == 6
        assert [e.n for e in led.items] == [4, 5, 6]

    def test_citing_an_evicted_number_is_invalid(self):
        led = ledger(5, capacity=3)
        g = ground_answer("Old [1] and new [5].", led)
        assert g.grounded and g.cited == [5] and g.invalid == [1]
        assert g.answer == "Old and new [5]."

    @pytest.mark.parametrize("capacity", [0, -1])
    def test_capacity_must_be_positive(self, capacity):
        with pytest.raises(ValueError):
            EvidenceLedger(capacity=capacity)

    def test_default_capacity(self):
        assert DEFAULT_LEDGER_CAPACITY == 2000
        led = ledger(DEFAULT_LEDGER_CAPACITY + 1)
        assert len(led) == DEFAULT_LEDGER_CAPACITY and 1 not in led

    def test_evidence_to_dict_omits_empty_fields(self):
        assert Evidence(n=1, tool="t", kind="k", content="c").to_dict() == {
            "n": 1,
            "tool": "t",
            "kind": "k",
            "content": "c",
        }
        full = Evidence(n=2, tool="t", kind="k", content="c", source="s", metadata={"a": 1})
        assert full.to_dict()["source"] == "s" and full.to_dict()["metadata"] == {"a": 1}


# ── ground_answer ────────────────────────────────────────────────


class TestGroundAnswer:
    def test_valid_citations(self):
        led = ledger(2)
        g = ground_answer("Alice works at Acme [1] in Berlin [2].", led)
        assert isinstance(g, GroundedAnswer)
        assert g.grounded and g.reason == "cited"
        assert g.cited == [1, 2] and g.invalid == []
        assert g.answer == "Alice works at Acme [1] in Berlin [2]."
        assert [e.content for e in g.citations(led)] == ["fact 1", "fact 2"]

    def test_cited_is_in_first_use_order_without_repeats(self):
        g = ground_answer("B [2]. A [1]. B again [2, 1].", ledger(2))
        assert g.cited == [2, 1]

    def test_invalid_markers_are_removed(self):
        g = ground_answer("Acme [1, 9] is big [7].", ledger(2))
        assert g.grounded and g.reason == "cited"
        assert g.answer == "Acme [1] is big."
        assert g.invalid == [9, 7]

    def test_only_invented_citations_is_ungrounded(self):
        # The toolkit reports the verdict; the cleaned text is returned as is
        # (the caller's agent decides what to reply).
        g = ground_answer("Acme is big [7].", ledger(2))
        assert not g.grounded and g.reason == "invalid_citations"
        assert g.answer == "Acme is big."
        assert g.cited == [] and g.invalid == [7]

    def test_uncited_answer_is_ungrounded(self):
        g = ground_answer("Acme is big.", ledger(2))
        assert not g.grounded and g.reason == "no_citations"
        assert g.answer == "Acme is big."

    def test_no_evidence_means_no_citation_can_match(self):
        g = ground_answer("Acme was founded in 1999 [1].", EvidenceLedger())
        assert not g.grounded and g.reason == "invalid_citations"
        assert g.answer == "Acme was founded in 1999."

    def test_conversation_is_not_special_cased(self):
        # The SDK no longer answers; there is no "conversation" exemption.
        g = ground_answer("Hello! How can I help?", EvidenceLedger())
        assert not g.grounded and g.reason == "no_citations"
        assert g.answer == "Hello! How can I help?"

    @pytest.mark.parametrize("answer", ["", "   ", None])
    def test_empty_answer_is_ungrounded(self, answer):
        g = ground_answer(answer, ledger(1))
        assert not g.grounded and g.reason == "empty" and g.answer == ""
        assert g.cited == [] and g.invalid == []

    def test_years_and_code_indexes_are_not_citations(self):
        g = ground_answer("In [2024] use items[0] and f(x)[1] [1].", ledger(1))
        assert g.answer == "In [2024] use items[0] and f(x)[1] [1]."
        assert g.cited == [1] and g.invalid == []
        g = ground_answer("Use items[0] as the key.", EvidenceLedger())
        assert g.answer == "Use items[0] as the key." and g.reason == "no_citations"

    def test_glued_and_chained_markers_are_citations(self):
        g = ground_answer("Acme ships to the Berlin plant[1].", ledger(1))
        assert g.grounded and g.cited == [1]
        g = ground_answer("Acme ships to Berlin [1][9].", ledger(1))
        assert g.answer == "Acme ships to Berlin [1]." and g.invalid == [9]

    @pytest.mark.parametrize(
        "answer", ["Acme was founded in 1998[2].", "Acme's (CEO)[2] is Jane.", "Berlin [1][2]."]
    )
    def test_marker_after_digit_or_paren_counts(self, answer):
        g = ground_answer(answer, ledger(2))
        assert g.grounded and 2 in g.cited

    def test_comma_separated_markers(self):
        g = ground_answer("Both [1, 2].", ledger(2))
        assert g.cited == [1, 2] and g.answer == "Both [1, 2]."

    @pytest.mark.parametrize("marker", ["[1-3]", "[1 - 3]", "[1–3]"])
    def test_range_markers_cite_every_number(self, marker):
        g = ground_answer(f"All three {marker}.", ledger(3))
        assert g.grounded and g.cited == [1, 2, 3] and g.answer == f"All three {marker}."

    def test_a_range_past_the_ledger_keeps_only_real_numbers(self):
        g = ground_answer("Some [2-4].", ledger(3))
        assert g.cited == [2, 3] and g.invalid == [4] and g.answer == "Some [2, 3]."

    @pytest.mark.parametrize("text", ["Rated [3-1] here [1].", "Pages [1-200] [1]."])
    def test_backwards_or_huge_ranges_are_not_citations(self, text):
        g = ground_answer(text, ledger(1))
        assert g.cited == [1] and g.invalid == [] and g.answer == text

    def test_semicolon_separated_markers(self):
        g = ground_answer("Both [1; 2].", ledger(2))
        assert g.cited == [1, 2] and g.answer == "Both [1, 2]."

    def test_markers_inside_code_are_untouched(self):
        g = ground_answer("Use `arr[9]` here [1].\n```\nx = y[7]\n```", ledger(1))
        assert g.answer == "Use `arr[9]` here [1].\n```\nx = y[7]\n```"
        assert g.invalid == []

    def test_tilde_fenced_code_is_untouched(self):
        g = ground_answer("Example [1]:\n~~~\nx = y[9]\n~~~", ledger(1))
        assert g.answer == "Example [1]:\n~~~\nx = y[9]\n~~~" and g.invalid == []

    def test_unclosed_fence_runs_to_the_end(self):
        g = ground_answer("See [1].\n```\nx = y[9]", ledger(1))
        assert g.answer == "See [1].\n```\nx = y[9]" and g.invalid == []

    def test_longer_fence_is_not_closed_by_a_shorter_run(self):
        # The inner ``` lines belong to the four-backtick block, so the [1]
        # between them is code, not a citation.
        answer = "Example:\n````\n```\n[1]\n```\n````"
        g = ground_answer(answer, ledger(1))
        assert not g.grounded and g.reason == "no_citations"
        assert g.cited == [] and g.invalid == [] and g.answer == answer

    def test_longer_fence_keeps_an_out_of_range_marker_in_code(self):
        answer = "Example:\n````\n```\nx = y[9]\n```\n````\nDone [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == [] and g.answer == answer

    def test_longer_tilde_fence_is_not_closed_by_a_shorter_run(self):
        answer = "Example:\n~~~~\n~~~\n[1]\n~~~\n~~~~"
        g = ground_answer(answer, ledger(1))
        assert not g.grounded and g.cited == [] and g.answer == answer

    def test_fence_closes_on_a_run_at_least_as_long(self):
        # A closing run longer than the opening one still closes the block, so
        # the marker after it is prose.
        g = ground_answer("```\ncode [9]\n````\nthen [8] and [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == [8]
        assert g.answer == "```\ncode [9]\n````\nthen and [1]."

    def test_fence_closes_on_an_equal_run_and_the_marker_after_it_counts(self):
        g = ground_answer("```\ncode [9]\n```\nthen [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert g.answer == "```\ncode [9]\n```\nthen [1]."

    def test_unclosed_longer_fence_runs_to_the_end(self):
        g = ground_answer("````\n```\n[1]\n```", ledger(1))
        assert not g.grounded and g.cited == []

    def test_claims_inside_a_longer_fence_are_not_checked(self):
        answer = "Total is 5 [1].\n````\n```\nGlobex owes 99 dollars.\n```\n````"
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.uncited == []

    def test_a_run_inside_a_line_does_not_close_a_fence(self):
        # Only a line holding just the run closes the block, so the [1] after
        # "foo ````x" is still code.
        answer = "````\n```\nfoo ````x\n[1]\n````"
        g = ground_answer(answer, ledger(1))
        assert not g.grounded and g.cited == [] and g.answer == answer

    def test_a_tilde_run_inside_a_line_does_not_close_a_fence(self):
        answer = "~~~\nfoo ~~~x\n[1]\n~~~"
        g = ground_answer(answer, ledger(1))
        assert not g.grounded and g.cited == [] and g.answer == answer

    def test_closing_fence_may_be_indented_and_followed_by_blanks(self):
        g = ground_answer("```\ncode [9]\n  ```  \nthen [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    def test_closing_fence_with_crlf_line_ends(self):
        g = ground_answer("```\r\ncode [9]\r\n```\r\nthen [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    @pytest.mark.parametrize(
        "answer",
        [
            "Use ````x```\nReal [1].",
            "Text ~~~text~~~ [1].",
        ],
    )
    def test_mid_line_fence_runs_do_not_hide_citations(self, answer):
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    @pytest.mark.parametrize("fence", ["```", "~~~"])
    def test_fenced_code_in_a_blockquote_closes_before_following_citation(self, fence):
        answer = f"> {fence}\n> code [9]\n> {fence}\n\nReal [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    @pytest.mark.parametrize("fence", ["```", "~~~"])
    def test_blockquote_closing_fence_may_omit_the_space_after_the_marker(self, fence):
        answer = f"> {fence}\n> code [9]\n>{fence}\n\nReal [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    @pytest.mark.parametrize("fence", ["```", "~~~"])
    def test_unclosed_fence_in_a_blockquote_ends_with_the_blockquote(self, fence):
        answer = f"> {fence}\n> code [9]\n\nReal [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    @pytest.mark.parametrize("fence", ["```", "~~~"])
    def test_fenced_code_in_a_list_item_hides_its_markers(self, fence):
        answer = f"- {fence}\n  code [1]\n  {fence}\nReal [2]."
        g = ground_answer(answer, ledger(2))
        assert g.grounded and g.cited == [2] and g.invalid == []

    def test_unclosed_fence_in_a_list_item_ends_with_the_item(self):
        # " [1]" is indented less than the item's content, so it is prose.
        g = ground_answer("- ~~~\n [1]\n ~~~", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    @pytest.mark.parametrize("indent", ["   ", "    ", "      "])
    def test_fence_on_a_line_after_a_list_marker_hides_its_markers(self, indent):
        answer = f"1. Step\n{indent}```\n{indent}code [9]\n{indent}```\n2. Next [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert "code [9]" in g.answer

    @pytest.mark.parametrize(
        "answer",
        [
            "1. Top\n   - sub\n\n    ```\n    code [9]\n    ```\n\nReal [1].",
            "1. Install\nthen run:\n    ```\n    code [9]\n    ```\n\nReal [1].",
        ],
    )
    def test_fence_in_an_outer_or_continued_list_item_hides_its_markers(self, answer):
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert "code [9]" in g.answer

    @pytest.mark.parametrize(
        "answer",
        [
            "1. ```sh\n   install\n   ```\n\n    ```sh\n    code [9]\n    ```\n\nReal [1].",
            "- Setup\n# Example\n  ~~~\ncode [9]\n  ~~~\n\nReal [1].",
        ],
    )
    def test_list_context_follows_items_opened_by_a_fence_and_ends_at_a_heading(self, answer):
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert "code [9]" in g.answer

    def test_tab_indented_fence_in_a_list_item_ends_with_the_item(self):
        g = ground_answer("- Setup\n\t~~~\n\tcode [9]\n\nReal [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert "code [9]" in g.answer

    def test_tab_before_a_list_fence_does_not_raise_the_item_indent(self):
        # The item's content starts at column 2; the rest of the tab indents
        # the fence, so a body indented two columns is still in the fence.
        g = ground_answer("- Setup\n\t~~~\n  code [9]\n  ~~~\nReal [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert "code [9]" in g.answer

    def test_tab_only_line_is_blank(self):
        # The blank line ends the list item, so "    ~~~" continues the
        # paragraph "Text" rather than opening a fence in the item.
        g = ground_answer("- item\n\t\t\nText\n    ~~~\n  Real [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    def test_fence_in_a_list_item_inside_a_blockquote_hides_its_markers(self):
        answer = "> - item\n>     `````\n>   code [9]\n>   `````\n\nReal [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert "code [9]" in g.answer

    @pytest.mark.parametrize("rule", ["- - -", "* * *"])
    def test_thematic_break_is_not_a_list_item(self, rule):
        answer = f"{rule}\n  ~~~\ncode [9]\n  ~~~\n\nReal [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert "code [9]" in g.answer

    def test_tab_indented_fence_right_after_a_paragraph_hides_its_markers(self):
        answer = "Example:\n\t```python\n\tx = a[9]\n\t```\nReal [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert g.answer == answer

    @pytest.mark.parametrize(
        "answer",
        [
            # The item's indent counts from after the ">", wherever it sits.
            "Intro.\n > 1. ```python\n>    x = a[9]\n>    ```\n\nReal [1].",
            # A tab-indented fence also interrupts a paragraph in a list item.
            "100. Example:\n\t```python\n\tx = a[9]\n\t```\n\nReal [1].",
            # Only a list starting at 1 interrupts a paragraph, so the fence
            # is at the top level.
            "Notes\n2. Run the command:\n   ```python\nx = a[9]\n   ```\nReal [1].",
        ],
    )
    def test_fence_after_list_and_quote_markers_hides_its_markers(self, answer):
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert "a[9]" in g.answer

    def test_blank_quoted_lines_after_deep_nesting_are_scanned_in_linear_time(self):
        answer = "> " + "- " * 12_500 + "x\n" + ">\n" * 12_499 + "[1]"
        start = time.perf_counter()
        g = ground_answer(answer, ledger(1))
        assert time.perf_counter() - start < 2.0
        assert g.grounded and g.cited == [1]

    def test_deeply_nested_blockquote_markers_are_scanned_in_linear_time(self):
        answer = "> " * 20_000 + "text [1]"
        start = time.perf_counter()
        g = ground_answer(answer, ledger(1))
        assert time.perf_counter() - start < 2.0
        assert g.grounded and g.cited == [1]

    @pytest.mark.parametrize("fence", ["```", "~~~"])
    def test_closing_fence_with_cr_only_line_ends(self, fence):
        answer = f"{fence}\rcode [9]\r{fence}{fence[0]}\rReal [1]."
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    def test_closing_fence_with_text_after_it_does_not_close(self):
        g = ground_answer("```\ncode [9]\n``` then [1].", ledger(1))
        assert not g.grounded and g.cited == []

    def test_triple_backticks_on_one_line_are_an_inline_span(self):
        # No fence opens, so the span is code and the marker after it counts.
        g = ground_answer("Use ```x[9]``` here [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert g.answer == "Use ```x[9]``` here [1]."

    def test_inline_span_closes_on_a_run_of_its_own_length(self):
        # The single backticks inside the triple-backtick span are content, so
        # the [1] between them is code; the one after the span counts.
        g = ground_answer("Use ```x` [1] `y``` here [2].", ledger(2))
        assert g.cited == [2] and g.invalid == []
        assert g.answer == "Use ```x` [1] `y``` here [2]."

    def test_four_backtick_inline_span_hides_its_own_marker_only(self):
        g = ground_answer("Use ````x[9]```` here [1].", ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []
        assert g.answer == "Use ````x[9]```` here [1]."

    def test_inline_span_with_no_matching_run_is_not_code(self):
        # `` opens, but only a single ` follows: nothing closes it.
        g = ground_answer("Use ``x` [1] here.", ledger(1))
        assert g.grounded and g.cited == [1]

    def test_unmatched_backtick_runs_do_not_hide_following_citation(self):
        answer = "`" * 4 + "x" + "`" * 3 + "\n[1]"
        g = ground_answer(answer, ledger(1))
        assert g.grounded and g.cited == [1] and g.invalid == []

    def test_long_backtick_runs_are_matched_in_linear_time(self):
        # A valid, unclosed fence with a shorter candidate closer once cost
        # O(N^2) and held the event loop; the bound is far above linear time.
        n = 100_000
        answer = "`" * n + " x\n" + "`" * (n - 1) + "\n[1]"
        start = time.perf_counter()
        g = ground_answer(answer, ledger(1))
        assert time.perf_counter() - start < 2.0
        assert not g.grounded and g.cited == []

    def test_cleanup_keeps_formatting_where_nothing_was_removed(self):
        answer = "Steps:\n- top [1]\n    - nested  item\n```\n    code\n```"
        assert ground_answer(answer, ledger(1)).answer == answer

    @pytest.mark.parametrize(
        ("answer", "shown"),
        [
            ("Acme [1] is big [9].", "Acme [1] is big."),
            ("word [9] [1].", "word [1]."),
            ("a [9] b [1].", "a b [1]."),
            ("plant[9] next [1].", "plant next [1]."),
            ("x [9]\nnext [1].", "x\nnext [1]."),
            ("Berlin [1][9].", "Berlin [1]."),
        ],
    )
    def test_cleanup_around_removed_markers(self, answer, shown):
        assert ground_answer(answer, ledger(1)).answer == shown

    def test_citations_skip_numbers_missing_from_the_ledger(self):
        g = GroundedAnswer("x", True, "cited", cited=[1, 9])
        assert [e.n for e in g.citations(ledger(1))] == [1]


# ── claim checks ─────────────────────────────────────────────────


def contract() -> EvidenceLedger:
    led = EvidenceLedger()
    led.add(
        tool="retrieve",
        kind="passage",
        content="Corvane pays 2% of the order value per week of delay, capped at 20%. "
        "Total 1,200,000 EUR.",
        source="corvane_contract.pdf",
    )
    led.add(tool="retrieve", kind="relation", content="Sofia Marquez -[SIGNED]-> HG-2025-118")
    return led


class TestClaimChecks:
    def test_supported_answer_has_no_warnings(self):
        g = ground_answer("The penalty is 2% per week, capped at 20% [1].", contract())
        assert g.grounded and g.uncited == [] and g.unsupported == []

    def test_a_thousands_group_with_a_unit_glued_on_is_the_same_figure(self):
        """``10,000km`` in the evidence supports ``10,000km`` in the answer (#472 item 2)."""
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="The wall is 10,000km long.")
        g = ground_answer("The wall is 10,000km long [1].", led)
        assert g.unsupported == []

    def test_figure_missing_from_the_cited_evidence(self):
        g = ground_answer("The penalty is 2% per week, capped at 25% [1].", contract())
        assert g.grounded and [u.missing for u in g.unsupported] == [["25"]]

    def test_figure_is_checked_against_the_cited_item_only(self):
        g = ground_answer("Sofia Marquez signed it, capped at 20% [2].", contract())
        assert [u.missing for u in g.unsupported] == [["20"]]

    def test_name_missing_from_the_cited_evidence(self):
        g = ground_answer("The Kestrel sensors are capped at 20% [1].", contract())
        assert [u.missing for u in g.unsupported] == [["Kestrel"]]

    def test_a_name_needs_every_word(self):
        g = ground_answer("Corvane Systems pays 2% a week [1].", contract())
        assert [u.missing for u in g.unsupported] == [["Corvane Systems"]]
        g = ground_answer("Sofia Marquez Rivera signed HG-2025-118 [2].", contract())
        assert [u.missing for u in g.unsupported] == [["Sofia Marquez Rivera"]]
        assert ground_answer("Sofia Marquez signed HG-2025-118 [2].", contract()).unsupported == []

    def test_a_different_first_name_is_flagged(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="John Doe signed the lease.")
        g = ground_answer("Then John Smith signed the lease [1].", led)
        assert [u.missing for u in g.unsupported] == [["John Smith"]]

    def test_a_lone_surname_still_needs_support(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="John Doe signed the lease.")
        assert ground_answer("Then Doe signed the lease [1].", led).unsupported == []
        g = ground_answer("Then Smith signed the lease [1].", led)
        assert [u.missing for u in g.unsupported] == [["Smith"]]

    def test_a_sentences_first_name_is_checked(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="Initech was acquired in 2019.")
        g = ground_answer("Globex acquired Initech in 2019 [1].", led)
        assert [u.missing for u in g.unsupported] == [["Globex"]]

    @pytest.mark.parametrize(
        "answer",
        [
            "Revenue grew to 40 million in 2019 [1].",
            "Penalty: 2% per week [1].",
            "However, Initech was acquired in 2019 [1].",
            "Acquisition of Initech closed in 2019 [1].",
        ],
    )
    def test_an_ordinary_first_word_is_not_a_name(self, answer):
        led = EvidenceLedger()
        led.add(
            tool="retrieve",
            kind="passage",
            content="Initech was acquired in 2019; revenue grew to 40 million. "
            "The acquisition carried a penalty of 2% per week.",
        )
        assert ground_answer(answer, led).unsupported == []

    @pytest.mark.parametrize("name", ["Ann", "Kest", "Order Kest Systems"])
    def test_names_match_whole_words_only(self, name):
        # "ann" is inside "planning"/"annual", "kest" inside "Kestrel": not a match.
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="Annual planning at Kestrel; order value.")
        g = ground_answer(f"Then {name} approved it [1].", led)
        assert [u.missing for u in g.unsupported] == [[name]]

    def test_whole_words_are_case_insensitive_and_unicode(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="JÜRGEN MÜLLER runs the Köln office.")
        g = ground_answer("Then Jürgen Müller approved it in Köln [1].", led)
        assert g.unsupported == []

    @pytest.mark.parametrize("figure", ["1,200,000", "1200000"])
    def test_thousands_separators_are_ignored(self, figure):
        assert ground_answer(f"It is {figure} EUR in total [1].", contract()).unsupported == []

    def test_a_figure_inside_a_longer_number_does_not_count(self):
        g = ground_answer("Version 2.8 is mentioned in it [1].", contract())
        assert [u.missing for u in g.unsupported] == [["2.8"]]

    @pytest.mark.parametrize(
        ("evidence", "claim", "missing"),
        [
            ("a balance of 5 dollars", "-5 dollars", ["-5"]),
            ("a balance of -5 dollars", "5 dollars", ["5"]),
            ("a balance of 8 dollars", "-5 dollars", ["-5"]),
            ("a balance of −1,200.00 dollars", "1200 dollars", ["1200"]),
            ("a balance of −1,200.00 dollars", "-1200 dollars", []),
            ("a balance of -$5", "$5", ["5"]),
            ("a balance of -$5", "$-5", []),
            ("a balance of minus 5 dollars", "-5 dollars", []),
            ("a balance of -5 dollars", "negative 5 dollars", []),
            ('{"balance":-5}', "-5 dollars", []),
            ("a balance of 5 dollars, after -5 in May", "5 dollars", []),
            ("a balance of –5 dollars", "-5 dollars", []),
            ("a balance of –5 dollars", "5 dollars", ["5"]),
            ("a balance of ‒$5", "-$5", []),
            ("a balance of －5 dollars", "–5 dollars", []),
            ("a balance of 8 dollars", "minus 5 dollars", ["5"]),
        ],
    )
    def test_a_figure_needs_the_same_sign(self, evidence, claim, missing):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content=f"Globex had {evidence}.")
        g = ground_answer(f"Globex had a balance of {claim} [1].", led)
        assert [u.missing for u in g.unsupported] == ([missing] if missing else [])

    @pytest.mark.parametrize(
        ("evidence", "claim"),
        [
            ("3-5 weeks", "5 weeks"),
            ("3 to 5 weeks", "3-5 weeks"),
            ("5%-10% of it", "10% of it"),
            ("5%-10% of it", "5% -10% of it"),
            ("$5-$10 a unit", "$10 a unit"),
            ("10 -20 units", "20 units"),
            ("ticket INC-0314", "ticket 0314"),
            ("the years 2020-2024", "the year 2024"),
            ("3–5 weeks", "5 weeks"),
            ("5%–10% of it", "10% of it"),
            ("5'-10' poles", "10' poles"),
            ("5℃-10℃ rooms", "10℃ rooms"),
            ("5~-10 staff", "10 staff"),
            ("5\t-7 staff", "7 staff"),
            ("5%  -10% of it", "10% of it"),
        ],
    )
    def test_a_hyphen_is_not_a_minus_sign(self, evidence, claim):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content=f"Globex needs {evidence}.")
        assert ground_answer(f"Globex needs {claim} [1].", led).unsupported == []

    @pytest.mark.parametrize(
        ("evidence", "claim"),
        [
            # A column of figures, or a range: the text does not say which.
            ("Net change 120 -5", "The net change was -5"),
            ("Net change 120 -5", "The net change was 5"),
            ("Margins 12% -3% 7%", "The margin was -3%"),
            ("Net change 120 –5", "The net change was -5"),
            # The word may describe the results, or mean a subtraction.
            ("After the negative 2023 results, staff left.", "The 2023 results were weak"),
            ("The 2023 results were weak.", "Staff left after the negative 2023 results"),
            ("It rose 5 points, minus 3 points from fees.", "Fees took 3 points"),
            ("The tolerance is +/-5%.", "The tolerance is ±5%"),
            ("The tolerance is +/-5%.", "The tolerance is 5%"),
            ("The tolerance is +-5%.", "The tolerance is 5%"),
            ("The tolerance is ±5%.", "The tolerance is +/-5%"),
            ("The offer ran from day 10 -2024-01-02.", "The offer ran until 2024-01-02"),
            # A name, a spaced dash, an em dash or accounting parentheses.
            ("The Minus 5 released an album.", "The Minus 5 released an album"),
            ("The balance was -5.", "The balance was - 5"),
            ("The balance was —5.", "The balance was -5"),
            ("The balance was (5).", "The balance was -5"),
            ("The balance was (5).", "The balance was 5"),
        ],
    )
    def test_a_sign_that_can_be_read_two_ways_matches_either(self, evidence, claim):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content=evidence)
        assert ground_answer(f"{claim} [1].", led).unsupported == []

    @pytest.mark.parametrize(
        ("evidence", "claim", "missing"),
        [
            ("2024-01-02", "2024-02-01", ["2024-02-01"]),
            ("2024-01-31", "2024-31-01", ["2024-31-01"]),
            ("2024-01-02 and 2023-02-01", "2024-02-01", ["2024-02-01"]),
            ("2024-01-02", "2024-01-02", []),
            ("2024-01-02T10:00:00Z", "2024-01-02", []),
            ("2024/01/02", "2024-01-02", []),
            ("2024-1-2", "2024-01-02", []),
            ("2024-01-02", "2024.01.02", []),
            ("2024-01-02", "2024.02.01", ["2024.02.01"]),
            ("build 2024.1.2.3", "build 2024.1.2.3", []),
            ("build 1.2024.1.2", "build 1.2024.1.2", []),
            ("build 2024.1.2.3", "2024-01-02", ["2024-01-02"]),
            ("v1.2024-01-02", "v1.2024-02-01", ["2024-02-01"]),
            ("v1.2024/01/02", "v1.2024/02/01", ["2024/02/01"]),
            ("v1.2024-01-02", "v1.2024-01-02", []),
            ("v1.2024-01-02", "2024-01-02", []),
            ("v1.2020-01-02", "v1.2020-01-02", []),
            ("v2.2024-01-02", "v1.2024-01-02", ["1"]),
            ("build 1.2024.1.2", "2024-01-02", ["2024-01-02"]),
            ("02.01.2024", "2024-01-02", []),
            ("01/02/2024", "2024-01-02", []),
            ("2024-01-02", "2024", []),
        ],
    )
    def test_a_date_keeps_the_order_of_its_parts(self, evidence, claim, missing):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content=f"The contract starts on {evidence}.")
        g = ground_answer(f"The contract starts on {claim} [1].", led)
        assert [u.missing for u in g.unsupported] == ([missing] if missing else [])

    def test_claim_without_its_own_citation_is_listed(self):
        answer = "Sofia Marquez signed HG-2025-118 [2]. Riverside lost power for 4 hours."
        g = ground_answer(answer, contract())
        assert g.grounded and g.uncited == ["Riverside lost power for 4 hours."]

    @pytest.mark.parametrize(
        "answer",
        [
            "Sofia signed it.[2] Corvane pays 2% a week. [1]",
            "- **Penalty:** 2% per week [1]\n- Cap: 20% [1]\n\nWant more detail?",
            "The penalty is 2% per week [1]. The evidence does not say more.",
            "Here is the code:\n```\nTotal = 99\n```\nIt is 2% per week [1].",
        ],
    )
    def test_markers_lists_questions_and_plain_sentences(self, answer):
        g = ground_answer(answer, contract())
        assert g.uncited == [] and g.unsupported == []

    def test_ungrounded_answer_skips_claim_checks(self):
        g = ground_answer("Riverside lost power for 4 hours.", contract())
        assert not g.grounded and g.uncited == [] and g.unsupported == []

    def test_flagged_claims_are_capped(self):
        answer = "Fact [1]. " + " ".join(f"Item {i} costs {i + 100} EUR." for i in range(30))
        assert len(ground_answer(answer, contract()).uncited) == 10

    @pytest.mark.parametrize(
        ("answer", "content"),
        [
            ("The rate is 2.80 percent [1].", "The rate is 2.8 percent."),
            ("The rate is 2.8 percent [1].", "The rate is 2.80 percent."),
            ("It weighs 40 kg [1].", "It weighs 40.0 kg."),
            ("It weighs 40.0 kg [1].", "It weighs 40 kg."),
        ],
    )
    def test_trailing_zeros_do_not_matter(self, answer, content):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content=content)
        assert ground_answer(answer, led).unsupported == []

    @pytest.mark.parametrize(
        ("answer", "content"),
        [
            ("Then Sean O’Brien signed it [1].", "Sean O'Brien signed it."),
            ("Then Sean O'Brien signed it [1].", "Sean O’Brien signed it."),
            ("Then Sean Oʼbrien signed it [1].", "Sean O‘Brien signed it."),
        ],
    )
    def test_curly_apostrophes_match_straight_ones(self, answer, content):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content=content)
        assert ground_answer(answer, led).unsupported == []

    @pytest.mark.parametrize(
        ("answer", "content"),
        [
            ("Then Sensara GmbH hired Bob [1].", "Sensara hired Bob."),
            ("Then Acme Corporation hired Bob [1].", "Acme Corp. hired Bob."),
            ("Then Acme Corp. hired Bob [1].", "Acme Corporation hired Bob."),
            ("Then Initech Inc. hired Bob [1].", "Initech, Ltd. hired Bob."),
            ("Then Globex Holdings LLC hired Bob [1].", "Globex Holdings hired Bob."),
        ],
    )
    def test_a_company_name_matches_without_its_legal_form(self, answer, content):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content=content)
        assert ground_answer(answer, led).unsupported == []

    def test_a_legal_form_does_not_excuse_another_name(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="Acme Corp. hired Bob.")
        g = ground_answer("Then Globex Corp hired Bob [1].", led)
        assert [u.missing for u in g.unsupported] == [["Globex Corp"]]

    def test_the_source_path_is_not_evidence(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="Sales rose.", source="report_2024.pdf")
        g = ground_answer("Sales rose in 2024 [1].", led)
        assert [u.missing for u in g.unsupported] == [["2024"]]


class TestGaps:
    @pytest.mark.parametrize(
        "sentence",
        [
            "The graph does not say who audited Initech.",
            "The evidence does not mention Globex.",
            "No information about Globex was found.",
            "Globex is not found in the graph.",
            "I could not find who audited Initech.",
            "The sources do not say who founded Globex.",
            "Globex's CEO John Smith is not listed in the graph.",
            "None of the passages mention Globex's 2023 revenue.",
            "There is no information on Globex's 2023 revenue.",
            "Who founded Globex could not be determined.",
            "The graph could not find any record of Globex.",
            "The graph cannot say who founded Globex.",
            "The sources can't say who founded Globex.",
            "I can't find who founded Globex.",
        ],
    )
    def test_a_sentence_stating_a_gap_needs_no_citation(self, sentence):
        assert states_a_gap(sentence)
        g = ground_answer(f"Initech was acquired in 2019 [1]. {sentence}", contract_2019())
        assert g.grounded and g.uncited == []

    def test_a_claim_is_not_a_gap(self):
        assert not states_a_gap("Globex acquired Initech in 2019.")
        answer = "Initech was acquired in 2019 [1]. Globex paid 40 million."
        assert ground_answer(answer, contract_2019()).uncited == ["Globex paid 40 million."]

    @pytest.mark.parametrize(
        "sentence",
        [
            "Globex does not provide pensions to its 40 employees.",
            "The 2023 revenue of 500 million was not included in Acme's filing.",
            "Globex is not listed on NASDAQ.",
            "Acme did not include Initech in its 2019 report.",
            "The sources say Globex does not provide pensions.",
            "Globex could not find a buyer in 2021.",
            "Bob can't attend the 2021 meeting.",
        ],
    )
    def test_a_negative_claim_about_the_world_needs_a_citation(self, sentence):
        assert not states_a_gap(sentence)
        g = ground_answer(f"Initech was acquired in 2019 [1]. {sentence}", contract_2019())
        assert g.uncited == [sentence]

    @pytest.mark.parametrize(
        "sentence",
        [
            (
                "The evidence does not say who founded Globex, but Globex was founded in 1850 "
                + "by Jane Roe."
            ),
            "Not stated in the evidence: Globex revenue was 9 billion in 2022.",
            "Globex was founded in 1850 by Jane Roe; the graph has no record of its CEO.",
            "I could not find who audits Globex, but Jane Roe ran it in 1850.",
            "Globex was founded in 1850 by Jane Roe, although the sources do not say where.",
            "Who founded Globex is not stated, but Jane Roe ran it in 1850.",
            "Globex was founded in 1850 by Jane Roe (the graph does not say where).",
        ],
    )
    def test_a_gap_does_not_excuse_a_claim_in_the_same_sentence(self, sentence):
        g = ground_answer(f"Initech was acquired in 2019 [1]. {sentence}", contract_2019())
        assert g.uncited == [sentence]

    @pytest.mark.parametrize(
        "sentence",
        [
            "The evidence does not say who founded Globex.",
            "Who founded Globex is not stated.",
            "The graph does not say who founded Globex, nor when Globex Holdings was formed.",
            "The sources do not say who founded Globex; I could not find it elsewhere.",
            "Globex's 2023 revenue is not stated in the evidence.",
        ],
    )
    def test_a_sentence_that_only_states_gaps_needs_no_citation(self, sentence):
        g = ground_answer(f"Initech was acquired in 2019 [1]. {sentence}", contract_2019())
        assert g.uncited == []


def contract_2019() -> EvidenceLedger:
    led = EvidenceLedger()
    led.add(tool="retrieve", kind="passage", content="Initech was acquired in 2019.")
    return led


class TestPerformance:
    def test_many_repeated_markers_are_checked_quickly(self):
        led = EvidenceLedger()
        for i in range(49):
            led.add(tool="retrieve", kind="passage", content=f"Fact {i + 1} holds. " * 100)
        answer = f"Fact 7 holds {'[1-49]' * 8000}."
        start = time.perf_counter()
        g = ground_answer(answer, led)
        assert time.perf_counter() - start < 2.0
        assert g.grounded and sorted(g.cited) == list(range(1, 50))

    def test_many_sentences_citing_the_whole_ledger_are_checked_quickly(self):
        led = EvidenceLedger()
        for i in range(DEFAULT_LEDGER_CAPACITY):
            led.add(
                tool="retrieve",
                kind="passage",
                content=(f"Acme Corp paid {i}.5 million to Globex in 2019. " * 8)[:300],
            )
        every = ", ".join(f"{a}-{min(a + 48, len(led))}" for a in range(1, len(led) + 1, 49))
        answer = " ".join(
            f"Acme paid {i}.5 million to Globex Holdings in {1900 + i} [{every}]."
            for i in range(128)
        )
        start = time.perf_counter()
        g = ground_answer(answer, led)
        # About 0.7 s on a laptop (was 2.5 s); CI runners are 2-3x slower.
        assert time.perf_counter() - start < 5.0
        assert g.grounded and len(g.unsupported) == 10
        assert g.unsupported[0].missing == ["1900", "Globex Holdings"]

    def test_cached_evidence_gives_the_same_results(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="passage", content="Corvane paid 1,200.50 EUR.")
        led.add(tool="retrieve", kind="passage", content="Systems at Initech cost 40.0 EUR.")
        answer = (
            "Corvane Systems paid 1200.5 EUR [1, 2]. Corvane Systems paid 40 EUR [2, 1]. "
            "Corvane Systems paid 40 EUR [1]. Initech Systems paid 7 EUR [2]. "
            "Corvane Systems paid 1200.5 EUR [1][2]."
        )
        g = ground_answer(answer, led)
        # A name may take its words from different cited items, in any order.
        assert [(u.sentence, u.missing) for u in g.unsupported] == [
            ("Corvane Systems paid 40 EUR [1].", ["40", "Corvane Systems"]),
            ("Initech Systems paid 7 EUR [2].", ["7"]),
        ]

    @pytest.mark.parametrize(
        "answer",
        [
            "Fact" + " " * 40_000 + "x [1].",
            "Fact [99]" + " " * 40_000 + "[98] x [1].",
        ],
    )
    def test_a_long_run_of_spaces_is_tidied_quickly(self, answer):
        start = time.perf_counter()
        g = ground_answer(answer, ledger(3))
        assert time.perf_counter() - start < 1.0
        assert g.grounded and g.cited == [1]


class TestLargeNumbersAndAbbreviations:
    def test_four_digit_citations_count_when_the_ledger_has_them(self):
        led = ledger(1001)
        g = ground_answer("Big fact [1000]. More [1, 1000].", led)
        assert g.grounded and g.cited == [1000, 1] and g.invalid == []

    def test_a_year_in_brackets_is_not_a_citation(self):
        g = ground_answer("The war ended [1945].", ledger(3))
        assert not g.grounded and g.reason == "no_citations" and g.invalid == []
        assert g.answer == "The war ended [1945]."
        cited = ground_answer("The war ended [1945] [1].", ledger(1001))
        assert cited.cited == [1] and cited.answer == "The war ended [1945] [1]."

    def test_a_year_mixed_into_a_citation_list_keeps_the_citation(self):
        g = ground_answer("The war ended in Europe [3, 1945].", ledger(3))
        assert g.cited == [3] and g.invalid == [1945]
        assert g.answer == "The war ended in Europe [3]."
        years = ground_answer("The war lasted [1939, 1945] [1].", ledger(3))
        assert years.cited == [1] and years.invalid == []

    @pytest.mark.parametrize(
        "answer",
        [
            "Sales at Corvane Inc. were 2.8 billion [1].",
            "Sales grew 40 percent under Mr. Stone [1].",
            "Sales grew 40 percent, e.g. at Corvane [1].",
            "Sales grew 40 percent in the U.S. under Stone [1].",
        ],
    )
    def test_abbreviations_do_not_end_a_sentence(self, answer):
        led = EvidenceLedger()
        led.add(
            tool="retrieve",
            kind="fact",
            content="Corvane Inc U.S. sales were 2.8 billion, up 40 percent under Stone",
        )
        g = ground_answer(answer, led)
        assert g.grounded and g.uncited == [] and g.unsupported == []

    def test_sentences_still_split_after_a_plain_full_stop(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="fact", content="Bob works at Acme")
        g = ground_answer("Acme grew 40 percent. It hired Bob Stone [1].", led)
        assert g.uncited == ["Acme grew 40 percent."]

    def test_a_marker_after_an_abbreviation_closes_the_sentence(self):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="fact", content="Acme bought Corvane Inc")
        g = ground_answer("Acme bought Corvane Inc. [1] Bob Stone runs Zeta Labs.", led)
        assert g.uncited == ["Bob Stone runs Zeta Labs."] and g.unsupported == []

    def test_mixed_marker_checks_each_number_against_the_ledger(self):
        led = ledger(1001, capacity=1)
        g = ground_answer("Both facts [1000, 1001].", led)
        assert g.grounded and g.cited == [1001] and g.invalid == [1000]
        assert g.answer == "Both facts [1001]."

    @pytest.mark.parametrize(
        "answer", ["Acme ships widgets [0] [1].", "Acme ships widgets, pages [1-200] [1]."]
    )
    def test_non_citation_brackets_are_not_claimed_figures(self, answer):
        led = EvidenceLedger()
        led.add(tool="retrieve", kind="fact", content="Acme ships widgets")
        g = ground_answer(answer, led)
        assert g.grounded and g.unsupported == []

    def test_a_bracketed_year_is_still_a_claimed_figure(self):
        g = ground_answer("The war ended [1945] [1].", ledger(1))
        assert [u.missing for u in g.unsupported] == [["1945"]]
