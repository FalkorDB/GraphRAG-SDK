"""A figure with a unit glued to it keeps its thousands separator dropped.

``_normalise_evidence`` strips thousands separators with ``(?<=\d),(?=\d{3}\b)``.
A word boundary needs a non-word character after the group, and the unit's first
letter is a word character, so ``10,000km`` kept its comma: the answer's
``10,000`` then matched nothing and the claim was reported unsupported while the
same figure written ``10,000 km`` passed.
"""

from __future__ import annotations

from graphrag_sdk.tools.evidence import EvidenceLedger, _normalise_evidence, ground_answer


def _ledger(content: str) -> EvidenceLedger:
    ledger = EvidenceLedger()
    ledger.add(tool="retrieve", kind="passage", content=content)
    return ledger


def test_a_figure_with_a_glued_unit_is_supported():
    answer = "The route is 10,000km long [1]."
    assert ground_answer(answer, _ledger("The route is 10,000km long.")).unsupported == []


def test_a_figure_with_a_spaced_unit_is_still_supported():
    answer = "The route is 10,000 km long [1]."
    assert ground_answer(answer, _ledger("The route is 10,000 km long.")).unsupported == []


def test_a_comma_that_is_not_a_thousands_separator_is_kept():
    # Four digits after the comma is not a thousands group.
    assert _normalise_evidence("code 1,0000") == "code 1,0000"


def test_a_glued_figure_still_has_to_match():
    answer = "The route is 12,000km long [1]."
    assert [u.missing for u in ground_answer(answer, _ledger("The route is 10,000km long.")).unsupported] == [["12,000"]]
