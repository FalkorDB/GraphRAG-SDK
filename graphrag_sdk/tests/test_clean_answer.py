"""Tests for GraphRAG._clean_answer post-processing."""

import pytest

from graphrag_sdk.api.main import GraphRAG


@pytest.mark.parametrize(
    "text",
    [
        "Based on the documentation, Alice works at Acme Corp.",
        "Based on the contextual clues, Alice works at Acme Corp.",
        "Based on the document-level summary, Alice works at Acme Corp.",
        "Alice drinks coffee (Sourced from Brazil) at Acme Corp.",
        "Alice drinks coffee [Sourced from Brazil] at Acme Corp.",
        "Alice drinks coffee (Source-based roast) at Acme Corp.",
    ],
)
def test_clean_answer_preserves_ordinary_text(text: str) -> None:
    assert GraphRAG._clean_answer(text) == text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Answer: Alice works at Acme Corp.", "Alice works at Acme Corp."),
        ("Based on the context: Alice works at Acme Corp.", "Alice works at Acme Corp."),
        (
            "Based on the document, Alice works at Acme Corp.",
            "Alice works at Acme Corp.",
        ),
        (
            "According to the provided context, Alice works at Acme Corp.",
            "Alice works at Acme Corp.",
        ),
        (
            "From the given sources. Alice works at Acme Corp.",
            "Alice works at Acme Corp.",
        ),
        (
            "Alice works at Acme Corp. (Source: doc1)",
            "Alice works at Acme Corp.",
        ),
        (
            "Alice works at Acme Corp. [Source: doc1]",
            "Alice works at Acme Corp.",
        ),
        (
            "Alice works at Acme Corp. (Sources: doc1, doc2)",
            "Alice works at Acme Corp.",
        ),
        (
            "Alice works at Acme Corp. [Sources: doc1, doc2]",
            "Alice works at Acme Corp.",
        ),
        (
            "Alice works at Acme Corp. (Source doc1)",
            "Alice works at Acme Corp.",
        ),
        (
            "Alice works at Acme Corp. [Source doc1]",
            "Alice works at Acme Corp.",
        ),
        (
            "Alice works at Acme Corp. (Source)",
            "Alice works at Acme Corp.",
        ),
        (
            "Alice works at Acme Corp. [Source]",
            "Alice works at Acme Corp.",
        ),
    ],
)
def test_clean_answer_strips_preambles_and_citations(raw: str, expected: str) -> None:
    assert GraphRAG._clean_answer(raw) == expected
