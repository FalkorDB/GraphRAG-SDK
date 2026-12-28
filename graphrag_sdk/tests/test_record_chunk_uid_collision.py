"""A record key must not be able to spell another key's occurrence suffix (#423)."""

from graphrag_sdk.ingestion.structured_pipeline import record_chunk_uid


def test_a_key_holding_the_separator_does_not_collide_with_a_suffix():
    assert record_chunk_uid("doc", "A", 1) != record_chunk_uid("doc", "A::1", 0)


def test_an_escaped_key_does_not_collide_with_the_escaped_text():
    assert record_chunk_uid("doc", "A::1", 0) != record_chunk_uid("doc", "A%3A%3A1", 0)


def test_keys_without_the_separator_keep_their_ids():
    # Chunk ids already written to a graph must not move.
    assert record_chunk_uid("doc", "A", 0) == record_chunk_uid("doc", "A")
    assert record_chunk_uid("doc", "K1", 0) != record_chunk_uid("doc", "K1", 1)


def test_an_occurrence_keeps_its_own_id_apart():
    ids = {record_chunk_uid("doc", "A", n) for n in range(3)}
    assert len(ids) == 3
