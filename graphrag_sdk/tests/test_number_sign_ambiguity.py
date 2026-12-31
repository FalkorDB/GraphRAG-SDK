"""A leading sign must not decide how a comma reads (#447)."""

import pytest

from graphrag_sdk.core.tables import _normalise_number


class TestSignDoesNotChangeTheReading:
    def test_a_plus_keeps_the_ambiguity_of_one_group(self):
        with pytest.raises(ValueError, match="is ambiguous"):
            _normalise_number("+1,234")

    def test_a_minus_keeps_it_too(self):
        with pytest.raises(ValueError, match="is ambiguous"):
            _normalise_number("-1,234")

    def test_a_plus_groups_like_the_unsigned_number(self):
        assert _normalise_number("+1,234,567") == "+1234567"

    def test_an_integer_column_reads_a_plus_as_grouping(self):
        assert _normalise_number("+1,234", integral=True) == "+1234"

    def test_a_plus_on_a_decimal_comma_is_unchanged(self):
        assert _normalise_number("+880,5") == "+880.5"

    def test_an_unsigned_number_reads_as_before(self):
        assert _normalise_number("1,234,567") == "1234567"
        assert _normalise_number("880,5") == "880.5"
