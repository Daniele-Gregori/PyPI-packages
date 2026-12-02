"""Tests of the conversion functions.

The tests of ``wolfram/Tests/Conversion.wlt``: ``spreadsheet_convert``,
``spreadsheet_index_to_position`` and ``position_to_spreadsheet_index``. The
test names carry the TestIDs. The last class is not in the Wolfram suite.
"""

import random
from itertools import product
from string import ascii_uppercase

import pytest

from spreadsheet_toolkit import (
    position_to_spreadsheet_index,
    spreadsheet_convert,
    spreadsheet_index_to_position,
)

# the 16384 column letters of a worksheet in their order, A to XFD: the letters,
# then the pairs, then the triples
COLUMN_LETTERS = [
    "".join(letters) for n in (1, 2, 3) for letters in product(ascii_uppercase, repeat=n)
][:16384]


class TestSpreadsheetConvert:
    def test_SpreadsheetConvert_examples_of_ResourceDefinition(self):
        assert [spreadsheet_convert("J2"), spreadsheet_convert((2, 10))] == [(2, 10), "J2"]

    def test_SpreadsheetConvert_column_number(self):
        assert spreadsheet_convert(28) == "AB"

    def test_SpreadsheetConvert_is_its_own_inverse(self):
        assert spreadsheet_convert(spreadsheet_convert("XFD1048576")) == "XFD1048576"
        assert spreadsheet_convert(spreadsheet_convert((5, 30))) == (5, 30)


class TestSpreadsheetIndexToPosition:
    def test_SpreadsheetIndexToPosition_cells(self):
        cells = ["A1", "Z9", "AA10", "AZ3", "BA3", "ZZ1", "AAA1", "XFD1048576"]
        expected = [(1, 1), (9, 26), (10, 27), (3, 52), (3, 53), (1, 702), (1, 703), (1048576, 16384)]
        assert [spreadsheet_index_to_position(cell) for cell in cells] == expected

    def test_SpreadsheetIndexToPosition_absolute_references(self):
        assert [spreadsheet_index_to_position(cell) for cell in ("$B$7", "B$7", "$B7")] == [(7, 2)] * 3

    def test_SpreadsheetIndexToPosition_all_columns(self):
        positions = [spreadsheet_index_to_position(letters + "7") for letters in COLUMN_LETTERS]
        assert positions == [(7, column) for column in range(1, 16385)]


class TestPositionToSpreadsheetIndex:
    def test_PositionToSpreadsheetIndex_positions(self):
        positions = [(1, 1), (9, 26), (10, 27), (1, 702), (1, 703), (1048576, 16384)]
        expected = ["A1", "Z9", "AA10", "ZZ1", "AAA1", "XFD1048576"]
        assert [position_to_spreadsheet_index(position) for position in positions] == expected

    def test_PositionToSpreadsheetIndex_column_numbers(self):
        columns = [1, 26, 27, 52, 53, 702, 703, 16384]
        expected = ["A", "Z", "AA", "AZ", "BA", "ZZ", "AAA", "XFD"]
        assert [position_to_spreadsheet_index(column) for column in columns] == expected

    def test_PositionToSpreadsheetIndex_all_columns(self):
        assert [position_to_spreadsheet_index(n) for n in range(1, 16385)] == COLUMN_LETTERS

    # positions with zero, negative or non-integer parts are not converted
    @pytest.mark.parametrize("position", [(0, 1), (1, 0), 0, -3, (1.5, 2), (1, 2, 3)])
    def test_PositionToSpreadsheetIndex_invalid_positions_unevaluated(self, position):
        with pytest.raises((TypeError, ValueError)):
            position_to_spreadsheet_index(position)


class TestRoundTrip:
    def test_round_trip_of_1000_random_positions(self):
        rng = random.Random(20261123)
        positions = [(rng.randint(1, 1048576), rng.randint(1, 16384)) for _ in range(1000)]
        cells = [position_to_spreadsheet_index(position) for position in positions]
        assert [spreadsheet_index_to_position(cell) for cell in cells] == positions


class TestArguments:
    """Not in the Wolfram suite: addresses in lower case, and what is not an address."""

    def test_lower_case(self):
        assert spreadsheet_index_to_position("a1") == (1, 1)
        assert spreadsheet_index_to_position("aA3") == (3, 27)
        assert spreadsheet_index_to_position("Bc10") == (10, 55)

    @pytest.mark.parametrize("cell", ["", "A", "ZZZ", "123", "1A", "A1B", "A1!", "A 1", "A1:B2", "Sheet1!B2"])
    def test_not_an_address_raises(self, cell):
        with pytest.raises(ValueError):
            spreadsheet_index_to_position(cell)

    def test_not_a_string_raises(self):
        with pytest.raises(TypeError):
            spreadsheet_index_to_position(123)

    def test_position_as_a_list(self):
        assert position_to_spreadsheet_index([2, 10]) == "J2"
