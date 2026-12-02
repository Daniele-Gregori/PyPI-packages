"""Tests of ``spreadsheet_expand``.

The tests of ``wolfram/Tests/Expansion.wlt``: a range label gives its cells,
with the sheet as written (plain, quoted, or a 3D span); any other label (a
cell, a defined name, whole columns) is returned as it is, so
``spreadsheet_expand`` undoes ``spreadsheet_contract``. The test names carry
the TestIDs.
"""

import random

from spreadsheet_toolkit import spreadsheet_contract, spreadsheet_expand, spreadsheet_trace

# ---------------------------------------------------------------------------
# Helpers, independent of the package code
# ---------------------------------------------------------------------------

COLUMN_NAMES = [chr(c) for c in range(65, 91)] + ["A" + chr(c) for c in range(65, 91)]


def flatten(items):
    """``Flatten``: the strings, and the strings of the lists, in one list."""
    flat = []
    for item in items:
        flat += item if isinstance(item, list) else [item]
    return flat


def random_labels(rng, n, rows, columns):
    """n random cells on sheets written plain, quoted (one with "!"), unquoted
    with an apostrophe, as a 3D span, or without sheet, some of them repeated,
    and up to three defined names."""
    sheets = ["Jan!", "'Q 3'!", "'Q1!'!", "O'Brien!", "Jan:Mar!", ""]
    cells = [
        rng.choice(sheets) + COLUMN_NAMES[rng.randint(1, columns) - 1] + str(rng.randint(1, rows))
        for _ in range(n)
    ]
    return cells + rng.sample(["start", "end", "Rate1"], rng.randint(0, 3))


def numeric_cells(trace):
    """``Cases[trace, {s_String, _?NumericQ} :> s, Infinity]``: the cells with a numeric value."""
    if len(trace) == 2 and isinstance(trace[1], float):
        return [trace[0]]
    return [cell for subtrace in trace[2:] for cell in numeric_cells(subtrace)]


# a workbook in list form: no sheet name has whitespace, so the trace writes
# the sheet O'Brien without quotes in the labels of the cells referred to on
# that sheet
APOSTROPHE_WORKBOOK = [
    ["Main", "O'Brien"], [[[1.0]], [[1.0], [2.0], [3.0]]],
    [[["'O''Brien'!A3"]], [[""], [""], ["A1+A2"]]],
]


class TestRanges:
    def test_SpreadsheetExpand_column_and_row_ranges(self):
        expected = [["Data!B2", "Data!B3", "Data!B4"], ["Data!B2", "Data!C2", "Data!D2"]]
        assert [spreadsheet_expand("Data!B2:B4"), spreadsheet_expand("Data!B2:D2")] == expected

    def test_SpreadsheetExpand_2D_range_row_by_row(self):
        expected = [f"'Technical Data'!{column}{row}" for row in range(14, 26) for column in "BC"]
        assert spreadsheet_expand("'Technical Data'!B14:C25") == expected

    def test_SpreadsheetExpand_corners_in_reverse_order(self):
        expected = ["Data!B2", "Data!C2", "Data!D2", "Data!B3", "Data!C3", "Data!D3"]
        assert spreadsheet_expand("Data!D3:B2") == expected

    def test_SpreadsheetExpand_absolute_references(self):
        assert spreadsheet_expand("Data!$B$2:$B$4") == ["Data!B2", "Data!B3", "Data!B4"]

    def test_SpreadsheetExpand_columns_after_Z(self):
        cells = "Data!Z5:AB5"
        cells2 = "Data!XFC1:XFD2"
        expected = [["Data!Z5", "Data!AA5", "Data!AB5"],
                    ["Data!XFC1", "Data!XFD1", "Data!XFC2", "Data!XFD2"]]
        assert [spreadsheet_expand(cells), spreadsheet_expand(cells2)] == expected

    def test_SpreadsheetExpand_ranges_without_sheet(self):
        expected = [["B2", "B3", "B4"], ["B2", "C2", "D2"], ["AA2", "AB2", "AA3", "AB3"],
                    ["B2", "B3", "B4"]]
        ranges = ["B2:B4", "B2:D2", "AA2:AB3", "$B$2:$B$4"]
        assert [spreadsheet_expand(rng) for rng in ranges] == expected



class TestSheets:
    def test_SpreadsheetExpand_quoted_sheet_names(self):
        expected = [["'O''Brien'!B2", "'O''Brien'!B3"], ["'Q1!'!B2", "'Q1!'!C2"],
                    ["'Monthly Costs (1st year,€)'!F9", "'Monthly Costs (1st year,€)'!G9",
                     "'Monthly Costs (1st year,€)'!H9"],
                    ["'2024'!B2", "'2024'!B3"]]
        ranges = ["'O''Brien'!B2:B3", "'Q1!'!B2:C2", "'Monthly Costs (1st year,€)'!F9:H9", "'2024'!B2:B3"]
        assert [spreadsheet_expand(rng) for rng in ranges] == expected

    def test_SpreadsheetExpand_sheet_names_without_quotes(self):
        expected = [["O'Brien!B2", "O'Brien!B3"], ["Q1-2024!B2", "Q1-2024!B3"]]
        ranges = ["O'Brien!B2:B3", "Q1-2024!B2:B3"]
        assert [spreadsheet_expand(rng) for rng in ranges] == expected

    def test_SpreadsheetExpand_whole_columns_kept_as_written(self):
        cells = "Data!A:C"
        cells2 = "A:C"
        expected = ["Data!A:C", "A:C"]
        assert flatten([spreadsheet_expand(cells), spreadsheet_expand(cells2)]) == expected



class TestThreeDimensionalReferences:
    def test_SpreadsheetExpand_3D_ranges(self):
        expected = [["Jan:Mar!B2", "Jan:Mar!B3"],
                    ["'Jan 2024:Mar 2024'!B2", "'Jan 2024:Mar 2024'!C2"],
                    ["Jan:Mar!B2", "Jan:Mar!B3"]]
        ranges = ["Jan:Mar!B2:B3", "'Jan 2024:Mar 2024'!B2:C2", "Jan:Mar!$B$2:$B$3"]
        assert [spreadsheet_expand(rng) for rng in ranges] == expected

    def test_SpreadsheetExpand_3D_cells_kept_as_written(self):
        cells = "'Jan 2024:Mar 2024'!B2"
        expected = ["Jan:Mar!B2", "'Jan 2024:Mar 2024'!B2"]
        assert flatten([spreadsheet_expand("Jan:Mar!B2"), spreadsheet_expand(cells)]) == expected

    def test_SpreadsheetExpand_3D_inverse_of_SpreadsheetContract(self):
        labels = ["Jan:Mar!B2", "Jan:Mar!B3", "Jan:Mar!C2", "Jan:Mar!C3", "'Jan 2024:Mar 2024'!D5",
                  "'Jan 2024:Mar 2024'!D6"]
        contracted = spreadsheet_contract(labels)
        assert sorted(contracted) == sorted(["Jan:Mar!B2:C3", "'Jan 2024:Mar 2024'!D5:D6"])
        assert sorted(flatten(map(spreadsheet_expand, contracted))) == sorted(labels)



class TestLabelsThatAreNotRanges:
    def test_SpreadsheetExpand_cells_and_defined_names_as_they_are(self):
        expected = ["Data!B2", "B5", "start", "'E - Bank Loan Schedule'!Loan_amount"]
        assert [spreadsheet_expand(label) for label in expected] == expected

    def test_SpreadsheetExpand_no_label(self):
        assert [spreadsheet_expand(x) for x in ("", 3.5)] == [[], []]



class TestInverseOfSpreadsheetContract:
    def test_SpreadsheetExpand_inverse_of_SpreadsheetContract_random_labels(self):
        # 30 random sets of labels: the cells and names come back, each once
        rng = random.Random(20261123)
        for _ in range(30):
            labels = random_labels(rng, rng.randint(1, 80), rng.randint(2, 12), rng.randint(2, 40))
            expanded = flatten(map(spreadsheet_expand, spreadsheet_contract(labels)))
            assert sorted(expanded) == sorted(set(labels))

    def test_SpreadsheetExpand_inverse_of_SpreadsheetContract_trace_labels(self):
        expected = [["O'Brien!A1", "O'Brien!A2"], ["O'Brien!A1:A2"], ["O'Brien!A1", "O'Brien!A2"]]
        # the final cells of a trace on a workbook whose sheets are written without quotes
        trace = spreadsheet_trace(APOSTROPHE_WORKBOOK, "Main!A1")
        cells = list(dict.fromkeys(numeric_cells(trace)))
        contracted = spreadsheet_contract(cells)
        assert [cells, contracted, flatten(map(spreadsheet_expand, contracted))] == expected
