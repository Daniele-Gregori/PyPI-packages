"""Tests of ``spreadsheet_parse``.

The tests of ``wolfram/Tests/Parsing.wlt``: the cells a formula refers to,
without a workbook, so sheets are kept as written and defined names are not
resolved. The test names carry the TestIDs.
"""

import pytest

from spreadsheet_toolkit import spreadsheet_parse


class TestExamples:
    def test_SpreadsheetParse_examples_of_ResourceDefinition(self):
        expected = {"A1+B1": ["A1", "B1"],
                    "C1*2": ["C1"],
                    "D1+A1": ["D1", "A1"],
                    "A3^2": ["A3"],
                    "B3-A3": ["B3", "A3"],
                    "LEN(A5)": ["A5"],
                    "B5+1": ["B5"]}
        assert {formula: spreadsheet_parse(formula) for formula in expected} == expected

    def test_SpreadsheetParse_no_formula(self):
        assert [spreadsheet_parse(x) for x in ("", 3.5, 7)] == [[], [], []]



class TestCellsAndRanges:
    def test_SpreadsheetParse_column_and_row_ranges(self):
        expected = [["B2", "B3", "B4"], ["B2", "C2", "D2"]]
        assert [spreadsheet_parse("SUM(B2:B4)"), spreadsheet_parse("SUM(B2:D2)")] == expected

    def test_SpreadsheetParse_2D_range_row_by_row(self):
        assert spreadsheet_parse("SUM(B2:C3)") == ["B2", "C2", "B3", "C3"]

    def test_SpreadsheetParse_corners_in_reverse_order(self):
        assert spreadsheet_parse("SUM(C3:B2)") == ["B2", "C2", "B3", "C3"]

    def test_SpreadsheetParse_absolute_references(self):
        expected = [["B2", "B3", "C4"], ["B2", "B3", "B4"]]
        assert [spreadsheet_parse("$B$2+B$3+$C4"), spreadsheet_parse("SUM($B$2:$B$4)")] == expected

    def test_SpreadsheetParse_columns_after_Z(self):
        assert spreadsheet_parse("XFD1048576+AAA1") == ["XFD1048576", "AAA1"]

    def test_SpreadsheetParse_ranges_inside_expressions(self):
        expected = [["B2", "B3", "C2", "C3"], ["B2", "C2"]]
        assert [spreadsheet_parse("SUM(B2:B3*C2:C3)"), spreadsheet_parse("B2 + C2")] == expected

    def test_SpreadsheetParse_order_of_appearance_with_repeats(self):
        assert spreadsheet_parse("A1+B1+A1") == ["A1", "B1", "A1"]



class TestSheets:
    def test_SpreadsheetParse_sheet_reference(self):
        assert spreadsheet_parse("Input!B2*2") == ["Input!B2"]

    def test_SpreadsheetParse_quoted_sheet_names(self):
        expected = [["'Monthly Costs (1st year,€)'!F9"], ["'O''Brien'!B3"],
                    ["'2024'!B2", "'2024'!B3"], ["'Q1!'!B2"], ["'Sheet 2'!A1", "'Sheet 2'!A2"]]
        formulas = ["'Monthly Costs (1st year,€)'!F9+1", "'O''Brien'!B3", "SUM('2024'!B2:B3)",
                    "'Q1!'!B2", "'Sheet 2'!A1:A2"]
        assert [spreadsheet_parse(formula) for formula in formulas] == expected

    def test_SpreadsheetParse_sheet_on_both_corners(self):
        assert spreadsheet_parse("SUM(Input!B2:Input!B4)") == ["Input!B2", "Input!B3", "Input!B4"]

    def test_SpreadsheetParse_3D_reference_kept_as_written(self):
        cells = "SUM(Jan:Mar!B2)"
        cells2 = "SUM('Jan:Mar'!B2)"
        expected = [["Jan:Mar!B2"], ["'Jan:Mar'!B2"]]
        assert [spreadsheet_parse(cells), spreadsheet_parse(cells2)] == expected

    def test_SpreadsheetParse_whole_columns_of_a_sheet_kept_as_written(self):
        cells = "VLOOKUP(A2,Data!$A:$C,3,FALSE)"
        expected = [["Data!A:B"], ["A2", "Data!A:C"]]
        assert [spreadsheet_parse("SUM(Data!A:B)"), spreadsheet_parse(cells)] == expected



class TestWhatIsNotAReference:
    def test_SpreadsheetParse_text_in_double_quotes(self):
        cells = 'IF(A1>0,"B2",C3)'
        cells2 = '"Total: A1"&B2'
        expected = [["A1", "C3"], ["B2"]]
        assert [spreadsheet_parse(cells), spreadsheet_parse(cells2)] == expected

    def test_SpreadsheetParse_function_names_with_digits(self):
        assert spreadsheet_parse("LOG10(A1)+ATAN2(B1,C1)") == ["A1", "B1", "C1"]

    def test_SpreadsheetParse_words_that_look_like_cells(self):
        assert [spreadsheet_parse("Tasso1*B2"), spreadsheet_parse("ABCD1+B2")] == [["B2"], ["B2"]]

    def test_SpreadsheetParse_booleans_and_numbers(self):
        expected = [["B2", "C2"], ["B2"]]
        assert [spreadsheet_parse("IF(TRUE,B2,C2)"), spreadsheet_parse("B2*1.5E3+2")] == expected

    def test_SpreadsheetParse_defined_names_are_not_cells(self):
        assert spreadsheet_parse("Rate1*B2+start") == ["B2"]

    def test_SpreadsheetParse_error_values(self):
        assert spreadsheet_parse("#REF!+B2") == ["B2"]



class TestRangesWrittenAlone:
    def test_SpreadsheetParse_range_written_alone(self):
        expected = [f"'Technical Data'!{column}{row}" for row in range(14, 26) for column in "BC"]
        assert spreadsheet_parse("'Technical Data'!B14:C25") == expected


class TestArguments:
    """Not in the Wolfram suite."""

    @pytest.mark.parametrize("formula", [None, True, ["A1"]])
    def test_not_a_formula_raises(self, formula):
        with pytest.raises(TypeError):
            spreadsheet_parse(formula)
