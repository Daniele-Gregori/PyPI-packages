"""Tests of the import functions.

The tests of ``wolfram/Tests/Import.wlt``: ``spreadsheet_import``,
``import_spreadsheet_sheets``, ``import_spreadsheet_data``,
``import_spreadsheet_formulas`` and ``import_spreadsheet_defined_names``, and
``spreadsheet_trace`` on the output of ``spreadsheet_import``. The test names
carry the TestIDs. The Wolfram tests on an XLS file are run here on an XLSX
file written with openpyxl, since XLS files are not read. The last class is
not in the Wolfram suite.
"""

import datetime
import hashlib
import struct
from pathlib import Path

import openpyxl
import pytest

from spreadsheet_toolkit import (
    import_spreadsheet_data,
    import_spreadsheet_defined_names,
    import_spreadsheet_formulas,
    import_spreadsheet_sheets,
    spreadsheet_import,
    spreadsheet_trace,
)

# SHA-256 of the sheets, data and formulas of the examples 1-13 as given by
# Import[file, {{"Sheets", "Data", "Formulas"}}] in Wolfram Language 14.3, over
# the text written by wolfram_text
WOLFRAM_IMPORT = [
    "45253801d73bf72a07fe692d1322727e7069decfcf8c77b4daff55bf70cbc8df",
    "d6748fe18c9a77f57524aa77930dd5432156ca69218ac592f23b025d06d25eb4",
    "ce34a57f9c1a4cff0f51d9ba144e69765f66f2b3ab877f66efefff7ffb0c6260",
    "d989752c26a0c0f51ff0e4d1340ad64b4799f278debab24f037bd343ffdd0a0d",
    "46a7a6fdd2fedf345128521dce6cce02e24948358264a08bf8a58494a5be0b03",
    "f13fd0b3ceaae51ff8cf6f527ad9b4c3318f36a301f9418f999b90dd0d682b8f",
    "a8a21057b9e443c6fc12954fff348d118d74445623e787f8188156071aa8d1ed",
    "dfbf83abb0a97a7dd721f3cc90c0b243b95cb17a01789a53314aa9b56a64f4a5",
    "c10faf8d45b109541a381b2e0a1162ea6b09c5d0e80075deba3a5489dbf7ca9d",
    "caa3016b5e24a6c75ef477476b7f2d4918cd9a6048a725b9694317bd301e0d95",
    "799b5ca6ec495b7daf41533021098e45a8c786e5aeb195a075fa82ad2e5bfc8d",
    "222e5d96b72e1a32385c6193a1a467c03f7258638a110683022875c61fe9c6f4",
    "fce9101e9c783acf3d495e163dede099a2d80bf3457db28b520cc15e4946eac8",
]


def wolfram_text(expr):
    """A text of the expression that is the same in Wolfram Language: a string
    with its length, a number as the bytes of its machine real, a date as D."""
    if isinstance(expr, str):
        return f"S{len(expr)}:{expr}"
    if isinstance(expr, bool):
        return "T" if expr else "F"
    if isinstance(expr, (int, float)):
        return "R" + struct.pack("<d", float(expr)).hex()
    if isinstance(expr, datetime.datetime):
        return "D"
    return "[" + ",".join(wolfram_text(e) for e in expr) + "]"


@pytest.fixture(scope="module")
def examples(file1, file4, file11, file12, file13):
    return [file1, file4, file11, file12, file13]


@pytest.fixture
def xlsx_file(tmp_path):
    """Two sheets without formulas and names, as the XLS file of the Wolfram tests."""
    path = tmp_path / "two-sheets.xlsx"
    workbook = openpyxl.Workbook()
    first = workbook.active
    first.title = "First"
    first.append([1, 2])
    first.append([3, 4])
    workbook.create_sheet("Second").append(["a"])
    workbook.save(path)
    workbook.close()
    return path


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("1,2\n3,4\n")
    return path


class TestSpreadsheetImport:
    def test_SpreadsheetImport_example_of_ResourceDefinition(self, file1):
        expected = (["Sheet1"],
                    [[[10.0, 20.0, 0.0, 0.0, 0.0], ["", "", "", "", ""], [5.0, 0.0, 0.0, "", ""],
                      ["", "", "", "", ""], ["hello", 0.0, 0.0, "", ""], ["", "", "", "", ""],
                      ["Linear chain: E1 depends on D1, which depends on C1, which depends on A1 and B1",
                       "", "", "", ""]]],
                    [[["", "", "A1+B1", "C1*2", "D1+A1"], ["", "", "", "", ""],
                      ["", "A3^2", "B3-A3", "", ""], ["", "", "", "", ""],
                      ["", "LEN(A5)", "B5+1", "", ""], ["", "", "", "", ""],
                      ["", "", "", "", ""]]],
                    [])
        assert spreadsheet_import(file1) == expected

    def test_SpreadsheetImport_is_the_four_import_functions(self, examples):
        for file in examples:
            assert spreadsheet_import(file) == (
                import_spreadsheet_sheets(file), import_spreadsheet_data(file),
                import_spreadsheet_formulas(file), import_spreadsheet_defined_names(file),
            )

    @pytest.mark.parametrize("number", range(1, 14))
    def test_SpreadsheetImport_sheets_data_and_formulas_as_Import(self, number, request):
        file = request.getfixturevalue(f"file{number}")
        text = wolfram_text(spreadsheet_import(file)[:3])
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == WOLFRAM_IMPORT[number - 1]

    def test_SpreadsheetImport_file_name_or_File(self, file1):
        assert spreadsheet_import(str(file1)) == spreadsheet_import(file1)

    def test_SpreadsheetImport_file_name_relative_to_the_directory(self, file4, monkeypatch):
        monkeypatch.chdir(file4.parent)
        assert import_spreadsheet_sheets(file4.name) == ["Input", "Summary"]

    def test_SpreadsheetImport_XLS(self, xlsx_file):
        expected = (["First", "Second"], [[[1.0, 2.0], [3.0, 4.0]], [["a"]]],
                    [[["", ""], ["", ""]], [[""]]], [])
        assert spreadsheet_import(xlsx_file) == expected


class TestImportSpreadsheetSheets:
    def test_ImportSpreadsheetSheets_digits_and_apostrophe(self, file12):
        expected = ["Calc", "2024", "Q1", "O'Brien", "Jan", "Feb", "Mar", "Circ", "Collegamenti"]
        assert import_spreadsheet_sheets(file12) == expected

    def test_ImportSpreadsheetSheets_spaces_brackets_quotes_and_euro_sign(self, file11):
        expected = ["Contents", "Administrative Data", "Technical Data",
                    "Prices and Occupancy (2025)", "Monthly Revenue (1st year, €)",
                    "Monthly Costs (1st year,€)", "Staff Costs (1st year)", "input Leasing",
                    "Price Table", "Price List 2025", "2 - Operating Revenue and Costs",
                    "3 - Income Statement", "4 - Balance Sheet", "5 - Cash Flow", "6 - Ratios",
                    "7 - WACC", "checks", "A - Working Capital", " B - Capex and Depreciation",
                    "C - Taxes", "D - Financing", "E - Bank Loan Schedule", "F - VAT Loan Schedule",
                    "O ''Brien", "Extra \"Q1\" (year's end)"]
        assert import_spreadsheet_sheets(file11) == expected


class TestImportSpreadsheetDefinedNames:
    def test_ImportSpreadsheetDefinedNames_no_names(self, file1, file4, file12):
        assert [import_spreadsheet_defined_names(f) for f in (file1, file4, file12)] == [[], [], []]

    # (name, scope, reference): scope "" for a workbook name, else the sheet of the name
    def test_ImportSpreadsheetDefinedNames_workbook_names_and_sheet_names(self, file11):
        expected = [
            ("start", "", "'input Leasing'!$E$10"), ("end", "", "'input Leasing'!$I$10"),
            ("Rate1", "", "'input Leasing'!$E$12"), ("term", "", "'input Leasing'!$B$12"),
            ("Loan_amount", "E - Bank Loan Schedule", "'E - Bank Loan Schedule'!$C$11"),
            ("Annual_rate", "E - Bank Loan Schedule", "'E - Bank Loan Schedule'!$C$12"),
            ("Years", "E - Bank Loan Schedule", "'E - Bank Loan Schedule'!$C$13"),
            ("Payments_per_year", "E - Bank Loan Schedule", "'E - Bank Loan Schedule'!$C$14"),
            ("Grace_years", "E - Bank Loan Schedule", "'E - Bank Loan Schedule'!$C$15"),
            ("Payment", "E - Bank Loan Schedule", "'E - Bank Loan Schedule'!$C$18"),
            ("Loan_amount", "F - VAT Loan Schedule", "'F - VAT Loan Schedule'!$C$11"),
            ("Annual_rate", "F - VAT Loan Schedule", "'F - VAT Loan Schedule'!$C$12"),
            ("Years", "F - VAT Loan Schedule", "'F - VAT Loan Schedule'!$C$13"),
            ("Payments_per_year", "F - VAT Loan Schedule", "'F - VAT Loan Schedule'!$C$14"),
            ("Grace_years", "F - VAT Loan Schedule", "'F - VAT Loan Schedule'!$C$15"),
            ("Payment", "F - VAT Loan Schedule", "'F - VAT Loan Schedule'!$C$18"),
        ]
        assert import_spreadsheet_defined_names(file11) == expected

    # the same text as a workbook name and as a sheet name (Base, Aliquota), names of a
    # range, names on a sheet that is not in the workbook (Altro), and the names Excel
    # adds itself (_xlnm.Print_Area)
    def test_ImportSpreadsheetDefinedNames_scopes(self, file13):
        expected = [
            ("Aliquota", "", "Parametri!$B$2"), ("Base", "", "Parametri!$B$4"),
            ("Sconto", "", "Parametri!$B$5"), ("Esterno", "", "Altro!$A$1"),
            ("EsternoRange", "", "Altro!$A$1:$A$3"),
            ("Vendite", "Gen 2025", "'Gen 2025'!$B$2:$B$4"),
            ("Totale", "Gen 2025", "'Gen 2025'!$B$5"),
            ("Base", "Gen 2025", "Parametri!$B$3"),
            ("_xlnm.Print_Area", "Gen 2025", "'Gen 2025'!$A$1:$C$8"),
            ("Vendite", "Feb 2025", "'Feb 2025'!$B$2:$B$4"),
            ("Totale", "Feb 2025", "'Feb 2025'!$B$5"),
            ("Aliquota", "Feb 2025", "'Feb 2025'!$B$1"),
            ("_xlnm.Print_Area", "Feb 2025", "'Feb 2025'!$A$1:$C$8"),
        ]
        assert import_spreadsheet_defined_names(file13) == expected

    # without xl/workbook.xml there are no names: {}
    def test_ImportSpreadsheetDefinedNames_other_formats(self, csv_file, xlsx_file):
        assert import_spreadsheet_defined_names(csv_file) == {}
        assert import_spreadsheet_defined_names(xlsx_file) == []


class TestSpreadsheetTraceOnTheOutputOfSpreadsheetImport:
    # the list form traces as the file, names included
    def test_SpreadsheetTrace_of_SpreadsheetImport_as_of_the_file(self, file1, file4, file11, file12, file13):
        cases = [(file1, "E1"), (file4, "Summary!B3"), (file11, "6 - Ratios!B99"),
                 (file11, "input Leasing!B13"), (file12, "Calc!B3"), (file12, "Circ!B2"),
                 (file13, "Riepilogo!B6")]
        for file, cell in cases:
            assert spreadsheet_trace(spreadsheet_import(file), cell) == spreadsheet_trace(file, cell)

    def test_SpreadsheetTrace_of_SpreadsheetImport_XLS(self, xlsx_file):
        assert spreadsheet_trace(spreadsheet_import(xlsx_file), "Second!A1") == ["Second!A1", "a"]


class TestValues:
    """Not in the Wolfram suite: the values of the cells, as the Wolfram Import gives them."""

    @pytest.fixture
    def values_file(self, tmp_path):
        path = tmp_path / "values.xlsx"
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Main"
        sheet["A1"], sheet["B1"], sheet["C1"], sheet["D1"] = True, -3, 2.5, "=B1+C1"
        sheet["A2"], sheet["C3"] = datetime.datetime(2025, 1, 5), "text"
        workbook.create_sheet("Empty")
        workbook.save(path)
        workbook.close()
        return path

    def test_numbers_are_floats(self, values_file):
        row = import_spreadsheet_data(values_file)[0][0]
        assert row[:3] == [True, -3.0, 2.5]
        assert [type(x) for x in row[:3]] == [bool, float, float]

    def test_formula_without_a_stored_value_is_zero(self, values_file):
        assert import_spreadsheet_data(values_file)[0][0][3] == 0.0
        assert import_spreadsheet_formulas(values_file)[0][0][3] == "B1+C1"

    def test_empty_cells_and_dates(self, values_file):
        data = import_spreadsheet_data(values_file)[0]
        assert data[1] == [datetime.datetime(2025, 1, 5), "", "", ""]
        assert data[2] == ["", "", "text", ""]
        assert import_spreadsheet_formulas(values_file)[0][1:] == [["", "", "", ""]] * 2

    def test_empty_sheet(self, values_file):
        assert import_spreadsheet_data(values_file)[1] == [[]]
        assert import_spreadsheet_formulas(values_file)[1] == [[]]

    def test_import_once(self, file1):
        assert import_spreadsheet_data(file1) is import_spreadsheet_data(file1)
        assert import_spreadsheet_defined_names(file1) is import_spreadsheet_defined_names(file1)

    def test_missing_file_raises(self):
        for function in (spreadsheet_import, import_spreadsheet_sheets, import_spreadsheet_defined_names):
            with pytest.raises(FileNotFoundError):
                function(Path("no_such_file.xlsx"))
