"""Tests of the names of the earlier versions.

The 0.7.0 names ``import_all``, ``index_to_position`` and
``position_to_index``, and the 0.1.x helpers ``import_sheets``,
``import_cells`` and ``import_formulas``, which remain available in terms of
the current functions.
"""

from pathlib import Path

import openpyxl
import pytest

from spreadsheet_toolkit import (
    import_all,
    import_cells,
    import_formulas,
    import_sheets,
    index_to_position,
    position_to_index,
    position_to_spreadsheet_index,
    spreadsheet_import,
    spreadsheet_index_to_position,
)


@pytest.fixture
def sample_xlsx(tmp_path):
    """A sample .xlsx with two sheets, values, and formulas."""
    p = tmp_path / "sample.xlsx"
    wb = openpyxl.Workbook()

    ws1 = wb.active
    ws1.title = "Data"
    ws1["A1"] = 10
    ws1["B1"] = 20
    ws1["C1"] = "=A1+B1"
    ws1["A2"] = "hello"
    ws1["B2"] = "world"
    ws1["C2"] = None
    ws1["A3"] = 3.14
    ws1["B3"] = True
    ws1["C3"] = "=SUM(A1:B1)"

    ws2 = wb.create_sheet("Summary")
    ws2["A1"] = "total"
    ws2["B1"] = "=Data!A1+Data!B1"

    wb.save(p)
    wb.close()
    return p


@pytest.fixture
def empty_xlsx(tmp_path):
    """An .xlsx with a single empty sheet."""
    p = tmp_path / "empty.xlsx"
    wb = openpyxl.Workbook()
    wb.active.title = "Empty"
    wb.save(p)
    wb.close()
    return p


class TestConversionNames:
    def test_index_to_position(self):
        assert index_to_position is spreadsheet_index_to_position
        assert index_to_position("AA1") == (1, 27)

    def test_position_to_index(self):
        assert position_to_index is position_to_spreadsheet_index
        assert position_to_index((1, 27)) == "AA1"

    def test_core_module(self):
        from spreadsheet_toolkit import core

        assert core.import_all is import_all
        assert core.index_to_position is index_to_position


class TestImportAll:
    def test_sheets_data_and_formulas(self, sample_xlsx):
        sheets, data, formulas = import_all(sample_xlsx)
        assert sheets == ["Data", "Summary"]
        # C1 and C3 are formulas without a stored value: 0.0, as in the Wolfram Import
        assert data == [[[10.0, 20.0, 0.0], ["hello", "world", ""], [3.14, True, 0.0]], [["total", 0.0]]]
        assert formulas == [[["", "", "A1+B1"], ["", "", ""], ["", "", "SUM(A1:B1)"]], [["", "Data!A1+Data!B1"]]]

    def test_is_spreadsheet_import_without_names(self, file11):
        assert import_all(file11) == spreadsheet_import(file11)[:3]

    def test_empty_sheet(self, empty_xlsx):
        assert import_all(empty_xlsx) == (["Empty"], [[[]]], [[[]]])

    def test_accepts_string_path(self, sample_xlsx):
        assert import_all(str(sample_xlsx)) == import_all(Path(sample_xlsx))

    def test_grids_are_rectangular_and_aligned(self, file4):
        _, data, formulas = import_all(file4)
        for grid_values, grid_formulas in zip(data, formulas):
            assert len({len(row) for row in grid_values}) == 1
            assert [len(row) for row in grid_values] == [len(row) for row in grid_formulas]

    def test_import_once_caching(self, file1):
        assert import_all(file1) is import_all(file1)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            import_all("no_such_file.xlsx")


class TestImportSheets:
    def test_two_sheets(self, sample_xlsx):
        assert import_sheets(sample_xlsx) == ["Data", "Summary"]

    def test_single_sheet(self, empty_xlsx):
        assert import_sheets(empty_xlsx) == ["Empty"]


class TestImportCells:
    def test_all_cells_default_sheet(self, sample_xlsx):
        assert import_cells(sample_xlsx) == [[10.0, 20.0, 0.0], ["hello", "world", ""], [3.14, True, 0.0]]

    def test_select_sheet_by_name(self, sample_xlsx):
        assert import_cells(sample_xlsx, sheet="Summary")[0][0] == "total"

    def test_select_sheet_by_index(self, sample_xlsx):
        assert import_cells(sample_xlsx, sheet=2)[0][0] == "total"

    def test_invalid_sheet_name(self, sample_xlsx):
        with pytest.raises(ValueError, match="not found"):
            import_cells(sample_xlsx, sheet="NoSuchSheet")

    def test_invalid_sheet_index(self, sample_xlsx):
        with pytest.raises(ValueError, match="out of range"):
            import_cells(sample_xlsx, sheet=99)

    def test_row_range(self, sample_xlsx):
        assert import_cells(sample_xlsx, rows=(2, 3)) == [["hello", "world", ""], [3.14, True, 0.0]]

    def test_column_range(self, sample_xlsx):
        assert import_cells(sample_xlsx, columns=(1, 2)) == [[10.0, 20.0], ["hello", "world"], [3.14, True]]

    def test_row_and_column_range(self, sample_xlsx):
        assert import_cells(sample_xlsx, rows=(1, 2), columns=(1, 2)) == [[10.0, 20.0], ["hello", "world"]]

    def test_single_cell_range(self, sample_xlsx):
        assert import_cells(sample_xlsx, rows=(2, 2), columns=(1, 1)) == [["hello"]]

    def test_empty_sheet(self, empty_xlsx):
        assert import_cells(empty_xlsx) == [[]]

    def test_result_is_a_copy_of_the_cache(self, sample_xlsx):
        import_cells(sample_xlsx)[0][0] = "mutated"
        assert import_cells(sample_xlsx)[0][0] == 10


class TestImportFormulas:
    def test_all_formulas_default_sheet(self, sample_xlsx):
        assert import_formulas(sample_xlsx) == [["", "", "A1+B1"], ["", "", ""], ["", "", "SUM(A1:B1)"]]

    def test_second_sheet_formula(self, sample_xlsx):
        assert import_formulas(sample_xlsx, sheet="Summary") == [["", "Data!A1+Data!B1"]]
        assert import_formulas(sample_xlsx, sheet=2) == [["", "Data!A1+Data!B1"]]

    def test_row_range(self, sample_xlsx):
        assert import_formulas(sample_xlsx, rows=(1, 1)) == [["", "", "A1+B1"]]

    def test_column_range(self, sample_xlsx):
        assert import_formulas(sample_xlsx, columns=(3, 3)) == [["A1+B1"], [""], ["SUM(A1:B1)"]]

    def test_empty_sheet(self, empty_xlsx):
        assert import_formulas(empty_xlsx) == [[]]
