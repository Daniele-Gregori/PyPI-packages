"""Import of spreadsheet files.

Python port of the Import section of the Wolfram Language package
``DanieleGregori`SpreadsheetToolkit```:

- ``spreadsheet_import``                <-> ``SpreadsheetImport``
- ``import_spreadsheet_sheets``         <-> ``ImportSpreadsheetSheets``
- ``import_spreadsheet_data``           <-> ``ImportSpreadsheetData``
- ``import_spreadsheet_formulas``       <-> ``ImportSpreadsheetFormulas``
- ``import_spreadsheet_defined_names``  <-> ``ImportSpreadsheetDefinedNames``

The values follow the Wolfram ``Import`` of ``"Data"`` and ``"Formulas"``:
numbers are floats, empty cells are ``""``, formula cells without a stored
value are ``0.0``, an empty sheet is ``[[]]``; formulas are written without
the leading ``=``, with ``""`` for cells without a formula. Repeated imports of
an unchanged file return the cached result, as ``ImportOnce``.
"""

from __future__ import annotations

import os
import stat
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Union

import openpyxl

try:
    from openpyxl.worksheet.formula import ArrayFormula
except ImportError:  # pragma: no cover - very old openpyxl
    ArrayFormula = ()

# ImportOnce: (path, modification time) -> result
_import_cache: dict = {}
_names_cache: dict = {}


def spreadsheet_import(file: Union[str, Path]) -> tuple:
    """Import the sheets, data, formulas and defined names of a spreadsheet.

    Mirrors ``SpreadsheetImport[file]``. The result can be passed to
    :func:`spreadsheet_trace` instead of the file.

    Parameters
    ----------
    file : str or Path
        An ``.xlsx`` (or ``.xlsm``) file.

    Returns
    -------
    tuple
        ``(sheets, data, formulas, names)``: as given by
        :func:`import_spreadsheet_sheets`, :func:`import_spreadsheet_data`,
        :func:`import_spreadsheet_formulas` and
        :func:`import_spreadsheet_defined_names`.
    """
    path, key = _file_key(file)
    sheets, data, formulas = _import_once(path, key)
    return (sheets, data, formulas, _defined_names_once(path, key))


def import_spreadsheet_sheets(file: Union[str, Path]) -> list:
    """Import the sheet names of a spreadsheet, as in the workbook (not quoted).

    Mirrors ``ImportSpreadsheetSheets[file]``.
    """
    return _import_once(*_file_key(file))[0]


def import_spreadsheet_data(file: Union[str, Path]) -> list:
    """Import the cell values of each sheet of a spreadsheet.

    Mirrors ``ImportSpreadsheetData[file]``: one 2D list (rows of values) per
    sheet, from cell ``A1`` to the last used row and column.
    """
    return _import_once(*_file_key(file))[1]


def import_spreadsheet_formulas(file: Union[str, Path]) -> list:
    """Import the cell formulas of each sheet of a spreadsheet.

    Mirrors ``ImportSpreadsheetFormulas[file]``: grids shaped as the data, with
    the formula without ``=`` (``"A1+B1"``), or ``""`` for a cell without one.
    """
    return _import_once(*_file_key(file))[2]


def import_spreadsheet_defined_names(file: Union[str, Path]):
    """Import the defined names of a spreadsheet, each as ``(name, scope, reference)``.

    Mirrors ``ImportSpreadsheetDefinedNames[file]``: the names stored in
    ``xl/workbook.xml``, in their order, with scope ``""`` for a workbook name
    and the sheet of a sheet name. A file without ``xl/workbook.xml`` (not an
    xlsx) gives ``{}``, as the Wolfram ``Import`` of ``"NamedRanges"`` of a
    format without names.

    Examples
    --------
    >>> import_spreadsheet_defined_names("book.xlsx")  # doctest: +SKIP
    [('start', '', "'input Leasing'!$E$10"), ('Payment', 'Loans', 'Loans!$C$18')]
    """
    return _defined_names_once(*_file_key(file))


# ---------------------------------------------------------------------------
# ImportOnce
# ---------------------------------------------------------------------------


def _file_key(file: Union[str, Path]) -> tuple:
    """The full name of a file, and the key of its current version in the caches."""
    path = os.path.abspath(os.path.expanduser(os.fspath(file)))
    try:
        info = os.stat(path)
    except OSError:
        info = None
    if info is None or not stat.S_ISREG(info.st_mode):
        raise FileNotFoundError(f"No such spreadsheet file: {path!r}")
    return path, (path, info.st_mtime_ns)


def _import_once(path: str, key: tuple) -> tuple:
    """``(sheets, data, formulas)`` of a file, imported once per version of it."""
    cached = _import_cache.get(key)
    if cached is not None:
        return cached

    wb_values = openpyxl.load_workbook(path, data_only=True)
    wb_formulas = openpyxl.load_workbook(path, data_only=False)
    try:
        sheets = list(wb_formulas.sheetnames)
        data, formulas = [], []
        for name in sheets:
            grid_values, grid_formulas = _sheet_grids(wb_values[name], wb_formulas[name])
            data.append(grid_values)
            formulas.append(grid_formulas)
    finally:
        wb_values.close()
        wb_formulas.close()

    result = (sheets, data, formulas)
    _import_cache[key] = result
    return result


def _sheet_grids(ws_values, ws_formulas) -> tuple:
    """The data and formulas grids of one worksheet, as the Wolfram Import."""
    max_row, max_col = ws_formulas.max_row, ws_formulas.max_column
    if max_row == 1 and max_col == 1 and ws_formulas.cell(1, 1).value is None:
        return [[]], [[]]  # an empty sheet
    grid_values, grid_formulas = [], []
    rows_v = ws_values.iter_rows(min_row=1, max_row=max_row, min_col=1, max_col=max_col)
    rows_f = ws_formulas.iter_rows(min_row=1, max_row=max_row, min_col=1, max_col=max_col)
    for row_v, row_f in zip(rows_v, rows_f):
        values_row, formulas_row = [], []
        for cell_v, cell_f in zip(row_v, row_f):
            formula = cell_f.value
            if isinstance(formula, ArrayFormula):
                formula = formula.text or ""
            is_formula = isinstance(formula, str) and formula.startswith("=")
            formulas_row.append(formula[1:] if is_formula else "")
            value = cell_v.value
            if value is None:
                # a formula without a stored value reads 0., as in the Wolfram Import
                value = 0.0 if is_formula else ""
            elif isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            values_row.append(value)
        grid_values.append(values_row)
        grid_formulas.append(formulas_row)
    return grid_values, grid_formulas


# ---------------------------------------------------------------------------
# Defined names
# ---------------------------------------------------------------------------


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _defined_names_once(path: str, key: tuple):
    if key not in _names_cache:
        _names_cache[key] = _defined_names(path)
    return _names_cache[key]


def _defined_names(path: str):
    """``[(name, scope, reference), ...]`` from ``xl/workbook.xml``; ``{}`` without it."""
    try:
        with zipfile.ZipFile(path) as archive:
            root = ET.fromstring(archive.read("xl/workbook.xml"))
    except (zipfile.BadZipFile, KeyError, ET.ParseError):
        return {}
    sheets = [el.get("name") for el in root.iter() if _local(el.tag) == "sheet"]
    names = []
    for el in root.iter():
        if _local(el.tag) != "definedName" or len(el) or el.text is None:
            continue
        name, sheet_id = el.get("name"), el.get("localSheetId", "")
        if sheet_id == "":
            names.append((name, "", el.text))
        elif sheet_id.isdecimal() and int(sheet_id) < len(sheets):
            names.append((name, sheets[int(sheet_id)], el.text))
    return names
