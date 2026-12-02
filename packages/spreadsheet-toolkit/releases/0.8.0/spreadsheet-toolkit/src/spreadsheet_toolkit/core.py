"""Names of the earlier versions.

The 0.7.0 names ``import_all``, ``index_to_position`` and
``position_to_index``, and the 0.1.x helpers ``import_sheets``,
``import_cells`` and ``import_formulas``, in terms of the current functions
(see :mod:`spreadsheet_toolkit.importing` and
:mod:`spreadsheet_toolkit.conversion`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

from spreadsheet_toolkit.conversion import (
    position_to_spreadsheet_index,
    spreadsheet_index_to_position,
)
from spreadsheet_toolkit.importing import _file_key, _import_once

index_to_position = spreadsheet_index_to_position
position_to_index = position_to_spreadsheet_index


def import_all(file: Union[str, Path]) -> tuple:
    """Import sheet names, data and formulas: ``(sheets, data, formulas)``.

    The 0.7.0 name: :func:`spreadsheet_toolkit.spreadsheet_import` without the
    defined names.
    """
    return _import_once(*_file_key(file))


def _select_grid(grids: list, sheets: list, sheet: Union[str, int, None]) -> list:
    """Pick one per-sheet grid by name or 1-based index (``None`` = first)."""
    if sheet is None:
        index = 1
    elif isinstance(sheet, int):
        if not 1 <= sheet <= len(sheets):
            raise ValueError(
                f"Sheet index {sheet} out of range (workbook has {len(sheets)} sheets)"
            )
        index = sheet
    else:
        if sheet not in sheets:
            raise ValueError(f"Sheet {sheet!r} not found (available: {sheets})")
        index = sheets.index(sheet) + 1
    return grids[index - 1]


def _slice_grid(grid: list, rows: Union[tuple, None], columns: Union[tuple, None]) -> list:
    """Slice a grid by inclusive 1-based (first, last) row/column ranges,
    returning fresh lists so the import cache stays untouched."""
    if rows is not None:
        grid = grid[rows[0] - 1 : rows[1]]
    if columns is not None:
        return [list(row[columns[0] - 1 : columns[1]]) for row in grid]
    return [list(row) for row in grid]


def import_sheets(file: Union[str, Path]) -> list:
    """The sheet names of a spreadsheet file (0.1.x name)."""
    return list(_import_once(*_file_key(file))[0])


def import_cells(
    file: Union[str, Path],
    sheet: Union[str, int, None] = None,
    rows: Union[tuple, None] = None,
    columns: Union[tuple, None] = None,
) -> list:
    """The cell values of one sheet of a spreadsheet (0.1.x name).

    ``sheet`` is a name or a 1-based index (``None``: the first sheet);
    ``rows`` and ``columns`` are inclusive 1-based ``(first, last)`` ranges.
    The values are as in :func:`spreadsheet_toolkit.import_spreadsheet_data`.
    """
    sheets, data, _ = _import_once(*_file_key(file))
    return _slice_grid(_select_grid(data, sheets, sheet), rows, columns)


def import_formulas(
    file: Union[str, Path],
    sheet: Union[str, int, None] = None,
    rows: Union[tuple, None] = None,
    columns: Union[tuple, None] = None,
) -> list:
    """The cell formulas of one sheet of a spreadsheet (0.1.x name).

    Parameters as in :func:`import_cells`; the formulas are as in
    :func:`spreadsheet_toolkit.import_spreadsheet_formulas`.
    """
    sheets, _, formulas = _import_once(*_file_key(file))
    return _slice_grid(_select_grid(formulas, sheets, sheet), rows, columns)
