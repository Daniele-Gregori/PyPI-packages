"""Conversion between cell addresses and grid positions.

Python port of the Conversion section of the Wolfram Language package
``DanieleGregori`SpreadsheetToolkit```:

- ``spreadsheet_index_to_position``  <-> ``SpreadsheetIndexToPosition``
- ``position_to_spreadsheet_index``  <-> ``PositionToSpreadsheetIndex``
- ``spreadsheet_convert``            <-> ``SpreadsheetConvert``
"""

from __future__ import annotations

import re
from typing import Union

# an address: letters, then digits, each optionally after "$" (absolute references)
_ADDRESS_RE = re.compile(r"\$?([A-Za-z]+)\$?([0-9]+)")


def spreadsheet_index_to_position(cell: str) -> tuple:
    """Give the grid position ``(row, column)`` of a cell.

    Mirrors ``SpreadsheetIndexToPosition[cell]``: the row is the number of the
    address and the column the base-26 value of its letters (``A`` = 1, ...,
    ``Z`` = 26, ``AA`` = 27); the ``$`` of absolute references is ignored.

    Parameters
    ----------
    cell : str
        A cell address such as ``"J2"``, ``"XFD1048576"`` or ``"$B$7"``.

    Returns
    -------
    tuple
        ``(row, column)``, 1-based.

    Examples
    --------
    >>> spreadsheet_index_to_position("J2")
    (2, 10)
    >>> spreadsheet_index_to_position("$B$7")
    (7, 2)
    """
    if not isinstance(cell, str):
        raise TypeError(f"Cell address must be a string, got {type(cell).__name__}")
    match = _ADDRESS_RE.fullmatch(cell)
    if match is None:
        raise ValueError(f"Invalid cell address: {cell!r}")
    column = 0
    for char in match.group(1).upper():
        column = 26 * column + ord(char) - 64
    return (int(match.group(2)), column)


def position_to_spreadsheet_index(position: Union[tuple, int]) -> str:
    """Give the cell at a grid position, or the letters of a column.

    Mirrors ``PositionToSpreadsheetIndex[{row, column}]`` and
    ``PositionToSpreadsheetIndex[n]``: the column number is written with the
    letters ``A``-``Z`` in bijective base 26.

    Parameters
    ----------
    position : (int, int) or int
        A 1-based ``(row, column)`` pair, or a column number.

    Returns
    -------
    str
        A cell address such as ``"J2"``, or column letters such as ``"AB"``.

    Examples
    --------
    >>> position_to_spreadsheet_index((2, 10))
    'J2'
    >>> position_to_spreadsheet_index(28)
    'AB'
    """
    if _integer(position):
        if position < 1:
            raise ValueError(f"Column must be >= 1, got {position}")
        return _column_letters(position)
    if not (isinstance(position, (tuple, list)) and len(position) == 2):
        raise TypeError(
            f"Position must be a (row, column) pair or a column number, got {position!r}"
        )
    row, column = position
    if not (_integer(row) and _integer(column)):
        raise TypeError(f"Position must be a pair of ints, got {position!r}")
    if row < 1 or column < 1:
        raise ValueError(f"Row and column must be >= 1, got {position!r}")
    return _column_letters(column) + str(row)


def spreadsheet_convert(arg):
    """Convert a cell to a grid position, or a grid position to a cell.

    Mirrors ``SpreadsheetConvert``: a string is converted with
    :func:`spreadsheet_index_to_position`, anything else with
    :func:`position_to_spreadsheet_index`.

    Examples
    --------
    >>> spreadsheet_convert("J2")
    (2, 10)
    >>> spreadsheet_convert((2, 10))
    'J2'
    >>> spreadsheet_convert(28)
    'AB'
    """
    if isinstance(arg, str):
        return spreadsheet_index_to_position(arg)
    return position_to_spreadsheet_index(arg)


def _integer(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _column_letters(n: int) -> str:
    """Column number -> letters (``pos2SsInd[n]``): 28 -> ``"AB"``."""
    letters = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        letters = chr(65 + r) + letters
    return letters
