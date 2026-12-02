"""Expansion of ranges of cells.

Python port of the Expansion section of the Wolfram Language package
``DanieleGregori`SpreadsheetToolkit```: ``spreadsheet_expand`` <->
``SpreadsheetExpand``.
"""

from __future__ import annotations

import re

from spreadsheet_toolkit.contraction import sheet_prefix
from spreadsheet_toolkit.trace import _CELL, _split, range_cells

# a range label: the sheet as written up to the last "!" (plain, quoted, or a
# 3D span Jan:Mar), if any, then cell:cell
_CELL_RANGE_RE = re.compile(rf"(?:.+!)?{_CELL}:{_CELL}", re.DOTALL)


def spreadsheet_expand(label):
    """Expand a range into its cells, leaving other labels unchanged.

    Mirrors ``SpreadsheetExpand[range]``: the cells of the range row by row,
    each with the sheet as written. Any other label (a cell, a defined name,
    whole columns) is returned as it is, so ``spreadsheet_expand`` undoes
    :func:`spreadsheet_contract`. An empty string or a number gives ``[]``.

    Examples
    --------
    >>> spreadsheet_expand("Data!B2:C3")
    ['Data!B2', 'Data!C2', 'Data!B3', 'Data!C3']
    >>> spreadsheet_expand("start")
    'start'
    """
    if isinstance(label, bool) or not isinstance(label, (str, int, float)):
        raise TypeError(f"Label must be a string, got {type(label).__name__}")
    if not isinstance(label, str) or label == "":
        return []
    if _CELL_RANGE_RE.fullmatch(label) is None:
        return label
    # the cells of the range row by row, each with the sheet as written
    prefix = sheet_prefix(label)
    return [prefix + cell for cell in range_cells(*_split(_split(label, "!")[-1], ":"))]
