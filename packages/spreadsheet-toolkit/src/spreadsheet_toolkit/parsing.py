"""Parsing of spreadsheet formulas.

Python port of the Parsing section of the Wolfram Language package
``DanieleGregori`SpreadsheetToolkit```: ``spreadsheet_parse`` <->
``SpreadsheetParse``. The parser is the one of :mod:`spreadsheet_toolkit.trace`.
"""

from __future__ import annotations

from spreadsheet_toolkit.trace import _Tracer


def spreadsheet_parse(formula) -> list:
    """Find all the cells involved in a spreadsheet formula.

    Mirrors ``SpreadsheetParse[formula]``: the cells in their order in the
    formula, repeats included, with ranges expanded row by row and the ``$``
    of absolute references dropped. There is no workbook, so sheets are kept
    as written (3D references and whole columns of a sheet too) and defined
    names are not cells. An empty string or a number gives ``[]``.

    Examples
    --------
    >>> spreadsheet_parse("SUM(B2:C3)+Input!$B$2")
    ['B2', 'C2', 'B3', 'C3', 'Input!B2']
    >>> spreadsheet_parse('IF(A1>0,"B2",C3)')
    ['A1', 'C3']
    """
    if isinstance(formula, bool) or not isinstance(formula, (str, int, float)):
        raise TypeError(f"Formula must be a string, got {type(formula).__name__}")
    return _Tracer().formula_parse(formula)
