"""Contraction of cells into ranges.

Python port of the Contraction section of the Wolfram Language package
``DanieleGregori`SpreadsheetToolkit```:

- ``spreadsheet_contract``                <-> ``SpreadsheetContract``
- ``contract_spreadsheet_rows``           <-> ``ContractSpreadsheetRows``
- ``contract_spreadsheet_columns``        <-> ``ContractSpreadsheetColumns``
- ``contract_spreadsheet_row_ranges``     <-> ``ContractSpreadsheetRowRanges``
- ``contract_spreadsheet_column_ranges``  <-> ``ContractSpreadsheetColumnRanges``

The results are in the order of the Wolfram functions: sheets, and within a
sheet columns or rows, by first appearance; ranges before single cells.
"""

from __future__ import annotations

from spreadsheet_toolkit.conversion import _column_letters
from spreadsheet_toolkit.trace import CELL_GEN_RE, _ind2pos, _split

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sheet_prefix(label: str) -> str:
    """Sheet of a cell label with its "!", "" for a label without sheet (``sheetPrefix``).

    The text up to the last "!", since a sheet name may contain "!" and an
    address cannot.
    """
    parts = _split(label, "!")
    return label[: len(label) - len(parts[-1])] if parts else label


def _address(label: str) -> str:
    """The label without its sheet."""
    parts = _split(label, "!")
    return parts[-1] if parts else ""


def _cell(position: tuple) -> str:
    return _column_letters(position[1]) + str(position[0])


def _grouped(pairs) -> dict:
    """The values of each key, keys in order of first appearance (``GroupBy``)."""
    groups = {}
    for key, value in pairs:
        groups.setdefault(key, []).append(value)
    return groups


def _partition_while(items: list, adjacent) -> list:
    """The runs of two or more items, each adjacent to the next.

    As the Wolfram resource function ``PartitionWhile`` with a criterion on
    consecutive items: from the left, the longest run starting at each item
    that is not in a run already.
    """
    runs, i = [], 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and adjacent(items[j], items[j + 1]):
            j += 1
        if j > i:
            runs.append(items[i : j + 1])
        i = j + 1
    return runs


def _positions_by_sheet(cells) -> tuple:
    """The positions of the cells by sheet, and the labels that are not cells, once each."""
    cells = list(cells)
    # True for cells, False for labels that are not cells: defined names
    q = [CELL_GEN_RE.fullmatch(cell) is not None for cell in cells]
    positions = _grouped(
        (sheet_prefix(cell), _ind2pos(_address(cell))) for cell, is_cell in zip(cells, q) if is_cell
    )
    return positions, list(dict.fromkeys(cell for cell, is_cell in zip(cells, q) if not is_cell))


def _runs_and_singles(numbers: list) -> tuple:
    """The runs of consecutive numbers, and the numbers in no run."""
    numbers = sorted(set(numbers))
    runs = _partition_while(numbers, lambda a, b: b - a == 1)
    in_runs = {n for run in runs for n in run}
    return runs, [n for n in numbers if n not in in_runs]


# ---------------------------------------------------------------------------
# Particular
# ---------------------------------------------------------------------------


def contract_spreadsheet_columns(cells) -> list:
    """Aggregate adjacent cells in each column into ranges.

    Mirrors ``ContractSpreadsheetColumns[cells]``. Sheets stay apart; labels
    that are not cells (defined names, ranges) come last, once each.

    Examples
    --------
    >>> contract_spreadsheet_columns(["Data!B2", "Data!B3", "Data!B5", "Data!C2"])
    ['Data!B2:B3', 'Data!B5', 'Data!C2']
    """
    by_sheet, others = _positions_by_sheet(cells)
    contracted = []
    for sheet, positions in by_sheet.items():
        for column, rows in _grouped((c, r) for r, c in positions).items():
            runs, singles = _runs_and_singles(rows)
            col = _column_letters(column)
            contracted += [f"{sheet}{col}{run[0]}:{col}{run[-1]}" for run in runs]
            contracted += [f"{sheet}{col}{row}" for row in singles]
    return contracted + others


def contract_spreadsheet_rows(cells) -> list:
    """Aggregate adjacent cells in each row into ranges.

    Mirrors ``ContractSpreadsheetRows[cells]``. Sheets stay apart; labels that
    are not cells (defined names, ranges) come last, once each.

    Examples
    --------
    >>> contract_spreadsheet_rows(["Data!B2", "Data!C2", "Data!E2", "Data!B3"])
    ['Data!B2:C2', 'Data!E2', 'Data!B3']
    """
    by_sheet, others = _positions_by_sheet(cells)
    contracted = []
    for sheet, positions in by_sheet.items():
        for row, columns in _grouped(positions).items():
            runs, singles = _runs_and_singles(columns)
            contracted += [
                f"{sheet}{_column_letters(run[0])}{row}:{_column_letters(run[-1])}{row}" for run in runs
            ]
            contracted += [f"{sheet}{_column_letters(column)}{row}" for column in singles]
    return contracted + others


def _contract_ranges(ranges, d: int) -> list:
    """Join the ranges that are side by side with the same rows (d = 1), or on
    top of each other with the same columns (d = 0)."""
    contracted = []
    by_sheet = _grouped((sheet_prefix(label), _address(label)) for label in ranges)
    for sheet, addresses in by_sheet.items():
        # by number of corners: 2 for a range; the other labels are kept as they are
        corners = (_split(address, ":") for address in addresses)
        for n, items in _grouped((len(c), c) for c in corners).items():
            if n != 2:
                contracted += [sheet + (c[0] if c else "") for c in items]
                continue
            blocks = [(_ind2pos(a), _ind2pos(b)) for a, b in items]
            # by the rows (the columns) of the ranges
            same_span = _grouped(((first[1 - d], last[1 - d]), (first, last)) for first, last in blocks)
            for same in same_span.values():
                same = sorted(same, key=lambda block: (block[1], block))
                runs = _partition_while(same, lambda b1, b2: b2[0][d] - b1[1][d] == 1)
                in_runs = {block for run in runs for block in run}
                contracted += [f"{sheet}{_cell(run[0][0])}:{_cell(run[-1][1])}" for run in runs]
                contracted += [
                    f"{sheet}{_cell(first)}:{_cell(last)}" for first, last in sorted(set(same) - in_runs)
                ]
    return contracted


def contract_spreadsheet_column_ranges(ranges) -> list:
    """Aggregate ranges with the same rows in adjacent columns.

    Mirrors ``ContractSpreadsheetColumnRanges[ranges]``. Labels that are not
    ranges pass through.

    Examples
    --------
    >>> contract_spreadsheet_column_ranges(["Data!B2:B4", "Data!C2:C4", "Data!F2:F4"])
    ['Data!B2:C4', 'Data!F2:F4']
    """
    return _contract_ranges(ranges, 1)


def contract_spreadsheet_row_ranges(ranges) -> list:
    """Aggregate ranges with the same columns in consecutive rows.

    Mirrors ``ContractSpreadsheetRowRanges[ranges]``. Labels that are not
    ranges pass through.

    Examples
    --------
    >>> contract_spreadsheet_row_ranges(["Data!B2:D2", "Data!B3:D3", "Data!B6:D6"])
    ['Data!B2:D3', 'Data!B6:D6']
    """
    return _contract_ranges(ranges, 0)


# ---------------------------------------------------------------------------
# General
# ---------------------------------------------------------------------------


def spreadsheet_contract(cells) -> list:
    """Contract a list of cells into ranges, aggregating rows, columns and ranges.

    Mirrors ``SpreadsheetContract[cells]``: rows, then columns on the cells
    left single, then the row ranges; and the same starting with columns; the
    shorter result is kept. Labels that are not cells pass through, so
    :func:`spreadsheet_expand` gives the cells back.

    Examples
    --------
    >>> spreadsheet_contract(["Data!B2", "Data!C2", "Data!B3", "Data!C3", "Data!E7", "start"])
    ['Data!B2:C3', 'Data!E7', 'start']
    """
    cells = list(cells)

    def pipeline(first, second, ranges):
        runs = first(cells)
        singles = second([label for label in runs if ":" not in label])
        return ranges([label for label in runs if ":" in label] + singles)

    by_rows = pipeline(
        contract_spreadsheet_rows, contract_spreadsheet_columns, contract_spreadsheet_row_ranges
    )
    by_columns = pipeline(
        contract_spreadsheet_columns, contract_spreadsheet_rows, contract_spreadsheet_column_ranges
    )
    return by_rows if len(by_rows) <= len(by_columns) else by_columns
