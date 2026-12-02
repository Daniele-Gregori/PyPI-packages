# spreadsheet-toolkit

[![Tests](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/spreadsheet-toolkit.yml/badge.svg)](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/spreadsheet-toolkit.yml)
[![PyPI version](https://badge.fury.io/py/spreadsheet-toolkit.svg)](https://badge.fury.io/py/spreadsheet-toolkit)
[![Python](https://img.shields.io/pypi/pyversions/spreadsheet-toolkit.svg)](https://pypi.org/project/spreadsheet-toolkit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Tools and utilities for spreadsheet analysis: formula **dependency tracing** and parsing, contraction of cells into ranges, workbook import, and cell reference conversion.

## Installation

```bash
pip install spreadsheet-toolkit
```

### Dependencies

- [**openpyxl**](https://openpyxl.readthedocs.io/) (>=3.1.0) — for reading `.xlsx` files

## Usage

### `spreadsheet_trace`

Trace all the formula dependencies of a spreadsheet cell, recursively, down to the elementary value cells. The output closely mirrors the Wolfram Language [`Trace`](https://reference.wolfram.com/language/ref/Trace.html): each traced cell produces `[cell, formula, subtraces...]` and each leaf cell produces `[cell, value]`.

```python
from spreadsheet_toolkit import spreadsheet_trace

spreadsheet_trace("book.xlsx", "D1")
# ['D1', 'C1*2', ['C1', 'A1+B1', ['A1', 10.0], ['B1', 20.0]]]
```

Cell ranges are expanded, and absolute references (`$B$10`) are followed like plain ones:

```python
spreadsheet_trace("sales.xlsx", "F2")
# ['F2', 'E2*$B$10', ['E2', 'C2*D2', ['C2', 25.5], ['D2', 100.0]], ['B10', 0.22]]
```

In a workbook with several sheets every cell is written with its sheet. Cross-sheet references, whole-column ranges (expanded across all rows of the sheet), 3D references and defined names are followed:

```python
spreadsheet_trace("report.xlsx", "Summary!B3")
# ['Summary!B3', 'Input!B14', ['Input!B14', 'SUM(B2:B13)', ['Input!B2', 12000.0], ...]]

spreadsheet_trace("plan.xlsx", "input Leasing!B13")
# ["'input Leasing'!B13", '+B12*Rate1',
#  ["'input Leasing'!B12", 'end-start+1', ['end', 5.0], ['start', 1.0]], ['Rate1', 0.045]]
```

A reference to a sheet or to a name that does not exist is kept as `[cell, Missing(reason)]`.

The options are keyword arguments:

| Option | Default | |
|---|---|---|
| `trace_duplicates` | `True` | keep duplicate dependency branches; `False` traces each cell of a formula only once |
| `explicit_sheets` | `"auto"` | write every cell with its sheet; by default, when the workbook has several sheets |
| `max_steps` | `inf` | trace at most this number of cells; the value of the others is `ABORTED` |
| `symbolic_subtraces` | `"auto"` | write repeated sub-traces as symbols; by default, when the trace has more than 1000 steps |

With symbolic sub-traces, each sub-trace that occurs more than once becomes a symbol `s[k]`, defined in the condition of a `ConditionalExpression`. This keeps very large traces compact; a circular reference is always a symbol:

```python
trace = spreadsheet_trace("names.xlsx", "Riepilogo!B7", symbolic_subtraces=True)
trace.expr
# ["'Riepilogo'!B7", "'Gen 2025'!Totale+'Gen 2025'!B5", s[1], s[1]]
trace.condition
# {s[1]: ["'Gen 2025'!Totale", 'SUM(Vendite)', ["'Gen 2025'!B2", 100.0], ...]}

spreadsheet_trace("circular.xlsx", "Circ!B2")
# ConditionalExpression(expr=s[1], condition={s[1]: ['Circ!B2', '+C2+1', ['Circ!C2', '+B2*0.5', s[1]]]})
```

Instead of a file, the `(sheets, data, formulas, names)` given by `spreadsheet_import` can be passed directly.

### `spreadsheet_parse`

Find all the cells involved in a formula, in order, with ranges expanded:

```python
from spreadsheet_toolkit import spreadsheet_parse

spreadsheet_parse("SUM(B2:C3)+Input!$B$2")
# ['B2', 'C2', 'B3', 'C3', 'Input!B2']

spreadsheet_parse('IF(A1>0,"B2",C3)')
# ['A1', 'C3']
```

### `spreadsheet_contract` and `spreadsheet_expand`

Contract a list of cells into ranges, aggregating rows, columns and ranges, and expand a range back into its cells. Labels that are not cells, such as defined names, pass through:

```python
from spreadsheet_toolkit import spreadsheet_contract, spreadsheet_expand

spreadsheet_contract(["Data!B2", "Data!C2", "Data!B3", "Data!C3", "Data!E7", "start"])
# ['Data!B2:C3', 'Data!E7', 'start']

spreadsheet_expand("Data!B2:C3")
# ['Data!B2', 'Data!C2', 'Data!B3', 'Data!C3']
```

The single steps are available as `contract_spreadsheet_rows`, `contract_spreadsheet_columns`, `contract_spreadsheet_row_ranges` and `contract_spreadsheet_column_ranges`:

```python
from spreadsheet_toolkit import contract_spreadsheet_rows

contract_spreadsheet_rows(["Data!B2", "Data!C2", "Data!E2", "Data!B3"])
# ['Data!B2:C2', 'Data!E2', 'Data!B3']
```

### `spreadsheet_import`

Import the sheet names, cell values, formulas and defined names of a workbook, in one call. Repeated imports of the same (unmodified) file return a cached result.

```python
from spreadsheet_toolkit import spreadsheet_import

sheets, data, formulas, names = spreadsheet_import("book.xlsx")

sheets
# ['Data', 'Summary']

data[0]       # 2D list of cell values of the first sheet ("" for empty cells)
# [[10.0, 20.0, 30.0], ['hello', 'world', '']]

formulas[0]   # same shape: formula strings without "=", "" for non-formula cells
# [['', '', 'A1+B1'], ['', '', '']]

names         # (name, scope, reference), with scope "" for a workbook name
# [('Rate1', '', 'Data!$B$1'), ('Total', 'Summary', 'Summary!$B$5')]
```

Each part is also given by `import_spreadsheet_sheets`, `import_spreadsheet_data`, `import_spreadsheet_formulas` and `import_spreadsheet_defined_names`.

### `spreadsheet_convert`

Convert a cell into a `(row, column)` grid position, or a grid position into a cell; a column number gives its letters. Absolute references (`$B$10`) are accepted.

```python
from spreadsheet_toolkit import spreadsheet_convert

spreadsheet_convert("J2")
# (2, 10)

spreadsheet_convert((2, 10))
# 'J2'

spreadsheet_convert(28)
# 'AB'
```

The two directions are `spreadsheet_index_to_position` and `position_to_spreadsheet_index`.

The function names of the earlier versions also remain available; see the [changelog](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/spreadsheet-toolkit/CHANGELOG.md).

## Performance

The Python functions give the same results as the Wolfram Language originals, and `spreadsheet_trace` produces identical traces while running roughly 6–20× faster; see the [benchmark](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/spreadsheet-toolkit/benchmark/BENCHMARK.md).

## See also

This Python package is a translation of the following **Wolfram Language** functions:

- [**SpreadsheetTrace**](https://resources.wolframcloud.com/FunctionRepository/resources/SpreadsheetTrace) (resource function by Daniele Gregori), version 2.0.0
- the `SpreadsheetToolkit` paclet by Daniele Gregori

## License

MIT
