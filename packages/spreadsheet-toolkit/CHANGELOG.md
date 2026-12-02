# Changelog

## 0.8.0 — 2026-11-23

Update to the current Wolfram Language sources: the `SpreadsheetToolkit` paclet and [SpreadsheetTrace](https://resources.wolframcloud.com/FunctionRepository/resources/SpreadsheetTrace) 2.0.0. Each function follows its Wolfram definition, and the modules follow the sections of the paclet.

### Added

- `spreadsheet_trace`, a port of `SpreadsheetTrace` 2.0.0:
  - options `explicit_sheets`, `max_steps` and `symbolic_subtraces`, with the Wolfram `Automatic` written `"auto"`;
  - each cell is traced once, and sub-traces that occur more than once can be written as symbols `s[k]` defined in a `ConditionalExpression`, which makes very large traces possible; circular references are traced, as symbols;
  - defined names, of the workbook or of a sheet, and 3D references (`Jan:Mar!B2`) are followed;
  - sheet names with any characters (spaces, brackets, quotes, apostrophes) are read;
  - references to a sheet or to a name that does not exist are kept as `[cell, Missing(reason)]`;
  - the list form takes the defined names as a fourth element.
- `spreadsheet_parse` — the cells involved in a formula.
- `spreadsheet_contract`, with its steps `contract_spreadsheet_rows`, `contract_spreadsheet_columns`, `contract_spreadsheet_row_ranges` and `contract_spreadsheet_column_ranges` — contraction of cells into ranges.
- `spreadsheet_expand` — the cells of a range, the inverse of `spreadsheet_contract`.
- `spreadsheet_import`, with `import_spreadsheet_sheets`, `import_spreadsheet_data`, `import_spreadsheet_formulas` and `import_spreadsheet_defined_names` — the import now includes the defined names, each as `(name, scope, reference)`.
- `spreadsheet_convert` — a cell to a grid position, or a grid position to a cell; `position_to_spreadsheet_index(n)` gives the letters of column `n`.
- The output expressions `ConditionalExpression`, `FormalS`, `Missing` and `ABORTED`.
- Tests: the six test suites of the paclet (263 tests, among them the 124 of the `SpreadsheetTrace` 2.0.0 definition notebook), with the example workbooks 11–13.

### Changed

As in `SpreadsheetTrace` 2.0.0, the output of `spreadsheet_trace` is not backward compatible:

- In a workbook with more than one sheet every cell is written with its sheet (`'Input!B2'`); `explicit_sheets=False` writes the cells as in their formulas.
- A trace of more than 1000 steps is a `ConditionalExpression` with symbolic sub-traces; `symbolic_subtraces=False` gives the plain trace.
- Ranges are expanded in full: `SUM(PnL!B3:H3)` gives the cells from `B3` to `H3` (it gave only `B3`), 2D ranges give all their cells, and ranges inside expressions are found.
- A cell beyond the used range gives `[cell, ""]` (it gave `[]`).

The imported values follow the Wolfram `Import` more closely:

- Numbers are floats (integers were `int`).
- A formula cell without a stored value is `0.0` (it was `""`).
- An empty sheet is `[[]]` (it was `[[""]]`).

Python 3.10 or later is required; Python 3.9 is no longer supported.

### Names of the earlier versions

They remain available:

- `import_all(file)` — `spreadsheet_import(file)` without the defined names.
- `index_to_position`, `position_to_index` — `spreadsheet_index_to_position`, `position_to_spreadsheet_index`.
- `import_sheets`, `import_cells`, `import_formulas` (0.1.x), as before.

### Differences from the Wolfram Language functions

- The trace is not recursive, so the dependency chains can be of any length. `SpreadsheetTrace` 2.0.0 stops at `$RecursionLimit` on chains of more than about 150–200 cells (for instance the last years of a 30-year model, traced directly).
- Cell addresses in lower case are read as Excel reads them (`b5` is `B5`). The Wolfram functions read lower-case letters as other columns.
- Only `.xlsx` and `.xlsm` files are imported, so the defined names always come from `xl/workbook.xml`.
- Arguments that are not valid raise an exception, where the Wolfram functions stay unevaluated.

## 0.7.0 — 2026-07-15

Complete rewrite following the Wolfram Language sources (`SpreadsheetToolkit` package and the [SpreadsheetTrace](https://resources.wolframcloud.com/FunctionRepository/resources/SpreadsheetTrace) resource function).

### Added

- `spreadsheet_trace` — recursive formula dependency tracing (cell ranges, sheet-prefixed column ranges, cross-sheet and absolute references, `trace_duplicates` option), a faithful port of the Wolfram `SpreadsheetTrace` 1.0.0 kernel, verified against its full `VerificationTest` suite.
- `import_all` — one-call cached import of `(sheets, data, formulas)`, following the Wolfram `Import` conventions: `""` for empty cells, formula strings without the leading `=`, `""` for non-formula cells in the formulas grid.
- `index_to_position` / `position_to_index` — cell reference conversion, mirroring the Wolfram `IndexToPosition` / `PositionToIndex` (absolute references like `$B$10` supported).

### Backward-compatible helpers

The 0.1.x names remain available, consistent with the new API:

- `spreadsheet_index_to_position` — alias of `index_to_position`
- `position_to_spreadsheet_index` — alias of `position_to_index` (takes a `(row, column)` pair)
- `import_sheets(file)` — the sheet names, equivalent to `import_all(file)[0]`
- `import_cells(file, sheet=None, rows=None, columns=None)` — cell values of one sheet (by name or 1-based index; optional inclusive 1-based ranges), with `""` for empty cells
- `import_formulas(file, sheet=None, rows=None, columns=None)` — likewise for formulas, without the leading `=` and with `""` for non-formula cells

### Changed (vs 0.1.0 behavior)

- Empty cells import as `""` instead of `None`.
- `import_formulas` returns formula strings without the leading `=`, and `""` (not the cell value) for non-formula cells.
- `position_to_spreadsheet_index` takes a single `(row, column)` pair instead of two arguments.
- Absolute references (`$A$1`) are accepted by the index conversion functions instead of raising `ValueError`.

## 0.1.0 — 2026-05-20

Initial release: `import_sheets`, `import_cells`, `import_formulas`, `spreadsheet_index_to_position`, `position_to_spreadsheet_index`.
