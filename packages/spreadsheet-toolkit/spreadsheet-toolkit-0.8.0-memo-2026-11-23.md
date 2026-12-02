# spreadsheet-toolkit 0.8.0: port memo

23 November 2026

## Summary

Version 0.8.0 of the Python package `spreadsheet-toolkit` is written, tested and staged for release in `releases/0.8.0/spreadsheet-toolkit/`. It ports every public function of the Wolfram Language paclet `SpreadsheetToolkit` (`wolfram/SpreadsheetToolkit.wl`), with `SpreadsheetTrace` as in `SpreadsheetTrace-1-2-0-definition.nb`, that is version 2.0.0 of the resource function.

- **Same results as the WL code.** The parser gives the same references on all 11,851 formulas of the 13 example workbooks, and 9,917 traces are identical to those of the paclet. The few deliberate differences are listed in section 5.
- **Tests.** 343 tests pass in about 2 seconds. They are generated from the six `.wlt` suites in `wolfram/Tests/`.
- **Speed.** Traces run 6 to 20 times faster than in WL (geometric mean about 12), contraction 36 times.
- **Two defects found in the WL code**, reported here and not touched: `SpreadsheetTrace` stops at `$RecursionLimit` on long dependency chains, and lower-case ranges are read as the wrong columns (section 4).
- **Left to do:** review the choices of section 6, commit, and upload to PyPI.

Section 1 explains how the Python trace works without recursion. Sections 2 to 9 record what was done, with all the numbers.

---

## 1. How the Python trace works without recursion

### 1.1 Where the recursion is in the WL code

In the paclet the core function calls itself once for each reference of a formula:

```wl
iSpreadsheetTrace[cell_String, psi_Integer] :=
  Block[{form, parse, si, key, lbl, k},
    ...
    (* a cell with dependencies, met for the first time *)
    k = Length[traced] + 1;
    traced[key] = k; refs[k] = 1;
    labels[k] = qualifiedLabel[cell, si];
    active[k] = True;
    nodes[k] = Prepend[iSpreadsheetTrace[#, si] & /@ parse, form];   (* the recursion *)
    KeyDropFrom[active, k];
    ref[k, lbl]]
```

To finish cell `k` the kernel must first finish every cell in `parse`. While it traces one of them, it has to remember where it was in `k`: which references are done, their outputs, and the values of `k`, `lbl` and `si`. It remembers this on its evaluation stack, as one unfinished call of `iSpreadsheetTrace` inside another, as many as the cells in the chain of dependencies.

`$RecursionLimit` bounds the depth of that stack, at 1024 levels by default. Each cell of the chain uses several levels (`Block`, `Which`, `If`, `Set`, `Prepend`, `Map`, the function). I measured about 5 to 7 levels per cell: a chain of 447 cells fails with a limit of 2000 and works with 3000.

The point that makes a non-recursive version possible: the recursion is not needed to compute the result. It is only the place where the unfinished cells are remembered.

### 1.2 The same memory, kept in a list

The Python code keeps that memory itself, in an ordinary list called `stack`. Each element is an **open cell**: a cell with dependencies whose references are not all traced yet. An open cell holds five things, the same that the unfinished WL call holds:

| Field | Meaning | In the WL call |
|---|---|---|
| `k` | number of the cell | `k` |
| `label` | the cell as written where it was reached | `lbl` |
| `si` | sheet of the cell's formula | `si` |
| `parse` | the references not yet traced | the part of `parse` that `Map` has not reached |
| `node` | `[form, outputs so far...]` | the list that `Map` is building, with `form` in front |

The WL function is split in two:

- `_trace_cell(cell, psi)` is `iSpreadsheetTrace` up to the recursive call, with the same checks in the same order: unknown sheet, cell traced before, value read before, `cellPipeline`. For a cell without new dependencies it returns the output, as in WL: `[label, value]`, `ref[k, label]` or `[label, Missing(...)]`. For a new cell with dependencies it does the same bookkeeping as WL (`traced`, `refs`, `labels`, `active`) and then, instead of calling itself, returns the open cell.
- `trace(cell, psi)` is the loop that replaces the recursion (the comments are added here):

```python
out = self._trace_cell(cell, psi)
if not isinstance(out, _Open):
    return out                      # the starting cell has no dependencies
stack = [out]
while True:
    top = stack[-1]                 # the cell being traced now
    for child in top.parse:         # its references not yet traced
        out = self._trace_cell(child, top.si)
        if isinstance(out, _Open):  # a new cell with dependencies:
            stack.append(out)       #   it is traced first (the "recursive call")
            break
        top.node.append(out)        # otherwise its output is ready
    else:                           # no references left: the cell is complete
        self.nodes[top.k] = top.node
        del self.active[top.k]
        self.done.append(top.k)
        stack.pop()                 # back to the cell that referred to it (the "return")
        out = _Ref(top.k, top.label)
        if not stack:
            return out              # it was the starting cell
        stack[-1].node.append(out)
```

Two Python details make this short:

- `top.parse` is an iterator: it remembers its position. When the loop comes back to a cell, the `for` continues from the first reference not yet traced.
- In `for ... else`, the `else` branch runs when the `for` ends without `break`, that is when no reference is left.

So adding an open cell to the list is the recursive call, and removing it is the return. The list lives in ordinary memory, so its length is limited only by the memory of the computer.

### 1.3 A small example

In example 1, `E1 = D1+A1`, `D1 = C1*2`, `C1 = A1+B1`, and `A1`, `B1` are the values 10 and 20. The trace of `E1` goes as follows (taken from an instrumented run of the loop):

| Step | What happens | Stack after |
|---|---|---|
| start | `E1` is a new cell with dependencies: open cell 1, node `['D1+A1']` | `E1` |
| 1 | reference `D1` of `E1`: new open cell 2, node `['C1*2']` | `E1, D1` |
| 2 | reference `C1` of `D1`: new open cell 3, node `['A1+B1']` | `E1, D1, C1` |
| 3 | reference `A1` of `C1`: a value, output `['A1', 10.0]` | `E1, D1, C1` |
| 4 | reference `B1` of `C1`: a value, output `['B1', 20.0]` | `E1, D1, C1` |
| 5 | `C1` has no references left: `nodes[3]` is stored, `ref[3, 'C1']` goes to the node of `D1` | `E1, D1` |
| 6 | `D1` has no references left: `nodes[2]` is stored, `ref[2, 'D1']` goes to the node of `E1` | `E1` |
| 7 | reference `A1` of `E1`: a value read before, output `['A1', 10.0]` | `E1` |
| 8 | `E1` has no references left: `nodes[1]` is stored; the stack is empty, the result is `ref[1, 'E1']` | (empty) |

The stack never holds more than 3 cells: the length of the chain `E1 → D1 → C1`. In WL, at steps 2 to 4, the kernel holds the same three calls of `iSpreadsheetTrace` in progress.

### 1.4 Why the results are the same

The cells are visited in the same order as in WL: depth first, the references of a formula from left to right. So everything that depends on the order is the same: the numbers `k`, the counts in `refs`, the marks in `cyclic` for circular references, and the count of steps for `MaxSteps`. This is checked, not only argued: the 9,917 traces of section 3 are identical.

### 1.5 Trace building and sizing, also without recursion

`buildTrace` and `traceSize` are recursive in WL too:

```wl
expand[ref[k_, lbl_]] := If[KeyExistsQ[sym, k], sym[k], Join[{lbl}, expandKids[k]]];
expand[x_] := x;
expandKids[k_] := expandKids[k] = expand /@ nodes[k];
```

`expandKids` remembers its values, so each cell is expanded once, but the first expansion of a cell still goes down its whole chain.

The Python code avoids this with the list `done`, filled by the loop above: the numbers of the cells in the order in which they were completed. In that order **every cell comes after the cells it refers to**. A reference of a cell `k` can only be one of three kinds:

1. a new cell, traced while `k` was open: it was completed before `k`;
2. a cell traced earlier and already completed: it is before `k` in `done`;
3. a cell still open, so that `k` is inside its own trace: a circular reference. Such a cell is marked in `cyclic`, it is always written as a symbol, and it is never expanded in place.

So one pass over `done` is enough, each cell using only values computed before:

```python
def expand(x):
    if isinstance(x, _Ref):
        return sym[x.k] if x.k in sym else [x.label] + kids[x.k]
    return x

kids = {}
for k in self.done:
    kids[k] = [expand(x) for x in self.nodes[k]]
tree = expand(root)
```

`expand` does not call itself: it reads `kids` of a cell completed earlier. In the example, `done = [3, 2, 1]`:

- `kids[3] = ['A1+B1', ['A1', 10.0], ['B1', 20.0]]`
- `kids[2] = ['C1*2', ['C1'] + kids[3]]`
- `kids[1] = ['D1+A1', ['D1'] + kids[2], ['A1', 10.0]]`
- the trace is `['E1'] + kids[1]`, that is `['E1', 'D1+A1', ['D1', 'C1*2', ['C1', 'A1+B1', ['A1', 10.0], ['B1', 20.0]]], ['A1', 10.0]]`.

`trace_size` works the same way: one pass over `done`, the size of a cell being 1 plus the sizes of its references, infinite for a circular one.

### 1.6 Why I did not simply raise Python's limit

Python has a recursion limit of its own: 1000 nested calls by default. A recursive Python version, with one call per cell, would have traced the chains of example 11 but not a chain of more than about 1000 cells, such as a monthly model over many years. The limit can be raised, but far enough it can crash the interpreter instead of giving an error, depending on the Python version and on the operating system. Without recursion there is nothing to tune.

The chains in example 11, measured as the largest number of open cells during the trace:

| Starting cell | Longest chain | Cells with dependencies traced |
|---|---:|---:|
| `'6 - Ratios'!C73` | 13 | 1,057 |
| `'6 - Ratios'!B83` | 30 | 8,145 |
| `'3 - Income Statement'!AA20` | 447 | 6,305 |
| `'6 - Ratios'!AF73` | 532 | 7,344 |
| `'3 - Income Statement'!AF20` | 537 | 7,385 |
| `'4 - Balance Sheet'!AF30` | 545 | 7,420 |

`B83` has a short chain although it covers all 30 years: it reaches the years in order, `C73`, then `D73`, and so on, and each year finds the previous one already traced. A cell of a late year traced directly has to go down through all the years in one chain.

The test `test_chain_longer_than_the_recursion_limit` traces a chain of 5,000 cells.

### 1.7 What this means for the WL function

The WL function fails on the long chains of the table (section 4.1). There are two ways to fix it:

- **Raise the limit locally**, with `Block[{$RecursionLimit = Infinity}, ...]` around the call of `iSpreadsheetTrace` and of `buildTrace` in the main function. This is the smaller change. What I tested: with `$RecursionLimit = 10^6` set globally, the traces of the 190 sampled cells of example 11 equal the Python ones; with values from 3,000 to 10^5 in a `Block` around the whole call, `AA20` gives a `ConditionalExpression`, with 3,032 definitions as in Python. I did not test the `Block` placed inside the main function, nor the value `Infinity`. The documentation warns that with a very deep stack the kernel itself can crash on some systems.
- **The same explicit stack**, with a `While` loop and a list of open cells. This removes the limit altogether, at the price of more code. I have not written it in WL; I can, if you want to compare the two.

---

## 2. What 0.8.0 contains

### 2.1 Functions

All 16 public functions of the paclet, with the same names in snake case:

| Paclet section | Wolfram Language | Python | Module |
|---|---|---|---|
| Import | `SpreadsheetImport` | `spreadsheet_import` | `importing.py` |
| | `ImportSpreadsheetSheets` | `import_spreadsheet_sheets` | |
| | `ImportSpreadsheetData` | `import_spreadsheet_data` | |
| | `ImportSpreadsheetFormulas` | `import_spreadsheet_formulas` | |
| | `ImportSpreadsheetDefinedNames` | `import_spreadsheet_defined_names` | |
| Conversion | `SpreadsheetConvert` | `spreadsheet_convert` | `conversion.py` |
| | `SpreadsheetIndexToPosition` | `spreadsheet_index_to_position` | |
| | `PositionToSpreadsheetIndex` | `position_to_spreadsheet_index` | |
| Tracing | `SpreadsheetTrace` | `spreadsheet_trace` | `trace.py` |
| Parsing | `SpreadsheetParse` | `spreadsheet_parse` | `parsing.py` |
| Contraction | `SpreadsheetContract` | `spreadsheet_contract` | `contraction.py` |
| | `ContractSpreadsheetRows` | `contract_spreadsheet_rows` | |
| | `ContractSpreadsheetColumns` | `contract_spreadsheet_columns` | |
| | `ContractSpreadsheetRowRanges` | `contract_spreadsheet_row_ranges` | |
| | `ContractSpreadsheetColumnRanges` | `contract_spreadsheet_column_ranges` | |
| Expansion | `SpreadsheetExpand` | `spreadsheet_expand` | `expansion.py` |

The names of the earlier versions still work, from `core.py`: `import_all`, `index_to_position`, `position_to_index` (0.7.0) and `import_sheets`, `import_cells`, `import_formulas` (0.1.x).

### 2.2 How the code follows the WL code

- One module for each section of the paclet.
- In `trace.py` each WL definition has a function or method with the same name in snake case, in the same order, with your comments: `sheetName` is `sheet_name`, `cellPipeline` is `cell_pipeline`, `refLabels` is `ref_labels`, and so on.
- The variables that the WL main function sets in its `Block` (`ssSheets`, `ssSheetNames`, `ssData`, `ssFormulas`, `ssRows`, `definedNames`, `traced`, `leaves`, `refs`, `labels`, `nodes`, `active`, `cyclic`, `steps`, `maxsteps`, `tracedup`, `explsheets`) are the attributes of one object, `_Tracer`.
- The string patterns (`colPatt`, `cellPatt`, `wordPatt`, `quotedPatt`, `sheetPatt`) are regular expressions, and the list `refRules` is one regular expression with the rules as alternatives in the same order, since `StringCases` tries the rules in order at each position.
- `PartitionWhile` is replaced by a scan of consecutive items, which gives the same runs for the criteria used in the contraction functions.

### 2.3 Options and outputs of `spreadsheet_trace`

| WL option | Python argument | Default |
|---|---|---|
| `"TraceDuplicates"` | `trace_duplicates` | `True` |
| `MaxSteps` | `max_steps` | `math.inf` (`None` is accepted too) |
| `"SymbolicSubtraces"` | `symbolic_subtraces` | `"auto"`, for `Automatic` |
| `"ExplicitSheets"` | `explicit_sheets` | `"auto"`, for `Automatic` |

| WL output | Python output |
|---|---|
| `{"A1", 10.}` | `['A1', 10.0]` |
| `ConditionalExpression[tree, s[1] == d1 && s[2] == d2]` | `ConditionalExpression(expr=tree, condition={s[1]: d1, s[2]: d2})` |
| `\[FormalS][1]` | `FormalS(1)`, printed `s[1]` |
| `Missing["UnknownSheet"]`, `Missing["UnknownName"]` | `Missing("UnknownSheet")`, `Missing("UnknownName")` |
| `$Aborted` | `ABORTED` |

The first argument is a file, or the list form `(sheets, data, formulas, names)` as given by `spreadsheet_import`; the names can be left out. The names are a list of `(name, scope, reference)`, or a dict shaped as the WL `"NamedRanges"`: `{sheet: {name: ((first row, last row), (first column, last column))}}`.

---

## 3. Verification against the WL code

Every comparison ran the paclet file `wolfram/SpreadsheetToolkit.wl` itself.

### 3.1 Method

To compare large traces between the two languages I wrote the same function twice, once in WL and once in Python. It turns a trace into a text that does not depend on the language: a string with its length in front, a number as the 8 bytes of its machine real, `s[k]` as `Yk`, and so on. The two texts are compared through their SHA-256.

### 3.2 Parser

The paclet's `spreadsheetFormulaParse[formula, sheet]` was called on every formula of the 13 example workbooks, with the `Block` variables set as the main function sets them (sheets, rows, defined names). The Python `formula_parse` gives the same list of references on all **11,851 formulas** (10,642 of them in example 11).

### 3.3 Traces

| Workbooks | Starting cells | Traces |
|---|---:|---:|
| examples 1–10 | all 1,180 formula cells | 8,360 |
| example 11 | 190: every 61st formula cell, and 15 chosen cells, most of them used in the tests | 1,354 |
| examples 12 and 13 | all 29 formula cells | 203 |
| **Total** | **1,399** | **9,917** |

Each cell was traced with these sets of options:

| Set | WL options |
|---|---|
| 1 | the defaults |
| 2 | `"TraceDuplicates" -> False` |
| 3 | `"ExplicitSheets" -> False` |
| 4 | `"SymbolicSubtraces" -> True` |
| 5 | sets 2, 3 and 4 together |
| 6 | `MaxSteps -> 7` |
| 7 | `"ExplicitSheets" -> True` |
| 8 | `"SymbolicSubtraces" -> False`, only where the default trace is symbolic and its plain form has fewer than 20,000 cells (124 traces) |

**All 9,917 traces are identical.** For example 11 the WL side ran with `$RecursionLimit = 10^6`, because of the defect of section 4.1.

### 3.4 Other functions

- **Import.** The sheets, data and formulas given by `spreadsheet_import` equal those of `Import[file, {{"Sheets", "Data", "Formulas"}}]` on all 13 workbooks.
- **Contraction and expansion.** On 250 random lists of cells and 250 random lists of ranges, the five contraction functions and `spreadsheet_expand` give the same lists as the paclet, in the same order.
- **Conversion.** Identical on 300 random positions, in both directions.
- **Parser without workbook.** On 3,000 synthetic formulas built from awkward pieces (letters such as `é`, `ß`, `α`, quotes inside text, function names with dots and digits, 3D references, whole columns), 2,827 are identical. The other 173 all contain a lower-case range: the defect of section 4.2.
- **Spelling of the starting cell.** 63 spellings (quoted or not, with `$`, lower case, unknown sheet, no sheet) with 6 sets of options: 366 of 378 identical. The other 12 are two spellings that are not valid on either side: `!B5` is rejected by both, and `Calc!A0` gives error messages in WL while Python treats row 0 as outside the sheet.

---

## 4. Defects found in the WL code

Both are in the paclet and in the 1-2-0 notebook. I did not change your code.

### 4.1 `$RecursionLimit` on long dependency chains

```wl
SpreadsheetTrace[file11, "3 - Income Statement!AF20"]
(* $RecursionLimit::reclim: Recursion depth of 1024 exceeded.
   TerminatedEvaluation["RecursionLimit"] *)
```

- It fails on `'3 - Income Statement'!AA20`, `'3 - Income Statement'!AF20` and `'6 - Ratios'!AF73`. It works on `'6 - Ratios'!B83`, whose chain is only 30 cells long (section 1.6).
- The threshold is a chain of roughly 150 to 200 cells. This is an estimate from two measurements: the 447-cell chain of `AA20` fails with a limit of 2000 and works with 3000, and `B83` needs about 270.
- With the limit raised the results are right: `AA20` gives a `ConditionalExpression` with 3,032 definitions, the same as Python.
- Possible fixes: section 1.7.

### 4.2 Lower-case ranges are read as other columns

```wl
SpreadsheetParse["sum(b5:c6)"]
(* {"AH5", "AI5", "AH6", "AI6"} *)
```

- The cause is `ssInd2Pos`, which reads upper-case letters only. Its comment says so, and the main function puts the starting cell in upper case for this reason; the references inside a formula are not put in upper case.
- Excel stores references in upper case, so this only affects formulas written by hand or by a script.
- A single lower-case cell keeps its label as written (`"b5"`) in both languages; the difference appears when it is resolved to a position.
- Python reads lower-case letters as Excel does, in every function.

---

## 5. Differences from the WL functions

All deliberate, and listed in the changelog:

| Difference | WL | Python |
|---|---|---|
| Long dependency chains | stops at `$RecursionLimit` | any length |
| Lower-case addresses | read as other columns | read as upper case |
| File formats | any format of `Import`; names from `"NamedRanges"` when there is no `xl/workbook.xml` | `.xlsx` and `.xlsm` only (openpyxl); a file without `xl/workbook.xml` gives `{}` as names |
| Arguments that are not valid | the function stays unevaluated | an exception (`TypeError`, `ValueError`, `FileNotFoundError`) |
| Row 0, as in `Calc!A0` | error messages | outside the sheet: `['Calc!A0', '']` |

---

## 6. Choices to confirm

These are my decisions; each is easy to change.

1. **`Automatic` is `"auto"`.** The alternative is `None`, which I avoided because `symbolic_subtraces=None` reads as "no".
2. **`ConditionalExpression` is a named tuple** `(expr, condition)`, and the condition is a dict from each symbol to its sub-trace, in order of first appearance. So `ce.expr` is `ce[[1]]`, and `ce.condition` plays the role of `ce[[2]]`.
3. **Imported values now equal those of the WL `Import`.** These three change what 0.7.0 returned:
   - numbers are floats, so the README shows `['A1', 10.0]` where it showed `['A1', 10]`;
   - a formula cell without a stored value is `0.0`, where it was `""`. This concerns files written by scripts, such as the examples; files saved by Excel always store the values;
   - an empty sheet is `[[]]`, where it was `[[""]]`.
4. **The output of `spreadsheet_trace` changes as in `SpreadsheetTrace` 2.0.0**, so it is not backward compatible: sheets are written on every cell of a workbook with several sheets, traces of more than 1000 steps are symbolic, ranges are expanded in full, and a cell beyond the used range gives `[cell, ""]` instead of `[]`.
5. **Records are tuples**: positions `(row, column)` and names `(name, scope, reference)`, where WL has lists.
6. **Sub-traces of a plain trace are shared.** Equal sub-traces are the same list object, as in WL, where `expandKids` remembers its values. Without this a plain trace with many repeats would not fit in memory.

---

## 7. Tests

The tests are generated from your `.wlt` files, so that no expected value is typed by hand: a WL script turns each `VerificationTest` into a tree, and a Python script writes the test from it. 185 of the 263 tests were converted this way from start to end. For the other 78 I wrote the input by hand and kept the generated expected value where there was one: these are the tests whose input is more than a function call (`With`, `Cases`, `Part`, `Map`, ...) and the Conversion and Import suites.

| File | Tests | From the WL suite | Added |
|---|---:|---:|---|
| `test_tracing.py` | 137 | 124 (`Tracing.wlt`, the tests of the 1-2-0 notebook) | 13: forms of the arguments, a chain of 5,000 cells |
| `test_contraction.py` | 77 | 77 (`Contraction.wlt`) | |
| `test_parsing.py` | 24 | 21 (`Parsing.wlt`) | 3: arguments that are not formulas |
| `test_expansion.py` | 16 | 16 (`Expansion.wlt`) | |
| `test_conversion.py` | 29 | 11 (`Conversion.wlt`) | 13: lower case, what is not an address |
| `test_import.py` | 32 | 14 (`Import.wlt`) | 6: values of the cells, cache, missing file |
| `test_compat.py` | 28 | | the names of versions 0.7.0 and 0.1.x |
| **Total** | **343** | **263** | |

Notes:

- Some WL tests become several Python tests, one for each case (for instance the import test runs on all 13 workbooks), so the columns do not add up row by row.
- The two WL tests on an XLS file run on an XLSX file written with openpyxl, since XLS files are not read.
- The WL test that compares `SpreadsheetImport` with `Import` compares, in Python, the SHA-256 of the imported values with the one computed in WL (section 3.1).
- The old files `test_core.py` and `test_spreadsheet_trace.py` are replaced by these. Examples 11, 12 and 13 are added to `tests/data/`; they are the same files as the cloud objects of the notebook.

---

## 8. Benchmark

The new benchmark is in `benchmark/` (`BENCHMARK.md`, `bench_python.py`, `bench_wolfram.wl`). As you asked, the 0.7.0 benchmark is restored unchanged in `releases/0.7.0/spreadsheet-toolkit/benchmark/`, and the current one is not copied into the 0.8.0 release folder.

Same machine (Intel Core i9-9980HK, macOS), Wolfram Language 14.3.0, Python 3.14.2, openpyxl 3.1.5. Imports are cached on both sides, so the times are those of the functions.

### 8.1 `spreadsheet_trace`

| Workbook | Cell | WL (ms) | Python (ms) | Speed-up |
|---|---|---:|---:|---:|
| example_01 | `D1` | 1.09 | 0.072 | 15× |
| example_01 | `E1` | 1.20 | 0.100 | 12× |
| example_02 | `C5` | 2.44 | 0.220 | 11× |
| example_02 | `D1` | 2.55 | 0.214 | 12× |
| example_03 | `B18` | 3.45 | 0.286 | 12× |
| example_03 | `F9` | 3.81 | 0.270 | 14× |
| example_04 | `Summary!B3` | 2.29 | 0.117 | 20× |
| example_05 | `Orders!D2` | 3.90 | 0.215 | 18× |
| example_05 | `Dashboard!B3` | 20.1 | 1.46 | 14× |
| example_07 | `Budget!B4` | 62.3 | 5.83 | 11× |
| example_08 | `Catalog!I2` | 3.01 | 0.204 | 15× |
| example_11 | `input Leasing!B13` | 2.65 | 0.250 | 11× |
| example_11 | `6 - Ratios!C73`, without duplicates | 296 | 47.2 | 6.3× |
| example_11 | `6 - Ratios!B83`, without duplicates | 1954 | 328 | 6.0× |
| example_12 | `Circ!B2` | 1.02 | 0.074 | 14× |
| example_13 | `Riepilogo!B6` | 3.21 | 0.329 | 9.8× |

The geometric mean is about 12. Against `SpreadsheetTrace` 1.0.0 the gap was 40 to 130 times: version 2.0.0 is itself much faster (`Budget!B4` took 2351 ms and takes 62 ms).

### 8.2 Other functions

| Function | Case | WL (ms) | Python (ms) | Speed-up |
|---|---|---:|---:|---:|
| `spreadsheet_contract` | the 323 input cells of the `C73` trace, into 42 ranges | 111 | 3.05 | 36× |
| `spreadsheet_expand` | those 42 ranges | 2.54 | 0.210 | 12× |
| `spreadsheet_parse` | a formula with two ranges on a quoted sheet | 0.291 | 0.045 | 6.5× |
| `spreadsheet_convert` | `"AF73"` | 0.0082 | 0.0009 | 9× |
| `spreadsheet_convert` | `(73, 32)` | 0.0081 | 0.0010 | 8× |
| `spreadsheet_import` | example 11, already imported | 0.649 | 0.0048 | 135× |

### 8.3 Where the difference comes from

Measured, not guessed:

- **Fixed cost of a call.** A one-cell trace takes 773 µs in WL and 53 µs in Python. About 580 µs of the WL time are the two lookups of the cached import (the workbook and its defined names): from the imported lists the same trace takes 191 µs.
- **Setting up the workbook.** On example 11 (25 sheets, 16 names) a one-cell trace from the imported lists takes 1572 µs in WL; in Python it takes 183 µs from the file.
- **Parsing.** 78 µs per formula in WL and 16 µs in Python, over the 10,642 formulas of example 11.
- **Tracing.** `B83` traces 8,145 cells with dependencies: about 245 µs each in WL and 35 µs in Python.
- **Contraction.** `PartitionWhile` evaluates its criterion on every prefix of a run; the Python code scans each row or column once.

---

## 9. State of the files, and what is left to do

### 9.1 Files

All changes are inside `packages/spreadsheet-toolkit/`. Nothing is committed and nothing is staged in git.

| Path | State |
|---|---|
| `src/spreadsheet_toolkit/importing.py`, `conversion.py`, `parsing.py`, `contraction.py`, `expansion.py` | new |
| `src/spreadsheet_toolkit/trace.py`, `core.py`, `__init__.py` | rewritten |
| `tests/test_*.py` (7 files), `tests/conftest.py` | new or rewritten; `test_core.py` and `test_spreadsheet_trace.py` deleted |
| `tests/data/example_11.xlsx`, `example_12.xlsx`, `example_13.xlsx` | new |
| `README.md`, `CHANGELOG.md`, `pyproject.toml` | updated to 0.8.0 |
| `benchmark/` | the 0.8.0 benchmark |
| `releases/0.7.0/spreadsheet-toolkit/benchmark/` | the 0.7.0 benchmark, restored |
| `releases/0.8.0/spreadsheet-toolkit/` | the release: sources, tests, `dist/` with the sdist and the wheel |
| `wolfram/` | yours, not touched |

The archives in `releases/0.8.0/spreadsheet-toolkit/dist/` pass `twine check`, and the 343 tests pass against the unpacked wheel.

### 9.2 Left to do

1. Review the choices of section 6.
2. Commit. The folder `wolfram/` is not tracked yet, and `benchmark/bench_wolfram.wl` loads `wolfram/SpreadsheetToolkit.wl`, so the benchmark can be reproduced only once that file is committed. Notebooks (`*.nb`) are ignored by `.gitignore`.
3. Upload to PyPI: `twine upload releases/0.8.0/spreadsheet-toolkit/dist/*`.
4. Decide on the two WL defects of section 4.

### 9.3 Scripts not kept

The scripts that read the notebook, wrote the WL reference results, compared them, generated the tests and ran the random comparisons exist only in the scratch folder of the session, which is not permanent:

`/private/tmp/claude-502/-Users-MacDan-Documents-GitHub-PyPI-packages/68f97c3a-3dd9-4d1e-bf6d-606c4f4c10be/scratchpad`

They would be useful again for the next version of the paclet. Tell me if you want them saved in the repository.

### 9.4 How WL was run

The Wolfram MCP server was not connected at the start of the session, so the first evaluations used `wolframscript`. Once it connected, I used it for the short checks, and kept `wolframscript`, in a kernel of its own, for the long runs, so that they would not occupy the shared kernel. The scratch copy of the paclet loaded in the shared kernel, under the context ``STPort` ``, was removed at the end.
