# Benchmark: Python `spreadsheet_toolkit` vs Wolfram Language `SpreadsheetToolkit`

The Python functions are ports of the Wolfram Language `SpreadsheetToolkit` paclet, whose `SpreadsheetTrace` is version 2.0.0 of the resource function [SpreadsheetTrace](https://resources.wolframcloud.com/FunctionRepository/resources/SpreadsheetTrace) (`wolfram/SpreadsheetToolkit.wl`). They give the same results: the tests transcribe the six test suites of the paclet, and `spreadsheet_trace` gives identical traces on 9,917 calls over the example workbooks (every formula cell of examples 1–10, 12 and 13 and 190 cells of example 11, with eight sets of options). This benchmark compares their wall-clock speed on the same machine, over the example workbooks in `tests/data`.

## Results

### `spreadsheet_trace`

| Workbook | Cell | Case | WL (ms) | Python (ms) | Speed-up |
|---|---|---|---:|---:|---:|
| example_01 | `D1` | two-level chain | 1.09 | 0.072 | 15× |
| example_01 | `E1` | three-level chain | 1.20 | 0.100 | 12× |
| example_02 | `C5` | deep trace, duplicate branches | 2.44 | 0.220 | 11× |
| example_02 | `D1` | deepest converging trace (5 levels) | 2.55 | 0.214 | 12× |
| example_03 | `B18` | nested `IF` over two range aggregations | 3.45 | 0.286 | 12× |
| example_03 | `F9` | `SUM` over absolute-reference formulas | 3.81 | 0.270 | 14× |
| example_04 | `Summary!B3` | cross-sheet reference + `SUM` range | 2.29 | 0.117 | 20× |
| example_05 | `Orders!D2` | `VLOOKUP` with column range `Products!A:C` | 3.90 | 0.215 | 18× |
| example_05 | `Dashboard!B3` | cross-sheet chain over column ranges | 20.1 | 1.46 | 14× |
| example_07 | `Budget!B4` | repeated column-range expansions, 2,903 steps | 62.3 | 5.83 | 11× |
| example_08 | `Catalog!I2` | `INDEX`/`MATCH` over two cross-sheet column ranges | 3.01 | 0.204 | 15× |
| example_11 | `input Leasing!B13` | defined names, workbook of 25 sheets | 2.65 | 0.250 | 11× |
| example_11 | `6 - Ratios!C73` | cash flow of the first year, 335 shared sub-traces | 296 | 47.2 | 6.3× |
| example_11 | `6 - Ratios!B83` | net present value over 30 years, 3,718 shared sub-traces | 1954 | 328 | 6.0× |
| example_12 | `Circ!B2` | circular reference | 1.02 | 0.074 | 14× |
| example_13 | `Riepilogo!B6` | names of the workbook and of two sheets | 3.21 | 0.329 | 9.8× |

The two traces of example 11 are run without duplicate branches (`"TraceDuplicates" -> False`, `trace_duplicates=False`).

**The Python port is roughly 6–20× faster (geometric mean ≈ 12×).** The gap is largest on small traces, where the fixed cost of a call dominates, and smallest on the long traces, where both spend their time on the cells.

It was 40–130× in version 0.7.0, against `SpreadsheetTrace` 1.0.0: version 2.0.0 is itself much faster (`Budget!B4` took 2351 ms and takes 62 ms).

### Other functions

| Function | Case | WL (ms) | Python (ms) | Speed-up |
|---|---|---:|---:|---:|
| `spreadsheet_contract` | the 323 input cells of the `C73` trace, into 42 ranges | 111 | 3.05 | 36× |
| `spreadsheet_expand` | those 42 ranges | 2.54 | 0.210 | 12× |
| `spreadsheet_parse` | a formula with two ranges on a quoted sheet | 0.291 | 0.045 | 6.5× |
| `spreadsheet_convert` | `"AF73"` | 0.0082 | 0.0009 | 9× |
| `spreadsheet_convert` | `(73, 32)` | 0.0081 | 0.0010 | 8× |
| `spreadsheet_import` | example_11, already imported | 0.649 | 0.0048 | 135× |

## Why the difference

The port keeps the algorithm, so the gap is all constant factors, measured as follows:

- **Fixed cost of a call.** A one-cell trace costs 773 µs in WL and 53 µs in Python. In WL about 580 µs of it are the two lookups of the cached import (`ImportOnce` of the workbook and of its defined names, 200–400 µs each): from the imported lists the same trace takes 191 µs, and 18 µs in Python.
- **Setting up the workbook.** Each trace quotes the sheet names, resolves the defined names and measures the sheets. On example 11 (25 sheets, 16 names) a one-cell trace from the imported lists takes 1572 µs in WL, and 183 µs in Python from the file.
- **Parsing.** Over the 10,642 formulas of example 11, `SpreadsheetParse` takes 78 µs per formula, with `StringCases` on a list of string patterns, and `spreadsheet_parse` 16 µs, with one compiled regular expression.
- **Tracing the cells.** `B83` traces 8,145 cells with dependencies, at about 245 µs each in WL and 35 µs in Python, parsing included: the rest is the evaluator overhead of each definition called per cell and per reference (pattern-matched dispatch, `Block`, `Association` updates), against dictionary lookups.
- **Contraction.** The WL functions find the runs of adjacent cells with the resource function `PartitionWhile`, which evaluates its criterion on every prefix of a run; the port scans each column or row once.

A difference that is not a constant factor: `SpreadsheetTrace` is recursive, and stops at `$RecursionLimit` when a dependency chain is longer than about 150–200 cells. This happens for the last years of example 11 traced directly (`'3 - Income Statement'!AF20` has a chain of 537 cells; `B83` reaches the same cells year by year, with chains of 30). The Python trace is not recursive, and takes 0.28 s on that cell.

## Methodology

- Same machine, single-threaded, warm caches: each case runs once as a warm-up, which also fills the import cache (`ImportOnce` on the Wolfram side, the import cache on the Python side). The timings of `spreadsheet_trace` therefore measure the trace from the file name, without the file import.
- Wolfram: trimmed-mean wall-clock time from `RepeatedTiming[..., 5]` (~5 s of repetitions per case, 2 s for the other functions).
- Python: mean wall-clock time over up to 200 repetitions within ~5 s per case (`time.perf_counter`), fast calls in batches; the means are within 10% of the minima, except for the two long traces of example 11 (within 20%).

## Environment

- Intel Core i9-9980HK @ 2.40 GHz (x86_64), macOS
- Wolfram Language 14.3.0, `SpreadsheetToolkit` paclet 1.0.0 (`SpreadsheetTrace` 2.0.0)
- Python 3.14.2, spreadsheet-toolkit 0.8.0, openpyxl 3.1.5

## Reproducing

From the package root (`packages/spreadsheet-toolkit`):

```bash
python benchmark/bench_python.py
wolframscript -file benchmark/bench_wolfram.wl
```

Both scripts print their results as JSON, including interpreter/kernel versions.
