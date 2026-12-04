# Benchmark: Python `leaf_complexity` vs Wolfram Language `LeafComplexity`

The Python `leaf_complexity` is a faithful port of the Wolfram Language resource function [LeafComplexity](https://resources.wolframcloud.com/FunctionRepository/resources/LeafComplexity) 1.1.0. Both produce identical values on the whole test corpus. See `tests/test_leaf_complexity.py`, which transcribes the examples of the original definition notebook and adds variants computed with the original definitions (`Heads -> False`, wrapping, the options `"DecomposedHeads"` and `"SymbolWeights"`). This benchmark compares the wall-clock speed of the two on the same machine, over identical expression trees. In every case below the two returned the same value; the only difference is in the last digits of the floating-point sum of the `-scaled` case.

## Results

| Case | Expression | WL (ms) | Python (ms) | WL speed-up |
|---|---|---:|---:|---:|
| small | `(x + 2)/(y - 2)` | 0.0274 | 0.0414 | 1.5× |
| medium | `(2 x^(1/3) + I)/(x - 2 - 3 I) - 5/x^2` | 0.0671 | 0.127 | 1.9× |
| poly-2var-15 | `Expand[(x + y + 1)^15]` (136 terms) | 2.14 | 3.06 | 1.4× |
| poly-3var-12 | `Expand[(x + y + z + 1)^12]` (455 terms) | 8.71 | 15.1 | 1.7× |
| nested-table | `Table[{i, j, i/j}, {i, 20}, {j, 20}]` | 5.10 | 5.29 | 1.0× |
| poly-2var-15-scaled | poly-2var-15 with `f = Log[1. + Abs[#]]&` | 3.72 | 8.69 | 2.3× |
| poly-2var-15-proper | poly-2var-15 with `Heads -> False` | 1.54 | 2.92 | 1.9× |
| poly-2var-15-weights | poly-2var-15 with `"SymbolWeights" -> {x -> 2, y -> 3, _Symbol -> 1}` | 2.59 | 3.41 | 1.3× |
| nested-table-undecomposed | nested-table with `"DecomposedHeads" -> None` | 3.41 | 4.45 | 1.3× |

**The Wolfram kernel is about 1–2.3× faster (geometric mean ≈ 1.6×).** This is the same pattern as the `farey` package and the opposite of `spreadsheet-toolkit`. The work here is a pure recursive tree scan with exact arithmetic. There is no parsing hot path for Python's compiled regex engine to exploit, so the constant factors of the compiled Wolfram evaluator win.

The gap is narrower than with the previous versions (≈ 2.5× for LeafComplexity 1.0.0 against leaf-complexity 0.7.0), for two reasons:

- **LeafComplexity 1.1.0 is 1.2–1.4× slower than 1.0.0** on the original cases, timed again on the same machine (e.g. poly-3var-12: 6.29 ms with 1.0.0, 8.71 ms with 1.1.0). Nearly all of it comes from the default-weights test `If[symrls === defsymrls, …]`, which the new `lc[e_Symbol]` runs at every symbol leaf, heads included. In a scratch copy of the 1.1.0 kernel with only that rule restored to its 1.0.0 form, poly-3var-12 takes 6.64 ms instead of 9.04 ms, and poly-2var-15 1.44 ms instead of 1.82 ms. That is about 1 µs for each of the 2402 symbol leaves of poly-3var-12 (out of 3712 leaves).
- **leaf-complexity 0.8.0 is 1.1–1.3× faster than 0.7.0** on the large cases (e.g. poly-3var-12: 18.0 ms with 0.7.0, 15.1 ms with 0.8.0). The recursive scan is now built once per call, whereas 0.7.0 created two closures at every node. Numbers are also dispatched before the probe for Gaussian literals. The fast path for the default weights is resolved once per call, outside the recursion.

## Why the difference

The port keeps the recursion (and the head-first `Scan` order) identical, so the remaining gap is all constant factors:

- **Node dispatch.** The WL implementation dispatches each node through compiled pattern matching on the atomic types (`_Integer | _Real`, `_Symbol`, `_Complex`, `_Rational`, `_Association`). The Python port walks an `isinstance` chain per node and pays a Python-level closure call for every accumulation step.
- **SymPy trees carry extra structural work.** SymPy has no `Complex` or `Power[E, z]` atoms, so the port must probe every `Add`/`Mul` for Gaussian numeric literals (`_gaussian_parts`) to reproduce the WL tree. That is pure overhead on expressions with none, such as the expanded polynomials.
- **Accumulator arithmetic.** `AddTo[s, Abs@e]` on machine or big integers is a single kernel operation; the Python side allocates a SymPy `Integer` result per leaf when the leaves are SymPy numbers.

The gap is smallest on the nested table, where the decomposition of SymPy `Rational`s is comparatively cheap. It is largest with a custom `f`, where WL applies a compiled `Function` while Python crosses the interpreter boundary at each leaf.

## Methodology

- Same machine, single-threaded; expressions are built once outside the timed region, and one warm-up call precedes timing.
- Wolfram: trimmed-mean wall-clock time from `RepeatedTiming[..., 2]` per case.
- Python: mean wall-clock time over up to 1000 repetitions within ~2 s per case (`time.perf_counter`).
- Each side was run twice; the table gives the mean of the two runs. They differed by at most 13% (17% for the 0.04 ms Python `small` case).

## Environment

- Intel Core i9-9980HK @ 2.40 GHz (x86_64), macOS
- Wolfram Language 14.3, `LeafComplexity` 1.1.0 (loaded from `wolfram/1.1.0/Kernel/LeafComplexity-1-1-0-kernel.wl`)
- Python 3.14.2, leaf-complexity 0.8.0, SymPy 1.14.0

## Reproducing

From the package root (`packages/leaf-complexity`):

```bash
python benchmark/bench_python.py
wolframscript -file benchmark/bench_wolfram.wl
```

Both scripts print their results as JSON, including interpreter/kernel versions.
