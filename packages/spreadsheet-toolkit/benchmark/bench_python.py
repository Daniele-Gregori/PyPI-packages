"""Benchmark the Python functions on the example workbooks.

Run from anywhere:

    python benchmark/bench_python.py

Methodology: each case runs once as a warm-up (which also fills the import
cache, matching the Wolfram ``ImportOnce``), then repeatedly for ~5 seconds;
the mean and minimum wall-clock times of one call are reported. Fast calls
are timed in batches.
"""

import json
import platform
import sys
import time
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

import spreadsheet_toolkit as st  # noqa: E402

DATA = PACKAGE_ROOT / "tests" / "data"

# (workbook, cell, options): the same cases as in bench_wolfram.wl
TRACES = [
    ("example_01.xlsx", "D1", {}),
    ("example_01.xlsx", "E1", {}),
    ("example_02.xlsx", "C5", {}),
    ("example_02.xlsx", "D1", {}),
    ("example_03.xlsx", "B18", {}),
    ("example_03.xlsx", "F9", {}),
    ("example_04.xlsx", "Summary!B3", {}),
    ("example_05.xlsx", "Orders!D2", {}),
    ("example_05.xlsx", "Dashboard!B3", {}),
    ("example_07.xlsx", "Budget!B4", {}),
    ("example_08.xlsx", "Catalog!I2", {}),
    ("example_11.xlsx", "input Leasing!B13", {}),
    ("example_11.xlsx", "6 - Ratios!C73", {"trace_duplicates": False}),
    ("example_11.xlsx", "6 - Ratios!B83", {"trace_duplicates": False}),
    ("example_12.xlsx", "Circ!B2", {}),
    ("example_13.xlsx", "Riepilogo!B6", {}),
]

FORMULA = (
    "+((SUM('Monthly Revenue (1st year, €)'!F$43:F$46))*36%)"
    "+SUM('Monthly Revenue (1st year, €)'!F$48:F$55)*38%"
)


def final_cells(trace):
    """The cells with a numeric value of a symbolic trace, once each."""
    cells, stack = {}, [trace.expr, *trace.condition.values()]
    while stack:
        e = stack.pop()
        if isinstance(e, list):
            if len(e) == 2 and isinstance(e[1], float):
                cells[e[0]] = None
            stack.extend(e)
    return list(cells)


def timing(function, seconds=5.0):
    """Mean and minimum time of one call, in milliseconds."""
    function()  # warm-up
    t0 = time.perf_counter()
    function()
    once = time.perf_counter() - t0
    batch = max(1, int(0.02 / once)) if once < 0.02 else 1
    samples, deadline = [], time.perf_counter() + seconds
    while len(samples) < 200 and (time.perf_counter() < deadline or len(samples) < 5):
        t0 = time.perf_counter()
        for _ in range(batch):
            function()
        samples.append((time.perf_counter() - t0) / batch)
    return {"mean_ms": round(1000 * sum(samples) / len(samples), 5), "min_ms": round(1000 * min(samples), 5)}


def main() -> None:
    results = []
    for name, cell, options in TRACES:
        path = str(DATA / name)
        results.append({"case": f"trace {name} {cell}", **timing(lambda: st.spreadsheet_trace(path, cell, **options))})

    file11 = str(DATA / "example_11.xlsx")
    cells = final_cells(st.spreadsheet_trace(file11, "6 - Ratios!C73", trace_duplicates=False))
    ranges = st.spreadsheet_contract(cells)
    others = {
        f"contract {len(cells)} cells": lambda: st.spreadsheet_contract(cells),
        f"expand {len(ranges)} ranges": lambda: [st.spreadsheet_expand(r) for r in ranges],
        "parse formula": lambda: st.spreadsheet_parse(FORMULA),
        "convert cell": lambda: st.spreadsheet_convert("AF73"),
        "convert position": lambda: st.spreadsheet_convert((73, 32)),
        "import example_11.xlsx (cached)": lambda: st.spreadsheet_import(file11),
    }
    for case, function in others.items():
        results.append({"case": case, **timing(function, 2.0)})

    print(json.dumps({
        "python": platform.python_version(),
        "machine": platform.machine(),
        "spreadsheet_toolkit": st.__version__,
        "results": results,
    }, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
