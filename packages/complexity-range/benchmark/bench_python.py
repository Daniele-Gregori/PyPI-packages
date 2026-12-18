"""
Benchmark complexity-range (Python) on the cases of BENCHMARK.md.

Run from the package root:

    python benchmark/bench_python.py

Each case is called once to warm up, then repeated, with SymPy's cache
cleared before every call, within a budget of seconds per case. Prints
the results as JSON, with the interpreter and library versions.
"""

import json
import math
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import sympy
from sympy.core.cache import clear_cache

from complexity_range import __version__, complexity_range

CBRT = ["minus", "sqrt", "cbrt", "plus", "times", "divide"]

CASES = [
    ("x=1000", lambda: complexity_range(1000)),
    ("x=10000", lambda: complexity_range(10000)),
    ("x=1000, all", lambda: complexity_range(1000, combining_functions="all")),
    ("x=1000, level 2", lambda: complexity_range(1000, nesting_level=2)),
    ("x=900..1000, level 2",
     lambda: complexity_range(900, 1000, nesting_level=2)),
    ("x=1000, level 3", lambda: complexity_range(1000, nesting_level=3)),
    ("x=1000, level 4", lambda: complexity_range(1000, nesting_level=4)),
    ("x=400, level inf",
     lambda: complexity_range(400, nesting_level=math.inf)),
    ("x=100, weight 1, level 2",
     lambda: complexity_range(100, nesting_level=2, symbol_weight=1)),
    ("x=24, leaf sum, level 3",
     lambda: complexity_range(24, nesting_level=3,
                              complexity_function="leaf_sum")),
    ("x=400, cube root, level 3",
     lambda: complexity_range(400, nesting_level=3,
                              combining_functions=CBRT)),
    ("x=200, all, level 2",
     lambda: complexity_range(200, nesting_level=2,
                              combining_functions="all")),
]

BUDGET = 10.0  # seconds of repetitions per case


def bench(func):
    clear_cache()
    func()  # warm-up
    times = []
    start = time.perf_counter()
    while time.perf_counter() - start < BUDGET and len(times) < 10:
        clear_cache()
        t0 = time.perf_counter()
        result = func()
        times.append(time.perf_counter() - t0)
    return min(times), sum(times) / len(times), len(result)


def main():
    results = []
    for name, func in CASES:
        t_min, t_mean, length = bench(func)
        results.append({"case": name, "min_s": round(t_min, 4),
                        "mean_s": round(t_mean, 4), "length": length})
        print(f"{name}: mean {t_mean:.3f} s (min {t_min:.3f} s), "
              f"len={length}", file=sys.stderr, flush=True)
    print(json.dumps({
        "package": f"complexity-range {__version__}",
        "python": platform.python_version(),
        "sympy": sympy.__version__,
        "machine": platform.machine(),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
