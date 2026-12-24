"""
Benchmark random-rational (Python) on the cases of BENCHMARK.md.

Run from the package root:

    python benchmark/bench_python.py

and compare with the Wolfram side:

    wolframscript -file benchmark/bench_wolfram.wl

Each case is a loop of calls, run once to warm up and then repeated
within a budget of seconds; the time is the mean over the loops, in
microseconds per call. Prints the results as JSON, with the interpreter
version.
"""

import json
import platform
import random
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from random_rational import __version__, random_rational

LEAF_SUM = {"complexity_function": "leaf_sum"}
INTEGERS = {"include_integers": True}
SPEED = {"performance_goal": "speed"}

# name, arguments, options, calls per loop
CASES = [
    ("c=100", (100,), {}, 20000),
    ("c=100, leaf sum", (100,), LEAF_SUM, 20000),
    ("c=100, integers", (100,), INTEGERS, 20000),
    ("c=10000", (10000,), {}, 20000),
    ("c=100, x=2", (100, 2), {}, 5000),
    ("c=100, x=10", (100, 10), {}, 5000),
    ("c=100, x=100", (100, 100), {}, 1000),
    ("c=100, x=100, speed", (100, 100), SPEED, 5000),
    ("c=100, x=10, leaf sum", (100, 10), LEAF_SUM, 5000),
    ("c=100, x=10, integers", (100, 10), INTEGERS, 5000),
    ("c=100, x=-5, y=5", (100, (-5, 5)), {}, 5000),
    ("c=10000, x=10000", (10000, 10000), {}, 1000),
    ("c=10000, x=10000, speed", (10000, 10000), SPEED, 5000),
]

BUDGET = 3.0  # seconds of loops per case
MAX_LOOPS = 20


def bench(args, options, calls):
    call = partial(random_rational, *args, **options)
    loop = range(calls)
    random.seed(1)
    for _ in loop:  # warm-up
        call()
    times = []
    start = time.perf_counter()
    while time.perf_counter() - start < BUDGET and len(times) < MAX_LOOPS:
        t0 = time.perf_counter()
        for _ in loop:
            call()
        times.append(time.perf_counter() - t0)
    return min(times) / calls, sum(times) / len(times) / calls, len(times)


def main():
    results = []
    for name, args, options, calls in CASES:
        t_min, t_mean, loops = bench(args, options, calls)
        results.append({"case": name,
                        "mean_us": round(t_mean * 1e6, 2),
                        "min_us": round(t_min * 1e6, 2),
                        "calls": calls, "loops": loops})
        print(f"{name}: mean {t_mean * 1e6:.2f} us "
              f"(min {t_min * 1e6:.2f} us)", file=sys.stderr, flush=True)
    print(json.dumps({
        "package": f"random-rational {__version__}",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
