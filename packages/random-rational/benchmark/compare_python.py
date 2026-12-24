"""
Counts of the results of random_rational, for the comparison of its
frequencies with the Wolfram Language RandomRational.

Run from the package root:

    python benchmark/compare_python.py 200000 counts.json

writes, for each case below, how many times each rational came out in
that many calls. Then

    wolframscript -file benchmark/compare_wolfram.wl counts.json

makes the same calls in Wolfram and compares the two sets of counts.

Each case is the list of arguments in Wolfram (a string) and the same
arguments in Python. The bounds are exact: with a float bound the two
functions differ by design (Python takes its exact binary value).
"""

import json
import math
import platform
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from random_rational import __version__, random_rational

F = Fraction
LEAF_SUM = {"complexity_function": "leaf_sum"}
INTEGERS = {"include_integers": True}
SPEED = {"performance_goal": "speed"}

CASES = [
    ('{30}', (30,), {}),
    ('{100}', (100,), {}),
    ('{97}', (97,), {}),
    ('{30, ComplexityFunction -> "LeafSum"}', (30,), LEAF_SUM),
    ('{30, "IncludeIntegers" -> True}', (30,), INTEGERS),
    ('{2, "IncludeIntegers" -> True}', (2,), INTEGERS),
    ('{40, 2}', (40, 2), {}),
    ('{30, 10}', (30, 10), {}),
    ('{50, 20}', (50, 20), {}),
    ('{30, 10, ComplexityFunction -> "LeafSum"}', (30, 10), LEAF_SUM),
    ('{30, 10, PerformanceGoal -> "Speed"}', (30, 10), SPEED),
    ('{30, 10, "IncludeIntegers" -> True}', (30, 10), INTEGERS),
    ('{30, {-4, 3}}', (30, (-4, 3)), {}),
    ('{30, {-4, 3}, PerformanceGoal -> "Speed"}', (30, (-4, 3)), SPEED),
    ('{30, {-4, 3}, "IncludeIntegers" -> True, '
     'ComplexityFunction -> "LeafSum"}',
     (30, (-4, 3)), {**INTEGERS, **LEAF_SUM}),
    ('{30, {-4, 3}, "IncludeIntegers" -> True, '
     'PerformanceGoal -> "Speed"}',
     (30, (-4, 3)), {**INTEGERS, **SPEED}),
    ('{30, {1/3, 7/2}}', (30, (F(1, 3), F(7, 2))), {}),
    ('{40, {3/10, 2/5}}', (40, (F(3, 10), F(2, 5))), {}),
    ('{30, {-5, -1}, "IncludeIntegers" -> True}', (30, (-5, -1)), INTEGERS),
    ('{20, {-Infinity, Infinity}}', (20, (-math.inf, math.inf)), {}),
    ('{20, {-Infinity, 5/2}, ComplexityFunction -> "LeafSum"}',
     (20, (-math.inf, F(5, 2))), LEAF_SUM),
]


def main():
    calls, out = int(sys.argv[1]), sys.argv[2]
    random.seed(41)
    cases = []
    for wl, args, options in CASES:
        counts = Counter(random_rational(*args, **options)
                         for _ in range(calls))
        cases.append({
            "wl": wl,
            "counts": [[r.numerator, r.denominator, k]
                       for r, k in sorted(counts.items())],
        })
        print(f"{wl}: {len(counts)} values", file=sys.stderr, flush=True)
    with open(out, "w") as file:
        json.dump({"package": f"random-rational {__version__}",
                   "python": platform.python_version(),
                   "calls": calls, "cases": cases}, file)


if __name__ == "__main__":
    main()
