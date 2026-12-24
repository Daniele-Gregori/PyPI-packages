# random-rational

[![Tests](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/random-rational.yml/badge.svg)](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/random-rational.yml)
[![PyPI version](https://badge.fury.io/py/random-rational.svg)](https://badge.fury.io/py/random-rational)
[![Python](https://img.shields.io/pypi/pyversions/random-rational.svg)](https://pypi.org/project/random-rational/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Generate a random rational within certain complexity and numeric bounds.

## Overview

While `random.random` produces floating point numbers, `random_rational` returns exact rational numbers, as [`fractions.Fraction`](https://docs.python.org/3/library/fractions.html).

To define a random rational number one must specify, as first argument, a cut-off on the product of its numerator and denominator. This is called a complexity level, because it is an instance of the more general leaf complexity (see [`leaf-complexity`](https://pypi.org/project/leaf-complexity/)). Alternatively, the complexity can be the sum of numerator and denominator.

With only one argument the rational number belongs to the unit interval, but one can also specify as second argument a numeric upper bound, or a pair of lower and upper bounds.

The algorithm is correct in the sense that, over many repeated calls, it returns all the rational numbers within the complexity and numeric bounds, if they exist. However, these are not obtained with a uniform numeric distribution.

This is a port of the Wolfram Language resource function [`RandomRational`](https://resources.wolframcloud.com/FunctionRepository/resources/RandomRational/), by the same author.

## Installation

```bash
pip install random-rational
```

No dependencies — pure Python.

## Usage

```python
from random_rational import random_rational
```

The results are random: the ones shown here are examples.

`random_rational(c)` gives a random rational between 0 and 1 with complexity up to `c`. Two of them, such that the product of numerator and denominator is at most 10 and 100:

```python
random_rational(10)    # Fraction(1, 8)
random_rational(100)   # Fraction(9, 10)
```

`random_rational(c, x)` gives a random rational with complexity up to `c` and numeric value between 1 and `x`:

```python
[random_rational(50, 10) for _ in range(5)]
# [Fraction(11, 2), Fraction(7, 2), Fraction(3, 2), Fraction(9, 2), Fraction(3, 2)]
```

`random_rational(c, (x, y))` gives a random rational with complexity up to `c` and numeric value between `x` and `y`:

```python
random_rational(100, (5, 6))     # Fraction(11, 2)
random_rational(100, (-5, -4))   # Fraction(-9, 2)
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `c` | *(required)* | the complexity level: a positive integer |
| `bound` | `None` | an upper bound `x` greater than 1, or a pair `(x, y)` with `x < y`; `None` means between 0 and 1 |
| `complexity_function` | `"leaf_product"` | how to compute the complexity level: `"leaf_product"` or `"leaf_sum"` |
| `include_integers` | `False` | return also integers besides proper fractions |
| `performance_goal` | `"quality"` | `"quality"` or `"speed"`: change performance and numeric distribution |

The options are given by keyword.

With `complexity_function="leaf_sum"` the complexity is the sum of numerator and denominator rather than their product:

```python
sums = [random_rational(50, 10, complexity_function="leaf_sum") for _ in range(5)]
# [Fraction(13, 3), Fraction(7, 5), Fraction(41, 5), Fraction(34, 11), Fraction(29, 8)]

[r.numerator + r.denominator for r in sums]
# [16, 12, 46, 45, 37]
```

With `include_integers=True` integers are returned too, still as fractions:

```python
[random_rational(100, 10, include_integers=True) for _ in range(5)]
# [Fraction(5, 1), Fraction(3, 1), Fraction(3, 2), Fraction(8, 1), Fraction(11, 2)]
```

With `performance_goal="speed"` and numeric bounds, many results are obtained faster, but the numeric distribution becomes more skewed towards the lower values; with the default `"quality"` it is more uniform:

```python
fast = [random_rational(100, 100, performance_goal="speed") for _ in range(10000)]
slow = [random_rational(100, 100) for _ in range(10000)]
```

### Details

* A bound is an `int`, a `Fraction`, a `decimal.Decimal` or a `float`, and it can be `math.inf` or `-math.inf`. The bounds are included among the possible results.

* A `float` bound stands for its exact binary value, as in Python's own comparisons, so that a result `r` between `x` and `y` always satisfies `x <= r <= y`. The float `0.1` is slightly more than 1/10: between `0.1` and `0.2` the fraction 1/10 is not a result, while between `Fraction(1, 10)` and `Fraction(1, 5)` it is.

* A result is always a `Fraction`: with `include_integers=True` an integer `n` is returned as `Fraction(n, 1)`.

* An integer `n` has complexity `abs(n)` as a product and `abs(n) + 1` as a sum, and 0 has the complexity of 1.

* There may not exist a rational of the given complexity within the numeric bounds: then a `ValueError` is raised. Often one exists at a higher complexity:

  ```python
  random_rational(20, (5, 6))
  # ValueError: no rational with complexity up to 20 exists between 5 and 6

  random_rational(50, (5, 6))   # Fraction(11, 2)
  ```

* Between 0 and 1 the simplest rational is 1/2, of complexity 2 as a product and 3 as a sum: `random_rational(1)` raises a `ValueError`.

* The random numbers come from the shared generator of the `random` module, so that `random.seed` makes the results reproducible:

  ```python
  import random

  random.seed(1)
  a = random_rational(100)
  random.seed(1)
  a == random_rational(100)   # True
  ```

* It is interesting to notice that there exist different correct algorithms, which however produce different numeric distributions: `performance_goal` chooses between two of them. The calls with numeric bounds are slower than the ones between 0 and 1.

## Properties

A large number of calls of `random_rational(c)` covers all the possible rationals within the complexity bound:

```python
from fractions import Fraction

found = {random_rational(100) for _ in range(100000)}

fractions = {Fraction(p, q) for q in range(2, 101) for p in range(1, q)}
possible = {r for r in fractions if r.numerator * r.denominator <= 100}

found == possible   # True
```

Similarly with a numeric bound:

```python
found = {random_rational(80, 20) for _ in range(100000)}

fractions = {Fraction(p, q) for q in range(1, 81) for p in range(1, 81)}
possible = {r for r in fractions
            if r.numerator * r.denominator <= 80 and 1 <= r <= 20 and r.denominator != 1}

found == possible   # True
```

## Comparison with the Wolfram Language function

`random_rational` follows step by step the algorithm of the Wolfram Language resource function [`RandomRational`](https://resources.wolframcloud.com/FunctionRepository/resources/RandomRational/). Being random, the two cannot be compared value by value: what agrees is which rationals can come out, and how often.

* **Same values, same frequencies.** On 21 cases (between 0 and 1, with an upper bound, between two bounds, with each option) and 200 000 calls each, the two return the same set of rationals in every case, and a two-sample chi-square finds no difference between their frequencies (`z` from −1.74 to 1.36).

* **Inexact bounds.** A `float` bound is its exact binary value in Python, while Wolfram makes an inexact bound exact with `Rationalize`: between `0.1` and `0.2` the fraction 1/10 is a result in Wolfram and not in Python.

* **No result.** Python raises a `ValueError`; Wolfram issues a message and returns `$Failed`. A wrong argument raises too, an unknown value of an option included, where Wolfram returns the call unevaluated or takes the default.

* **Integers.** An integer result is a `Fraction` with denominator 1 in Python and an `Integer` in Wolfram.

### Benchmark

Python is about 5 times faster than Wolfram on the same calls (from 3.6 to 8.2 times, geometric mean 5.5), in microseconds per call:

| Case | WL (µs) | Python (µs) | Python speed-up |
|---|---:|---:|---:|
| `random_rational(100)` | 14.5 | 2.23 | 6.5× |
| `random_rational(100, complexity_function="leaf_sum")` | 9.25 | 2.06 | 4.5× |
| `random_rational(100, 10)` | 99.1 | 17.2 | 5.8× |
| `random_rational(100, 10, include_integers=True)` | 31.5 | 8.77 | 3.6× |
| `random_rational(100, (-5, 5))` | 49.5 | 10.7 | 4.6× |
| `random_rational(100, 100)` | 564 | 68.7 | 8.2× |
| `random_rational(100, 100, performance_goal="speed")` | 79.0 | 14.0 | 5.6× |

The two make the same random draws, and a draw costs the same on the two sides: the difference is in the small steps around the draws (assignments, comparisons, branches), which take the Wolfram evaluator about 10 µs for each attempt and Python about 1.3 µs. See [benchmark/BENCHMARK.md](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/random-rational/benchmark/BENCHMARK.md) for all the cases, the comparison of the frequencies and the methodology.

## Changes

See [CHANGELOG.md](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/random-rational/CHANGELOG.md).

## See also

This Python package has been inspired by the following **Wolfram** functions:

- [**RandomRational**](https://resources.wolframcloud.com/FunctionRepository/resources/RandomRational/) (resource function contributed by the same author);
- [**RandomInteger**](https://reference.wolfram.com/language/ref/RandomInteger.html) and [**RandomReal**](https://reference.wolfram.com/language/ref/RandomReal.html) (built-in Wolfram Language functions).

Related Python packages by the same author: [`leaf-complexity`](https://pypi.org/project/leaf-complexity/) and [`complexity-range`](https://pypi.org/project/complexity-range/).

## License

MIT
