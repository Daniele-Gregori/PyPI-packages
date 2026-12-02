# complexity-range

[![Tests](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/complexity-range.yml/badge.svg)](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/complexity-range.yml)
[![PyPI version](https://badge.fury.io/py/complexity-range.svg)](https://badge.fury.io/py/complexity-range)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Generate ranges of numbers bounded by complexity.

## Overview

A range is usually bounded by size. `complexity_range(x)` is bounded by *complexity* instead: it gives the numbers of complexity up to `x` that are obtained from positive integers with one elementary operation — negation, reciprocal, square root, sum, difference, product or quotient — sorted by complexity or by value.

The default measure of complexity is [`leaf-complexity`](https://pypi.org/project/leaf-complexity/) minus 1, which weighs each integer by its absolute value. Any other monotonic measure can be given.

This is an experimental early release: the interface and the results may change.

## Installation

```bash
pip install complexity-range
```

## Usage

```python
from complexity_range import complexity_range

complexity_range(6)
# [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 1/3, 5, -6, 1/4, 2/3, 3/2, 6]
```

The results are [SymPy](https://www.sympy.org) numbers. Square roots appear from complexity 7:

```python
complexity_range(10)[-9:]
# [-10, 1/8, 2/7, 4/5, 5/4, 7/2, 10, 2*sqrt(2), sqrt(5)]
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `complexity_function` | `None` | measure of complexity, a monotonic function of a SymPy number (`None` means the leaf complexity minus 1) |
| `sort_by` | `"complexity"` | sort by `"complexity"` or by numerical `"value"` |

With `sort_by="value"` the same numbers come in increasing order:

```python
complexity_range(6, sort_by="value")
# [-6, -5, -4, -3, -2, -1, 0, 1/4, 1/3, 1/2, 2/3, 1, 3/2, 2, 3, 4, 5, 6]
```

With `complexity_function` the numbers are measured in another way, for instance by the binary logarithm of their integers instead of their size, so that the range reaches larger integers:

```python
from math import log2
from leaf_complexity import leaf_complexity

def bits(e):
    return leaf_complexity(e, lambda v: log2(abs(v)) if v else 0)

complexity_range(3, complexity_function=bits, sort_by="value")
# [-4, -3, -2, -1, 0, 1/4, 1/3, 1/2, 1, sqrt(2), 2, 3, 4]
```

### Details

* The operands are the positive integers of complexity up to `x`: with the default measure, the integers from 1 to `x`. The range contains every result of one operation on them whose complexity is up to `x`.

* With the default measure an integer `n` has complexity `|n|`, a fraction `p/q` in lowest terms `p + q + 1`, a square root `sqrt(s)` `s + 5` and its multiple `k*sqrt(s)` `k + s + 6`. The range is then written down directly, without measuring any number: `complexity_range(100)` gives 3195 numbers in about 10 milliseconds.

* Another measure has to be monotonic: it must not decrease along the positive integers, where it has to exceed `x` at some point, nor along the fractions `p/q` with the same `q`. Each scan stops at the first number above the bound.

* Numbers of the same complexity are sorted with the rational numbers first, by value, and then the square roots.

## Changes

See [CHANGELOG.md](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/complexity-range/CHANGELOG.md).

## License

MIT
