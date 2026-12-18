# complexity-range

[![Tests](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/complexity-range.yml/badge.svg)](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/complexity-range.yml)
[![PyPI version](https://badge.fury.io/py/complexity-range.svg)](https://badge.fury.io/py/complexity-range)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Generate ranges of numbers bounded by complexity.

## Overview

A range is usually bounded by size. `complexity_range(x)` is bounded by *complexity* instead: it applies a set of combining functions — negation, square root, sum, product and quotient, and optionally exponential, logarithms and real roots of any index — to the integers of complexity up to `x`, and gives the results of complexity up to `x`, sorted by complexity. The functions can be applied again to the numbers obtained, any number of times, or until no new number appears.

The numbers are [SymPy](https://www.sympy.org) numbers, in the form SymPy gives them, and their complexity is a leaf complexity of that form, as in [`leaf-complexity`](https://pypi.org/project/leaf-complexity/): the product, or the sum, of the integers the number is written with and of a weight for each operation. Any other leaf measure can be given.

This is an experimental early release: the interface and the results may change.

## Installation

```bash
pip install complexity-range
```

## Usage

```python
from complexity_range import complexity_range

complexity_range(6)
# [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 5, -6, 1/3, 6]
```

With two bounds, the numbers of complexity from `v` to `x`:

```python
complexity_range(4, 6)
# [-4, 1/2, 4, -5, 5, -6, 1/3, 6]
```

With the default measure a fraction `p/q` has complexity `2*p*q` and a square root `sqrt(s)` has `8*s`:

```python
complexity_range(16)[-6:]
# [-15, 15, -16, 1/8, sqrt(2), 16]
```

### Nesting levels

With `nesting_level=n` the combining functions are applied `n` times, each time to all the numbers obtained before and to their pairs:

```python
complexity_range(48, nesting_level=2)[-6:]
# [-1 + sqrt(3), 3**(1/4), sqrt(6), 8/3, 1 + sqrt(3), 48]
```

With `nesting_level=math.inf` they are applied until no new number appears:

```python
import math
len(complexity_range(100, nesting_level=math.inf))
# 471
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `complexity_function` | `"leaf_product"` | the measure: `"leaf_product"`, `"leaf_sum"`, `"leaf_log_sum"`, a `LeafMeasure`, or a function of a SymPy number |
| `symbol_weight` | `2` | the weight of each operation in a leaf measure |
| `combining_functions` | `None` | the functions applied: `None` for the default ones, `"all"`, or a list of names |
| `nesting_level` | `1` | how many times the functions are applied: a positive integer or `math.inf` |
| `sort_by` | `"complexity"` | sort by `"complexity"` or by numerical `"value"` |
| `method` | `"fast"` | `"fast"`, or `"exhaustive"`: every function on every number and every pair |

The options are given by keyword.

### Combining functions

| Name | Result on numbers `a`, `b` | Default |
|------|----------------------------|:-------:|
| `"identity"` | `a` (always applied) | ✓ |
| `"minus"` | `-a` | ✓ |
| `"sqrt"` | `sqrt(a)` | ✓ |
| `"plus"` | `a + b` | ✓ |
| `"times"` | `a*b` | ✓ |
| `"divide"` | `a/b` | ✓ |
| `"exp"` | `exp(a)` | |
| `"log"` | `log(a)` | |
| `"log2"` | `log(a, 2)` | |
| `"surd"` | the real `b`-th root of `a`, for an integer `b` | |

`"all"` is the list of the ten. Only real numbers are kept: square roots and logarithms are taken of the positive numbers, and even roots of the positive numbers.

### Measures

A number is a tree of operations (heads) over integers (leaves). A leaf measure weighs each integer leaf, weighs each head like a leaf equal to `symbol_weight`, and combines the weights:

| Measure | Weight of an integer leaf `n` | Combined by |
|---------|-------------------------------|-------------|
| `"leaf_product"` | `\|n\|` | product |
| `"leaf_sum"` | `\|n\|` | sum |
| `"leaf_log_sum"` | `log2(\|n\|)` | sum |

A fraction `p/q` is a head with the leaves `p` and `q`, `exp(z)` is the power `E**z`, and `E` weighs `e`. With the weight `w`:

| Number | `"leaf_product"` | `"leaf_sum"` |
|--------|------------------|--------------|
| `n` | `\|n\|` | `\|n\|` |
| `p/q` | `w*p*q` | `w + p + q` |
| `sqrt(s)` | `2*w**2*s` | `2*w + s + 3` |
| `k*sqrt(s)` | `2*w**3*k*s` | `3*w + k + s + 3` |
| `log(a)` | `w*a` | `w + a` |
| `exp(a)` | `w*e*a` | `w + e + a` |

The operands are the integers of complexity up to `x`: from 1 to `x` with the first two measures, and from 1 to `2**x` with `"leaf_log_sum"`, which is the binary logarithm of `"leaf_product"`. So `complexity_range(10, complexity_function="leaf_log_sum")` is `complexity_range(1024)`, measured in bits.

Any other leaf measure is a `LeafMeasure`: the weight of a leaf, how two weights combine, and the neutral element of the combination.

```python
import operator
from complexity_range import LeafMeasure

squares = LeafMeasure(lambda v: v * v, operator.add, 0)
complexity_range(30, complexity_function=squares, symbol_weight=1)[-6:]
# [5, 3/4, 4/3, 1/5, 2/5, 5/2]
```

The fast method needs the weights not to decrease and the combination to be associative, commutative and not decreasing, with every weight at least the neutral element: then a number is never less complex than a part of it, and a pair of numbers that cannot be within the bound is not formed. With a measure that does not meet this (like the leaf product with a weight below 1), the nesting levels are computed by the exhaustive method.

A function of a SymPy number can be used as measure with `method="exhaustive"`, here `leaf_complexity` with its defaults:

```python
from leaf_complexity import leaf_complexity

complexity_range(7, complexity_function=leaf_complexity, method="exhaustive")
# [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 1/3, 5, -6, 1/4, 2/3, 3/2, 6]
```

The operands are then the integers from 1 up to the first one above the bound, and every function is applied to every operand and every pair: the bound must not let in many integers.

### Details

* Every result is the number SymPy gives for the operation, and its complexity is measured on that form. SymPy distributes a rational coefficient over a sum and rationalizes the inverse of a root: `2*(1 + sqrt(2))` is `2 + 2*sqrt(2)`, and `1/sqrt(2)` is `sqrt(2)/2`. Two forms of the same value are two numbers of the range: `1/(1 + sqrt(2))` and `-1 + sqrt(2)`.

* Numbers of the same complexity are sorted by value.

* The fast method and the exhaustive one give the same list; the fast one forms only the results that can be within the bound. At the first level it forms no number above the bound; at the next ones it pairs only the numbers whose complexities allow a result within the bound, and the pairs that SymPy can simplify by what they share.

* With the leaf product and a weight up to 1 an operation can cost nothing, and the numbers within a bound can be infinitely many: `nesting_level=math.inf` raises a `ValueError`.

## Changes

See [CHANGELOG.md](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/complexity-range/CHANGELOG.md).

## License

MIT
