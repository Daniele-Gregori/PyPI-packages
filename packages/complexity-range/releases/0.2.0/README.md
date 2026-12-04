# complexity-range

[![Tests](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/complexity-range.yml/badge.svg)](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/complexity-range.yml)
[![PyPI version](https://badge.fury.io/py/complexity-range.svg)](https://badge.fury.io/py/complexity-range)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Generate ranges of numbers bounded by complexity.

## Overview

A range is usually bounded by size. `complexity_range(x)` is bounded by *complexity* instead: it applies a set of combining functions — identity, negation, reciprocal, square root, sum, product and quotient, and optionally exponential, logarithms and roots of any degree — to the integers from 1 to `x`, and gives the results of complexity up to `x`, sorted by complexity or by value.

The complexity of a number is a leaf complexity, as in [`leaf-complexity`](https://pypi.org/project/leaf-complexity/): the product, or the sum, of the integers the number is written with and of a weight for each operation. Four such measures have a name; any other function of a number can be given.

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

The results are [SymPy](https://www.sympy.org) numbers. With the default measure a fraction `p/q` has complexity `2*p*q` and a square root `sqrt(s)` has `8*s`:

```python
complexity_range(16)[-6:]
# [-15, 15, -16, 1/8, 16, sqrt(2)]
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `complexity_function` | `"leaf_product"` | measure of complexity: `"leaf_product"`, `"leaf_sum"`, `"leaf_log_product"`, `"leaf_log_sum"`, or a function of a SymPy number |
| `sort_by` | `"complexity"` | sort by `"complexity"` or by numerical `"value"` |
| `symbol_weight` | `2` | weight of each operation in the four named measures |
| `combining_functions` | `None` | functions applied to the integers: `None` for the default ones, `"all"`, or a list of names |

`symbol_weight` and `combining_functions` are given by keyword.

With `sort_by="value"` the same numbers come in increasing order:

```python
complexity_range(6, sort_by="value")
# [-6, -5, -4, -3, -2, -1, 0, 1/3, 1/2, 1, 2, 3, 4, 5, 6]
```

With `"leaf_sum"` the integers and the weights are added instead of multiplied. With `symbol_weight=1` this is the leaf complexity minus 1:

```python
complexity_range(6, "leaf_sum", symbol_weight=1)
# [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 1/3, 5, -6, 1/4, 2/3, 3/2, 6]
```

A smaller weight lets more fractions and roots within the bound, a larger one fewer:

```python
complexity_range(8, symbol_weight=1)
# [0, -1, 1, -2, 1/2, 2, -3, 1/3, 3, -4, 1/4, 4, sqrt(2), -5, 1/5, 5, -6, 1/6, 2/3, 3/2, 6,
#  sqrt(3), -7, 1/7, 7, -8, 1/8, 8, 2*sqrt(2)]

complexity_range(8, symbol_weight=3)
# [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 1/2, 6, -7, 7, -8, 8]
```

The two logarithmic measures weigh each integer by its binary logarithm, so that sums and products of the integers up to `x` can be within the bound too:

```python
complexity_range(3, "leaf_log_sum")
# [0, -1, 1, -2, 2, -3, 3, 1/2, 4, 5, 1/3, 6]
```

With `combining_functions="all"` the exponential, the logarithms and the roots of any degree are applied as well:

```python
complexity_range(12, combining_functions="all")[-12:]
# [1/5, 10, log(5), exp(2), -11, 11, -12, 1/6, 2/3, 3/2, 12, log(6)]
```

The functions can also be chosen one by one:

```python
complexity_range(12, combining_functions=["surd"], symbol_weight=1)
# [0, 1, 2, 3, 4, sqrt(2), 5, 6, 2**(1/3), sqrt(3), 7, 8, 2**(1/4), 2*sqrt(2), 9, 3**(1/3),
#  10, 2**(1/5), sqrt(5), 11, 12, 2**(1/6), 2**(2/3), 3**(1/4), 2*sqrt(3), sqrt(6)]
```

A function given as `complexity_function` measures the numbers in any other way, for instance with a leaf complexity that takes the binary logarithm of each integer:

```python
from math import log2
from leaf_complexity import leaf_complexity

def bits(e):
    return leaf_complexity(e, lambda v: log2(abs(v)) if v else 0)

complexity_range(3, bits, sort_by="value")
# [-3, -2, -1, 0, 1/3, 1/2, 1, sqrt(2), 2, 3, 4]
```

### Combining functions

| Name | Result on the integers `a`, `b` from 1 to `x` | Default |
|------|-----------------------------------------------|:-------:|
| `"identity"` | `a` | ✓ |
| `"minus"` | `-a` | ✓ |
| `"reciprocal"` | `1/a` | ✓ |
| `"sqrt"` | `sqrt(a)` | ✓ |
| `"plus"` | `a + b` | ✓ |
| `"times"` | `a*b` | ✓ |
| `"divide"` | `a/b` | ✓ |
| `"exp"` | `exp(a)` | |
| `"log"` | `log(a)` | |
| `"log2"` | `log(a)/log(2)` | |
| `"surd"` | `a**(1/b)` | |

### Measures

A number is a tree of operations (heads) over integers (leaves). A measure weighs each leaf, weighs each head like a leaf equal to `symbol_weight`, and combines the weights:

| Measure | Weight of a leaf | Combined by |
|---------|------------------|-------------|
| `"leaf_product"` | absolute value | product |
| `"leaf_sum"` | absolute value | sum |
| `"leaf_log_product"` | binary logarithm of the absolute value | product |
| `"leaf_log_sum"` | binary logarithm of the absolute value | sum |

With the weight `w` the complexities are:

| Number | Leaves | Heads | `"leaf_product"` | `"leaf_sum"` |
|--------|--------|:-----:|------------------|--------------|
| `n` | `\|n\|` | 0 | `\|n\|` | `\|n\|` |
| `p/q` | `p`, `q` | 1 | `w*p*q` | `w + p + q` |
| `sqrt(s)` | `s`, 1, 2 | 2 | `2*w**2*s` | `2*w + s + 3` |
| `k*sqrt(s)` | `k`, `s`, 1, 2 | 3 | `2*w**3*k*s` | `3*w + k + s + 3` |
| `b**(n/d)` | `b`, `n`, `d` | 2 | `w**2*b*n*d` | `2*w + b + n + d` |
| `exp(a)` | `e`, `a` | 1 | `w*e*a` | `w + e + a` |
| `log(a)` | `a` | 1 | `w*a` | `w + a` |
| `log(a)/log(2)` | `a`, 2, 1 | 4 | `2*w**4*a` | `4*w + a + 3` |

The number `e`, which is `exp(1)`, is a leaf by itself. `"leaf_log_sum"` is the binary logarithm of `"leaf_product"`. `"leaf_log_product"` is the product of the binary logarithms of the leaves and of `w` for each head: it is 0 for every number written with a 1, like a reciprocal or a square root.

### Details

* The operands are the integers from 1 to `x` (to its integer part, if `x` is not an integer). The range contains every result of one combining function on them whose complexity is up to `x`, and 0.

* With the four named measures the complexity of each number is known from its integers, without building it: `complexity_range(1000)` gives 3956 numbers in about 30 milliseconds.

* A function given as `complexity_function` is called once on every result of the combining functions. It does not have to grow with the numbers, and `symbol_weight` is not used.

* A root is written as a product of powers of coprime integers, with the integer part taken out: `12**(1/3)` is `2**(2/3)*3**(1/3)` and `sqrt(8)` is `2*sqrt(2)`. The roots of `"surd"` include the square roots of `"sqrt"`.

* Numbers of the same complexity are sorted with the rational numbers first, by value, then the roots, the powers of `e` and the logarithms.

* With the logarithmic measures 0 has complexity minus infinity and comes first.

## Changes

See [CHANGELOG.md](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/complexity-range/CHANGELOG.md).

## License

MIT
