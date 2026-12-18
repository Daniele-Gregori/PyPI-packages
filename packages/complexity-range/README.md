# complexity-range

[![Tests](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/complexity-range.yml/badge.svg)](https://github.com/Daniele-Gregori/PyPI-packages/actions/workflows/complexity-range.yml)
[![PyPI version](https://badge.fury.io/py/complexity-range.svg)](https://badge.fury.io/py/complexity-range)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Generate ranges of numbers bounded by complexity.

Python port of the **Wolfram Language** resource function
[`ComplexityRange`](https://resources.wolframcloud.com/FunctionRepository/resources/ComplexityRange/),
by the same author, with the numbers in the forms [SymPy](https://www.sympy.org)
gives them (see [The Wolfram Language function](#the-wolfram-language-function)).

## Overview

A range is usually bounded by size. `complexity_range(x)` is bounded by *complexity* instead: it applies a set of combining functions — negation, square root, sum, product and quotient, and optionally exponential, logarithms, the cube root and real roots of any index — to the integers of complexity up to `x`, and gives the results of complexity up to `x`, sorted by complexity. The functions can be applied again to the numbers obtained, any number of times, or until no new number appears.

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
| `"cbrt"` | the real cube root of `a` | |
| `"surd"` | the real `b`-th root of `a`, for an integer `b` | |

`"all"` is the list of the eleven. Only real numbers are kept: square roots and logarithms are taken of the positive numbers, and even roots of the positive numbers. The real cube root of a negative number is negative:

```python
complexity_range(47, 48, combining_functions=["minus", "cbrt"], nesting_level=2)
# [-47, 47, -48, -2**(1/3), 2**(2/3), 48]
```

With `"surd"` the square root and the cube root add nothing: they are its roots of index 2 and 3.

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

## How it works

* **Level one: windows.** A scan is a function of one integer `n` with the rest fixed, like `n/3` or `2*sqrt(n)`. When `n` does not simplify with the scan its complexity grows with `n`, so the operands with a result within the bounds are a run of integers, found by binary search. The operands that simplify give the results of another scan (`6/4` is `3/2`, `sqrt(12)` is `2*sqrt(3)`).
* **Level two with the default functions: closed form.** A number of level two is a number of level one or its opposite, the square root of a square root, a sum that does not simplify, or a monomial `c*sqrt(k)`. The sums are found by windows on the operands sorted by complexity, and the monomials are written directly, with the coefficients of a window: no pair is formed to see whether it simplifies.
* **The next levels: growth.** Each level combines only the numbers that are new, with themselves and with all the others. A pair that shares nothing that SymPy can merge has the complexity of its two parts, so its partners are a prefix of the operands sorted by weight. The pairs that can merge (a common prime, a power with the same base or exponent, a term with the same irrational part) are filed under what they share, each with a valid lower bound. The complexity of a sum with like terms is computed before the sum is formed, and so is that of a rational number distributed over a sum when no factor of its terms changes.
* **Monomials of square roots.** With `"minus"` and `"divide"` every rational number within the bound is in the range from level two on. A product or a quotient of two monomials of square roots, as SymPy writes them in canonical form, is again such a monomial, so these pairs are not formed: the monomials that a level adds are written by windows and kept by a lookup of their value.
* Memory: the new numbers of a level join in blocks of 1000, and every result is kept or thrown away as soon as it is formed, measured without keeping its complexity, so that the memory in use is that of the range, not of the results of a level.

## The Wolfram Language function

`complexity_range` follows the resource function [`ComplexityRange`](https://resources.wolframcloud.com/FunctionRepository/resources/ComplexityRange/) of the Wolfram Function Repository, by the same author, and its algorithm: windows at level one, closed forms at level two, growth with the monomials of square roots in closed form above. The options correspond:

| Python | Wolfram Language |
|--------|------------------|
| `complexity_range(x)`, `complexity_range(v, x)` | `ComplexityRange[x]`, `ComplexityRange[v, x]` |
| `complexity_function="leaf_product"`, `"leaf_sum"` | `ComplexityFunction -> "LeafProduct"`, `"LeafSum"` |
| `symbol_weight` | `"SymbolWeight"` |
| `combining_functions` (`"cbrt"`, `"surd"`, `"log2"`, ...) | `"CombiningFunctions"` (`CubeRoot`, `Surd`, `Log2`, ...) |
| `nesting_level` (`math.inf`) | `"NestingLevel"` (`Infinity`) |
| `sort_by="complexity"`, `"value"` | `"SortedBy" -> "Complexity"`, `N` |
| `method="exhaustive"` | `"Test" -> True` |

The differences:

* **The forms.** The numbers are those SymPy writes, and their complexity is measured on SymPy's form, so the lists differ from the Wolfram ones from level two on: `2*(1 + sqrt(2))` is distributed in SymPy and not in Wolfram, `Sqrt[6]/2` is `Sqrt[3/2]` in Wolfram and `sqrt(6)/2` in SymPy. At level one with the default functions the numbers are the same.
* **The order of ties**: by value in Python, by the canonical order in Wolfram.
* **The measures.** Besides the leaf product and the leaf sum, the logarithmic sum and any monotone `LeafMeasure`, with the fast method; the closed forms of level two and of the monomials hold for any of them.
* **The weight.** Wolfram refuses a symbol weight below 1; here any positive weight is accepted, and with the leaf product a weight below 1 (a measure that is not monotone) computes the nesting levels by the exhaustive method.
* **Speed.** With the default functions Python is about as fast as Wolfram from nesting level three on, 1.3 to 5 times slower at levels one and two, and 17 to 23 times slower with `"all"`: see [benchmark/BENCHMARK.md](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/complexity-range/benchmark/BENCHMARK.md).

## Changes

See [CHANGELOG.md](https://github.com/Daniele-Gregori/PyPI-packages/blob/main/packages/complexity-range/CHANGELOG.md).

## License

MIT
