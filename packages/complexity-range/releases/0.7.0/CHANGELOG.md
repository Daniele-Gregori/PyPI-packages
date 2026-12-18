# Changelog

## 0.7.0

The same lists as 0.5.0, faster, but for the numbers that 0.5.0 missed (see Fixed); the real cube root added.

### Added

- The combining function `"cbrt"`, the real cube root: `-2**(1/3)` for -2. Not among the default functions; in `"all"`. With `"surd"`, `"sqrt"` and `"cbrt"` add nothing (they are its roots of index 2 and 3) and the fast method leaves them out.
- The README and `benchmark/BENCHMARK.md` refer to the Wolfram Language resource function this package follows, and compare the two.

### Changed

- Nesting level two with the default functions is computed in closed form: the sums that do not simplify by windows on the operands sorted by complexity, and the monomials `c*sqrt(k)` written directly, without forming the pairs that give them. 4 to 25 times faster (0.25 s for 3.0 s at `x = 1000`).
- From level three, with `"minus"` and `"divide"` among the functions, the products and quotients of two monomials of square roots are no longer formed: the monomials that a level adds are written by windows and kept by a lookup of their value.
- The complexity of a sum with like terms, and of a rational number distributed over a sum, is computed before the sum is formed, and only the sums within the bound are formed.
- Less memory: the new numbers of a level are combined in blocks of 1000, and every result is selected as soon as it is formed and measured without keeping its complexity, so that neither the results of a level nor their complexities are held (at `x = 200` with `"all"`, level three, 128 MB for 283 MB, and 8 % faster). The exhaustive method keeps or throws away each result in the same way.
- From level three, with the default functions, 4 to 10 times faster than 0.5.0 (at `x = 1000` level three takes 3.2 s for 32 s and level four 8.2 s for 60 s; the invariant range at `x = 600` 4.6 s for 19 s); 1.7 times with `symbol_weight=1` at level four, 1.1 to 1.5 times with the exponential, the logarithms or the roots of any index.

### Fixed

- At the nesting levels, the product of two powers of numbers with the same exponent was missed when the exponent is not rational: `2**E*3**E` is `6**E`, which `complexity_range(33, combining_functions=["exp", "log", "times"], nesting_level=4)` lacked.
- A division by a number that is 0 but that SymPy does not write as 0, as `2**(1/log(2)) - E`, gave an expression that is no number, and could stop the computation with a `ZeroDivisionError` (`complexity_range(15, combining_functions="all", symbol_weight=Fraction(5, 4), nesting_level=math.inf)`). A result is now kept only if its value can be computed.
- A positive number below the smallest float, as `exp(-exp(exp(4)))`, was taken as 0, so its square root, its logarithms and its roots were not formed; its sign is now found with 30 digits.

## 0.5.0

A new interface; the lists of 0.2.0 change.

### Added

- Option `nesting_level`: the combining functions are applied that many times, each time to all the numbers obtained before and to their pairs; with `math.inf`, until no new number appears. With the leaf product and a symbol weight up to 1 the numbers within a bound can be infinitely many, and `math.inf` raises a `ValueError`.
- Two bounds: `complexity_range(v, x)` gives the numbers of complexity from `v` to `x`.
- `LeafMeasure`, any leaf measure: the weight of a leaf, how weights combine, and the neutral element. With weights that do not decrease and an associative, commutative combination that does not decrease, it has the fast method.
- Option `method`: `"fast"` (default) or `"exhaustive"`, which applies every function to every number and every pair. They give the same list.
- The nesting levels by growth: each level combines the new numbers with all the others, only in the pairs that can be within the bound, found by binary search on the numbers sorted by complexity, and in the pairs that SymPy can simplify by what they share.

### Changed

- Every number is in the form SymPy gives it, and its complexity is measured on that form. At the first level with the default functions the numbers are the same as in 0.2.0; with `"surd"` and `"log2"` they are SymPy's: `12**(1/3)` in place of `2**(2/3)*3**(1/3)`, `1 + log(3)/log(2)` in place of `log(6)/log(2)`.
- The operands are the integers of complexity up to `x`: 1 to `x` with the leaf product and the leaf sum, 1 to `2**x` with `"leaf_log_sum"`.
- Numbers of the same complexity are sorted by value.
- `"identity"` is always among the combining functions.
- The first level is computed by windows: for each function of one integer with the rest fixed, the integers with a result within the bounds, by binary search.
- All the options other than the bounds are given by keyword.

### Removed

- The measure `"leaf_log_product"`, under which every number written with a 1 has complexity 0.
- The combining function `"reciprocal"`, which `"divide"` contains.
- A function as `complexity_function` with the default method: it needs `method="exhaustive"`.

## 0.2.0

### Added

- Four named measures for `complexity_function`: `"leaf_product"`, `"leaf_sum"`, `"leaf_log_product"` and `"leaf_log_sum"`. They weigh each integer of a number by its absolute value or by its binary logarithm, and take the product or the sum.
- Option `symbol_weight`, the weight of each operation of a number in the four named measures (default 2), given by keyword.
- Option `combining_functions`, given by keyword, to choose the functions applied to the integers. `"all"` adds the exponential, the natural and the binary logarithm and the roots of any degree (`"exp"`, `"log"`, `"log2"`, `"surd"`) to the default ones.

### Changed

- The default measure is `"leaf_product"` with `symbol_weight=2`: a fraction `p/q` has complexity `2*p*q` instead of `p + q + 1`. The default range of 0.1.0 is `complexity_range(x, "leaf_sum", symbol_weight=1)`.
- The operands are the integers from 1 to `x` for every measure, no longer the positive integers of complexity up to `x`.
- A function given as `complexity_function` is called on every result of the combining functions. It no longer has to be monotonic, and one that does not grow no longer raises a `ValueError`.
- `leaf-complexity` 0.8.0 or later is required.
- The difference is no longer a combining function. Its results, 0 and the negative integers, are still in the range: the negative integers come from `"minus"`, and 0 is always there.

## 0.1.0

### Added

- Option `sort_by`, to sort the range by `"complexity"` (default) or by numerical `"value"`.
- Monotonic measures of complexity that grow at another pace than the default one, like a leaf complexity with the binary logarithm of each integer. The operands are now the positive integers of complexity up to `x`, instead of the integers up to `x`; with the default measure they are the same.

### Fixed

- Square roots within the bound were missing for most `x` from 10 on, like `2*sqrt(2)` in `complexity_range(10)`. The range now contains every result of one operation on the operands whose complexity is up to `x`.

### Changed

- The default range is written down directly in order of complexity, without measuring any number: `complexity_range(100)` takes about 10 milliseconds instead of 100.
- A custom `complexity_function` has to be monotonic. One that never exceeds `x` on the integers raises a `ValueError`.
- An `x` that is not a finite real number raises a `TypeError`.
- Python 3.10 or later is required; Python 3.9 is no longer supported.

## 0.0.5

First experimental release: `complexity_range`, with the option `complexity_function`.
