# Changelog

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
