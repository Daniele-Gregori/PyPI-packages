# Changelog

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
