# complexity-range

[![PyPI version](https://badge.fury.io/py/complexity-range.svg)](https://badge.fury.io/py/complexity-range)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Generate ranges of numbers bounded and sorted by complexity.

`complexity_range(x)` combines the positive integers up to `x` with one elementary operation (negation, reciprocal, square root, sum, difference, product or quotient), keeps the results of complexity up to `x` and sorts them by complexity. The default measure of complexity is [`leaf-complexity`](https://pypi.org/project/leaf-complexity/) minus 1.

This is an experimental early release, ported from a draft of the Wolfram Language function `ComplexityRange` by the same author. The interface and the results may change.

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

The results are [SymPy](https://www.sympy.org) numbers. The option `complexity_function` sets another measure, for instance the absolute value:

```python
complexity_range(3, complexity_function=lambda e: abs(float(e)))
# [0, 1/3, 1/2, 2/3, -1, 1, sqrt(2), 3/2, sqrt(3), -2, 2, -3, 3]
```

Each scan over the integers stops at the first result of complexity above `x`, so a square root within the bound can be missing, like `2*sqrt(2)` in `complexity_range(10)`.

## License

MIT
