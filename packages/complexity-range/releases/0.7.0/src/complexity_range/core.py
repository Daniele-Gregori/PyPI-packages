"""
Core implementation of complexity_range.

A range is usually bounded by size. complexity_range(x) is bounded by
complexity instead: the combining functions (by default the identity,
negation, square root, sum, product and quotient) are applied to the
integers of complexity up to x, and the results of complexity up to x
are returned, with 0, sorted by complexity. With nesting_level=n the
functions are applied n times, each time to the numbers obtained
before; with nesting_level=math.inf until no new number appears.

Every number is a SymPy number, in the form SymPy gives it, and its
complexity is a leaf complexity of that form, as in the package
leaf-complexity: the expression is a tree of heads and numeric leaves,
every leaf is weighed and the weights are combined.

The fast method computes level one by windows (_first), level two with
the default functions in closed form (_second), and the further levels
by growth (_growth), with the monomials of square roots in closed form
(_monomials). The exhaustive method (_exhaustive) is the definition.

Author: Daniele Gregori
"""

import math
from fractions import Fraction
from numbers import Real

from ._exhaustive import exhaustive_range
from ._first import first_level
from ._growth import grow
from ._measures import NAMED, BlackBox, Complexity, LeafMeasure, as_real
from ._numbers import Values, effective, functions_of
from ._second import has_closed_form, second_level

__all__ = ["complexity_range"]


def _measure_of(complexity_function, symbol_weight):
    if isinstance(symbol_weight, bool):
        raise TypeError("symbol_weight must be a real number, got "
                        f"{symbol_weight!r}")
    weight = as_real(symbol_weight, "symbol_weight")
    if not (weight > 0 and math.isfinite(weight)):
        raise ValueError(
            f"symbol_weight must be a positive number, got {symbol_weight!r}")
    if isinstance(complexity_function, str):
        try:
            return Complexity(NAMED[complexity_function], weight)
        except KeyError:
            raise ValueError(
                "complexity_function must be a LeafMeasure, a function or "
                f"one of {', '.join(NAMED)}; got {complexity_function!r}"
            ) from None
    if isinstance(complexity_function, LeafMeasure):
        return Complexity(complexity_function, weight)
    if callable(complexity_function):
        return BlackBox(complexity_function)
    raise TypeError("complexity_function must be a name, a LeafMeasure or a "
                    f"function, got {complexity_function!r}")


def _level_of(nesting_level):
    if isinstance(nesting_level, bool):
        raise TypeError(f"nesting_level must be a positive integer or "
                        f"math.inf, got {nesting_level!r}")
    if nesting_level == math.inf:
        return math.inf
    if isinstance(nesting_level, int) or (
            isinstance(nesting_level, Real) and float(nesting_level).is_integer()):
        level = int(nesting_level)
        if level >= 1:
            return level
    raise ValueError("nesting_level must be a positive integer or math.inf, "
                     f"got {nesting_level!r}")


def _sort_key(c):
    """A complexity as a sort key: floats are rounded, so that two
    complexities that differ by rounding sort as equal."""
    if isinstance(c, float) and math.isfinite(c) and c:
        return float(f"{c:.12g}")
    return c


def complexity_range(*bounds, complexity_function="leaf_product",
                     symbol_weight=2, combining_functions=None,
                     nesting_level=1, sort_by="complexity", method="fast"):
    """
    Generate the range of numbers of complexity up to x.

    complexity_range(x) applies each combining function to the integers
    of complexity up to x (with the default measure, 1 to x) and to
    their pairs, and gives the results of complexity up to x, with 0,
    without duplicates, sorted by complexity. complexity_range(v, x)
    gives those of complexity from v to x.

    Parameters
    ----------
    x : real number
        The upper bound of the complexity.
    v : real number, optional
        The lower bound of the complexity, given before x. The operands
        are still the numbers of complexity up to x.
    complexity_function : str, LeafMeasure or callable, optional
        The measure of complexity: "leaf_product" (default), "leaf_sum",
        "leaf_log_sum", a LeafMeasure, or a function of a SymPy number
        (only with method="exhaustive").
    symbol_weight : positive real number, optional
        The weight of a head (an operation) in a leaf measure. Default 2.
    combining_functions : None, "all" or names, optional
        The functions applied. None (default) is "identity", "minus",
        "sqrt", "plus", "times" and "divide"; "all" adds "exp", "log",
        "log2" (the binary logarithm), "cbrt" (the real cube root) and
        "surd" (the real root of any index). "identity" is always among
        them.
    nesting_level : positive integer or math.inf, optional
        How many times the functions are applied, each time to all the
        numbers obtained before and to their pairs. Default 1. With
        math.inf, until no new number appears.
    sort_by : "complexity" or "value", optional
        The order of the result. Numbers of the same complexity are
        sorted by value.
    method : "fast" or "exhaustive", optional
        "fast" (default) computes only the results that can be within
        the bound; "exhaustive" applies every function to every number
        and every pair, as in the definition. They give the same list.

    Returns
    -------
    list of sympy numbers

    Examples
    --------
    >>> complexity_range(6)
    [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 5, -6, 1/3, 6]
    >>> complexity_range(4, 6)
    [-4, 1/2, 4, -5, 5, -6, 1/3, 6]
    >>> complexity_range(6, sort_by="value")
    [-6, -5, -4, -3, -2, -1, 0, 1/3, 1/2, 1, 2, 3, 4, 5, 6]
    >>> complexity_range(48, nesting_level=2)[-6:]
    [-1 + sqrt(3), 3**(1/4), sqrt(6), 8/3, 1 + sqrt(3), 48]
    """
    if len(bounds) == 1:
        v, x = None, bounds[0]
    elif len(bounds) == 2:
        v, x = bounds
    else:
        raise TypeError("complexity_range takes the bound x, or the bounds "
                        f"v and x; got {len(bounds)} arguments")
    x = as_real(x, "x")
    if not math.isfinite(x):
        raise ValueError(f"x must be finite, got {x!r}")
    v = -math.inf if v is None else as_real(v, "v")
    if sort_by not in ("complexity", "value"):
        raise ValueError(
            f'sort_by must be "complexity" or "value", got {sort_by!r}')
    if method not in ("fast", "exhaustive"):
        raise ValueError(
            f'method must be "fast" or "exhaustive", got {method!r}')
    functions = functions_of(combining_functions)
    levels = _level_of(nesting_level)
    measure = _measure_of(complexity_function, symbol_weight)
    if isinstance(measure, BlackBox) and method == "fast":
        raise ValueError(
            "a function as complexity_function needs method=\"exhaustive\": "
            "only a leaf measure allows to leave out the pairs that cannot "
            "be within the bound")
    if levels == math.inf and measure.endless():
        raise ValueError(
            "with this measure a head and a leaf 1 cost nothing, so the "
            "numbers within a complexity bound can be infinitely many and "
            "nesting_level=math.inf does not end: use a larger "
            "symbol_weight or a finite nesting level")

    if method == "exhaustive" or (levels > 1 and not measure.monotone()):
        numbers, values = exhaustive_range(x, functions, measure, levels)
        complexities = {a: measure(a) for a in numbers}
    else:
        values = Values()
        functions = effective(functions)
        closed = has_closed_form(functions, measure)
        if levels == 1:
            complexities = first_level(v, x, functions, measure)
        elif levels == 2 and closed:
            first = first_level(-math.inf, x, functions, measure)
            complexities = second_level(v, x, first, measure)
        else:
            first = first_level(-math.inf, x, functions, measure)
            second = second_level(-math.inf, x, first, measure) if closed \
                else None
            numbers = grow(set(first), x, functions, measure, values, levels,
                           second)
            complexities = {a: measure(a) for a in numbers}
    at_least = measure.at_least
    numbers = [a for a, c in complexities.items() if at_least(c, v)]
    if sort_by == "complexity":
        numbers.sort(key=lambda a: (_sort_key(complexities[a]), values(a),
                                    str(a)))
    else:
        numbers.sort(key=lambda a: (values(a), _sort_key(complexities[a]),
                                    str(a)))
    return numbers
