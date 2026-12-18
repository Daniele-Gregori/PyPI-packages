"""The exhaustive method: the definition, without any cut.

Level one: every combining function on every operand 1, ..., N (the
integers of complexity up to x) and on every pair of them. Each further
level: every function on every number of the level before (0 left out)
and on every pair of them. The results that are real and of complexity
up to x are kept, with 0.
"""

from itertools import combinations_with_replacement

from sympy import Integer, S

from ._numbers import POSITIVE, UNARY, Values, apply_unary, surd


def one_level(numbers, functions, measure, values, x):
    """The real numbers of complexity up to x obtained from numbers with
    one combining function, and 0."""
    out = {S.Zero}
    ops = [a for a in numbers if a != 0]
    if "identity" in functions:
        out.update(ops)
    for name in UNARY:
        if name not in functions:
            continue
        for a in ops:
            if name in POSITIVE and values.sign(a) <= 0:
                continue
            out.add(apply_unary(name, a))
    if "plus" in functions or "times" in functions:
        plus, times = "plus" in functions, "times" in functions
        for a, b in combinations_with_replacement(ops, 2):
            if plus:
                out.add(a + b)
            if times:
                out.add(a * b)
    if "divide" in functions:
        for a in ops:
            for b in ops:
                out.add(a / b)
    if "surd" in functions:
        ints = [b for b in ops if b.is_Integer]
        for a in ops:
            s = values.sign(a)
            if s == 0:
                continue
            for n in ints:
                r = surd(a, n, s)
                if r is not None:
                    out.add(r)
    at_most = measure.at_most
    return {r for r in out if at_most(measure(r), x)}


def exhaustive_range(x, functions, measure, levels):
    """The numbers of complexity up to x after levels operations (an
    integer, or inf for the invariant range), as a set."""
    values = Values()
    n = measure.seeds(x)
    numbers = [Integer(k) for k in range(1, n + 1)]
    level = 0
    current = None
    while level < levels:
        result = one_level(numbers, functions, measure, values, x)
        level += 1
        if result == current:
            break
        current = result
        numbers = list(result)
    return current, values
