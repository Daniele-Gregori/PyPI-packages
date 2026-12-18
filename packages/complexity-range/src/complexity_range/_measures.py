"""Leaf measures of complexity on SymPy numbers.

A number is a tree of heads (Add, Mul, Pow, log, ...) and leaves
(integers, and E). A leaf measure gives each integer leaf a weight,
gives each head the weight of the symbol weight, and folds the weights
with an associative and commutative function, as the package
leaf-complexity does:

- an integer n weighs weight(|n|);
- a fraction p/q is a head with the leaves p and q;
- exp(z) is the power E**z: a head, the leaf E and z;
- E weighs weight(e).
"""

import math
import operator
from fractions import Fraction
from numbers import Real

from sympy import S
from sympy import exp as _exp

__all__ = ["LeafMeasure", "LEAF_PRODUCT", "LEAF_SUM", "LEAF_LOG_SUM"]


class LeafMeasure:
    """A leaf measure of complexity.

    Parameters
    ----------
    weight : callable
        The weight of a leaf, from its absolute value: an integer, the
        symbol weight or the number e. It must not decrease.
    combine : callable
        How two weights combine: associative, commutative and not
        decreasing in each argument, like ``operator.mul``,
        ``operator.add`` or ``max``.
    neutral : real number
        The neutral element of combine: 1 for a product, 0 for a sum.
    name : str, optional
        A name for printing.

    The fast method needs every weight of a positive integer, of the
    symbol weight and of e to be at least neutral: then a number is
    never less complex than a part of it, which is what allows to leave
    out the pairs that cannot be within the bound.
    """

    def __init__(self, weight, combine, neutral, name=None):
        if not callable(weight) or not callable(combine):
            raise TypeError("weight and combine must be callable")
        self.weight = weight
        self.combine = combine
        self.neutral = neutral
        self.name = name

    def __repr__(self):
        if self.name:
            return f"LeafMeasure({self.name!r})"
        return (f"LeafMeasure(weight={self.weight!r}, "
                f"combine={self.combine!r}, neutral={self.neutral!r})")


def _identity(v):
    return v


def _log2(v):
    if not v:
        return -math.inf
    if isinstance(v, Fraction):
        return math.log2(v.numerator) - math.log2(v.denominator)
    return math.log2(v)


LEAF_PRODUCT = LeafMeasure(_identity, operator.mul, 1, "leaf_product")
LEAF_SUM = LeafMeasure(_identity, operator.add, 0, "leaf_sum")
LEAF_LOG_SUM = LeafMeasure(_log2, operator.add, 0, "leaf_log_sum")

NAMED = {m.name: m for m in (LEAF_PRODUCT, LEAF_SUM, LEAF_LOG_SUM)}

# relative tolerance for complexities that are floats (with e, or
# logarithms): they are compared with the bounds up to rounding
_TOLERANCE = 1e-12


class Complexity:
    """A leaf measure with its symbol weight: the complexity of SymPy
    numbers, cached."""

    def __init__(self, measure, symbol_weight):
        self.measure = measure
        self.f = measure.weight
        self.g = measure.combine
        self.unit = measure.neutral
        self.w = symbol_weight
        self.h = self.f(symbol_weight)
        self.e = self.f(math.e)
        self.cache = {}
        self.product = measure is LEAF_PRODUCT
        self.sum = measure is LEAF_SUM

    # -- measuring --------------------------------------------------------

    def __call__(self, x):
        """The complexity of x, kept: for the numbers of the range."""
        c = self.cache.get(x)
        if c is None:
            c = self.cache[x] = self._measure(x, self)
        return c

    def once(self, x):
        """The complexity of x, not kept: for the results that are measured
        and then thrown away unless they are new. Its parts that are kept
        (the numbers of the range) are read from the cache."""
        c = self.cache.get(x)
        if c is None:
            c = self._measure(x, self.once)
        return c

    def _measure(self, x, part):
        f, g = self.f, self.g
        if x.is_Rational:
            if x.q == 1:
                return f(abs(int(x.p)))
            return g(g(self.h, f(abs(int(x.p)))), f(int(x.q)))
        if isinstance(x, _exp):
            return g(g(self.h, self.e), part(x.args[0]))
        args = x.args
        if not args:
            if x is S.Exp1:
                return self.e
            raise ValueError(f"no complexity for the leaf {x!r}")
        c = self.h
        for a in args:
            c = g(c, part(a))
        return c

    def integer(self, n):
        return self.f(abs(n))

    def rational(self, p, q=1):
        """The complexity of p/q in lowest terms, q > 0."""
        if q == 1:
            return self.f(abs(p))
        return self.g(self.g(self.h, self.f(abs(p))), self.f(q))

    def fold(self, values, start=None):
        c = self.unit if start is None else start
        g = self.g
        for v in values:
            c = g(c, v)
        return c

    # -- properties -------------------------------------------------------

    def monotone(self):
        """Whether no weight is below neutral: then a part of a number is
        never more complex than the number."""
        try:
            return (self.h >= self.unit and self.e >= self.unit
                    and self.f(1) >= self.unit)
        except TypeError:
            return False

    def endless(self):
        """Whether a head and a leaf 1 cost nothing, so that the numbers
        within a bound can be infinitely many: 1 + 1/(1 + 1/(1 + ...))."""
        try:
            return self.h <= self.unit and self.f(1) <= self.unit
        except TypeError:
            return False

    # -- comparing ----------------------------------------------------------

    @staticmethod
    def at_most(c, x):
        if isinstance(c, float) or isinstance(x, float):
            return c <= x + _TOLERANCE * abs(x) if math.isfinite(x) else c <= x
        return c <= x

    @staticmethod
    def at_least(c, v):
        if isinstance(c, float) or isinstance(v, float):
            return c >= v - _TOLERANCE * abs(v) if math.isfinite(v) else c >= v
        return c >= v

    def seeds(self, x):
        """The largest n such that every integer from 1 to n has
        complexity up to x (the weights do not decrease)."""
        if not self.at_most(self.integer(1), x):
            return 0
        lo, hi = 1, 2
        while self.at_most(self.integer(hi), x):
            lo, hi = hi, 2 * hi
            if hi > 1 << 62:
                raise ValueError(
                    "the integers of complexity up to x are too many")
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.at_most(self.integer(mid), x):
                lo = mid
            else:
                hi = mid
        return lo


class BlackBox:
    """A function of a SymPy number used as complexity: only the
    exhaustive method can use it."""

    def __init__(self, function):
        self.function = function
        self.cache = {}

    def __call__(self, x):
        c = self.cache.get(x)
        if c is None:
            c = self.cache[x] = self.function(x)
        return c

    def once(self, x):
        c = self.cache.get(x)
        return self.function(x) if c is None else c

    at_most = staticmethod(Complexity.at_most)
    at_least = staticmethod(Complexity.at_least)

    def seeds(self, x, limit=10**6):
        from sympy import Integer
        n = 0
        while self.at_most(self(Integer(n + 1)), x):
            n += 1
            if n >= limit:
                raise ValueError(
                    "more than a million integers have complexity up to x")
        return n

    def monotone(self):
        return False

    def endless(self):
        return False


def as_real(value, name):
    """A real number as an int, a Fraction or a float."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    if isinstance(value, (int, Fraction)):
        return value
    if isinstance(value, float):
        return value
    if getattr(value, "is_Rational", False):
        return Fraction(int(value.p), int(value.q))
    if isinstance(value, Real):
        return float(value)
    if getattr(value, "is_real", False) and getattr(value, "is_number", False):
        return float(value)
    raise TypeError(f"{name} must be a real number, got {value!r}")
