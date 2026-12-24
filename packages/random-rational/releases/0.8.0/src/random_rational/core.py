"""
Core implementation of random_rational.

random_rational(c) gives a random rational number between 0 and 1 whose
complexity is at most c, as a fractions.Fraction. The complexity of a
rational is the product of its numerator and denominator or, with an
option, their sum. A second argument gives the numeric bounds: an upper
bound x (the result is between 1 and x) or a pair (x, y).

This is a direct translation of the Wolfram Language resource function
RandomRational (by the same author), as submitted to the Wolfram
Function Repository in December 2026, with its options
"IncludeIntegers", ComplexityFunction and PerformanceGoal. It follows
the same algorithm step by step:

- a pair of positive integers (i0, i1) is drawn within the complexity:
  i0 * i1 <= c, or i0 + i1 <= c;
- between 0 and 1 the result is the smaller over the larger;
- between two bounds the result lies between the integers start and
  start + 1, with start drawn among those within the bounds: the
  smaller of the pair is the denominator, and the numerator is drawn
  among those the larger allows. A result outside the bounds is drawn
  again.

Over many calls every rational within the complexity and the bounds is
returned, but not with a uniform numeric distribution.

Author: Daniele Gregori
"""

import math
import numbers
import random
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache

_COMPLEXITY_FUNCTIONS = ("leaf_product", "leaf_sum")
_PERFORMANCE_GOALS = ("quality", "speed")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _factorized(c):
    """The prime factors of c, each as many times as it divides c."""
    factors = []
    p = 2
    while p * p <= c:
        while c % p == 0:
            factors.append(p)
            c //= p
        p += 1
    if c > 1:
        factors.append(c)
    return tuple(factors)


@lru_cache(maxsize=None)
def _exists_rational(c, lbound, hbound, leaf_sum, include_integers):
    """Whether some rational within the bounds has complexity up to c.

    With the denominator q the numerator goes from a to b: within the
    bounds and at most m in absolute value. One of these integers is
    not a multiple of q, unless a is the only one and it is.
    """
    for q in range(1, c + 1):
        m = c - q if leaf_sum else c // q
        if m < 1:
            continue
        a = -m if lbound == -math.inf else max(math.ceil(lbound * q), -m)
        b = m if hbound == math.inf else min(math.floor(hbound * q), m)
        if a <= b and (include_integers or (q >= 2 and (a < b or a % q != 0))):
            return True
    return False


def _exact(bound):
    """A bound as an exact number: a Fraction, or plus or minus math.inf."""
    if isinstance(bound, bool):
        raise TypeError("a bound must be a real number, not a bool")
    if isinstance(bound, numbers.Rational):
        return Fraction(int(bound.numerator), int(bound.denominator))
    if isinstance(bound, Decimal):
        if bound.is_nan():
            raise ValueError("a bound cannot be NaN")
        if bound.is_infinite():
            return math.inf if bound > 0 else -math.inf
        return Fraction(bound)
    if isinstance(bound, numbers.Real):
        value = float(bound)
        if math.isnan(value):
            raise ValueError("a bound cannot be NaN")
        if math.isinf(value):
            return value
        return Fraction(value)
    raise TypeError(
        f"a bound must be a real number, not {type(bound).__name__}"
    )


def _no_rational(c, x, y):
    return ValueError(
        f"no rational with complexity up to {c} exists between {x} and {y}"
    )


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------

def _unit(c, leaf_sum, include_integers):
    """A random rational between 0 and 1 of complexity up to c."""
    randint = random.randint
    while True:
        if leaf_sum:
            i1 = 0
            while i1 == 0:
                i0 = randint(1, c)
                i1 = randint(0, c - i0)
        else:
            # i0 up to the product of prime factors of c chosen at random
            factors = _factorized(c)
            bits = random.getrandbits(len(factors))
            divisor = 1
            for p in factors:
                if not bits & 1:
                    divisor *= p
                bits >>= 1
            i0 = randint(1, divisor)
            i1 = randint(1, c // i0)

        if i0 < i1:
            return Fraction(i0, i1)
        if i0 > i1:
            return Fraction(i1, i0)
        if include_integers:
            return Fraction(randint(0, 1))


def _between(c, lbound, hbound, leaf_sum, include_integers, speed):
    """A random rational between two bounds of complexity up to c, or None.

    The result lies between the integers start and start + 1. With a
    negative start it is reflected (start becomes -start - 1 and the
    result changes sign), and with start 0 it is the fraction of the
    case between 0 and 1. A result outside the bounds is drawn again.
    None means that no such rational exists.
    """
    randint = random.randint

    # lowest and highest start within the bounds (with integers, one
    # start more where the bound itself is a result) and the complexity
    if lbound == -math.inf:
        lowest = -c
    elif include_integers and lbound > 0:
        lowest = max(math.ceil(lbound) - 1, -c)
    else:
        lowest = max(math.floor(lbound), -c)
    if hbound == math.inf:
        highest = c - 1
    elif include_integers and hbound < 0:
        highest = min(math.floor(hbound), c - 1)
    else:
        highest = min(math.ceil(hbound) - 1, c - 1)

    tries = 0
    while True:
        # after many vain attempts, check that a result exists at all
        tries += 1
        if tries == 1000 and not _exists_rational(
            c, lbound, hbound, leaf_sum, include_integers
        ):
            return None

        i0 = randint(1, c)
        if leaf_sum:
            i1 = randint(0, c - i0)
            if i1 == 0:
                continue
        else:
            i1 = randint(1, c // i0)

        # i0 becomes the denominator, i1 the bound of the numerator
        if i0 > i1:
            i0, i1 = i1, i0

        if speed:
            high = i1 // i0
            low = max(lowest, -high - 1)
            high = min(highest, high)
        else:
            low, high = lowest, highest
        if low > high:
            continue
        start = randint(low, high)

        if start < 0:
            sign = -1
            start = -start - 1
        else:
            sign = 1

        if start >= 1:
            # i1/i0 = start + (i1 - i0*start)/i0
            f = min(i1 - i0 * start, i0)
            if f < 1:
                continue
            result = Fraction(sign * (i0 * start + randint(1, f)), i0)
        elif i0 < i1:
            result = Fraction(sign * i0, i1)
        else:
            result = Fraction(sign * randint(0, 1))

        if ((include_integers or result.denominator != 1)
                and lbound <= result <= hbound):
            return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def random_rational(c, bound=None, *, include_integers=False,
                    complexity_function="leaf_product",
                    performance_goal="quality"):
    """Generate a random rational within complexity and numeric bounds.

    ``random_rational(c)`` gives a random rational between 0 and 1 with
    complexity up to ``c``; ``random_rational(c, x)`` one between 1 and
    ``x``; ``random_rational(c, (x, y))`` one between ``x`` and ``y``.
    The bounds are included.

    Parameters
    ----------
    c : int
        The complexity bound, a positive integer: a cut-off on the
        product of numerator and denominator (or on their sum).
    bound : real number or pair of real numbers, optional
        A numeric upper bound greater than 1, or a pair ``(x, y)`` of a
        lower and an upper bound with ``x < y``. A bound is an ``int``,
        a ``Fraction``, a ``Decimal`` or a ``float``, ``math.inf``
        included; a ``float`` stands for its exact binary value.
    include_integers : bool, default False
        Return also integers besides proper fractions.
    complexity_function : {"leaf_product", "leaf_sum"}
        How to compute the complexity: the product of numerator and
        denominator, or their sum.
    performance_goal : {"quality", "speed"}
        With bounds, ``"speed"`` gives results faster, with a numeric
        distribution more skewed towards the lower values.

    Returns
    -------
    fractions.Fraction
        An integer result is a ``Fraction`` with denominator 1.

    Raises
    ------
    ValueError
        If no rational with complexity up to ``c`` exists between the
        bounds, or if an argument has a value that is not allowed.
    TypeError
        If ``c`` is not an integer or a bound is not a real number.

    Examples
    --------
    The results are random; these are possible ones.

    >>> random_rational(10)                               # doctest: +SKIP
    Fraction(1, 8)
    >>> random_rational(50, 10)                           # doctest: +SKIP
    Fraction(11, 2)
    >>> random_rational(100, (-5, -4))                    # doctest: +SKIP
    Fraction(-9, 2)
    >>> random_rational(50, 10, complexity_function="leaf_sum")   # doctest: +SKIP
    Fraction(41, 5)
    """
    if isinstance(c, bool) or not isinstance(c, numbers.Integral):
        raise TypeError("the complexity c must be a positive integer")
    c = int(c)
    if c < 1:
        raise ValueError("the complexity c must be a positive integer")
    if complexity_function not in _COMPLEXITY_FUNCTIONS:
        raise ValueError(
            f"complexity_function must be one of {_COMPLEXITY_FUNCTIONS}, "
            f"not {complexity_function!r}"
        )
    if performance_goal not in _PERFORMANCE_GOALS:
        raise ValueError(
            f"performance_goal must be one of {_PERFORMANCE_GOALS}, "
            f"not {performance_goal!r}"
        )
    leaf_sum = complexity_function == "leaf_sum"
    include_integers = bool(include_integers)

    if bound is None:
        # between 0 and 1 the simplest rational is 1/2, of complexity 3
        # as a sum and 2 as a product; the integers 0 and 1 come from
        # the pair (1, 1), of complexity 2 and 1. Below these values
        # nothing can be drawn
        if c < (3 if leaf_sum else 2) - include_integers:
            raise _no_rational(c, 0, 1)
        return _unit(c, leaf_sum, include_integers)

    if isinstance(bound, (tuple, list)):
        if len(bound) != 2:
            raise ValueError("the bounds must be a pair (x, y)")
        x, y = bound
        lbound, hbound = _exact(x), _exact(y)
        if not lbound < hbound:
            raise ValueError(
                "the lower bound must be less than the upper bound"
            )
    else:
        x, y = 1, bound
        lbound, hbound = Fraction(1), _exact(y)
        if not hbound > 1:
            raise ValueError("a single bound must be greater than 1")

    result = _between(c, lbound, hbound, leaf_sum, include_integers,
                      performance_goal == "speed")
    if result is None:
        raise _no_rational(c, x, y)
    return result
