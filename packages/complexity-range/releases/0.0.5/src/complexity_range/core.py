"""
Core implementation of complexity_range.

A range is usually bounded by size. complexity_range(x) is bounded by
complexity instead: it combines the positive integers up to x with one
elementary operation (negation, reciprocal, square root, sum,
difference, product, quotient), keeps the results whose complexity
does not exceed x and returns them sorted by complexity.

This is a direct translation of a development draft (0.2.1) of the
Wolfram Language function ComplexityRange, by the same author. It
follows the draft loop by loop, including its stopping rule: each scan
over the integers stops, like Break[], at the first result whose
complexity exceeds x. Since an argument of higher complexity can give
a result of lower complexity (Sqrt[8] = 2 Sqrt[2] is simpler than
Sqrt[7]), a scan can stop before reaching a number that is within the
bound, which is then missing from the range.

Author: Daniele Gregori
"""

from fractions import Fraction
from math import floor

from sympy import Integer, Rational, S, sqrt

from leaf_complexity import leaf_complexity


def _leaf_complexity(expr):
    """The default complexity function.

    WL: leafComplexity = -1 + ResourceFunction["LeafComplexity"][#] &

    leaf_complexity starts its recursion from 1, so that subtracting 1
    gives complexity 0 to the number 0 and |n| to any integer n.
    """
    return leaf_complexity(expr) - 1


# The heads act on Python integers and return SymPy numbers. As in the
# draft, the "plain" heads are scanned over the whole range, while for
# the "simp" heads (the square root and the quotient) the arguments
# whose result simplifies to an integer are left out.

# heads1 = {Minus[#] &, If[# =!= 0, Divide[1, #], 0] &, Sqrt[#] &}

def _minus(a):
    return Integer(-a)


def _reciprocal(a):
    return Rational(1, a) if a != 0 else S.Zero


def _sqrt(a):
    return sqrt(Integer(a))


# heads2 = {Plus[#, #2] &, Subtract[#, #2] &, Times[#, #2] &,
#           If[#2 =!= 0, Divide[#, #2], Indeterminate] &}

def _plus(a, b):
    return Integer(a + b)


def _subtract(a, b):
    return Integer(a - b)


def _times(a, b):
    return Integer(a * b)


def _divide(a, b):
    return Rational(a, b) if b != 0 else S.NaN


# {headsPlain1, headsSimp1} = TakeDrop[heads1, 2]
# {headsPlain2, headsSimp2} = TakeDrop[heads2, 3]
_HEADS_PLAIN_1 = (_minus, _reciprocal)
_HEADS_PLAIN_2 = (_plus, _subtract, _times)


def _range_length(x):
    """The length of Range[x]: the integers from 1 to Floor[x]."""
    try:
        return max(int(floor(x)), 0)
    except (TypeError, ValueError, OverflowError):
        raise TypeError(f"x must be a finite real number, got {x!r}") from None


def _canonical_key(expr):
    """The Wolfram canonical order among the generated numbers.

    SortBy breaks the ties of the complexity by canonical order:
    rational numbers come first, by value, and then the square roots
    k*sqrt(m), by radicand m and then by coefficient k.
    """
    if expr.is_Rational:
        return (0, Fraction(expr.p, expr.q), 0)
    coefficient, root = expr.as_coeff_Mul()
    return (1, int(root.base), int(coefficient))


def complexity_range(x, complexity_function=None):
    """
    Generate the range of numbers of complexity up to x.

    Direct translation of a development draft (0.2.1) of the Wolfram
    Language function ComplexityRange. The positive integers from 1 to
    x are combined with one elementary operation: negation, reciprocal,
    square root, sum, difference, product or quotient. The results
    whose complexity does not exceed x are collected without
    duplicates and sorted by complexity.

    With the default complexity function, leaf_complexity(e) - 1, an
    integer n has complexity |n|, a fraction p/q in lowest terms
    p + q + 1, a square root sqrt(n) n + 5 and k*sqrt(m) k + m + 6.
    The range then consists of the integers from -x to x, the positive
    fractions p/q with p + q + 1 <= x, and square roots.

    Each scan over the integers stops at the first result whose
    complexity exceeds x. An argument of higher complexity can give a
    result of lower complexity, so a square root within the bound can
    be missing: complexity_range(10) stops at sqrt(6), of complexity
    11, before reaching sqrt(8) = 2*sqrt(2), of complexity 10.

    Parameters
    ----------
    x : real number
        The upper bound of the complexity. The integers combined are
        those from 1 to floor(x), like Range[x], so that the result is
        empty for x < 1.
    complexity_function : callable, optional
        The measure of complexity, like the option ComplexityFunction:
        a function of a SymPy number returning a real number. It is
        called once per distinct number generated. If None (default),
        leaf_complexity(e) - 1.

    Returns
    -------
    list of sympy numbers
        The numbers of complexity up to x, sorted by complexity. Ties
        are in the canonical order of the Wolfram Language: rational
        numbers by value, and then square roots.

    Examples
    --------
    >>> complexity_range(6)
    [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 1/3, 5, -6, 1/4, 2/3, 3/2, 6]
    >>> complexity_range(8)[-12:]
    [-7, 1/5, 7, sqrt(2), -8, 1/6, 2/5, 3/4, 4/3, 5/2, 8, sqrt(3)]
    >>> complexity_range(2, complexity_function=lambda e: abs(float(e)))
    [0, 1/2, -1, 1, sqrt(2), -2, 2]
    """
    cf = _leaf_complexity if complexity_function is None else complexity_function
    if not callable(cf):
        raise TypeError(
            f"complexity_function must be callable, got {complexity_function!r}")

    rg = range(1, _range_length(x) + 1)  # rg = Range[x]

    # basic1, the DynamicArray of the numbers found, kept without
    # duplicates (DeleteDuplicates) and with their complexity, which is
    # computed only once per distinct number generated
    basic = {}
    measured = {}

    def append(curr):
        # If[cf[curr] <= x, basic1["Append", curr], Break[]]
        try:
            complexity = measured[curr]
        except KeyError:
            complexity = measured[curr] = cf(curr)
        if complexity <= x:
            basic[curr] = complexity
            return True
        return False

    for h in _HEADS_PLAIN_1:
        for a in rg:
            if not append(h(a)):
                break

    for h in _HEADS_PLAIN_2:
        for a in rg:
            for b in rg:
                if not append(h(a, b)):
                    break

    # headsSimp1, the square root: srg = Intersection[rg, rg^2] are the
    # perfect squares and nrg = Complement[rg, srg] the other integers
    srg = {a * a for a in rg}
    nrg = [a for a in rg if a not in srg]
    for a in nrg:
        if not append(_sqrt(a)):
            break

    # headsSimp2, the quotient: srg = Intersection[rg, rg rg[[i]]] are
    # the multiples of the denominator b and nrg the other integers
    for b in rg:
        nrg = [a for a in rg if a % b != 0]
        for a in nrg:
            if not append(_divide(a, b)):
                break

    # SortBy[cf] @ DeleteDuplicates @ Normal[basic1]
    return sorted(basic, key=lambda e: (basic[e], _canonical_key(e)))
