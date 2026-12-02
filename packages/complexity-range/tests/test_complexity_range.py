"""Tests for the complexity-range package.

TestDefinition compares the range with its literal definition: every
operation over every operand and every pair of operands, without any
early stop, and then the bound. TestReference compares it with lists
computed independently of this implementation, which are kept in
reference_results.json. The remaining classes cover the default
complexity, the two orders, other measures and the input.
"""

import json
from fractions import Fraction
from math import log2
from pathlib import Path

import pytest
from sympy import Integer, Rational, Symbol, sqrt, sympify

from leaf_complexity import leaf_complexity

import complexity_range as package
from complexity_range import complexity_range, core

REFERENCE = json.loads(
    (Path(__file__).parent / "reference_results.json").read_text())


def parse(strings):
    return [sympify(s) for s in strings]


def complexity(expr):
    """The default measure: the leaf complexity minus 1."""
    return leaf_complexity(expr) - 1


def doubled(expr):
    return 2 * complexity(expr)


def absolute_value(expr):
    return abs(float(expr))


def proper_leaves(expr):
    return leaf_complexity(expr, heads=False)


def bits(expr):
    """A leaf complexity with the binary logarithm of each integer."""
    return leaf_complexity(expr, lambda v: log2(abs(v)) if v else 0)


MEASURES = {
    "doubled": doubled,
    "absolute_value": absolute_value,
    "proper_leaves": proper_leaves,
    "bits": bits,
}


def place(expr):
    """The order among numbers of the same complexity: rational
    numbers by value, and then the square roots k*sqrt(s) by s."""
    if expr.is_Rational:
        return (0, Fraction(expr.p, expr.q))
    k, root = expr.as_coeff_Mul()
    return (1, int(root.base), int(k))


def definition(x, cf=complexity):
    """The range by its literal definition, as {number: complexity}.

    The operands are the positive integers of complexity up to x; no
    integer after the first one above the bound is within it.
    """
    n = 0
    while cf(Integer(n + 1)) <= x:
        n += 1
    assert all(cf(Integer(a)) > x for a in range(n + 1, 3 * n + 10))
    operands = range(1, n + 1)
    results = set()
    for a in operands:
        results.update((Integer(-a), Rational(1, a), sqrt(Integer(a))))
        for b in operands:
            results.update((Integer(a + b), Integer(a - b), Integer(a * b),
                            Rational(a, b)))
    values = {e: cf(e) for e in results}
    return {e: values[e] for e in results if values[e] <= x}


def by_complexity(numbers):
    return sorted(numbers, key=lambda e: (numbers[e], place(e)))


# ===========================================================================
# Examples
# ===========================================================================

class TestExamples:
    def test_range_6(self):
        assert complexity_range(6) == [
            0, -1, 1, -2, 2, -3, 3, -4, Rational(1, 2), 4, -5,
            Rational(1, 3), 5, -6, Rational(1, 4), Rational(2, 3),
            Rational(3, 2), 6]

    def test_range_6_complexities(self):
        assert [complexity(e) for e in complexity_range(6)] == [
            0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 6, 6]

    def test_range_10(self):
        assert complexity_range(10) == [
            0, -1, 1, -2, 2, -3, 3, -4, Rational(1, 2), 4, -5,
            Rational(1, 3), 5, -6, Rational(1, 4), Rational(2, 3),
            Rational(3, 2), 6, -7, Rational(1, 5), 7, sqrt(2), -8,
            Rational(1, 6), Rational(2, 5), Rational(3, 4), Rational(4, 3),
            Rational(5, 2), 8, sqrt(3), -9, Rational(1, 7), Rational(3, 5),
            Rational(5, 3), 9, -10, Rational(1, 8), Rational(2, 7),
            Rational(4, 5), Rational(5, 4), Rational(7, 2), 10,
            2 * sqrt(2), sqrt(5)]

    def test_range_20(self):
        result = complexity_range(20)
        assert len(result) == 156
        assert result[:10] == [0, -1, 1, -2, 2, -3, 3, -4, Rational(1, 2), 4]
        assert result[-7:] == [
            Rational(13, 6), Rational(14, 5), Rational(15, 4),
            Rational(16, 3), Rational(17, 2), 20, sqrt(15)]
        assert [e for e in result if not e.is_Rational] == [
            sqrt(2), sqrt(3), 2 * sqrt(2), sqrt(5), 3 * sqrt(2),
            2 * sqrt(3), sqrt(6), sqrt(7), 2 * sqrt(5), sqrt(10), sqrt(11),
            sqrt(13), sqrt(14), sqrt(15)]

    def test_sorted_by_value(self):
        assert complexity_range(6, sort_by="value") == [
            -6, -5, -4, -3, -2, -1, 0, Rational(1, 4), Rational(1, 3),
            Rational(1, 2), Rational(2, 3), 1, Rational(3, 2), 2, 3, 4, 5, 6]

    def test_absolute_value(self):
        assert complexity_range(3, complexity_function=absolute_value) == [
            0, Rational(1, 3), Rational(1, 2), Rational(2, 3), -1, 1,
            sqrt(2), Rational(3, 2), sqrt(3), -2, 2, -3, 3]

    def test_bits(self):
        assert complexity_range(3, complexity_function=bits) == [
            -1, 0, 1, -2, Rational(1, 2), 2, -3, Rational(1, 3), 3, -4,
            Rational(1, 4), 4, sqrt(2)]
        assert complexity_range(
            3, complexity_function=bits, sort_by="value") == [
            -4, -3, -2, -1, 0, Rational(1, 4), Rational(1, 3),
            Rational(1, 2), 1, sqrt(2), 2, 3, 4]


# ===========================================================================
# The literal definition
# ===========================================================================

class TestDefinition:
    @pytest.mark.parametrize(
        "x", list(range(0, 41)) + [50, 64, 6.5, 17.99, Fraction(13, 2)])
    def test_default(self, x):
        """Nothing within the bound is missing, nothing exceeds it, and
        the order is by complexity."""
        assert complexity_range(x) == by_complexity(definition(x))

    @pytest.mark.parametrize("name", list(MEASURES))
    @pytest.mark.parametrize("x", [0.5, 1, 2, 3, 4, 5, 6, 7.5])
    def test_measures(self, name, x):
        cf = MEASURES[name]
        result = complexity_range(x, complexity_function=cf)
        assert result == by_complexity(definition(x, cf))

    @pytest.mark.parametrize("name", ["doubled", "absolute_value",
                                      "proper_leaves"])
    @pytest.mark.parametrize("x", [12, 20, 31])
    def test_measures_larger_bounds(self, name, x):
        cf = MEASURES[name]
        result = complexity_range(x, complexity_function=cf)
        assert result == by_complexity(definition(x, cf))

    @pytest.mark.parametrize("x", [0, 1, 7, 12, 30, 6.5])
    def test_sorted_by_value(self, x):
        """The same numbers, in increasing order."""
        result = complexity_range(x, sort_by="value")
        assert result == sorted(definition(x))


# ===========================================================================
# The default range, written without measuring
# ===========================================================================

class TestDefaultRange:
    @pytest.mark.parametrize("x", list(range(0, 31)) + [47, 64, 100, 9.5])
    @pytest.mark.parametrize("sort_by", ["complexity", "value"])
    def test_same_as_measured(self, x, sort_by):
        """complexity_function=None is the leaf complexity minus 1."""
        assert complexity_range(x, sort_by=sort_by) == complexity_range(
            x, complexity_function=complexity, sort_by=sort_by)

    def test_complexities(self):
        """n -> |n|, p/q -> p + q + 1, sqrt(s) -> s + 5,
        k*sqrt(s) -> k + s + 6"""
        assert complexity(Integer(0)) == 0
        assert complexity(Integer(-7)) == 7
        assert complexity(Rational(3, 4)) == 8
        assert complexity(sqrt(7)) == 12
        assert complexity(2 * sqrt(3)) == 11

    @pytest.mark.parametrize("x", [1, 2, 7, 12, 25, 60])
    def test_bounded_and_sorted_by_complexity(self, x):
        values = [complexity(e) for e in complexity_range(x)]
        assert values == sorted(values)
        assert values[0] == 0
        assert values[-1] <= x

    @pytest.mark.parametrize("x", [1, 2, 7, 12, 25, 60])
    def test_no_duplicates(self, x):
        result = complexity_range(x)
        assert len(set(result)) == len(result)

    @pytest.mark.parametrize("x", [1, 6, 15, 30])
    def test_integers(self, x):
        """The integers of the range are those from -x to x."""
        integers = [e for e in complexity_range(x) if e.is_Integer]
        assert sorted(integers) == list(range(-x, x + 1))

    @pytest.mark.parametrize("x", [6, 15, 30])
    def test_fractions(self, x):
        """The fractions of the range are the positive p/q in lowest
        terms with p + q + 1 <= x."""
        fractions = {e for e in complexity_range(x)
                     if e.is_Rational and not e.is_Integer}
        expected = {Rational(p, q)
                    for q in range(2, x) for p in range(1, x)
                    if p % q != 0 and sum(Rational(p, q).as_numer_denom()) + 1 <= x}
        assert fractions == expected

    @pytest.mark.parametrize("x", [8, 12, 20, 30])
    def test_square_roots(self, x):
        """The square roots of the range are those of the integers up
        to x that are not perfect squares, if within the bound."""
        roots = {e for e in complexity_range(x) if not e.is_Rational}
        expected = {sqrt(n) for n in range(2, x + 1)
                    if not sqrt(n).is_Rational and complexity(sqrt(n)) <= x}
        assert roots == expected

    def test_simplified_square_roots(self):
        """sqrt(8) = 2*sqrt(2) has complexity 10: it is in the range
        from 10 on, although sqrt(6) and sqrt(7) are not yet."""
        assert complexity(2 * sqrt(2)) == 10
        assert 2 * sqrt(2) not in complexity_range(8)
        assert 2 * sqrt(2) not in complexity_range(9)
        assert 2 * sqrt(2) in complexity_range(10)
        assert sqrt(6) not in complexity_range(10)
        assert 2 * sqrt(3) in complexity_range(12)
        assert 3 * sqrt(2) in complexity_range(18)
        assert 4 * sqrt(2) in complexity_range(32)

    def test_same_complexity(self):
        """Rational numbers by value, then square roots."""
        tied = [e for e in complexity_range(12) if complexity(e) == 10]
        assert tied == [
            -10, Rational(1, 8), Rational(2, 7), Rational(4, 5),
            Rational(5, 4), Rational(7, 2), 10, 2 * sqrt(2), sqrt(5)]

    def test_types(self):
        result = complexity_range(8)
        assert isinstance(result, list)
        assert all(e.is_number for e in result)


# ===========================================================================
# Lists computed independently of this implementation
# ===========================================================================

class TestReference:
    @pytest.mark.parametrize("x", [int(k) for k in REFERENCE["default"]])
    def test_default(self, x):
        assert complexity_range(x) == parse(REFERENCE["default"][str(x)])

    @pytest.mark.parametrize("x", [6.5, Fraction(13, 2), Rational(13, 2)])
    def test_real_bound(self, x):
        assert complexity_range(x) == parse(REFERENCE["real"]["13/2"])

    @pytest.mark.parametrize("x", [-3, 0.5])
    def test_bound_below_one(self, x):
        assert REFERENCE["real"][str(x)] == []
        assert complexity_range(x) == []

    @pytest.mark.parametrize("x", [int(k) for k in REFERENCE["absolute_value"]])
    def test_absolute_value(self, x):
        result = complexity_range(x, complexity_function=absolute_value)
        assert result == parse(REFERENCE["absolute_value"][str(x)])


# ===========================================================================
# The order
# ===========================================================================

class TestSortBy:
    @pytest.mark.parametrize("x", [1, 6, 12, 20, 33])
    def test_same_numbers(self, x):
        assert set(complexity_range(x, sort_by="value")) == set(
            complexity_range(x))

    @pytest.mark.parametrize("x", [6, 12, 20, 33])
    def test_increasing(self, x):
        result = complexity_range(x, sort_by="value")
        assert all(a < b for a, b in zip(result, result[1:]))

    def test_square_roots_among_fractions(self):
        """sqrt(2) lies between 7/5 and 3/2, sqrt(3) between 5/3 and
        7/4."""
        result = complexity_range(13, sort_by="value")
        i = result.index(sqrt(2))
        assert result[i - 1:i + 2] == [Rational(7, 5), sqrt(2), Rational(3, 2)]
        j = result.index(sqrt(3))
        assert result[j - 1:j + 2] == [Rational(5, 3), sqrt(3), Rational(7, 4)]

    @pytest.mark.parametrize("name", list(MEASURES))
    def test_measures(self, name):
        cf = MEASURES[name]
        result = complexity_range(5, complexity_function=cf, sort_by="value")
        assert result == sorted(definition(5, cf))

    def test_default_is_complexity(self):
        assert complexity_range(9, sort_by="complexity") == complexity_range(9)

    @pytest.mark.parametrize("sort_by", ["size", "Value", None, 1])
    def test_invalid(self, sort_by):
        with pytest.raises(ValueError):
            complexity_range(6, sort_by=sort_by)


# ===========================================================================
# Other measures of complexity
# ===========================================================================

class TestMeasures:
    def test_operands_follow_the_complexity(self):
        """With the binary logarithm the integers up to 2**(x - 1) are
        within the bound x, with the doubled complexity those up to
        x / 2."""
        result = complexity_range(5, complexity_function=bits)
        assert max(result) == 16
        assert min(result) == -16
        result = complexity_range(12, complexity_function=doubled)
        assert max(result) == 6

    @pytest.mark.parametrize("x", [5, 12, 20, 31, 15.5])
    def test_scaling(self, x):
        """Doubling the complexity and the bound gives the same range."""
        result = complexity_range(2 * x, complexity_function=doubled)
        assert result == complexity_range(x)

    @pytest.mark.parametrize("name", list(MEASURES))
    def test_bound(self, name):
        cf = MEASURES[name]
        result = complexity_range(6, complexity_function=cf)
        assert all(cf(e) <= 6 for e in result)

    def test_proper_leaves(self):
        result = complexity_range(6, complexity_function=proper_leaves)
        assert result == [
            0, -1, 1, -2, 2, -3, Rational(1, 2), 3, -4, Rational(1, 3), 4,
            -5, Rational(1, 4), Rational(2, 3), Rational(3, 2), 5, sqrt(2)]

    def test_called_once_per_number(self):
        calls = []

        def counting(expr):
            calls.append(expr)
            return complexity(expr)

        result = complexity_range(15, complexity_function=counting)
        assert len(set(calls)) == len(calls)
        assert set(result) <= set(calls)
        # one more call at the end of each scan
        assert len(calls) <= len(result) + 2 * 15

    def test_not_growing(self, monkeypatch):
        """A complexity that never exceeds the bound on the integers
        would give an endless range."""
        monkeypatch.setattr(core, "_MAX_OPERANDS", 1000)
        with pytest.raises(ValueError, match="grow"):
            complexity_range(5, complexity_function=lambda e: 0)

    def test_complexity_of_one_above_the_bound(self):
        assert complexity_range(1.5, complexity_function=doubled) == []

    def test_sympy_complexities(self):
        """A measure may return SymPy numbers."""
        result = complexity_range(3, complexity_function=abs)
        assert result == complexity_range(
            3, complexity_function=absolute_value)


# ===========================================================================
# Input
# ===========================================================================

class TestInput:
    def test_default_is_none(self):
        assert complexity_range(9, complexity_function=None) == \
            complexity_range(9)

    def test_sympy_integer_bound(self):
        assert complexity_range(Integer(7)) == complexity_range(7)

    def test_zero(self):
        assert complexity_range(0) == []
        assert complexity_range(0, sort_by="value") == []

    def test_one(self):
        assert complexity_range(1) == [0, -1, 1]
        assert complexity_range(1, sort_by="value") == [-1, 0, 1]

    @pytest.mark.parametrize("x", ["6", None, Symbol("x"), 2 + 3j,
                                   float("inf"), float("nan")])
    def test_invalid_bound(self, x):
        with pytest.raises(TypeError):
            complexity_range(x)
        with pytest.raises(TypeError):
            complexity_range(x, complexity_function=complexity)

    def test_invalid_complexity_function(self):
        with pytest.raises(TypeError):
            complexity_range(6, complexity_function=3)

    def test_version(self):
        assert package.__version__ == "0.1.0"
