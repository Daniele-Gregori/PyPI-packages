"""Tests for the complexity-range package.

TestDefinition compares the range with its literal definition: every
combining function over every operand and every pair of operands,
without any early stop, each result measured with leaf_complexity, and
then the bound. TestReference compares it with lists computed
independently of this implementation, which are kept in
reference_results.json. The remaining classes cover the examples, the
four measures, the combining functions, the two orders, a function
given as measure and the input.
"""

import json
from fractions import Fraction
from math import inf, log2
from pathlib import Path

import pytest
from sympy import (E, Integer, Mul, Pow, Rational, S, Symbol, exp, factorint,
                   log, sqrt, sympify)
from sympy.core.numbers import NumberSymbol

from leaf_complexity import leaf_complexity

import complexity_range as package
from complexity_range import complexity_range

REFERENCE = json.loads(
    (Path(__file__).parent / "reference_results.json").read_text())["cases"]

MEASURES = ["leaf_product", "leaf_sum", "leaf_log_product", "leaf_log_sum"]

DEFAULT = ["identity", "minus", "reciprocal", "sqrt", "plus", "times",
           "divide"]

ALL = ["identity", "minus", "reciprocal", "exp", "log", "sqrt", "log2",
       "plus", "times", "divide", "surd"]

def measure(name, weight):
    """One of the four measures, written with leaf_complexity."""
    def weigh(symbol):
        return symbol if isinstance(symbol, NumberSymbol) else weight

    def binary(leaf):
        return log2(abs(leaf)) if leaf else -inf

    def times(total, leaf):
        return total * leaf

    def plus(total, leaf):
        return total + leaf

    if name == "leaf_product":
        return lambda e: leaf_complexity(e, abs, times, symbol_weights=weigh)
    if name == "leaf_sum":
        return lambda e: leaf_complexity(
            e, abs, plus, symbol_weights=weigh) - 1
    if name == "leaf_log_product":
        return lambda e: leaf_complexity(
            e, binary, times, symbol_weights=weigh)
    return lambda e: leaf_complexity(e, binary, plus, symbol_weights=weigh) - 1


def surd(a, m):
    """a**(1/m) as a product of powers of the primes of a: SymPy takes
    out the integers and joins the primes with the same exponent."""
    return Mul(*(Pow(Integer(p), Rational(e, m))
                 for p, e in factorint(int(a)).items()))


def binary_log(a):
    k = int(a).bit_length() - 1
    return Integer(k) if a == 2 ** k else log(a) / log(Integer(2))


ONE = {"identity": lambda a: a, "minus": lambda a: -a,
       "reciprocal": lambda a: 1 / a, "exp": exp, "log": log, "sqrt": sqrt,
       "log2": binary_log}

TWO = {"plus": lambda a, b: a + b, "times": lambda a, b: a * b,
       "divide": lambda a, b: a / b, "surd": surd}


def definition(x, cf, functions=DEFAULT):
    """The range by its literal definition, as {number: complexity}."""
    operands = [Integer(a) for a in range(1, int(x // 1) + 1)]
    results = {S.Zero}
    for name in functions:
        if name in ONE:
            results.update(ONE[name](a) for a in operands)
        else:
            results.update(TWO[name](a, b) for a in operands for b in operands)
    values = {e: cf(e) for e in results}
    return {e: values[e] for e in results if values[e] <= x}


def place(expr):
    """The order among numbers of the same complexity: the rational
    numbers by value, then the roots (by their powers from the largest
    radicand, and then by coefficient), the powers of e and the
    logarithms."""
    if expr.is_Rational:
        return (0, Fraction(int(expr.p), int(expr.q)))
    if expr is E or expr.func is exp:
        return (2, 1 if expr is E else int(expr.args[0]))
    if expr.has(log):
        argument = max(int(a.args[0]) for a in expr.atoms(log))
        return (3, argument, expr.func is not log)
    coefficient, radical = expr.as_coeff_Mul()
    powers = sorted(((int(p.base), Fraction(int(p.exp.p), int(p.exp.q)))
                     for p in Mul.make_args(radical)), reverse=True)
    return (1, tuple(powers), int(coefficient))


def by_complexity(numbers):
    return sorted(numbers, key=lambda e: (numbers[e], place(e)))


def parse(strings):
    return [sympify(s) for s in strings]


def real(string):
    if "/" in string:
        return Fraction(string)
    return float(string) if "." in string else int(string)


# ===========================================================================
# Examples
# ===========================================================================

class TestExamples:
    def test_range_6(self):
        assert complexity_range(6) == [
            0, -1, 1, -2, 2, -3, 3, -4, Rational(1, 2), 4, -5, 5, -6,
            Rational(1, 3), 6]

    def test_range_16(self):
        result = complexity_range(16)
        assert len(result) == 43
        assert result[-6:] == [-15, 15, -16, Rational(1, 8), 16, sqrt(2)]

    def test_sorted_by_value(self):
        assert complexity_range(6, sort_by="value") == [
            -6, -5, -4, -3, -2, -1, 0, Rational(1, 3), Rational(1, 2), 1, 2,
            3, 4, 5, 6]

    def test_leaf_sum(self):
        assert complexity_range(6, "leaf_sum", symbol_weight=1) == [
            0, -1, 1, -2, 2, -3, 3, -4, Rational(1, 2), 4, -5,
            Rational(1, 3), 5, -6, Rational(1, 4), Rational(2, 3),
            Rational(3, 2), 6]

    def test_leaf_log_sum(self):
        assert complexity_range(3, "leaf_log_sum") == [
            0, -1, 1, -2, 2, -3, 3, Rational(1, 2), 4, 5, Rational(1, 3), 6]

    def test_leaf_log_product(self):
        assert complexity_range(4, "leaf_log_product") == [
            0, -1, Rational(1, 4), Rational(1, 3), Rational(1, 2), 1,
            sqrt(2), sqrt(3), -2, 2, -3, Rational(2, 3), Rational(3, 2), 3,
            -4, 4, 5, 6, 7, 8, Rational(3, 4), Rational(4, 3), 9, 12, 16]

    def test_all_functions(self):
        result = complexity_range(20, combining_functions="all")
        assert result[-8:] == [
            -19, 19, -20, Rational(1, 10), Rational(2, 5), Rational(5, 2),
            20, log(10)]

    def test_some_functions(self):
        assert complexity_range(
            8, combining_functions=["identity", "sqrt"]) == [
            0, 1, 2, 3, 4, 5, 6, 7, 8]

    def test_function(self):
        assert complexity_range(3, lambda e: abs(float(e))) == [
            0, Rational(1, 3), Rational(1, 2), Rational(2, 3), -1, 1,
            sqrt(2), Rational(3, 2), sqrt(3), -2, 2, -3, 3]


# ===========================================================================
# The literal definition
# ===========================================================================

class TestDefinition:
    @pytest.mark.parametrize("name", ["leaf_product", "leaf_sum"])
    @pytest.mark.parametrize("weight", [1, 2, 3, Fraction(3, 2)])
    @pytest.mark.parametrize(
        "x", list(range(2, 31)) + [40, 6.5, 17.99, Fraction(13, 2)])
    def test_default_functions(self, name, weight, x):
        """Nothing within the bound is missing, nothing exceeds it, and
        the order is by complexity."""
        result = complexity_range(x, name, symbol_weight=weight)
        assert result == by_complexity(definition(x, measure(name, weight)))

    @pytest.mark.parametrize("name", ["leaf_log_product", "leaf_log_sum"])
    @pytest.mark.parametrize("weight", [1, 2, 3, Fraction(3, 2)])
    @pytest.mark.parametrize("x", list(range(2, 17)) + [20, 2.5, 3.1, 7.3])
    def test_default_functions_logarithmic(self, name, weight, x):
        """The same numbers; the complexities are floats, which are
        compared up to rounding."""
        result = complexity_range(x, name, symbol_weight=weight)
        expected = definition(x, measure(name, weight))
        assert set(result) == set(expected)
        assert len(result) == len(expected)
        values = [expected[e] for e in result]
        assert all(a <= b + 1e-9 for a, b in zip(values, values[1:]))

    @pytest.mark.parametrize("name", ["leaf_product", "leaf_sum"])
    @pytest.mark.parametrize("weight", [1, 2, Fraction(3, 2)])
    @pytest.mark.parametrize("x", [2, 3, 5, 8, 12, 16, 20, 7.3])
    def test_all_functions(self, name, weight, x):
        result = complexity_range(
            x, name, symbol_weight=weight, combining_functions="all")
        assert result == by_complexity(
            definition(x, measure(name, weight), ALL))

    @pytest.mark.parametrize("name", ["leaf_log_product", "leaf_log_sum"])
    @pytest.mark.parametrize("weight", [1, 2, Fraction(3, 2)])
    @pytest.mark.parametrize("x", [2, 3, 5, 8, 12, 3.1])
    def test_all_functions_logarithmic(self, name, weight, x):
        result = complexity_range(
            x, name, symbol_weight=weight, combining_functions="all")
        expected = definition(x, measure(name, weight), ALL)
        assert set(result) == set(expected)
        assert len(result) == len(expected)

    @pytest.mark.parametrize("name", MEASURES)
    @pytest.mark.parametrize("function", ALL)
    @pytest.mark.parametrize("x", [3, 6, 10])
    def test_one_function(self, name, function, x):
        """Also without "identity" the integers that a function gives
        are in the range."""
        for weight in (1, 2, 3):
            result = complexity_range(x, name, symbol_weight=weight,
                                      combining_functions=[function])
            expected = definition(x, measure(name, weight), [function])
            assert set(result) == set(expected)

    @pytest.mark.parametrize("name", MEASURES)
    @pytest.mark.parametrize("functions", [
        ["plus", "times"], ["exp", "log"], ["divide", "minus"],
        ["sqrt", "surd", "log2"], ["identity", "plus", "times"],
        ["reciprocal", "surd", "exp"], ["log2", "divide", "times", "sqrt"]])
    @pytest.mark.parametrize("x", [3, 3.1, 6, 13])
    def test_some_functions(self, name, functions, x):
        result = complexity_range(x, name, combining_functions=functions)
        expected = definition(x, measure(name, 2), functions)
        assert set(result) == set(expected)

    @pytest.mark.parametrize("name", MEASURES)
    @pytest.mark.parametrize("weight", [Fraction(1, 2), 0.75, 5, 2.5])
    @pytest.mark.parametrize("x", [2, 4, 9, 14])
    def test_other_weights(self, name, weight, x):
        result = complexity_range(
            x, name, symbol_weight=weight, combining_functions="all")
        expected = definition(x, measure(name, weight), ALL)
        assert set(result) == set(expected)

    @pytest.mark.parametrize("name", MEASURES)
    @pytest.mark.parametrize("x", [5, 12, 30])
    def test_sorted_by_value(self, name, x):
        """The same numbers, in increasing order."""
        result = complexity_range(x, name, sort_by="value")
        assert result == sorted(definition(x, measure(name, 2)))


# ===========================================================================
# Lists computed independently of this implementation
# ===========================================================================

class TestReference:
    @pytest.mark.parametrize("case", REFERENCE, ids=lambda case: "-".join(
        (case["complexity_function"], case["combining_functions"],
         case["symbol_weight"], case["x"])))
    def test_reference(self, case):
        """The same numbers; in the same order too when the complexities
        are exact."""
        name = case["complexity_function"]
        functions = (None if case["combining_functions"] == "default"
                     else "all")
        result = complexity_range(
            real(case["x"]), name, symbol_weight=real(case["symbol_weight"]),
            combining_functions=functions)
        expected = parse(case["numbers"])
        assert len(expected) == len(set(expected))
        if name in ("leaf_product", "leaf_sum"):
            assert result == expected
        else:
            assert set(result) == set(expected)
            assert len(result) == len(expected)


# ===========================================================================
# The four measures
# ===========================================================================

class TestMeasures:
    def first(self, expr, name, weight):
        """The first integer bound whose range has the number."""
        return next(
            x for x in range(2, 250)
            if expr in complexity_range(x, name, symbol_weight=weight,
                                        combining_functions="all"))

    @pytest.mark.parametrize("weight", [1, 2, 3])
    def test_leaf_product(self, weight):
        """p/q -> w*p*q, sqrt(s) -> 2*w**2*s, k*sqrt(s) -> 2*w**3*k*s,
        log(a) -> w*a"""
        w = weight
        assert self.first(Rational(2, 3), "leaf_product", w) == 6 * w
        assert self.first(sqrt(3), "leaf_product", w) == 6 * w ** 2
        assert self.first(2 * sqrt(2), "leaf_product", w) == 8 * w ** 3
        assert self.first(log(5), "leaf_product", w) == 5 * w

    @pytest.mark.parametrize("weight", [1, 2, 3])
    def test_leaf_sum(self, weight):
        """p/q -> w + p + q, sqrt(s) -> 2*w + s + 3,
        k*sqrt(s) -> 3*w + k + s + 3, log(a) -> w + a"""
        w = weight
        assert self.first(Rational(2, 3), "leaf_sum", w) == w + 5
        assert self.first(sqrt(3), "leaf_sum", w) == 2 * w + 6
        assert self.first(2 * sqrt(2), "leaf_sum", w) == 3 * w + 7
        assert self.first(log(5), "leaf_sum", w) == w + 5

    def test_integers(self):
        """An integer n has complexity |n|, or log2|n|: the integers of
        the range reach x, or 2*x with the sums and x**2 with the
        products."""
        for name in ("leaf_product", "leaf_sum"):
            integers = [e for e in complexity_range(12, name) if e.is_Integer]
            assert sorted(integers) == list(range(-12, 13))
        for name in ("leaf_log_product", "leaf_log_sum"):
            result = complexity_range(12, name)
            assert max(result) == 144
            assert min(result) == -12
            assert max(complexity_range(
                12, name, combining_functions=["identity", "plus"])) == 24

    def test_leaf_log_sum_is_the_logarithm_of_leaf_product(self):
        """The same numbers as "leaf_product" up to 2**x, among those
        of the operands up to x."""
        for x in (3, 4, 5, 6):
            wide = set(complexity_range(2 ** x, combining_functions=["divide"]))
            narrow = set(complexity_range(
                x, "leaf_log_sum", combining_functions=["divide"]))
            operands = {Rational(p, q) for p in range(1, x + 1)
                        for q in range(1, x + 1)} | {S.Zero}
            assert narrow == wide & operands

    def test_leaf_log_product_is_zero_on_a_leaf_one(self):
        """A number with a leaf 1 has complexity 0: the reciprocals and
        the square roots of all the operands are in the range."""
        result = complexity_range(9, "leaf_log_product", symbol_weight=7)
        assert {Rational(1, q) for q in range(1, 10)} <= set(result)
        assert {sqrt(a) for a in range(1, 10)} <= set(result)
        assert Rational(8, 9) not in result

    @pytest.mark.parametrize("name", MEASURES)
    def test_zero_is_always_there(self, name):
        for functions in (None, "all", ["sqrt"], ["exp"]):
            result = complexity_range(5, name, combining_functions=functions)
            assert result[0] == 0

    @pytest.mark.parametrize("name", MEASURES)
    @pytest.mark.parametrize("x", [7, 20])
    def test_no_duplicates(self, name, x):
        result = complexity_range(x, name, combining_functions="all")
        assert len(set(result)) == len(result)
        assert all(e.is_number for e in result)

    def test_larger_weight_smaller_range(self):
        sizes = [len(complexity_range(60, symbol_weight=w))
                 for w in (1, 2, 3, 5)]
        assert sizes == sorted(sizes, reverse=True)
        assert len(set(sizes)) == 4

    @pytest.mark.parametrize("name", MEASURES)
    def test_bound(self, name):
        cf = measure(name, 2)
        result = complexity_range(15, name, combining_functions="all")
        assert all(cf(e) <= 15 for e in result)

    def test_large_bound(self):
        result = complexity_range(300)
        values = [measure("leaf_product", 2)(e) for e in result]
        assert len(result) == 1069
        assert values == sorted(values)
        assert values[-1] <= 300


# ===========================================================================
# The combining functions
# ===========================================================================

class TestCombiningFunctions:
    def test_default(self):
        assert complexity_range(30, combining_functions=DEFAULT) == \
            complexity_range(30)
        assert complexity_range(30, combining_functions=None) == \
            complexity_range(30)

    def test_all(self):
        assert complexity_range(30, combining_functions=ALL) == \
            complexity_range(30, combining_functions="all")

    def test_order_and_repetitions_do_not_matter(self):
        assert complexity_range(
            20, combining_functions=["divide", "sqrt", "minus", "sqrt"]) == \
            complexity_range(20, combining_functions=("minus", "sqrt", "divide"))

    def test_one_name(self):
        assert complexity_range(20, combining_functions="divide") == \
            complexity_range(20, combining_functions=["divide"])

    def test_union(self):
        """The range of some functions is the union of their ranges."""
        union = set()
        for function in ALL:
            union.update(complexity_range(40, combining_functions=[function]))
        assert union == set(complexity_range(40, combining_functions="all"))

    def test_irrational_numbers(self):
        result = complexity_range(20, combining_functions="all")
        assert [e for e in result if not e.is_Rational] == [
            E, log(2), log(3), log(4), log(5), exp(2), log(6), log(7),
            sqrt(2), log(8), exp(3), log(9), log(10)]

    def test_roots(self):
        """A root is a product of powers of coprime integers, one for
        each exponent."""
        result = complexity_range(
            130, combining_functions=["surd"], symbol_weight=1)
        assert Mul(Pow(2, Rational(2, 3)), Pow(3, Rational(1, 3))) in result
        assert Pow(12, Rational(1, 3)) not in result
        assert Pow(6, Rational(1, 3)) in result
        assert 2 * Pow(2, Rational(1, 3)) in result

    def test_sqrt_is_in_surd(self):
        roots = set(complexity_range(60, combining_functions=["sqrt"]))
        assert roots <= set(complexity_range(60, combining_functions=["surd"]))

    def test_binary_logarithm(self):
        result = complexity_range(
            48, combining_functions=["log2"], symbol_weight=1)
        assert log(3) / log(2) in result
        assert [e for e in result if e.is_Integer] == [0, 1, 2, 3, 4, 5]

    @pytest.mark.parametrize("functions", [
        "none", ["identity", "subtract"], [1, 2], 5, [["sqrt"]]])
    def test_invalid(self, functions):
        with pytest.raises(ValueError):
            complexity_range(6, combining_functions=functions)


# ===========================================================================
# The order
# ===========================================================================

class TestSortBy:
    @pytest.mark.parametrize("name", MEASURES)
    @pytest.mark.parametrize("x", [6, 12, 33])
    def test_same_numbers(self, name, x):
        assert set(complexity_range(
            x, name, sort_by="value", combining_functions="all")) == set(
            complexity_range(x, name, combining_functions="all"))

    @pytest.mark.parametrize("name", MEASURES)
    @pytest.mark.parametrize("x", [6, 12, 33])
    def test_increasing(self, name, x):
        result = complexity_range(
            x, name, sort_by="value", combining_functions="all")
        assert all(a < b for a, b in zip(result, result[1:]))

    def test_square_roots_among_fractions(self):
        """sqrt(2) lies between 1 and 3/2 in the range up to 16."""
        result = complexity_range(16, sort_by="value")
        i = result.index(sqrt(2))
        assert result[i - 1:i + 2] == [1, sqrt(2), Rational(3, 2)]

    def test_zero_is_first(self):
        """With the logarithmic measures 0 has complexity -infinity."""
        for name in ("leaf_log_product", "leaf_log_sum"):
            assert complexity_range(9, name)[0] == 0

    def test_positional(self):
        assert complexity_range(9, "leaf_sum", "value") == complexity_range(
            9, complexity_function="leaf_sum", sort_by="value")

    def test_default_is_complexity(self):
        assert complexity_range(9, sort_by="complexity") == complexity_range(9)

    @pytest.mark.parametrize("sort_by", ["size", "Value", None, 1])
    def test_invalid(self, sort_by):
        with pytest.raises(ValueError):
            complexity_range(6, sort_by=sort_by)


# ===========================================================================
# A function as measure
# ===========================================================================

def absolute_value(expr):
    return abs(float(expr))


def proper_leaves(expr):
    return leaf_complexity(expr, heads=False)


def bits(expr):
    """A leaf complexity with the binary logarithm of each integer."""
    return leaf_complexity(expr, lambda v: log2(abs(v)) if v else 0)


FUNCTIONS = {"absolute_value": absolute_value,
             "proper_leaves": proper_leaves, "bits": bits}


class TestFunction:
    @pytest.mark.parametrize("name", list(FUNCTIONS))
    @pytest.mark.parametrize("x", [2, 3, 4, 5, 6, 7.5, 12])
    def test_definition(self, name, x):
        cf = FUNCTIONS[name]
        result = complexity_range(x, cf)
        assert result == by_complexity(definition(x, cf))

    @pytest.mark.parametrize("name", list(FUNCTIONS))
    @pytest.mark.parametrize("x", [3, 6, 9])
    def test_all_functions(self, name, x):
        cf = FUNCTIONS[name]
        result = complexity_range(x, cf, combining_functions="all")
        assert set(result) == set(definition(x, cf, ALL))

    @pytest.mark.parametrize("name", ["leaf_product", "leaf_sum"])
    @pytest.mark.parametrize("x", [5, 12, 20])
    def test_same_as_the_named_measures(self, name, x):
        for weight in (1, 2, 3):
            assert complexity_range(
                x, measure(name, weight), combining_functions="all"
            ) == complexity_range(
                x, name, symbol_weight=weight, combining_functions="all")

    def test_leaf_complexity_minus_one(self):
        """The leaf complexity minus 1 is "leaf_sum" with weight 1."""
        for x in (6, 15, 30):
            assert complexity_range(
                x, lambda e: leaf_complexity(e) - 1) == complexity_range(
                x, "leaf_sum", symbol_weight=1)

    def test_not_monotonic(self):
        """The function is called on every result: it does not have to
        grow with the numbers."""
        def distance(expr):
            return abs(float(expr) - 4)

        result = complexity_range(6, distance)
        assert result == by_complexity(definition(6, distance))
        assert result[:3] == [4, 3, 5]
        assert min(result) == -2 and max(result) == 10

    def test_called_once_per_number(self):
        calls = []

        def counting(expr):
            calls.append(expr)
            return leaf_complexity(expr)

        result = complexity_range(12, counting)
        assert len(set(calls)) == len(calls)
        assert set(result) <= set(calls)

    def test_symbol_weight_is_not_used(self):
        assert complexity_range(8, absolute_value, symbol_weight=5) == \
            complexity_range(8, absolute_value)

    def test_sympy_complexities(self):
        """A function may return SymPy numbers."""
        assert complexity_range(5, abs) == complexity_range(5, absolute_value)

    def test_sorted_by_value(self):
        assert complexity_range(5, bits, "value") == sorted(
            definition(5, bits))


# ===========================================================================
# Input
# ===========================================================================

class TestInput:
    def test_none_is_the_default_measure(self):
        assert complexity_range(9, complexity_function=None) == \
            complexity_range(9)
        assert complexity_range(9, "leaf_product", symbol_weight=2) == \
            complexity_range(9)

    @pytest.mark.parametrize("x", [Integer(7), 7.0, Fraction(7), Rational(7)])
    def test_integer_bound(self, x):
        assert complexity_range(x) == complexity_range(7)

    @pytest.mark.parametrize("x", [6.5, Fraction(13, 2), Rational(13, 2)])
    @pytest.mark.parametrize("name", MEASURES)
    def test_real_bound(self, x, name):
        """The operands are the integers up to x; the bound is x."""
        result = complexity_range(x, name)
        assert result == complexity_range(Fraction(13, 2), name)
        assert set(complexity_range(6, name)) <= set(result)

    def test_bound_between_integers(self):
        assert Rational(1, 3) not in complexity_range(5.9)
        assert Rational(1, 3) in complexity_range(6)
        assert E in complexity_range(2.8, combining_functions=["exp"])
        assert E not in complexity_range(2.7, combining_functions=["exp"])

    @pytest.mark.parametrize("weight", [2.0, Fraction(2), Integer(2),
                                        Rational(2)])
    def test_weight_types(self, weight):
        assert complexity_range(40, symbol_weight=weight) == \
            complexity_range(40)

    @pytest.mark.parametrize("x", ["6", None, Symbol("x"), 2 + 3j,
                                   float("inf"), float("nan")])
    def test_invalid_bound(self, x):
        with pytest.raises(TypeError):
            complexity_range(x)
        with pytest.raises(TypeError):
            complexity_range(x, absolute_value)

    @pytest.mark.parametrize("name", ["leaf", "LeafProduct", "", "value"])
    def test_invalid_measure(self, name):
        with pytest.raises(ValueError):
            complexity_range(6, name)

    @pytest.mark.parametrize("cf", [3, 2.5, ["leaf_sum"]])
    def test_invalid_complexity_function(self, cf):
        with pytest.raises(TypeError):
            complexity_range(6, cf)

    @pytest.mark.parametrize("weight", [0, -2, float("inf"), float("nan"),
                                        True])
    def test_invalid_weight(self, weight):
        with pytest.raises(ValueError):
            complexity_range(6, symbol_weight=weight)

    @pytest.mark.parametrize("weight", ["2", None, Symbol("w")])
    def test_weight_not_a_number(self, weight):
        with pytest.raises(TypeError):
            complexity_range(6, symbol_weight=weight)

    def test_options_by_keyword(self):
        with pytest.raises(TypeError):
            complexity_range(6, "leaf_sum", "value", 2)

    def test_types(self):
        result = complexity_range(8)
        assert isinstance(result, list)
        assert all(e.is_number for e in result)

    def test_version(self):
        assert package.__version__ == "0.2.0"
