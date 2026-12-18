"""Tests for the package complexity-range.

TestDefinition compares the default method with the literal definition,
written here independently of the package: every combining function on
every operand and every pair, each result measured with leaf_complexity,
level after level. TestExhaustive compares the default method with the
package's own exhaustive method on more settings, at more levels.
TestReference compares level one with lists computed independently of
this implementation, kept in reference_results.json. The other classes
cover the measures, the bounds, the order, the nesting levels and the
input.
"""

import json
import math
import operator
from fractions import Fraction
from itertools import combinations_with_replacement
from pathlib import Path

import pytest
from sympy import E, Integer, Pow, Rational, S, exp, log, sqrt, sympify
from sympy.core.numbers import NumberSymbol

from leaf_complexity import leaf_complexity

import complexity_range as package
from complexity_range import LeafMeasure, complexity_range

REFERENCE = json.loads(
    (Path(__file__).parent / "reference_results.json").read_text())["cases"]

DEFAULT = ["identity", "minus", "sqrt", "plus", "times", "divide"]
ALL = ["identity", "minus", "exp", "log", "sqrt", "log2", "cbrt", "plus",
       "times", "divide", "surd"]
CBRT = ["identity", "minus", "sqrt", "cbrt", "plus", "times", "divide"]


# ===========================================================================
# The definition, independently of the package
# ===========================================================================

def measure(name, weight):
    """A named measure, written with leaf_complexity."""
    def weigh(symbol):
        return symbol if isinstance(symbol, NumberSymbol) else weight

    def binary(leaf):
        return math.log2(abs(leaf)) if leaf else -math.inf

    if name == "leaf_product":
        return lambda e: leaf_complexity(e, abs, operator.mul,
                                         symbol_weights=weigh)
    if name == "leaf_sum":
        return lambda e: leaf_complexity(e, abs, operator.add,
                                         symbol_weights=weigh) - 1
    return lambda e: leaf_complexity(e, binary, operator.add,
                                     symbol_weights=weigh) - 1


def real_root(a, n):
    """The real n-th root of a, or None."""
    n = int(n)
    if a > 0:
        return Pow(a, Rational(1, n))
    if n % 2:
        return -Pow(-a, Rational(1, n))
    return None


def one_level(numbers, functions):
    out = {S.Zero}
    ops = [a for a in numbers if a != 0]
    for a in ops:
        if "identity" in functions:
            out.add(a)
        if "minus" in functions:
            out.add(-a)
        if "exp" in functions:
            out.add(exp(a))
        if "cbrt" in functions:
            out.add(real_root(a, 3))
        if a > 0:
            if "sqrt" in functions:
                out.add(sqrt(a))
            if "log" in functions:
                out.add(log(a))
            if "log2" in functions:
                out.add(log(a, 2))
    for a, b in combinations_with_replacement(ops, 2):
        if "plus" in functions:
            out.add(a + b)
        if "times" in functions:
            out.add(a * b)
    for a in ops:
        for b in ops:
            if "divide" in functions:
                out.add(a / b)
            if "surd" in functions and b.is_Integer:
                r = real_root(a, b)
                if r is not None:
                    out.add(r)
    return out


def definition(x, cf, functions=DEFAULT, levels=1):
    """The range by its definition, as a set."""
    n = 0
    while cf(Integer(n + 1)) <= x:
        n += 1
    numbers = [Integer(k) for k in range(1, n + 1)]
    result = None
    level = 0
    while level < levels:
        new = {e for e in one_level(numbers, functions) if cf(e) <= x + 1e-9}
        if new == result:
            break
        result = new
        numbers = list(result)
        level += 1
    return result


# ===========================================================================
# Examples
# ===========================================================================

class TestExamples:
    def test_range_6(self):
        assert complexity_range(6) == [
            0, -1, 1, -2, 2, -3, 3, -4, Rational(1, 2), 4, -5, 5, -6,
            Rational(1, 3), 6]

    def test_lower_bound(self):
        assert complexity_range(4, 6) == [
            -4, Rational(1, 2), 4, -5, 5, -6, Rational(1, 3), 6]

    def test_sorted_by_value(self):
        assert complexity_range(6, sort_by="value") == [
            -6, -5, -4, -3, -2, -1, 0, Rational(1, 3), Rational(1, 2), 1, 2,
            3, 4, 5, 6]

    def test_nesting_level(self):
        assert complexity_range(48, nesting_level=2)[-6:] == [
            -1 + sqrt(3), Integer(3) ** Rational(1, 4), sqrt(6),
            Rational(8, 3), 1 + sqrt(3), 48]

    def test_square_roots(self):
        # sqrt(2) and 16 have the same complexity: by value
        assert complexity_range(16)[-6:] == [
            -15, 15, -16, Rational(1, 8), sqrt(2), 16]

    def test_forms_are_sympy_forms(self):
        r = complexity_range(400, nesting_level=2)
        assert sqrt(2) / 2 in r            # 1/sqrt(2), as SymPy writes it
        assert 2 + 2 * sqrt(2) in r        # 2*(1 + sqrt(2)), distributed
        assert 1 / (1 + sqrt(2)) not in r  # 1 + sqrt(2) is of level two
        r = complexity_range(70, nesting_level=3)
        assert 1 / (1 + sqrt(2)) in r and -1 + sqrt(2) in r


# ===========================================================================
# The definition
# ===========================================================================

LEVEL_ONE = (
    [("leaf_product", w, x, DEFAULT) for w in (1, 2, 3, Fraction(3, 2))
     for x in (1, 2, 5, 12, 30, 64)]
    + [("leaf_product", w, x, ALL) for w in (1, 2) for x in (3, 10, 24, 40)]
    + [("leaf_sum", w, x, DEFAULT) for w in (1, 2) for x in (2, 5, 9, 14)]
    + [("leaf_sum", w, x, ALL) for w in (1, 2) for x in (4, 8, 11)]
    + [("leaf_log_sum", w, x, fs) for w in (2, 4) for x in (1, 2, 3, 4)
       for fs in (DEFAULT, ALL)])


class TestDefinition:
    @pytest.mark.parametrize("name, weight, x, functions", LEVEL_ONE)
    def test_level_one(self, name, weight, x, functions):
        cf = measure(name, weight)
        result = complexity_range(x, complexity_function=name,
                                  symbol_weight=weight,
                                  combining_functions=functions)
        assert set(result) == definition(x, cf, functions)
        assert len(result) == len(set(result))

    @pytest.mark.parametrize("name, weight, x, functions, levels", [
        ("leaf_product", 2, 20, DEFAULT, 2),
        ("leaf_product", 2, 40, DEFAULT, 2),
        ("leaf_product", 2, 16, DEFAULT, 3),
        ("leaf_product", 2, 12, DEFAULT, math.inf),
        ("leaf_product", 1, 10, DEFAULT, 2),
        ("leaf_product", 3, 30, DEFAULT, 3),
        ("leaf_product", Fraction(3, 2), 12, DEFAULT, 2),
        ("leaf_product", 2, 16, ALL, 2),
        ("leaf_product", 2, 20, ["minus", "log", "divide"], 3),
        ("leaf_product", 2, 24, ["surd", "times", "divide"], 2),
        ("leaf_sum", 2, 8, DEFAULT, 2),
        ("leaf_sum", 1, 6, DEFAULT, 3),
        ("leaf_sum", 2, 6, ALL, 2),
        ("leaf_log_sum", 2, 3, DEFAULT, 2),
        ("leaf_product", 2, 48, DEFAULT, 4),
        ("leaf_product", 2, 40, CBRT, 3),
        ("leaf_product", 2, 40, ["minus", "sqrt", "divide"], 3),
        ("leaf_sum", 2, 9, DEFAULT, 4),
    ])
    def test_nesting_levels(self, name, weight, x, functions, levels):
        cf = measure(name, weight)
        result = complexity_range(x, complexity_function=name,
                                  symbol_weight=weight,
                                  combining_functions=functions,
                                  nesting_level=levels)
        assert set(result) == definition(x, cf, functions, levels)

    def test_complexity_is_leaf_complexity(self):
        # every number of a range is within the bound by leaf_complexity
        for name, w, x in [("leaf_product", 2, 120), ("leaf_sum", 1, 12),
                           ("leaf_log_sum", 2, 6)]:
            cf = measure(name, w)
            for e in complexity_range(x, complexity_function=name,
                                      symbol_weight=w, nesting_level=2,
                                      combining_functions="all"):
                assert cf(e) <= x + 1e-9


# ===========================================================================
# The default method against the exhaustive one
# ===========================================================================

SETTINGS = [
    dict(x=60, nesting_level=2),
    dict(x=100, nesting_level=2),
    dict(x=30, nesting_level=3),
    dict(x=40, nesting_level=math.inf),
    dict(x=20, nesting_level=2, symbol_weight=1),
    dict(x=40, nesting_level=2, symbol_weight=Fraction(3, 2)),
    dict(x=60, nesting_level=3, symbol_weight=3),
    dict(x=10, nesting_level=2, complexity_function="leaf_sum"),
    dict(x=8, nesting_level=3, complexity_function="leaf_sum",
         symbol_weight=1),
    dict(x=4, nesting_level=2, complexity_function="leaf_log_sum"),
    dict(x=30, nesting_level=2, combining_functions="all"),
    dict(x=20, nesting_level=2, combining_functions="all", symbol_weight=1),
    dict(x=8, nesting_level=2, combining_functions="all",
         complexity_function="leaf_sum"),
    dict(x=40, nesting_level=3, combining_functions=["minus", "surd",
                                                      "plus"]),
    dict(x=40, nesting_level=3, combining_functions=["log", "divide"]),
    dict(x=30, nesting_level=3, combining_functions=["exp", "log", "plus",
                                                      "times"]),
    dict(x=30, nesting_level=2, combining_functions=["sqrt", "divide"]),
    dict(x=50, nesting_level=2, combining_functions=["minus", "log2",
                                                      "times", "divide"]),
    dict(x=40, nesting_level=2, combining_functions=["surd", "times",
                                                      "divide"]),
    # level two in closed form, and the monomials of square roots in
    # closed form at the next levels
    dict(x=60, nesting_level=3),
    dict(x=60, nesting_level=4),
    dict(x=48, nesting_level=math.inf),
    dict(x=16, nesting_level=3, symbol_weight=1),
    dict(x=40, nesting_level=3, symbol_weight=Fraction(3, 2)),
    dict(x=100, nesting_level=3, symbol_weight=3),
    dict(x=11, nesting_level=4, complexity_function="leaf_sum"),
    dict(x=5, nesting_level=3, complexity_function="leaf_log_sum"),
    dict(x=60, nesting_level=3, combining_functions=["minus", "sqrt",
                                                      "plus", "divide"]),
    dict(x=40, nesting_level=3, combining_functions=["minus", "log", "sqrt",
                                                      "plus", "times",
                                                      "divide"]),
    dict(x=24, nesting_level=3, combining_functions="all"),
    # two powers with the same irrational exponent: 2**E*3**E is 6**E
    dict(x=33, nesting_level=4, combining_functions=["exp", "log", "times"]),
    # the cube root
    dict(x=60, nesting_level=3, combining_functions=CBRT),
    dict(x=80, nesting_level=3, combining_functions=["minus", "cbrt", "plus",
                                                      "times", "divide"]),
    dict(x=10, nesting_level=3, combining_functions=CBRT,
         complexity_function="leaf_sum"),
]


class TestExhaustive:
    @pytest.mark.parametrize("options", SETTINGS)
    def test_same_list(self, options):
        options = dict(options)
        x = options.pop("x")
        assert complexity_range(x, **options) == complexity_range(
            x, method="exhaustive", **options)

    @pytest.mark.parametrize("options", SETTINGS[:8] + SETTINGS[19:22])
    def test_same_list_lower_bound(self, options):
        options = dict(options)
        x = options.pop("x")
        assert complexity_range(x / 2, x, **options) == complexity_range(
            x / 2, x, method="exhaustive", **options)


# ===========================================================================
# Lists computed independently
# ===========================================================================

class TestReference:
    # level one with the default functions, where the numbers are written
    # as SymPy writes them
    @pytest.mark.parametrize(
        "case", [c for c in REFERENCE
                 if c["combining_functions"] == "default"
                 and c["complexity_function"] in ("leaf_product", "leaf_sum")],
        ids=lambda c: f"{c['complexity_function']}-{c['symbol_weight']}-"
                      f"{c['x']}")
    def test_reference(self, case):
        x = Fraction(case["x"])
        w = Fraction(case["symbol_weight"])
        result = complexity_range(x, complexity_function=case[
            "complexity_function"], symbol_weight=w)
        assert set(result) == {sympify(s) for s in case["numbers"]}


# ===========================================================================
# Measures
# ===========================================================================

class TestMeasures:
    def test_log_sum_is_the_product_at_a_power_of_2(self):
        # with the operands of complexity up to x, the logarithmic sum at
        # x is the leaf product at 2**x, in the same order
        for x in (3, 5, 8):
            assert complexity_range(x, complexity_function="leaf_log_sum") \
                == complexity_range(2 ** x)
        assert set(complexity_range(4, complexity_function="leaf_log_sum",
                                    nesting_level=2)) == set(
            complexity_range(16, nesting_level=2))

    def test_operands_up_to_complexity(self):
        assert max(complexity_range(10, complexity_function="leaf_log_sum")) \
            == 1024

    @pytest.mark.parametrize("leaf_measure", [
        LeafMeasure(lambda v: v, max, 0, "max"),
        LeafMeasure(lambda v: v * v, operator.add, 0, "squares"),
        LeafMeasure(lambda v: v + 1, operator.mul, 1, "shifted product"),
    ], ids=lambda m: m.name)
    @pytest.mark.parametrize("levels", [1, 2])
    def test_leaf_measure(self, leaf_measure, levels):
        x = {"max": 6, "squares": 40, "shifted product": 60}[leaf_measure.name]
        options = dict(complexity_function=leaf_measure, nesting_level=levels,
                       symbol_weight=2)
        assert complexity_range(x, **options) == complexity_range(
            x, method="exhaustive", **options)

    def test_leaf_measure_is_leaf_complexity(self):
        squares = LeafMeasure(lambda v: v * v, operator.add, 0)

        def cf(e):
            return leaf_complexity(
                e, lambda v: abs(v) ** 2, operator.add,
                symbol_weights=lambda s: s if isinstance(s, NumberSymbol)
                else 2) - 1

        for e in complexity_range(60, complexity_function=squares,
                                  nesting_level=2, combining_functions="all"):
            assert cf(e) <= 60 + 1e-9

    def test_function_of_a_number(self):
        # any function of a number, here leaf_complexity with its defaults
        result = complexity_range(7, complexity_function=leaf_complexity,
                                  method="exhaustive", nesting_level=2)
        assert set(result) == definition(7, leaf_complexity, DEFAULT, 2)

    def test_function_needs_exhaustive(self):
        with pytest.raises(ValueError):
            complexity_range(4, complexity_function=lambda e: 1)

    def test_weight_below_one(self):
        # not monotone: the nesting levels are computed exhaustively
        r = complexity_range(6, symbol_weight=Fraction(1, 2), nesting_level=2)
        assert set(r) == definition(
            6, measure("leaf_product", Fraction(1, 2)), DEFAULT, 2)

    def test_e(self):
        r = complexity_range(10, combining_functions=["exp"])
        assert E in r and exp(2) not in r

    def test_powers_with_the_same_irrational_exponent(self):
        # 2**E and 3**E (exp(E*log(2)), exp(E*log(3))) give 6**E
        r = complexity_range(33, combining_functions=["exp", "log", "times"],
                             nesting_level=4)
        assert Integer(6) ** E in r

    def test_custom_measures_deeper(self):
        # the closed forms hold for any monotone leaf measure
        for leaf_measure, x in [(LeafMeasure(lambda v: v * v, operator.add,
                                             0), 40),
                                (LeafMeasure(lambda v: v + 1, operator.mul,
                                             1), 60)]:
            options = dict(complexity_function=leaf_measure, nesting_level=3)
            assert complexity_range(x, **options) == complexity_range(
                x, method="exhaustive", **options)


# ===========================================================================
# Nesting levels
# ===========================================================================

class TestNesting:
    def test_levels_grow(self):
        previous = set()
        for level in range(1, 5):
            r = set(complexity_range(40, nesting_level=level))
            assert previous <= r
            previous = r

    def test_invariant(self):
        r = complexity_range(40, nesting_level=math.inf)
        assert r == complexity_range(40, nesting_level=20)

    def test_infinite(self):
        with pytest.raises(ValueError):
            complexity_range(10, symbol_weight=1, nesting_level=math.inf)
        with pytest.raises(ValueError):
            complexity_range(3, complexity_function="leaf_log_sum",
                             symbol_weight=1, nesting_level=math.inf)

    def test_sum_ends_with_weight_1(self):
        r = complexity_range(5, complexity_function="leaf_sum",
                             symbol_weight=1, nesting_level=math.inf)
        assert r == complexity_range(5, complexity_function="leaf_sum",
                                     symbol_weight=1, nesting_level=30)


# ===========================================================================
# Bounds and order
# ===========================================================================

class TestBounds:
    @pytest.mark.parametrize("level", [1, 2, 3])
    @pytest.mark.parametrize("v", [0, 10, 50, 99, 100])
    def test_lower_bound(self, v, level):
        cf = measure("leaf_product", 2)
        full = complexity_range(100, nesting_level=level)
        assert complexity_range(v, 100, nesting_level=level) == [
            e for e in full if cf(e) >= v]

    def test_real_bounds(self):
        assert complexity_range(6.5) == complexity_range(6)
        assert complexity_range(Rational(13, 2)) == complexity_range(6)
        assert complexity_range(Fraction(9, 2), 6) == complexity_range(5, 6)

    def test_no_lower_bound(self):
        assert complexity_range(None, 20) == complexity_range(20)

    def test_zero(self):
        assert complexity_range(0) == [0]
        assert complexity_range(-1) == []


class TestSortBy:
    @pytest.mark.parametrize("level", [1, 2])
    def test_same_numbers(self, level):
        a = complexity_range(80, nesting_level=level)
        b = complexity_range(80, nesting_level=level, sort_by="value")
        assert set(a) == set(b) and len(a) == len(b)
        assert [float(e) for e in b] == sorted(float(e) for e in b)

    def test_complexity_order(self):
        cf = measure("leaf_product", 2)
        c = [cf(e) for e in complexity_range(200, nesting_level=2)]
        assert c == sorted(c)

    def test_ties_by_value(self):
        cf = measure("leaf_product", 2)
        r = complexity_range(200, nesting_level=2)
        for a, b in zip(r, r[1:]):
            if cf(a) == cf(b):
                assert float(a) <= float(b)


# ===========================================================================
# Input
# ===========================================================================

class TestCubeRoot:
    def test_real_cube_root(self):
        r = complexity_range(48, combining_functions=["minus", "cbrt"],
                             nesting_level=2)
        two = Integer(2) ** Rational(1, 3)
        assert two in r and -two in r
        assert all(e.is_real for e in r)

    def test_forms(self):
        r = complexity_range(400, combining_functions=["cbrt"])
        # 4**(1/3) is 2**(2/3), 12**(1/3) stays as SymPy writes them
        assert Integer(2) ** Rational(2, 3) in r
        assert Pow(12, Rational(1, 3)) in r

    def test_surd_contains_the_roots(self):
        # with "surd", "sqrt" and "cbrt" give nothing more
        for level in (1, 2):
            assert complexity_range(
                40, nesting_level=level,
                combining_functions=["minus", "surd", "times"]) == \
                complexity_range(40, nesting_level=level,
                                 combining_functions=["minus", "surd", "sqrt",
                                                      "cbrt", "times"])


class TestInput:
    def test_identity_always(self):
        assert complexity_range(10, combining_functions=["sqrt"]) == \
            complexity_range(10, combining_functions=["identity", "sqrt"])

    def test_all(self):
        assert set(complexity_range(12, combining_functions="all")) == set(
            complexity_range(12, combining_functions=ALL))

    @pytest.mark.parametrize("functions", ["sine", ["reciprocal"], 3])
    def test_invalid_functions(self, functions):
        with pytest.raises(ValueError):
            complexity_range(5, combining_functions=functions)

    @pytest.mark.parametrize("kwargs, error", [
        (dict(complexity_function="leaf_log_product"), ValueError),
        (dict(complexity_function=3), TypeError),
        (dict(symbol_weight=0), ValueError),
        (dict(symbol_weight="2"), TypeError),
        (dict(symbol_weight=True), TypeError),
        (dict(nesting_level=0), ValueError),
        (dict(nesting_level=1.5), ValueError),
        (dict(nesting_level=True), TypeError),
        (dict(sort_by="size"), ValueError),
        (dict(method="quick"), ValueError),
    ])
    def test_invalid_options(self, kwargs, error):
        with pytest.raises(error):
            complexity_range(5, **kwargs)

    @pytest.mark.parametrize("args, error", [
        ((), TypeError), ((1, 2, 3), TypeError), (("5",), TypeError),
        ((math.inf,), ValueError), ((5, None), TypeError)])
    def test_invalid_bounds(self, args, error):
        with pytest.raises(error):
            complexity_range(*args)

    def test_version(self):
        assert package.__version__ == "0.7.0"
