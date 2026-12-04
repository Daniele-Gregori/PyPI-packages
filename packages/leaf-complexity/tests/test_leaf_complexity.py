"""Tests for the leaf-complexity package.

The TestBasicExamples, TestScope, TestCustomWrapping, TestHeadsOption,
TestDecomposedHeadsOption, TestSymbolWeightsOption, TestApplications,
TestPropertiesAndRelations and TestNeatExamples classes translate, one
by one, the examples of the original Wolfram Language LeafComplexity
1.1.0 definition notebook; the expected values are the ones recorded
there. The remaining classes add Heads -> False variants, edge cases
and Python-specific coverage, whose expected values were computed with
the original Wolfram Language definitions.
"""

import pytest
from fractions import Fraction

import sympy
from sympy import (
    Abs, Add, E, Function, I, Mod, Mul, Pow, Rational, S, Symbol, atan,
    csch, exp, log, nan, oo, pi, simplify, sin, sqrt, symbols, zoo,
)

from leaf_complexity import leaf_complexity

x, y, a, b, c = symbols("x y a b c")


# ===========================================================================
# Wolfram Language notebook — Basic Examples
# ===========================================================================

class TestBasicExamples:
    def test_same_leaf_count_different_complexity(self):
        """Expressions with the same LeafCount may have different total
        over their leaves. WL: LeafComplexity[x + 2] == 5,
        LeafComplexity[x + 10] == 13."""
        assert leaf_complexity(x + 2) == 5
        assert leaf_complexity(x + 10) == 13

    def test_custom_function_log10(self):
        """WL: LeafComplexity[x + 1000000, Log10] == 7"""
        assert leaf_complexity(x + 1000000, lambda v: log(v, 10)) == 7


# ===========================================================================
# Wolfram Language notebook — Scope
# ===========================================================================

class TestScope:
    def test_rational_expression(self):
        """WL: LeafComplexity[(x + 2)/(y - 2)] == 12"""
        assert leaf_complexity((x + 2) / (y - 2)) == 12

    def test_algebraic_expression(self):
        """WL: LeafComplexity[(Sqrt[x] - 1)/(y^(1/5) + 2)] == 24"""
        expr = (sqrt(x) - 1) / (y**Rational(1, 5) + 2)
        assert leaf_complexity(expr) == 24

    def test_complex_expression(self):
        """WL: LeafComplexity[(x + I)/(x - 2 - 2 I) - 4 I/x^2] == 26"""
        expr = (x + I) / (x - 2 - 2 * I) - 4 * I / x**2
        assert leaf_complexity(expr) == 26

    def test_floats(self):
        """WL: LeafComplexity[1.5 x^2 + 1.1 Log[y]] == 12.6"""
        expr = 1.5 * x**2 + 1.1 * log(y)
        assert leaf_complexity(expr) == pytest.approx(12.6)

    def test_symbolic_constants(self):
        """WL: LeafComplexity[E^x + Pi^2] == 7 + E + Pi"""
        assert leaf_complexity(E**x + pi**2) == 7 + E + pi

    def test_nested_list(self):
        """WL: LeafComplexity[{1, 2, {4, 0, 1, {0, 6, 3, 4, {2, 3, 0},
        {5, 2, 0}, 1}, 0}}] == 40"""
        expr = [1, 2, [4, 0, 1, [0, 6, 3, 4, [2, 3, 0], [5, 2, 0], 1], 0]]
        assert leaf_complexity(expr) == 40

    def test_nested_association(self):
        """WL: LeafComplexity[<|a -> {2, 3}, b -> <|{0, 1} -> <|gamma
        -> 20, delta -> 40|>, {-1, -2} -> 50|>|>] == 120 (values only)"""
        expr = {
            "a": [2, 3],
            "b": {(0, 1): {"gamma": 20, "delta": 40}, (-1, -2): 50},
        }
        assert leaf_complexity(expr) == 120

    def test_custom_function_abs_log(self):
        """WL: LeafComplexity[Exp[-Exp[-Exp[x]]], Abs@Log[#]&]
        == 4 + 2 Pi"""
        expr = exp(-exp(-exp(x)))
        assert leaf_complexity(expr, lambda v: Abs(log(v))) == 4 + 2 * pi

    def test_custom_function_mod(self):
        """WL: LeafComplexity[{a[2], a[E], a[4], a[8], a[E^2], a[16]},
        If[Mod[#, 2] =!= 0, 0, Log2[#]]&] == 12"""
        func = Function("a")
        expr = [func(2), func(E), func(4), func(8), func(E**2), func(16)]

        def f(v):
            return log(v, 2) if Mod(v, 2) == 0 else 0

        assert leaf_complexity(expr, f) == 12


# ===========================================================================
# Wolfram Language notebook — Scope: custom wrapping over Range[5]
# ===========================================================================

class TestCustomWrapping:
    RANGE = [1, 2, 3, 4, 5]

    def test_wrapping_times(self):
        """WL: LeafComplexity[Range[5], Exp, Times] == E^16"""
        assert leaf_complexity(self.RANGE, exp, Mul) == exp(16)

    def test_wrapping_exp_of_second(self):
        """WL: LeafComplexity[Range[5], Exp[#]&, Exp[#2]&] == E^E^5"""
        result = leaf_complexity(self.RANGE, exp, lambda s, v: exp(v))
        assert result == exp(exp(5))

    def test_wrapping_exp_of_first(self):
        """WL: LeafComplexity[Range[5], Exp[#]&, Exp[#1]&]
        == E^E^E^E^E^E"""
        result = leaf_complexity(self.RANGE, exp, lambda s, v: exp(s))
        assert result == exp(exp(exp(exp(exp(E)))))

    def test_wrapping_times_proper(self):
        """WL: wrappingProperLeafTotal[Range[5], Exp, Times] == E^15
        (the List head is not wrapped)."""
        assert leaf_complexity(self.RANGE, exp, Mul, heads=False) == exp(15)

    def test_wrapping_additive_recovers_scaling(self):
        """Setting g to Plus recovers the other definitions up to two
        arguments (see the notebook Details)."""
        expr = (sqrt(x) - 1) / (y**Rational(1, 5) + 2)
        assert (leaf_complexity(expr, Abs, lambda s, v: s + v)
                == leaf_complexity(expr, Abs)
                == leaf_complexity(expr))


# ===========================================================================
# Wolfram Language notebook — Options: Heads
# ===========================================================================

class TestHeadsOption:
    def test_heads_false_basic(self):
        """WL: LeafComplexity[x + 1, Heads -> False] == 3 (vs 4)"""
        assert leaf_complexity(x + 1, heads=False) == 3
        assert leaf_complexity(x + 1) == 4

    def test_heads_false_discards_four_heads(self):
        """WL: (x + 1)/(y - 3) has LeafComplexity 8 with Heads -> False
        and 4 discarded heads (Times, Plus, Power, Plus)."""
        expr = (x + 1) / (y - 3)
        leaftot = leaf_complexity(expr, heads=False)
        assert leaftot == 8
        assert leaf_complexity(expr) - leaftot == 4


# ===========================================================================
# Wolfram Language notebook — Options: DecomposedHeads
# ===========================================================================

class TestDecomposedHeadsOption:
    def test_no_decomposition(self):
        """WL: LeafComplexity[2192/3391, "DecomposedHeads" -> None]
        == 5583/3391, LeafComplexity[2 + 3 I, "DecomposedHeads" -> None]
        == 1 + Sqrt[13]."""
        assert (leaf_complexity(Rational(2192, 3391), decomposed_heads=None)
                == Rational(5583, 3391))
        assert leaf_complexity(2 + 3 * I, decomposed_heads=None) == 1 + sqrt(13)

    def test_default_decomposition(self):
        """WL: LeafComplexity[2192/3391] == 5585,
        LeafComplexity[2 + 3 I] == 7"""
        assert leaf_complexity(Rational(2192, 3391)) == 5585
        assert leaf_complexity(2 + 3 * I) == 7

    def test_decompose_only_rational_or_complex(self):
        """WL: LeafComplexity[1/2 + I/3, "DecomposedHeads" -> Rational]
        == 1 + Sqrt[13]/6, and with "DecomposedHeads" -> Complex
        == 17/6."""
        z = Rational(1, 2) + I / 3
        assert leaf_complexity(z, decomposed_heads=Rational) == 1 + sqrt(13) / 6
        assert leaf_complexity(z, decomposed_heads=complex) == Rational(17, 6)

    def test_decompose_dict(self):
        """WL: LeafComplexity[<|a -> 2, b -> 3, c -> 4|>] == 11 (values
        only), and with "DecomposedHeads" -> Association == 17 (the full
        Normal form, a list of key-value pairs)."""
        assert leaf_complexity({a: 2, b: 3, c: 4}) == 11
        assert leaf_complexity({a: 2, b: 3, c: 4}, decomposed_heads=dict) == 17


# ===========================================================================
# Wolfram Language notebook — Options: SymbolWeights
# ===========================================================================

class TestSymbolWeightsOption:
    def test_weigh_a_head(self):
        """WL: LeafComplexity[Sin[Sin[1]], "SymbolWeights" -> {Sin -> 2}]
        == 6, against 4 by default."""
        assert leaf_complexity(sin(sin(1)), symbol_weights={sin: 2}) == 6
        assert leaf_complexity(sin(sin(1))) == 4

    def test_weigh_symbols_with_catch_all(self):
        """WL: LeafComplexity[Exp[-Exp[a + b]]/Sinh[a b], "SymbolWeights"
        -> {E -> 3, Csch -> 6, a -> 2, b -> 2, _Symbol -> 1}] == 28,
        against 13 + 2 E by default.

        WL evaluates the input to Csch[a b]/E^E^(a + b), and the weights
        refer to that form. SymPy keeps 1/sinh(a*b), so the expression
        is written here directly with csch; exp(z) is measured as the
        WL Power[E, z]."""
        expr = exp(-exp(a + b)) * csch(a * b)
        weights = {E: 3, csch: 6, a: 2, b: 2, Symbol: 1}
        assert leaf_complexity(expr, symbol_weights=weights) == 28
        assert leaf_complexity(expr) == 13 + 2 * E


# ===========================================================================
# Wolfram Language notebook — Applications
# ===========================================================================

class TestApplications:
    def test_simplify_measure(self):
        """leaf_complexity works as the measure of sympy.simplify, like
        ComplexityFunction -> LeafComplexity in WL Simplify:
        WL: Simplify[(-4 - 4 a b^2 - 2 a^2 b)/(a b),
        ComplexityFunction -> LeafComplexity] == 2 (-a - 2/(a b) - 2 b),
        with LeafComplexity 21 vs 23 of the default result."""
        expr = (-4 - 4 * a * b**2 - 2 * a**2 * b) / (a * b)
        default = simplify(expr)
        steered = simplify(expr, measure=leaf_complexity)
        assert sympy.simplify(steered - expr) == 0
        assert leaf_complexity(steered) <= leaf_complexity(default)

    def test_simplify_measure_logarithms(self):
        """WL: Simplify[2 Log[a] + 4 Log[-4],
        ComplexityFunction -> LeafComplexity] avoids the large Log[16]."""
        expr = 2 * log(a) + 4 * log(-4)
        default = simplify(expr)
        steered = simplify(expr, measure=leaf_complexity)
        assert sympy.simplify(steered - expr) == 0
        assert leaf_complexity(steered) <= leaf_complexity(default)

    def test_select_simplest(self):
        """Select the simplest element of a list according to a custom
        function applied to each leaf, like WL MinimalBy."""
        func = Function("f")
        candidates = [func(75), func(26), func(124), func(103)]

        def digitish(v):
            v = sympy.sympify(v)
            if v.is_Integer:
                return sum(int(d) for d in str(abs(int(v))))
            return 0

        simplest = min(candidates, key=lambda e: leaf_complexity(e, digitish))
        assert simplest == func(103)

    def test_filter_algebraic_closed_forms(self):
        """Functions like AlgebraicRange tend to overproduce complex
        closed forms; LeafComplexity[#] <= 30 selects the simpler ones.

        Note: for a square root of a rational, SymPy rationalizes the
        denominator (sqrt(611/2) -> sqrt(1222)/2) whereas WL keeps
        Sqrt[611/2], so those complexities differ (1293 vs 660 and 37
        vs 22); the measure itself agrees on identical trees, as the
        other values show."""
        closed_forms = [
            13 * sqrt(Rational(611, 2)) / 25,   # 13*sqrt(1222)/50
            89 * sqrt(57) / 50,                 # WL: 204
            3 * sqrt(5) / 2,                    # WL: 18
            sqrt(Rational(13, 2)),              # sqrt(26)/2
            2 * sqrt(7),                        # WL: 16
            sympy.Integer(12),                  # WL: 13
            15 * sqrt(5),                       # WL: 27
        ]
        assert [leaf_complexity(e) for e in closed_forms] == [
            1293, 204, 18, 37, 16, 13, 27]
        simple = [e for e in closed_forms if leaf_complexity(e) <= 30]
        assert simple == [closed_forms[2], closed_forms[4],
                          closed_forms[5], closed_forms[6]]

    def test_sort_transcendental_range(self):
        """Sort a range of transcendental numbers giving a different
        weight to each symbol. WL: SortBy[trarange, LeafComplexity[#,
        "SymbolWeights" -> {Pi -> 1, E -> 2, ArcTan -> 4, _Symbol -> 6},
        "DecomposedHeads" -> None]&] == {Pi, E, ArcTan[2], ArcTan[3],
        Pi/2, 3 Pi/4, ArcTan[4], 2 ArcTan[2], 3 ArcTan[2], 2 ArcTan[3],
        3 ArcTan[3], 2 ArcTan[4], 3 ArcTan[4]}.

        trarange is TranscendentalRange[4, Method -> {Exp, ArcTan}], the
        same as transcendental_range(4, method=['exp', 'atan']). WL
        SortBy breaks ties in canonical order whereas Python's sort
        keeps the input order, so the tied elements are not compared by
        position."""
        trarange = [atan(2), atan(3), atan(4), pi / 2, 2 * atan(2),
                    3 * pi / 4, 2 * atan(3), 2 * atan(4), E, pi,
                    3 * atan(2), 3 * atan(3), 3 * atan(4)]
        weights = {pi: 1, E: 2, atan: 4, Symbol: 6}

        def key(e):
            return leaf_complexity(e, symbol_weights=weights,
                                   decomposed_heads=None)

        result = sorted(trarange, key=key)
        assert result[:8] == [pi, E, atan(2), atan(3), pi / 2, 3 * pi / 4,
                              atan(4), 2 * atan(2)]
        assert [key(e) for e in result] == [
            2, 3, 7, 8, Rational(17, 2), Rational(35, 4), 9, 15,
            16, 16, 17, 17, 18]


# ===========================================================================
# Wolfram Language notebook — Properties and Relations
# ===========================================================================

class TestPropertiesAndRelations:
    def test_equals_leaf_count_plus_one_for_unit_leaves(self):
        """WL: if all numeric leaves are 1 or -1, LeafComplexity[expr]
        == LeafCount[expr] + 1 == 14 for (x + 1)/(x - 1) + 1/x."""
        expr = (x + 1) / (x - 1) + 1 / x
        assert leaf_complexity(expr) == 14
        assert leaf_complexity(expr, lambda v: 1) == 14

    def test_greater_than_leaf_count_without_zeros(self):
        """WL: with no 0 in the expression, LeafComplexity[expr] >
        LeafCount[expr] + 1 (22 vs 20)."""
        expr = (2 * x + 1) / (sqrt(x) - 1) + 1 / x
        assert leaf_complexity(expr) == 22
        assert leaf_complexity(expr, lambda v: 1) == 20

    def test_less_than_leaf_count_with_zeros(self):
        """WL: LeafComplexity[{1, 0, 0, 0}] == 3 <
        LeafCount[{1, 0, 0, 0}] + 1 == 6."""
        assert leaf_complexity([1, 0, 0, 0]) == 3
        assert leaf_complexity([1, 0, 0, 0], lambda v: 1) == 6

    def test_infinity_reciprocal_vanishes(self):
        """WL: LeafComplexity[x + 1/Infinity] == 2"""
        assert leaf_complexity(x + 1 / oo) == 2

    def test_infinity_dominates(self):
        """WL: LeafComplexity[x + Infinity] == Infinity"""
        assert leaf_complexity(x + oo) == oo


# ===========================================================================
# Wolfram Language notebook — Neat Examples (adapted)
# ===========================================================================

class TestNeatExamples:
    @staticmethod
    def discr_gen_factorial(start, stop, step):
        """WL: discrGenFactorial[x_, y_, s_] :=
        LeafComplexity[Range[x, y, s], Identity, Times]"""
        n = int((Rational(stop) - start) / step)
        return leaf_complexity([start + k * step for k in range(n + 1)],
                               lambda v: v, Mul)

    def test_generalized_factorial(self):
        """The values match those of Factorial: WL:
        Table[discrGenFactorial[1, n, 1], {n, 1, 6}] ==
        {1, 2, 6, 24, 120, 720}."""
        assert ([self.discr_gen_factorial(1, n, 1) for n in range(1, 7)]
                == [1, 2, 6, 24, 120, 720])

    def test_generalized_factorial_rational_steps(self):
        """And generalize them, remaining integer: WL: Transpose[Table[
        discrGenFactorial[1, 1 + n/s, 1/s], {n, 0, 5}, {s, 1, 5}]]."""
        grid = [[self.discr_gen_factorial(1, 1 + Rational(n, s),
                                          Rational(1, s))
                 for n in range(6)] for s in range(1, 6)]
        assert grid == [
            [1, 2, 6, 24, 120, 720],
            [1, 6, 12, 120, 360, 5040],
            [1, 12, 180, 360, 7560, 181440],
            [1, 20, 120, 3360, 6720, 241920],
            [1, 30, 1050, 42000, 1890000, 3780000],
        ]

    def test_log2exp2_complexity(self):
        """Doubly nested Log/Exp wrapping shows no overflow.

        Adapted from the notebook to leaves > 1 and Heads -> False,
        because for a leaf equal to 1 the two languages branch: WL
        Log[0] == -Infinity whereas SymPy log(0) == zoo. WL:
        wrappingProperLeafTotal[Range[2, 5], Log[1 - Log[1 - #]]&,
        Exp[#1 - Exp[#2]]&] == -4 E^(-1 - 3 E^(-1 - 2/E^2))."""
        result = leaf_complexity(
            [2, 3, 4, 5],
            lambda v: log(1 - log(1 - v)),
            lambda s, v: exp(s - exp(v)),
            heads=False,
        )
        expected = -4 * exp(-1 - 3 * exp(-1 - 2 * exp(-2)))
        assert sympy.simplify(result - expected) == 0
        assert abs(complex(result.evalf()) - (-0.6340447491499852)) < 1e-12


# ===========================================================================
# Heads -> False variants of the notebook examples
# (expected values computed with the original WL definitions)
# ===========================================================================

class TestProperWolframVerified:
    CASES = [
        (x + 2, 4),
        (x + 10, 12),
        ((x + 2) / (y - 2), 8),
        ((sqrt(x) - 1) / (y**Rational(1, 5) + 2), 16),
        ((x + I) / (x - 2 - 2 * I) - 4 * I / x**2, 16),
        ((2 * x**Rational(1, 3) + I) / (x - 2 - 3 * I) - 5 / x**2, 24),
        (E**x + pi**2, 4 + E + pi),
        ([1, 2, [4, 0, 1, [0, 6, 3, 4, [2, 3, 0], [5, 2, 0], 1], 0]], 35),
        ({"a": [2, 3],
          "b": {(0, 1): {"gamma": 20, "delta": 40}, (-1, -2): 50}}, 116),
        ((x + 1) / (x - 1) + 1 / x, 8),
        ([1, 0, 0, 0], 2),
    ]

    @pytest.mark.parametrize("expr,expected", CASES, ids=str)
    def test_proper_complexity(self, expr, expected):
        assert leaf_complexity(expr, heads=False) == expected

    def test_proper_floats(self):
        """WL: LeafComplexity[1.5 x^2 + 1.1 Log[y], Heads -> False]
        == 7.6"""
        expr = 1.5 * x**2 + 1.1 * log(y)
        assert leaf_complexity(expr, heads=False) == pytest.approx(7.6)

    def test_proper_scaled_square(self):
        """WL: scalingProperLeafTotal[x + 3, #^2&] == 11"""
        assert leaf_complexity(x + 3, lambda v: v**2, heads=False) == 11


# ===========================================================================
# Complex literal edge cases
# (expected values computed with the original WL definitions)
# ===========================================================================

class TestComplexLiteralEdgeCases:
    def test_full_complex_algebraic(self):
        """WL: LeafComplexity[(2 x^(1/3) + I)/(x - 2 - 3 I) - 5/x^2]
        == 36 (the notebook Tests section)."""
        expr = (2 * x**Rational(1, 3) + I) / (x - 2 - 3 * I) - 5 / x**2
        assert leaf_complexity(expr) == 36

    def test_float_imaginary(self):
        """WL: LeafComplexity[2.5 I] == 4.5"""
        assert leaf_complexity(2.5 * I) == 4.5

    def test_rational_imaginary(self):
        """WL: LeafComplexity[I/2] == 6 (the imaginary part is a
        Rational and decomposes further), 4 without heads."""
        assert leaf_complexity(I / 2) == 6
        assert leaf_complexity(I / 2, heads=False) == 4

    def test_negative_imaginary_unit(self):
        """WL: LeafComplexity[-I] == 3"""
        assert leaf_complexity(-I) == 3

    def test_gaussian_integer(self):
        """WL: LeafComplexity[3 - I] == 6"""
        assert leaf_complexity(3 - I) == 6

    def test_mixed_symbolic_factor_not_absorbed(self):
        """WL: LeafComplexity[2 I Pi] == 5 + Pi: only the Gaussian
        literal 2 I is a complex atom; Pi stays a separate factor."""
        assert leaf_complexity(2 * I * pi) == 5 + pi


# ===========================================================================
# Miscellaneous cases verified against the WL definitions
# ===========================================================================

class TestMiscWolframVerified:
    def test_nested_functions(self):
        """WL: LeafComplexity[Sin[Cos[x]]] == 4, proper == 2"""
        expr = sympy.sin(sympy.cos(x))
        assert leaf_complexity(expr) == 4
        assert leaf_complexity(expr, heads=False) == 2

    def test_exp_of_number(self):
        """WL: LeafComplexity[E^2] == 4 + E (SymPy writes E**2 as
        exp(2))."""
        assert leaf_complexity(E**2) == 4 + E

    def test_number_symbols(self):
        """WL: LeafComplexity[GoldenRatio + EulerGamma] ==
        2 + EulerGamma + GoldenRatio"""
        expr = sympy.GoldenRatio + sympy.EulerGamma
        assert (leaf_complexity(expr)
                == 2 + sympy.EulerGamma + sympy.GoldenRatio)

    def test_rational_sum(self):
        """WL: LeafComplexity[x + 3/2] == 9, proper == 7"""
        assert leaf_complexity(x + Rational(3, 2)) == 9
        assert leaf_complexity(x + Rational(3, 2), heads=False) == 7

    def test_negative_powers(self):
        """WL: LeafComplexity[x^-2 - x^-3] == 13"""
        assert leaf_complexity(x**-2 - x**-3) == 13

    def test_generic_function_head(self):
        """WL: LeafComplexity[Fibonacci[10 x]] == 14"""
        assert leaf_complexity(sympy.fibonacci(10 * x)) == 14

    def test_logarithms(self):
        """WL: LeafComplexity[2 Log[a] + 4 Log[-4]] == 21 + Pi.

        SymPy gives 23 + Pi instead: it automatically distributes the
        numeric coefficient, 4*(log(4) + I*pi) -> 4*log(4) + 4*I*pi,
        whereas WL keeps the nested Times[4, Plus[...]] tree. Same
        expression, slightly different canonical tree."""
        assert leaf_complexity(2 * log(a) + 4 * log(-4)) == 23 + pi

    def test_empty_dict(self):
        """WL: LeafComplexity[<||>] == 2, proper == 1"""
        assert leaf_complexity({}) == 2
        assert leaf_complexity({}, heads=False) == 1

    def test_special_values(self):
        """WL: LeafComplexity[Indeterminate] == 2,
        LeafComplexity[ComplexInfinity] == Infinity"""
        assert leaf_complexity(nan) == 2
        assert leaf_complexity(zoo) == oo
        assert leaf_complexity(S.true) == 2

    def test_infinity_scaled(self):
        """In the scaling case, f is applied to the infinity itself."""
        assert leaf_complexity(oo, lambda v: 5) == 6
        assert leaf_complexity(-oo, lambda v: v) == 1 - oo


# ===========================================================================
# Options — further cases verified against the WL 1.1.0 definitions
# ===========================================================================

class TestOptionsWolframVerified:
    CASES = [
        # True and False are symbols in WL: {True, False}, {_Symbol -> 3}
        ([True, False], dict(symbol_weights={Symbol: 3}), 10),
        # the head of NumeratorDenominator: 1/2, {List -> 0, _Symbol -> 1}
        (Rational(1, 2), dict(symbol_weights={list: 0, Symbol: 1}), 4),
        (pi, dict(symbol_weights={pi: -5}), 6),
        # as with ReplaceAll, no rule after _Symbol applies
        (pi, dict(symbol_weights={Symbol: 6, pi: 1}), 7),
        (E**2, dict(symbol_weights={E: 3, Pow: 5, Symbol: 1}), 11),
        ([zoo], dict(symbol_weights={Symbol: 2}), oo),
        ([oo], dict(symbol_weights={Symbol: 2}), oo),
        (sin(x) + 1, dict(heads=False, symbol_weights={x: 5, Symbol: 1}), 7),
        ({a: 2, b: 3, c: 4}, dict(heads=False, decomposed_heads=dict), 13),
        ({a: 2, b: 3, c: 4}, dict(heads=False), 10),
        ({a: Rational(1, 2), (0, 1): 2 + I},
         dict(decomposed_heads=(Rational, complex, dict)), 15),
        ({a: Rational(1, 2), (0, 1): 2 + I},
         dict(decomposed_heads=dict), Rational(15, 2) + sqrt(5)),
        (Rational(-3, 2), dict(decomposed_heads=None), Rational(5, 2)),
        ([Rational(2, 3), 4], dict(heads=False, decomposed_heads=None),
         Rational(17, 3)),
        ({}, dict(decomposed_heads=dict), 2),
    ]

    @pytest.mark.parametrize("expr,options,expected", CASES, ids=str)
    def test_options(self, expr, options, expected):
        assert leaf_complexity(expr, **options) == expected

    def test_unmatched_symbols_stay_symbolic(self):
        """WL: LeafComplexity[Sin[x], "SymbolWeights" -> {Sin -> 2}] ==
        3 + Abs[x], LeafComplexity[x + 1, "SymbolWeights" -> {x -> 2}] ==
        4 + Abs[Plus] (the head keeps here its SymPy name, Add) and
        LeafComplexity[Pi + x, "SymbolWeights" -> {x -> 2, Plus -> 0}]
        == 3 + Pi."""
        assert leaf_complexity(sin(x), symbol_weights={sin: 2}) == 3 + Abs(x)
        assert (leaf_complexity(x + 1, symbol_weights={x: 2})
                == 4 + Abs(Symbol("Add")))
        assert leaf_complexity(pi + x, symbol_weights={x: 2, Add: 0}) == 3 + pi

    def test_indeterminate(self):
        """WL: LeafComplexity[{Indeterminate}, "SymbolWeights" ->
        {List -> 1}] == Indeterminate"""
        assert leaf_complexity([nan], symbol_weights={list: 1}) is nan

    def test_scaling_and_wrapping(self):
        """WL: LeafComplexity[x + 2/3, #^2&, "DecomposedHeads" -> None]
        == 31/9; LeafComplexity[x + Pi, #^2&, "SymbolWeights" ->
        {x -> 3, _Symbol -> 1}] == 12, and the same with Plus as third
        argument."""
        square = lambda v: v**2
        assert (leaf_complexity(x + Rational(2, 3), square,
                                decomposed_heads=None) == Rational(31, 9))
        weights = {x: 3, Symbol: 1}
        assert leaf_complexity(x + pi, square, symbol_weights=weights) == 12
        assert leaf_complexity(x + pi, square, lambda s, v: s + v,
                               symbol_weights=weights) == 12

    def test_wrapping_undecomposed_numbers(self):
        """Deviation from LeafComplexity 1.1.0, where with a wrapping
        function a Rational or Complex that is not decomposed is
        skipped: the wlc and pwlc definitions compute g[s, f[e]]
        without assigning it to s. WL: LeafComplexity[x + 2/3, Abs,
        Plus, "DecomposedHeads" -> None] == 3, LeafComplexity[2 + 3 I,
        Abs, Plus, "DecomposedHeads" -> None] == 1. Here they are
        wrapped like every other leaf, so that g = Plus recovers the
        two-argument form, as the notebook states."""
        plus = lambda s, v: s + v
        assert (leaf_complexity(x + Rational(2, 3), Abs, plus,
                                decomposed_heads=None) == Rational(11, 3))
        for expr in (x + Rational(2, 3), 2 + 3 * I, [Rational(2, 3), 4]):
            for heads in (True, False):
                assert (leaf_complexity(expr, Abs, plus, heads=heads,
                                        decomposed_heads=None)
                        == leaf_complexity(expr, Abs, heads=heads,
                                           decomposed_heads=None))

    def test_callable_weights(self):
        """A function of each symbol leaf (heads as SymPy classes), like
        rules with patterns. WL: LeafComplexity[x + 2 y, "SymbolWeights"
        -> {Plus | Times | Power -> 0, _Symbol -> 1}] == 5"""
        def weigh(sym):
            return 0 if sym in (Add, Mul, Pow) else 1

        assert leaf_complexity(x + 2 * y, symbol_weights=weigh) == 5


# ===========================================================================
# Additional coverage — Python objects
# ===========================================================================

class TestPythonObjects:
    def test_python_integers(self):
        assert leaf_complexity(5) == 6
        assert leaf_complexity(-5) == 6

    def test_python_floats(self):
        assert leaf_complexity(2.5) == 3.5

    def test_python_complex(self):
        assert leaf_complexity(3 + 4j) == 9.0
        assert leaf_complexity(3 + 4j, heads=False) == 8.0

    def test_python_fraction(self):
        assert leaf_complexity(Fraction(-3, 2)) == 7
        assert leaf_complexity(Fraction(-3, 2), heads=False) == 6

    def test_strings_and_booleans(self):
        assert leaf_complexity("hello") == 2
        assert leaf_complexity(["a", "b"]) == 4
        assert leaf_complexity([True, False]) == 4

    def test_mixed_containers(self):
        assert leaf_complexity((1, {2, 3}, [4])) == 14

    def test_negative_leaves_absolute_value(self):
        assert leaf_complexity(x - 3) == leaf_complexity(x + 3) == 6

    def test_custom_function_gets_raw_values(self):
        """Like WL, a custom f receives the signed leaf value."""
        assert leaf_complexity(x - 3, lambda v: v) == 0

    def test_dict_keys_are_ignored(self):
        assert leaf_complexity({x**5: 1}) == 3
        assert leaf_complexity({(1, 2, 3): 1}) == 3

    def test_python_numbers_not_decomposed(self):
        assert (leaf_complexity(Fraction(2192, 3391), decomposed_heads=None)
                == Fraction(5583, 3391))
        assert leaf_complexity(2.0 + 3.0j, decomposed_heads=None) == (
            pytest.approx(4.60555127546399))
        # Fraction is accepted as a synonym of Rational
        assert leaf_complexity(Rational(1, 2), decomposed_heads=Fraction) == 5

    def test_deep_nesting(self):
        """A deeply nested list neither crashes nor miscounts."""
        expr = [1]
        for _ in range(300):
            expr = [expr]
        assert leaf_complexity(expr) == 303  # 301 heads + leaf + 1
        assert leaf_complexity(expr, heads=False) == 2


# ===========================================================================
# Structural properties
# ===========================================================================

class TestStructuralProperties:
    FINITE_EXPRESSIONS = [
        x + 10,
        (x + 2) / (y - 2),
        (sqrt(x) - 1) / (y**Rational(1, 5) + 2),
        (x + I) / (x - 2 - 2 * I) - 4 * I / x**2,
        E**x + pi**2,
        [1, 2, [4, 0, {"k": Rational(3, 2)}]],
        sympy.sin(sympy.cos(x)),
        exp(3 + 2 * I) + 2 * a**2,
        Rational(-7, 3) * x + sqrt(2) * I / 5,
    ]

    @pytest.mark.parametrize("expr", FINITE_EXPRESSIONS, ids=str)
    def test_abs_scaling_equals_identity(self, expr):
        """leaf_complexity(e, Abs) coincides with the default measure,
        as the WL definitions do rule by rule."""
        assert leaf_complexity(expr, Abs) == leaf_complexity(expr)
        assert (leaf_complexity(expr, Abs, heads=False)
                == leaf_complexity(expr, heads=False))

    @pytest.mark.parametrize("expr", FINITE_EXPRESSIONS, ids=str)
    def test_additive_wrapping_equals_scaling(self, expr):
        """g = Plus recovers the scaling case (notebook Details)."""
        f = lambda v: Abs(v) + 1
        assert (leaf_complexity(expr, f, lambda s, v: s + v)
                == leaf_complexity(expr, f))

    @pytest.mark.parametrize("expr", FINITE_EXPRESSIONS, ids=str)
    def test_proper_never_exceeds_improper(self, expr):
        assert (leaf_complexity(expr, heads=False)
                <= leaf_complexity(expr))

    def test_return_types(self):
        assert isinstance(leaf_complexity(x + 1), int)
        assert isinstance(leaf_complexity(1.5 * x), float)
        assert isinstance(leaf_complexity([1, 2, 3]), int)
        assert leaf_complexity(pi) == 1 + pi

    def test_not_callable_raises(self):
        with pytest.raises(TypeError):
            leaf_complexity(x + 1, 3)
        with pytest.raises(TypeError):
            leaf_complexity(x + 1, Abs, 3)

    def test_wrapping_without_f_raises(self):
        with pytest.raises(TypeError):
            leaf_complexity(x + 1, None, Mul)

    def test_invalid_options_raise(self):
        """WL ignores unknown "DecomposedHeads" values; here they raise."""
        with pytest.raises(ValueError):
            leaf_complexity(x + 1, decomposed_heads=Add)
        with pytest.raises(ValueError):
            leaf_complexity(x + 1, decomposed_heads=[Rational, "Complex"])
        with pytest.raises(TypeError):
            leaf_complexity(x + 1, symbol_weights=3)
