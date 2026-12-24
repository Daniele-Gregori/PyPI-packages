"""Tests for the random-rational package.

They follow the Tests section of the definition notebook of the Wolfram
Language resource function RandomRational: a naive reference (all the
possible results, selected among the fractions with numerator and
denominator up to c) and one general check, applied to particular
parameters. Repeated calls must give all the possible results and no
other; when there is none, a ValueError. The parameters of the first
eight groups are the ones of the notebook; the remaining tests are
specific to Python.
"""

import math
import random
from decimal import Decimal
from fractions import Fraction

import pytest

from random_rational import random_rational

LEAF_SUM = {"complexity_function": "leaf_sum"}
INTEGERS = {"include_integers": True}
SPEED = {"performance_goal": "speed"}


# ===========================================================================
# Test definitions
# ===========================================================================

def is_case(r, c, bound=None, *, include_integers=False,
            complexity_function="leaf_product", performance_goal="quality"):
    """Whether the rational r is a possible result: of complexity up to
    c, between the bounds, an integer only with the option."""
    if bound is None:
        x, y = 0, 1
    elif isinstance(bound, (tuple, list)):
        x, y = bound
    else:
        x, y = 1, bound
    n, d = abs(r.numerator), r.denominator
    complexity = n + d if complexity_function == "leaf_sum" else n * d
    return complexity <= c and x <= r <= y and (include_integers or d != 1)


def cases(c, *args, **options):
    """All the possible results, among the fractions with numerator and
    denominator up to c."""
    fractions = {Fraction(n, d)
                 for n in range(-c, c + 1) for d in range(1, c + 1)}
    return {r for r in fractions if is_case(r, c, *args, **options)}


def union(expected, *args, **options):
    """The results of repeated calls, in batches of doubling size, until
    all the possible ones are found, or one that is not possible, or
    after about a million calls."""
    found = set()
    calls, batch = 0, 100
    while found != expected and found <= expected and calls < 10**6:
        found.update(random_rational(*args, **options) for _ in range(batch))
        calls += batch
        batch *= 2
    return found


def check(*args, **options):
    """Repeated calls give all the possible results and no other; when
    there is none, a ValueError."""
    expected = cases(*args, **options)
    if expected:
        assert union(expected, *args, **options) == expected
    else:
        with pytest.raises(ValueError, match="no rational"):
            random_rational(*args, **options)


def check_large(*args, **options):
    """For large arguments the possible results are too many to list:
    100 calls give possible results."""
    results = [random_rational(*args, **options) for _ in range(100)]
    assert all(is_case(r, *args, **options) for r in results)


@pytest.fixture(autouse=True)
def seed():
    random.seed(2026)


# ===========================================================================
# Wolfram Language notebook
# ===========================================================================

@pytest.mark.parametrize("args", [(100,), (2,), (3,), (8,)])
def test_single_argument(args):
    check(*args)


@pytest.mark.parametrize("args", [(30, 20), (50, 10)])
def test_numeric_bound(args):
    check(*args)


@pytest.mark.parametrize("args", [
    (30, (2, 6)),
    (30, (Fraction(1, 3), Fraction(7, 2))),
    (30, (Fraction(5, 2), 3)),
    (40, (0.3, 0.4)),
    (60, (Fraction(1, 2), Fraction(2, 3))),
    (30, (-5, -1)),
    (20, (-4, 3)),
    (20, (Fraction(-7, 2), Fraction(5, 2))),
    (20, (-math.pi, math.e)),
    (30, (-math.inf, math.inf)),
])
def test_numeric_interval(args):
    check(*args)


@pytest.mark.parametrize("args", [
    (100,),
    (3,),
    (50, 10),
    (30, (-4, 3)),
    (30, (Fraction(1, 3), Fraction(7, 2))),
])
def test_complexity_function(args):
    check(*args, **LEAF_SUM)


@pytest.mark.parametrize("args, options", [
    ((100,), INTEGERS),
    ((1,), INTEGERS),
    ((2,), INTEGERS),
    ((3,), INTEGERS),
    ((2,), {**INTEGERS, **LEAF_SUM}),
    ((20, (1, 5)), INTEGERS),
    ((20, (-4, 3)), INTEGERS),
    ((20, (-4, 3)), {**INTEGERS, **LEAF_SUM}),
])
def test_include_integers(args, options):
    check(*args, **options)


@pytest.mark.parametrize("args, options", [
    ((30, 10), SPEED),
    ((30, (1, 5)), SPEED),
    ((30, (-4, 3)), SPEED),
    ((20, (-4, 3)), {**SPEED, **LEAF_SUM}),
])
def test_performance_goal(args, options):
    check(*args, **options)


@pytest.mark.parametrize("args, options", [
    ((1,), {}),
    ((1,), LEAF_SUM),
    ((2,), LEAF_SUM),
    ((3, 5), {}),
    ((20, (5, 6)), {}),
    ((100, (0.5001, 0.5002)), {}),
])
def test_no_rational(args, options):
    assert not cases(*args, **options)
    check(*args, **options)


def test_large_arguments():
    check_large(10000, 10000)


# ===========================================================================
# Python
# ===========================================================================

def test_random_small_inputs():
    """Either all the possible results or a ValueError, on random bounds
    and options at small complexity."""
    draw = random.Random(1223)
    for _ in range(100):
        c = draw.randint(2, 10)
        x, y = sorted(Fraction(draw.randint(-12, 12), draw.randint(1, 3))
                      for _ in range(2))
        if x == y:
            continue
        options = {
            "include_integers": draw.random() < 0.5,
            "complexity_function": draw.choice(["leaf_product", "leaf_sum"]),
            "performance_goal": draw.choice(["quality", "speed"]),
        }
        check(c, (x, y), **options)


@pytest.mark.parametrize("args", [
    (20, (0.1, 0.2)),
    (20, (Fraction(1, 10), Fraction(1, 5))),
    (20, (Decimal("0.1"), Decimal("0.2"))),
    (20, [2, 4]),
    (20, 2.5),
    (20, (-1.5, math.inf)),
    (20, (-math.inf, Fraction(1, 2))),
    (20, math.inf),
])
def test_bound_types(args):
    check(*args)


def test_float_bound_is_exact():
    """The float 0.1 is slightly more than 1/10, and Python compares it
    exactly: 1/10 is a result between Fraction(1, 10) and 1/5, not
    between 0.1 and 0.2."""
    tenth = Fraction(1, 10)
    assert tenth not in cases(20, (0.1, 0.2))
    assert tenth in cases(20, (tenth, Fraction(1, 5)))
    results = [random_rational(20, (0.1, 0.2)) for _ in range(1000)]
    assert all(0.1 <= r <= 0.2 for r in results)


def test_result_type():
    """Every result is a Fraction, integers included."""
    results = [random_rational(20, (-4, 3), include_integers=True)
               for _ in range(500)]
    assert all(type(r) is Fraction for r in results)
    assert any(r.denominator == 1 for r in results)
    assert type(random_rational(1, include_integers=True)) is Fraction


def test_seed():
    """The results follow the generator of the random module."""
    random.seed(7)
    first = [random_rational(100, 10) for _ in range(20)]
    random.seed(7)
    second = [random_rational(100, 10) for _ in range(20)]
    assert first == second


@pytest.mark.parametrize("c", [2.0, "3", None, True, Fraction(3)])
def test_complexity_type(c):
    with pytest.raises(TypeError):
        random_rational(c)


@pytest.mark.parametrize("c", [0, -3])
def test_complexity_value(c):
    with pytest.raises(ValueError):
        random_rational(c)


@pytest.mark.parametrize("bound", ["5", True, 2j, (1, "a"), (None, 3)])
def test_bound_type(bound):
    with pytest.raises(TypeError):
        random_rational(10, bound)


@pytest.mark.parametrize("bound", [
    1, 0.5, -2, (3, 3), (4, 2), (1, 2, 3), (), math.nan, (0, math.nan),
    Decimal("NaN"), -math.inf, (math.inf, math.inf),
])
def test_bound_value(bound):
    with pytest.raises(ValueError):
        random_rational(10, bound)


@pytest.mark.parametrize("options", [
    {"complexity_function": "LeafSum"},
    {"complexity_function": None},
    {"performance_goal": "fast"},
])
def test_option_value(options):
    with pytest.raises(ValueError):
        random_rational(10, 5, **options)


def test_options_by_keyword():
    with pytest.raises(TypeError):
        random_rational(10, 5, True)
