"""
Core implementation of complexity_range.

A range is usually bounded by size. complexity_range(x) is bounded by
complexity instead. Its operands are the integers from 1 to x. Each
combining function (identity, negation, reciprocal, square root, sum,
product, quotient, and optionally exponential, logarithms and roots)
is applied to every operand, or to every pair of operands, and the
results whose complexity does not exceed x are returned, together
with 0, sorted by complexity or by value.

The complexity of a number is a leaf complexity, as in the package
leaf-complexity: the expression of the number is a tree of heads and
numeric leaves, and every leaf is weighed and the weights are
combined.

- An integer n is the leaf |n|.
- A fraction p/q has the leaves p and q under one head.
- A root b**(n/d) has the leaves b, n and d under two heads (the
  power and the fraction); a product of a coefficient and of roots has
  one more head.
- exp(a) has the leaves e and a under one head, log(a) the leaf a
  under one head, and log(a)/log(2) the leaves a, 2 and -1 under four
  heads.

The four measures weigh a leaf by its absolute value or by the binary
logarithm of it, weigh a head like a leaf equal to symbol_weight, and
take the product or the sum:

    "leaf_product"       product of the absolute values
    "leaf_sum"           sum of the absolute values
    "leaf_log_product"   product of the binary logarithms
    "leaf_log_sum"       sum of the binary logarithms

An integer n has then complexity |n| with the first two and log2|n|
with the other two. For these measures no number has to be built
before it is known to be in the range.

Author: Daniele Gregori
"""

from fractions import Fraction
from functools import reduce
from math import e as _E
from math import exp as _exp
from math import floor, gcd, inf, isfinite, isqrt, log2, prod
from math import log as _log

from sympy import Integer, Mul, Pow, Rational, exp, log

_MEASURES = ("leaf_product", "leaf_sum", "leaf_log_product", "leaf_log_sum")

_DEFAULT_FUNCTIONS = ("identity", "minus", "reciprocal", "sqrt",
                      "plus", "times", "divide")

_ALL_FUNCTIONS = ("identity", "minus", "reciprocal", "exp", "log", "sqrt",
                  "log2", "plus", "times", "divide", "surd")

# A number is kept as a form, a tuple that tells what it is without
# building it:
#
#   ("q", p, q)        the fraction p/q in lowest terms; an integer if
#                      q is 1
#   ("r", c, factors)  c times the product of the roots b**(n/d), for
#                      the factors (b, n, d) by decreasing b, with
#                      0 < n/d < 1 in lowest terms and coprime b
#   ("e", a)           exp(a)
#   ("l", a)           log(a)
#   ("b", a)           log(a)/log(2)


def _leaves(form):
    """The numeric leaves of a number and how many heads it has."""
    kind = form[0]
    if kind == "q":
        _, p, q = form
        return ((abs(p),), 0) if q == 1 else ((p, q), 1)
    if kind == "r":
        _, c, factors = form
        leaves = tuple(leaf for factor in factors for leaf in factor)
        product = len(factors) + (c > 1) > 1
        return ((c,) + leaves if c > 1 else leaves,
                2 * len(factors) + product)
    if kind == "e":
        return ((_E,), 0) if form[1] == 1 else ((_E, form[1]), 1)
    if kind == "l":
        return (form[1],), 1
    return (form[1], 2, 1), 4


def _number(form):
    """The SymPy number of a form."""
    kind = form[0]
    if kind == "q":
        return Rational(form[1], form[2])
    if kind == "r":
        _, c, factors = form
        return Mul(Integer(c), *(Pow(Integer(b), Rational(n, d))
                                 for b, n, d in reversed(factors)))
    if kind == "e":
        return exp(Integer(form[1]))
    if kind == "l":
        return log(Integer(form[1]))
    return log(Integer(form[1])) / log(Integer(2))


def _value(form):
    """The value of a form, as a float; inf if it is too large."""
    kind = form[0]
    try:
        if kind == "q":
            return form[1] / form[2]
        if kind == "r":
            return form[1] * prod(b ** (n / d) for b, n, d in form[2])
        if kind == "e":
            return _exp(form[1])
        return _log(form[1]) if kind == "l" else log2(form[1])
    except OverflowError:
        return inf


def _place(form):
    """The order among numbers of the same complexity: the rational
    numbers by value; then the roots, by their factors from the
    largest radicand and then by coefficient; then the powers of e;
    then the logarithms, by argument."""
    kind = form[0]
    if kind == "q":
        return (0, form[1] / form[2])
    if kind == "r":
        return (1, tuple((b, n / d) for b, n, d in form[2]), form[1])
    if kind == "e":
        return (2, form[1])
    return (3, form[1], kind == "b")


def _log2(value):
    """The binary logarithm: exact on the powers of 2, -inf at 0."""
    if not value:
        return -inf
    if isinstance(value, Fraction):
        return log2(value.numerator) - log2(value.denominator)
    return log2(value)


def _measure(name, weight):
    """One of the four measures, as a function of the leaves of a
    number and of how many heads it has."""
    if name == "leaf_product":
        return lambda leaves, heads: weight ** heads * prod(leaves)
    if name == "leaf_sum":
        return lambda leaves, heads: heads * weight + sum(leaves)
    if name == "leaf_log_sum":
        return lambda leaves, heads: _log2(weight ** heads * prod(leaves))
    log_weight = _log2(weight)
    # the same leaves always in the same order, so that equal
    # complexities are equal floats
    return lambda leaves, heads: (
        log_weight ** heads * prod(map(_log2, sorted(leaves))))


def _factorizations(n):
    """The prime factorization of every integer up to n, as pairs
    (prime, exponent) by increasing prime."""
    least = list(range(n + 1))
    for p in range(2, isqrt(n) + 1):
        if least[p] == p:
            for multiple in range(p * p, n + 1, p):
                if least[multiple] == multiple:
                    least[multiple] = p
    factorizations = [(), ()]
    for a in range(2, n + 1):
        p = least[a]
        rest = factorizations[a // p]
        if rest and rest[0][0] == p:
            factorizations.append(((p, rest[0][1] + 1),) + rest[1:])
        else:
            factorizations.append(((p, 1),) + rest)
    return factorizations


def _root(factorization, degree):
    """The form of a**(1/degree), from the factorization of a.

    The whole part of each exponent goes to the coefficient, and the
    primes left with the same exponent are multiplied together:
    12**(1/3) is 2**(2/3) * 3**(1/3), and 72**(1/2) is 6 * 2**(1/2).
    """
    coefficient = 1
    radicands = {}
    for p, exponent in factorization:
        whole, rest = divmod(exponent, degree)
        coefficient *= p ** whole
        if rest:
            common = gcd(rest, degree)
            key = (rest // common, degree // common)
            radicands[key] = radicands.get(key, 1) * p
    if not radicands:
        return ("q", coefficient, 1)
    return ("r", coefficient, tuple(sorted(
        ((b, n, d) for (n, d), b in radicands.items()), reverse=True)))


def _range(x, n, functions, complexity, small_integers=False,
           grows_with_numerator=False, grows_with_denominator=False,
           max_degree=None):
    """The numbers of the range, as {form: complexity}.

    complexity gives the complexity of a form. The other arguments say
    what is known about it, which allows to skip numbers that are
    above the bound:

    - small_integers: an integer above n is above the bound;
    - grows_with_numerator: so are the fractions p/q after the first
      one above the bound, for a given q;
    - grows_with_denominator: so are the fractions 1/q after the first
      one above the bound;
    - max_degree: so are the roots of a degree above it that are not
      roots of a smaller degree.
    """
    found = {}

    def keep(form):
        value = complexity(form)
        if bool(value <= x):
            found[form] = value

    # --- the integers ------------------------------------------------------
    integers = {0}
    if not {"identity", "divide", "surd"}.isdisjoint(functions):
        integers.update(range(1, n + 1))
    elif "reciprocal" in functions and n:
        integers.add(1)
    if "minus" in functions:
        integers.update(range(-n, 0))
    if "sqrt" in functions:
        integers.update(range(1, isqrt(n) + 1))
    if "log2" in functions:
        integers.update(range(n.bit_length()))
    if "plus" in functions:
        integers.update(range(2, (n if small_integers else 2 * n) + 1))
    if "times" in functions:
        if small_integers:
            integers.update(range(1, n + 1))
        else:
            for a in range(1, n + 1):
                integers.update(range(a * a, a * n + 1, a))
    for k in integers:
        keep(("q", k, 1))

    # --- the fractions -----------------------------------------------------
    if "divide" in functions:
        numerators = range(1, n + 1)
    elif "reciprocal" in functions:
        numerators = (1,)
    else:
        numerators = ()
    for q in range(2, n + 1):
        if grows_with_denominator and complexity(("q", 1, q)) > x:
            break
        for p in numerators:
            lowest_terms = gcd(p, q) == 1
            # a fraction not in lowest terms is measured only to stop
            if not (lowest_terms or grows_with_numerator):
                continue
            form = ("q", p, q)
            value = complexity(form)
            if bool(value <= x):
                if lowest_terms:
                    found[form] = value
            elif grows_with_numerator:
                break

    # --- the roots ---------------------------------------------------------
    if "surd" in functions:
        degrees = range(2, n + 1)
        if max_degree is not None:
            degrees = range(2, min(n, max_degree) + 1)
    elif "sqrt" in functions:
        degrees = (2,)
    else:
        degrees = ()
    if degrees:
        factorizations = _factorizations(n)
    for degree in degrees:
        for a in range(2, n + 1):
            factorization = factorizations[a]
            # otherwise a root of a smaller operand, of a smaller degree
            if reduce(gcd, (e for _, e in factorization), degree) == 1:
                form = _root(factorization, degree)
                if form not in found:
                    keep(form)

    # --- exponential and logarithms ----------------------------------------
    if "exp" in functions:
        for a in range(1, n + 1):
            keep(("e", a))
    if "log" in functions:
        for a in range(2, n + 1):
            keep(("l", a))
    if "log2" in functions:
        for a in range(3, n + 1):
            if a & (a - 1):
                keep(("b", a))

    return found


def _by_value(found, numbers):
    """The forms by increasing value. Numbers whose float values are
    equal are compared with 50 digits."""
    values = {form: _value(form) for form in found}
    forms = sorted(found, key=values.__getitem__)
    start = 0
    for stop in range(1, len(forms) + 1):
        if stop == len(forms) or values[forms[stop]] != values[forms[start]]:
            if stop - start > 1:
                forms[start:stop] = sorted(
                    forms[start:stop],
                    key=lambda form: numbers(form).evalf(50))
            start = stop
    return forms


def _real(value, name):
    """A real number as an int, a Fraction or a float."""
    if isinstance(value, (int, Fraction, float)) and not isinstance(value, bool):
        return value
    if getattr(value, "is_Rational", False):
        return Fraction(int(value.p), int(value.q))
    try:
        if isinstance(value, (str, bytes)):
            raise TypeError
        return float(value)
    except (TypeError, ValueError):
        raise TypeError(
            f"{name} must be a real number, got {value!r}") from None


def _range_length(x):
    """The number of operands: the integers from 1 to floor(x)."""
    try:
        return max(int(floor(x)), 0)
    except (TypeError, ValueError, OverflowError):
        raise TypeError(f"x must be a finite real number, got {x!r}") from None


def _functions(option):
    """The combining functions, as a set of names."""
    if option is None:
        return frozenset(_DEFAULT_FUNCTIONS)
    if isinstance(option, str):
        if option == "all":
            return frozenset(_ALL_FUNCTIONS)
        option = (option,)
    try:
        names = frozenset(option)
    except TypeError:
        names = None
    if names is None or not names <= frozenset(_ALL_FUNCTIONS):
        raise ValueError(
            'combining_functions must be None, "all" or names among '
            f"{', '.join(_ALL_FUNCTIONS)}; got {option!r}")
    return names


def complexity_range(x, complexity_function="leaf_product",
                     sort_by="complexity", *, symbol_weight=2,
                     combining_functions=None):
    """
    Generate the range of numbers of complexity up to x.

    The operands are the integers from 1 to x. Each combining function
    is applied to every operand, or to every pair of operands, and the
    results whose complexity does not exceed x are returned without
    duplicates, together with 0, sorted by complexity or by value.

    The complexity is a leaf complexity. With the default measure,
    "leaf_product", an integer n has complexity |n|, a fraction p/q in
    lowest terms w*p*q, a square root sqrt(s) 2*w**2*s and its
    multiple k*sqrt(s) 2*w**3*k*s, where w is symbol_weight. With
    "leaf_sum" they are |n|, w + p + q, 2*w + s + 3 and
    3*w + k + s + 3. "leaf_log_product" and "leaf_log_sum" take the
    binary logarithm of each integer and of w.

    Parameters
    ----------
    x : real number
        The upper bound of the complexity, and of the operands.
    complexity_function : str or callable, optional
        The measure of complexity: "leaf_product" (default),
        "leaf_sum", "leaf_log_product", "leaf_log_sum", or a function
        of a SymPy number returning a real number. A function is
        called on every result of the combining functions.
    sort_by : "complexity" or "value", optional
        The order of the result: by complexity (default) or by
        numerical value. Numbers of the same complexity are sorted
        with the rational numbers first, by value, then the roots, the
        powers of e and the logarithms.
    symbol_weight : positive real number, optional
        The weight of each head in the four named measures: the power
        of a root, the pair of numerator and denominator of a
        fraction, the product of a coefficient and a root, a
        logarithm. Default 2. It is not used by a function given as
        complexity_function.
    combining_functions : None, "all" or names, optional
        The functions applied to the operands. None (default) is
        "identity", "minus", "reciprocal", "sqrt", "plus", "times" and
        "divide"; "all" adds "exp", "log", "log2" and "surd" (the
        roots of every degree up to x).

    Returns
    -------
    list of sympy numbers
        The numbers of complexity up to x.

    Examples
    --------
    >>> complexity_range(6)
    [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 5, -6, 1/3, 6]
    >>> complexity_range(6, sort_by="value")
    [-6, -5, -4, -3, -2, -1, 0, 1/3, 1/2, 1, 2, 3, 4, 5, 6]
    >>> complexity_range(6, "leaf_sum", symbol_weight=1)
    [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 1/3, 5, -6, 1/4, 2/3, 3/2, 6]
    >>> complexity_range(16)[-6:]
    [-15, 15, -16, 1/8, 16, sqrt(2)]
    >>> complexity_range(3, "leaf_log_sum", sort_by="value")
    [-3, -2, -1, 0, 1/3, 1/2, 1, 2, 3, 4, 5, 6]
    """
    if sort_by not in ("complexity", "value"):
        raise ValueError(
            f'sort_by must be "complexity" or "value", got {sort_by!r}')
    functions = _functions(combining_functions)
    n = _range_length(x)
    x = _real(x, "x")
    if complexity_function is None:
        complexity_function = "leaf_product"

    built = {}

    def number(form):
        if form not in built:
            built[form] = _number(form)
        return built[form]

    if isinstance(complexity_function, str):
        if complexity_function not in _MEASURES:
            raise ValueError(
                "complexity_function must be a function or one of "
                f"{', '.join(_MEASURES)}; got {complexity_function!r}")
        weight = _real(symbol_weight, "symbol_weight")
        if isinstance(symbol_weight, bool) or not (
                weight > 0 and isfinite(weight)):
            raise ValueError(
                f"symbol_weight must be a positive number, got {symbol_weight!r}")
        measure = _measure(complexity_function, weight)
        linear = complexity_function in ("leaf_product", "leaf_sum")
        found = _range(
            x, n, functions,
            lambda form: measure(*_leaves(form)),
            small_integers=linear,
            grows_with_numerator=(
                complexity_function != "leaf_log_product" or weight >= 1),
            grows_with_denominator=complexity_function != "leaf_log_product",
            # a root of degree m that is not one of a smaller degree
            # has at least the leaves 2 and m under two heads
            max_degree=(int(x / (2 * weight * weight))
                        if complexity_function == "leaf_product"
                        and weight >= 1 else None))
    elif callable(complexity_function):
        found = _range(
            x, n, functions,
            lambda form: complexity_function(number(form)))
    else:
        raise TypeError(
            "complexity_function must be a name or a function, got "
            f"{complexity_function!r}")

    if sort_by == "complexity":
        forms = sorted(found, key=lambda form: (found[form], _place(form)))
    else:
        forms = _by_value(found, number)
    return [number(form) for form in forms]
