"""The combining functions on SymPy numbers, and their values."""

import math

from sympy import Add, Integer, Mul, Pow, Rational, S
from sympy import exp as _exp
from sympy import log as _log
from sympy import sqrt as _sqrt

FUNCTIONS = ("identity", "minus", "exp", "log", "sqrt", "log2",
             "plus", "times", "divide", "surd")
DEFAULT = ("identity", "minus", "sqrt", "plus", "times", "divide")
UNARY = ("minus", "exp", "log", "sqrt", "log2")
BINARY = ("plus", "times", "divide", "surd")

# functions defined, as real numbers, on the positive numbers only
POSITIVE = frozenset(("log", "sqrt", "log2"))


def functions_of(option):
    """The combining functions of an option, as a frozenset of names,
    with "identity" always among them."""
    if option is None:
        return frozenset(DEFAULT)
    if isinstance(option, str):
        if option == "all":
            return frozenset(FUNCTIONS)
        option = (option,)
    try:
        names = frozenset(option)
    except TypeError:
        names = None
    if names is None or not names <= frozenset(FUNCTIONS):
        raise ValueError(
            'combining_functions must be None, "all" or names among '
            f"{', '.join(FUNCTIONS)}; got {option!r}")
    return names | {"identity"}


def apply_unary(name, a):
    if name == "minus":
        return -a
    if name == "sqrt":
        return _sqrt(a)
    if name == "exp":
        return _exp(a)
    if name == "log":
        return _log(a)
    return _log(a, 2)


def surd(a, n, sign):
    """The real n-th root of a, for an integer n other than 0 and the
    sign of a: a**(1/n), or -(-a)**(1/n) for a negative a and an odd n.
    None when it is not real (a negative a and an even n)."""
    n = int(n)
    if sign > 0:
        return Pow(a, Rational(1, n))
    if n % 2 == 0:
        return None
    return -Pow(-a, Rational(1, n))


class Values:
    """The values of SymPy numbers as floats, cached. A sum that cancels
    to near 0 is evaluated again with 50 digits."""

    def __init__(self):
        self.cache = {S.Zero: 0.0}

    def __call__(self, x):
        v = self.cache.get(x)
        if v is None:
            v = self.cache[x] = self._value(x)
        return v

    def _value(self, x):
        try:
            if x.is_Rational:
                return int(x.p) / int(x.q)
            if x is S.Exp1:
                return math.e
            if isinstance(x, _exp):
                return math.exp(self(x.args[0]))
            if isinstance(x, _log):
                return math.log(self(x.args[0]))
            if isinstance(x, Add):
                terms = [self(t) for t in x.args]
                v = math.fsum(terms)
                if abs(v) < 1e-9 * max(map(abs, terms)):
                    v = float(x.evalf(50))
                return v
            if isinstance(x, Mul):
                v = 1.0
                for f in x.args:
                    v *= self(f)
                return v
            if isinstance(x, Pow):
                v = self(x.base) ** self(x.exp)
                if not isinstance(v, complex):
                    return v
        except (OverflowError, ValueError, ZeroDivisionError):
            pass
        v = x.evalf(30)
        try:
            return float(v)
        except OverflowError:
            return math.inf if v > 0 else -math.inf

    def sign(self, x):
        v = self(x)
        return (v > 0) - (v < 0)
