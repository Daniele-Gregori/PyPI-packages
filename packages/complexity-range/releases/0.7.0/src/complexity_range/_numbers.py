"""The combining functions on SymPy numbers, and their values."""

import math

from sympy import Add, Integer, Mul, Pow, Rational, S
from sympy import exp as _exp
from sympy import log as _log
from sympy import sqrt as _sqrt

FUNCTIONS = ("identity", "minus", "exp", "log", "sqrt", "log2", "cbrt",
             "plus", "times", "divide", "surd")
DEFAULT = ("identity", "minus", "sqrt", "plus", "times", "divide")
UNARY = ("minus", "exp", "log", "sqrt", "log2", "cbrt")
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


def effective(functions):
    """The functions that the fast method applies: with "surd", "sqrt" and
    "cbrt" are left out, since they are its roots of index 2 and 3."""
    if "surd" in functions:
        return functions - {"sqrt", "cbrt"}
    return functions


def apply_unary(name, a, sign=1):
    """The function name on a; sign is the sign of a, needed by "cbrt"."""
    if name == "minus":
        return -a
    if name == "sqrt":
        return _sqrt(a)
    if name == "exp":
        return _exp(a)
    if name == "log":
        return _log(a)
    if name == "cbrt":
        return surd(a, 3, sign)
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
                if not math.isnan(v):
                    return v
            if isinstance(x, Pow):
                v = self(x.base) ** self(x.exp)
                if not isinstance(v, complex) and not math.isnan(v):
                    return v
        except (OverflowError, ValueError, ZeroDivisionError):
            pass
        try:
            v = x.evalf(30)
        except ZeroDivisionError:
            # a division by a number that is 0 but not written 0, as
            # 2**(1/log(2)) - E: not a number
            return math.nan
        try:
            return float(v)
        except OverflowError:
            return math.inf if v > 0 else -math.inf
        except TypeError:
            return math.nan

    def defined(self, x):
        """Whether x is a number: not a division by a number that is 0 but
        not written 0, which SymPy does not see."""
        return not math.isnan(self(x))

    def sign(self, x):
        """The sign of x. A value that is 0 as a float (exp(-exp(exp(4))),
        below the smallest float) is evaluated again with 30 digits, which
        hold any exponent."""
        v = self(x)
        if v == 0 and x != 0:
            v = x.evalf(30)
            return int(bool(v > 0)) - int(bool(v < 0))
        return (v > 0) - (v < 0)
