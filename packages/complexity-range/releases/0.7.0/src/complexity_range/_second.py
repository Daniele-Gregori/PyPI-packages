"""Nesting level two in closed form, for the default functions.

With the default functions the numbers of level one are 0, the integers n
and -n, the positive fractions p/q and the square roots k*sqrt(s), with s
square-free and k a positive integer. One more operation gives, in the forms
SymPy writes:

1. a number of level one, or its opposite;
2. the square root of a square root, like sqrt(2)*3**(1/4), as SymPy
   writes it;
3. a sum that does not simplify: r + b, with r rational and b a square root
   of level one, or b1 + b2, two square roots of different square-free
   parts. Its complexity is that of the pair, g(h, c1, c2), so for each
   square root the partners are a window of the operands sorted by
   complexity;
4. a monomial c*sqrt(k), with c rational: every positive one within the
   bound, which is times(c, sqrt(k)) on two numbers of level one, and the
   negative ones that one operation gives from level one: -a*sqrt(k)
   (minus), -n*a*sqrt(k), -(a/n)*sqrt(k) and -(n/(a*k))*sqrt(k) (times
   and divide with -n), for a*sqrt(k) and -n of level one. They are
   written directly, for each square root the coefficients of a window,
   and no pair is formed to find them.
Every rational number of complexity up to x is of level one or its
opposite, so these are all the numbers of level two. A product or a
quotient of two square roots is a rational number or a monomial, and so is
a sum of two square roots of the same square-free part.
"""

import bisect
from fractions import Fraction

from sympy import Add, Mul, Rational

__all__ = ["second_level", "has_closed_form"]

CLOSED = frozenset(("identity", "minus", "sqrt", "plus", "times", "divide"))


def has_closed_form(functions, measure):
    """Whether level two has the closed form: the default functions and a
    measure under which a number is never less complex than its parts."""
    return functions == CLOSED and measure.monotone()


class _Windows:
    """The windows of a list of complexities, sorted, for a partner of
    complexity u: the positions of the c with v <= g(h, u, c) <= x."""

    def __init__(self, measure, v, x):
        self.m = measure
        self.v = v
        self.x = x
        g, h = measure.g, measure.h
        if measure.product and h > 0:
            self.upper = lambda u: x / (h * u) if u else float("inf")
            self.lower = lambda u: v / (h * u) if u else float("-inf")
        elif measure.sum:
            self.upper = lambda u: x - h - u
            self.lower = lambda u: v - h - u
        else:
            self.upper = self.lower = None
        self.pair = lambda u, c: g(g(h, u), c)

    def last(self, cs, u, start=0):
        """The end (exclusive) of the window in cs, from start."""
        at_most = self.m.at_most
        if self.upper is not None:
            lim = self.upper(u)
            k = bisect.bisect_right(cs, lim, start)
            while k < len(cs) and at_most(cs[k], lim):
                k += 1
            while k > start and not at_most(cs[k - 1], lim):
                k -= 1
            return k
        lo, hi = start, len(cs)
        while lo < hi:
            mid = (lo + hi) // 2
            if at_most(self.pair(u, cs[mid]), self.x):
                lo = mid + 1
            else:
                hi = mid
        return lo

    def first(self, cs, u, start=0):
        """The start of the window in cs, from start."""
        at_least = self.m.at_least
        if self.lower is not None:
            lim = self.lower(u)
            k = bisect.bisect_left(cs, lim, start)
            while k > start and at_least(cs[k - 1], lim):
                k -= 1
            while k < len(cs) and not at_least(cs[k], lim):
                k += 1
            return k
        lo, hi = start, len(cs)
        while lo < hi:
            mid = (lo + hi) // 2
            if at_least(self.pair(u, cs[mid]), self.v):
                hi = mid
            else:
                lo = mid + 1
        return lo


def _root_parts(b):
    """k and s of a square root k*sqrt(s) of level one."""
    if b.is_Pow:
        return 1, int(b.base)
    k, r = b.args
    return int(k), int(r.base)


def second_level(v, x, first, measure):
    """The numbers of complexity from v to x of nesting level two with the
    default functions, as a dict {number: complexity}; first is level one,
    all of it up to x, as a dict {number: complexity}."""
    at_least, at_most = measure.at_least, measure.at_most
    found = {}

    def keep(number):
        c = measure(number)
        if at_least(c, v) and at_most(c, x):
            found[number] = c

    rats = sorted(((c, a) for a, c in first.items()
                   if a.is_Rational and a != 0), key=lambda t: t[0])
    roots = sorted(((c, a) for a, c in first.items() if not a.is_Rational),
                   key=lambda t: t[0])
    rc = [c for c, _ in rats]
    rn = [a for _, a in rats]
    pos = [(c, a) for c, a in rats if a > 0 and a != 1]
    pc = [c for c, _ in pos]
    pn = [Fraction(int(a.p), int(a.q)) for _, a in pos]

    # 1. the numbers of level one and their opposites
    for a in first:
        keep(a)
        keep(-a)

    # 2. the square roots of the square roots
    for _, b in roots:
        keep(b ** Rational(1, 2))

    win = _Windows(measure, v, x)

    # 3. the sums that do not simplify: a square root with the rational
    # numbers of its window, and with the square roots after it of its
    # window that have another square-free part
    parts = [_root_parts(b) for _, b in roots]
    cs = [c for c, _ in roots]
    for i, (cb, b) in enumerate(roots):
        lo, hi = win.first(rc, cb), win.last(rc, cb)
        for r in rn[lo:hi]:
            keep(Add(r, b))
        lo = win.first(cs, cb, i + 1)
        hi = win.last(cs, cb, i + 1)
        s = parts[i][1]
        for j in range(lo, hi):
            if parts[j][1] != s:
                keep(Add(b, roots[j][1]))

    # 4. the monomials c*sqrt(k): for each sqrt(k) of level one the
    # coefficients of its window, among the positive rational numbers of
    # level one (every one of complexity up to x is there)
    coefficients = {}
    for k, s in parts:
        coefficients.setdefault(s, set()).add(k)
    negative = {int(-a) for a in first if a.is_Integer and a < 0}

    def reachable(c, k):
        """Whether -c*sqrt(k) is one operation on level one."""
        ks = coefficients[k]
        if c.denominator == 1 and c.numerator in ks:
            return True
        for a in ks:
            for n in (c / a, a / c, c * a * k):
                if n.denominator == 1 and n.numerator in negative:
                    return True
        return False

    for (cr, root), (k, s) in zip(roots, parts):
        if k != 1:
            continue
        lo, hi = win.first(pc, cr), win.last(pc, cr)
        for c in pn[lo:hi]:
            q = Rational(c.numerator, c.denominator)
            keep(Mul(q, root))
            if reachable(c, s):
                keep(Mul(-q, root))
    return found
