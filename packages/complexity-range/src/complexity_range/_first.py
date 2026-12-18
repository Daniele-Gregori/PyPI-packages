"""Level one by windows: the numbers of complexity from v to x obtained
from the integers 1, ..., N with one combining function.

A scan is a function of one integer n with everything else fixed, like
n/3 or 2*sqrt(n). When n does not simplify with the scan, it is a leaf
of the result, and the complexity of the result grows with n. So the
operands with a result from v to x are a run of consecutive integers,
whose two ends are found by a binary search. The operands that simplify
with a scan give the results of another scan: 6/4 is 3/2, in the scan
of the halves; sqrt(12) is 2*sqrt(3), in the scan of 2*sqrt(s).
Only the results within the bounds are formed, and no SymPy number is
built before its complexity is known, except for the roots of the
integers that are not square-free.
"""

from math import gcd, isqrt

from sympy import E, Integer, Mul, Pow, Rational, S
from sympy import exp as _exp
from sympy import log as _log


def _first_at_least(cf, lo, hi, v, measure):
    """The smallest n in lo..hi with cf(n) >= v, for cf not decreasing;
    hi + 1 if there is none."""
    if measure.at_least(cf(lo), v):
        return lo
    if not measure.at_least(cf(hi), v):
        return hi + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if measure.at_least(cf(mid), v):
            hi = mid
        else:
            lo = mid
    return hi


def _last_at_most(cf, lo, hi, x, measure):
    """The largest n in lo..hi with cf(n) <= x, for cf not decreasing;
    lo - 1 if there is none."""
    if not measure.at_most(cf(lo), x):
        return lo - 1
    if measure.at_most(cf(hi), x):
        return hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if measure.at_most(cf(mid), x):
            lo = mid
        else:
            hi = mid
    return lo


def window(cf, lo, hi, v, x, measure):
    """The run a..b of lo..hi where v <= cf(n) <= x, for cf not
    decreasing; empty when a > b."""
    if lo > hi:
        return lo, lo - 1
    b = _last_at_most(cf, lo, hi, x, measure)
    if b < lo:
        return lo, lo - 1
    return _first_at_least(cf, lo, b, v, measure), b


def _squarefree_table(n):
    free = bytearray([1]) * (n + 1)
    for k in range(2, isqrt(n) + 1):
        free[k * k::k * k] = bytearray(len(free[k * k::k * k]))
    return free


def _factor_table(n):
    """For every integer up to n: its largest prime P, the exponent of P,
    the largest exponent of a prime, and the gcd of the exponents."""
    least = list(range(n + 1))
    for p in range(2, isqrt(n) + 1):
        if least[p] == p:
            for m in range(p * p, n + 1, p):
                if least[m] == m:
                    least[m] = p
    table = [(1, 0, 0, 0)] * (n + 1)
    for m in range(2, n + 1):
        p, r, e = least[m], m, 0
        while r % p == 0:
            r //= p
            e += 1
        if r == 1:
            table[m] = (p, e, e, e)
        else:
            big, e_big, top, common = table[r]
            if p > big:
                big, e_big = p, e
            table[m] = (big, e_big, max(e, top), gcd(e, common))
    return table


def first_level(v, x, functions, measure):
    """The numbers of complexity from v to x of level one, as a dict
    {number: complexity}."""
    found = {}
    n_max = measure.seeds(x)
    g, h = measure.g, measure.h
    at_least, at_most = measure.at_least, measure.at_most

    def keep(number, c):
        if at_least(c, v) and at_most(c, x):
            found[number] = c

    keep(S.Zero, measure.f(0))
    if n_max == 0:
        return found

    # --- the integers: identity, and minus -----------------------------
    a, b = window(measure.integer, 1, n_max, v, x, measure)
    for n in range(a, b + 1):
        c = measure.integer(n)
        found[Integer(n)] = c
        if "minus" in functions:
            found[Integer(-n)] = c

    # --- divide: for each divisor q a scan of the dividends p ------------
    if "divide" in functions:
        q = 2
        while q <= n_max and at_most(measure.rational(1, q), x):
            a, b = window(lambda p: measure.rational(p, q), 1, n_max, v, x,
                          measure)
            for p in range(a, b + 1):
                if gcd(p, q) == 1:
                    found[Rational(p, q)] = measure.rational(p, q)
            q += 1

    # --- square roots: sqrt(k**2 s) is k*sqrt(s), s square-free --------
    free = _squarefree_table(n_max)
    if "sqrt" in functions or "surd" in functions:
        half = measure.rational(1, 2)

        def root_c(s):
            return g(g(h, measure.integer(s)), half)

        for k in range(1, isqrt(n_max) + 1):
            if k == 1:
                cf = root_c
            else:
                cf = (lambda ck: lambda s: g(g(h, ck), root_c(s)))(
                    measure.integer(k))
            a, b = window(cf, 2, n_max // (k * k), v, x, measure)
            for s in range(a, b + 1):
                if free[s]:
                    r = Pow(Integer(s), S.Half)
                    found[r if k == 1 else Mul(Integer(k), r)] = cf(s)

    # --- exp and log ----------------------------------------------------
    if "exp" in functions:
        keep(E, measure.e)
        cf = lambda n: g(g(h, measure.e), measure.integer(n))
        a, b = window(cf, 2, n_max, v, x, measure)
        for n in range(a, b + 1):
            found[_exp(Integer(n))] = cf(n)
    if "log" in functions:
        cf = lambda n: g(h, measure.integer(n))
        a, b = window(cf, 2, n_max, v, x, measure)
        for n in range(a, b + 1):
            found[_log(Integer(n))] = cf(n)

    # --- log2: log(2**j m, 2) is j + log(m)/log(2), m odd -----------------
    if "log2" in functions:
        # log(m)/log(2): the heads Mul, Pow and twice log, the leaves 2, -1, m
        base = measure.fold((h, h, h, h, measure.integer(2),
                             measure.integer(1)))
        j = 0
        while 3 << j <= n_max:
            if j == 0:
                cf = lambda m: g(base, measure.integer(m))
            else:
                cf = (lambda cj: lambda m: g(g(h, cj),
                                             g(base, measure.integer(m))))(
                    measure.integer(j))
            # the odd m = 2 i + 1 from 3 to n_max / 2**j
            a, b = window(lambda i: cf(2 * i + 1), 1,
                          ((n_max >> j) - 1) // 2, v, x, measure)
            for i in range(a, b + 1):
                m = 2 * i + 1
                found[_log(Integer(m << j), 2)] = cf(m)
            j += 1

    # --- surd: n**(1/k) ------------------------------------------------------
    if "surd" in functions and n_max >= 2:
        # square-free n: n**(1/k) stays a power, with the leaves n, 1, k
        def surd_c(n, k):
            return g(g(h, measure.integer(n)), measure.rational(1, k))

        k = 2
        while k <= n_max and at_most(surd_c(2, k), x):
            a, b = window(lambda n: surd_c(n, k), 2, n_max, v, x, measure)
            for n in range(a, b + 1):
                if free[n]:
                    found[Pow(Integer(n), Rational(1, k))] = surd_c(n, k)
            k += 1
        # the other n = p1**e1 p2**e2 ...: when k shares a factor c with the
        # gcd of the exponents, n**(1/k) is the root of the integer
        # n**(1/c) with the index k/c, found with it. Otherwise, above the
        # largest exponent e, the result has the largest prime P of n in a
        # power with an exponent of denominator k/gcd(eP, k), at least k/e:
        # its complexity is at least that of a power with the leaves P, 1
        # and that denominator.
        table = _factor_table(n_max)
        monotone = measure.monotone()
        for n in range(4, n_max + 1):
            if free[n]:
                continue
            big, e_big, e, common = table[n]
            cbig = measure.integer(big)
            k = 2
            while k <= n_max:
                if k > e and monotone:
                    if not at_most(g(g(h, cbig),
                                     measure.rational(1, -(-k // e))), x):
                        break
                    if gcd(common, k) > 1 or not at_most(
                            g(g(h, cbig),
                              measure.rational(1, k // gcd(e_big, k))), x):
                        k += 1
                        continue
                r = Pow(Integer(n), Rational(1, k))
                keep(r, measure(r))
                k += 1

    # --- cbrt: n**(1/3) ------------------------------------------------------
    if "cbrt" in functions and n_max >= 2:
        third = measure.rational(1, 3)

        def cube_c(n):
            return g(g(h, measure.integer(n)), third)

        # square-free n: n**(1/3) stays a power, with the leaves n, 1 and 3
        a, b = window(cube_c, 2, n_max, v, x, measure)
        for n in range(a, b + 1):
            if free[n]:
                found[Pow(Integer(n), Rational(1, 3))] = cube_c(n)
        # the other n: SymPy takes out the cubes and can change the base
        # (4**(1/3) is 2**(2/3), 24**(1/3) is 2*3**(1/3), 12**(1/3) stays).
        # A cube is an integer, which the identity gives. Otherwise the
        # largest prime P of n is in the base of the root, or in the
        # coefficient when 3 divides its exponent: the complexity is at least
        # that of a power with the leaves P, 1 and 3, or that of P
        table = _factor_table(n_max)
        monotone = measure.monotone()
        for n in range(4, n_max + 1):
            if free[n]:
                continue
            big, e_big, _, common = table[n]
            if common % 3 == 0:
                continue
            low = cube_c(big) if e_big % 3 else measure.integer(big)
            if monotone and not at_most(low, x):
                continue
            r = Pow(Integer(n), Rational(1, 3))
            keep(r, measure(r))
    return found
