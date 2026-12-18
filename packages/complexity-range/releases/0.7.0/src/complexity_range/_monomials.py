"""The monomials of square roots in closed form, at every nesting level.

A monomial of square roots is a rational number times powers of integers
whose exponents have a power of 2 as denominator. SymPy writes it, when it
is the product or the quotient of two such monomials so written, in one
form: c * B1**e1 * B2**e2 * ..., with c rational, the exponents distinct
and in (0, 1), and the bases square-free and pairwise coprime (the integer
parts of the exponents go into c, the powers with the same exponent are
joined, the common primes of two bases are taken out). This form is called
canonical here. Its complexity is that of its parts, with the head of the
product counted once: g(h, c(c), c(P1), ...), or c(P1) for a power alone.

Not every root is written so: the square root of a monomial can keep two
powers of one prime (sqrt(8*sqrt(2)) is 2*2**(1/4)*sqrt(2)), and the roots
of other indices can keep a base that is not square-free (12**(1/3)). Such
numbers are not monomials here: they go with every other number.

The product or the quotient of two canonical monomials is a canonical
monomial, no deeper than the deeper of the two (the depth is the largest j
of the denominators 2**j). So their pairs are not formed: the monomials
that a level adds are written directly, by windows (every canonical
monomial of complexity up to x and of depth up to that of the operands),
and each one is kept if one operation gives it from two monomials of the
range, which is a lookup of its value: t/a for times(a, b), a/t for
divide(a, b), t*a for divide(b, a), for an operand a at least as deep as t.
The number kept is the one SymPy gives for the pair.
"""

from fractions import Fraction

from sympy import Mul
from sympy.ntheory import factorint

__all__ = ["Monomials"]

# the exponents are held as integers over 2**_K
_K = 64
_Q = 1 << _K
_MASK = _Q - 1


def _combine(k1, k2, sign):
    """The value of k1*k2 (sign 1) or k1/k2 (sign -1), as a key."""
    c = k1[0] * k2[0] if sign > 0 else k1[0] / k2[0]
    d = dict(k1[1])
    for p, m in k2[1]:
        d[p] = d.get(p, 0) + sign * m
    rad = []
    for p, m in d.items():
        carry = m >> _K
        if carry:
            c *= Fraction(p) ** carry
        r = m & _MASK
        if r:
            rad.append((p, r))
    rad.sort()
    return c, tuple(rad)


class Monomials:
    """The canonical monomials of the range, and the step that finds the
    new ones of a level."""

    def __init__(self, x, measure, rationals, n_max, squarefree):
        self.x = x
        self.m = measure
        self.rc, self.rn = rationals      # the rational numbers, sorted
        self.n_max = n_max
        self.free = squarefree            # free[n] == 1 for square-free n
        self.table = {}                   # key -> number of the range
        self.deep = []                    # (depth, key, number), depth >= 1
        self._primes = {}
        self._powers = {}                 # depth -> powers within x

    # -- keys ------------------------------------------------------------------

    def primes(self, n):
        """The primes of a square-free n, or None."""
        ps = self._primes.get(n)
        if ps is None:
            f = factorint(n)
            ps = tuple(sorted(f)) if all(e == 1 for e in f.values()) else ()
            self._primes[n] = ps
        return ps or None

    def key(self, a):
        """(key, depth) of a canonical monomial of square roots, or None."""
        if a.is_Rational:
            return (Fraction(int(a.p), int(a.q)), ()), 0
        coef = Fraction(1)
        rad = []
        depth = 0
        exponents = set()
        for f in Mul.make_args(a):
            if f.is_Rational:
                coef = Fraction(int(f.p), int(f.q))
                continue
            if not f.is_Pow:
                return None
            b, e = f.args
            if not (b.is_Integer and e.is_Rational) or b <= 1:
                return None
            p, q = int(e.p), int(e.q)
            if q & (q - 1) or not 0 < p < q or q > _Q or e in exponents:
                return None
            exponents.add(e)
            ps = self.primes(int(b))
            if ps is None:
                return None
            m = p * (_Q // q)
            rad.extend((r, m) for r in ps)
            depth = max(depth, q.bit_length() - 1)
        rad.sort()
        for i in range(1, len(rad)):
            if rad[i][0] == rad[i - 1][0]:
                return None
        return (coef, tuple(rad)), depth

    def add(self, a, kd):
        """Record a number of the range, with its key and depth."""
        k, d = kd
        self.table[k] = a
        if d >= 1:
            self.deep.append((d, k, a))

    # -- the monomials within x --------------------------------------------------

    def _power_list(self, depth):
        """The powers B**(a/2**j) of complexity up to x, j <= depth, as
        (complexity, base, numerator over 2**_K), sorted by complexity."""
        out = self._powers.get(depth)
        if out is not None:
            return out
        m, x = self.m, self.x
        g, h = m.g, m.h
        at_most = m.at_most
        out = []
        for j in range(1, depth + 1):
            den = 1 << j
            for a in range(1, den, 2):
                ce = m.rational(a, den)
                if not at_most(g(g(h, m.integer(2)), ce), x):
                    continue
                lo, hi = 2, self.n_max
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if at_most(g(g(h, m.integer(mid)), ce), x):
                        lo = mid
                    else:
                        hi = mid - 1
                num = a * (_Q >> j)
                for b in range(2, lo + 1):
                    if self.free[b]:
                        out.append((g(g(h, m.integer(b)), ce), b, num))
        out.sort(key=lambda t: t[0])
        self._powers[depth] = out
        return out

    def within(self, depth):
        """Every canonical monomial of depth 1 to depth and complexity up to
        x, as {key: depth}: the sets of powers with distinct exponents and
        coprime bases, alone or with a rational coefficient of a window."""
        m, x = self.m, self.x
        g, h = m.g, m.h
        at_most = m.at_most
        powers = self._power_list(depth)
        cs = [c for c, _, _ in powers]
        rc, rn = self.rc, self.rn
        out = {}

        def last(weights, u, head=True):
            # how many of the sorted weights w give g(h, u, w) <= x
            lo, hi = 0, len(weights)
            while lo < hi:
                mid = (lo + hi) // 2
                c = g(g(h, u), weights[mid]) if head else g(u, weights[mid])
                if at_most(c, x):
                    lo = mid + 1
                else:
                    hi = mid
            return lo

        def emit(u, n, rad, d):
            # the set of n powers (weight u, primes rad), alone and with each
            # coefficient of its window
            rad = tuple(sorted(rad))
            if n == 1 or at_most(g(h, u), x):
                out[(Fraction(1), rad)] = d
            for i in range(last(rc, u)):
                c = rn[i]
                if c != 1 and c != 0:
                    out[(Fraction(int(c.p), int(c.q)), rad)] = d

        def extend(start, u, n, rad, used, nums, d):
            emit(u, n, rad, d)
            k = last(cs, u)
            for i in range(start, k):
                c, b, num = powers[i]
                if num in nums:
                    continue
                ps = self.primes(b)
                if any(p in used for p in ps):
                    continue
                j = _K - (num & -num).bit_length() + 1
                extend(i + 1, g(u, c), n + 1, rad + [(p, num) for p in ps],
                       used | set(ps), nums | {num}, max(d, j))

        for i, (c, b, num) in enumerate(powers):
            ps = self.primes(b)
            j = _K - (num & -num).bit_length() + 1
            extend(i + 1, c, 1, [(p, num) for p in ps], set(ps), {num}, j)
        return out

    # -- one level -----------------------------------------------------------------

    def step(self, times):
        """The canonical monomials that times (if among the functions) or
        divide gives from two monomials of the range, and that are not in
        the range: the SymPy numbers of the pairs found."""
        if not self.deep:
            return []
        top = max(d for d, _, _ in self.deep)
        cands = {k: d for k, d in self.within(top).items()
                 if k not in self.table}
        if not cands:
            return []
        ops = sorted(self.deep, key=lambda t: -t[0])
        todo = sorted(cands.items(), key=lambda t: -t[1])
        table = self.table
        found = []
        for da, ka, a in ops:
            # the candidates deeper than a were looked up with the deeper
            # operands, which come first
            todo = [(kt, dt) for kt, dt in todo if dt <= da]
            if not todo:
                break
            rest = []
            for kt, dt in todo:
                if times:
                    b = table.get(_combine(kt, ka, -1))
                    if b is not None:
                        found.append(a * b)
                        continue
                b = table.get(_combine(ka, kt, -1))
                if b is not None:
                    found.append(a / b)
                    continue
                b = table.get(_combine(kt, ka, 1))
                if b is not None:
                    found.append(b / a)
                    continue
                rest.append((kt, dt))
            todo = rest
        return found
