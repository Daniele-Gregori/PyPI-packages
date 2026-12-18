"""The nesting levels by growth.

After level one the operands are any numbers, and the range grows level
by level. Since the identity is always among the combining functions,
the numbers of a level are numbers of the next ones: each level combines
only the new numbers of the level before, with themselves and with all
the others (the other pairs were combined before). The levels end when
no number is new, or at the nesting level asked for.

Which pairs are combined:

- The cut. Two numbers a and b that share nothing that SymPy can merge
  give a result that keeps all their parts: its complexity is exactly
  g(w, U(a), U(b)), from the weights U of the two operands (for a sum,
  its complexity without the head of the sum; for a product, without the
  head of the product). The operands are sorted by weight, and for each
  new operand the partners are a prefix of the sorted list, found by a
  binary search.
- The keys. What SymPy can merge in a sum: the rational terms, and the
  terms with the same irrational part (sqrt(2) and 3*sqrt(2)). In a
  product: the coefficients, the powers of the same base, and the
  radicals of integers with a common prime or with the same exponent
  (sqrt(2)*sqrt(3) is sqrt(6), sqrt(6)*2**(1/4) is 2**(3/4)*sqrt(3)). A
  pair that shares the set S of keys keeps at least the parts of its
  operands without those keys, so its complexity is at least
  g(U_S(a), U_S(b)), with U_S the weight of the parts without the keys
  of S. Each operand is filed under every subset of its keys, with that
  weight, and each family has its own cut.
- A rational number r with another number b: only the coefficient or
  the rational term of b changes (r*b is s*X for b = c*X, with s = r*c;
  r + b is s + Y for b = q + Y, with s = r + q), or, for a product with
  a sum, r is distributed over the terms. So the results within the
  bound come from rational numbers s of small complexity, which are
  enumerated, and r is computed from s.
- Two rational numbers give a rational number: with minus and divide
  every rational number of complexity up to x is in level one, and these
  pairs are skipped; otherwise they are all combined.

- The monomials of square roots. With minus and divide every rational
  number of complexity up to x is in the range from level two, and the
  products and quotients of two monomials of square roots in canonical
  form (_monomials) are found in closed form after the blocks of each
  level: written by windows and kept by a lookup. Their pairs are left out
  of the families and of the products with a rational number.

Every result is then measured: those of complexity up to x that are new
are the operands of the next level. The cut and the keys need a
monotone measure: no weight below the neutral element.
"""

import bisect
from fractions import Fraction
from itertools import combinations
from math import gcd

from sympy import Add, Integer, Mul, Rational, S
from sympy import exp as _exp
from sympy.ntheory import factorint

from ._first import _squarefree_table
from ._monomials import Monomials
from ._numbers import POSITIVE, UNARY, apply_unary, surd

_MAX_KEYS = 10

# the new operands of a level join in blocks: the results of a block are
# measured, and only its new numbers kept, before the next block joins
_BLOCK = 1000


def _primes(n):
    return [p for p in factorint(abs(int(n))) if p > 1]


def _rational_list(x, measure):
    """All the rational numbers of complexity up to x, both signs, sorted
    by complexity, as (complexities, numbers)."""
    n_max = measure.seeds(x)
    pairs = []
    at_most = measure.at_most
    for q in range(1, n_max + 1):
        if not at_most(measure.rational(1, q), x):
            break
        for p in range(0 if q == 1 else 1, n_max + 1):
            c = measure.rational(p, q)
            if not at_most(c, x):
                break
            if gcd(p, q) == 1:
                pairs.append((c, Rational(p, q)))
                if p:
                    pairs.append((c, Rational(-p, q)))
    pairs.sort(key=lambda t: t[0])
    return [c for c, _ in pairs], [r for _, r in pairs]


class _Family:
    """Operands filed under a set of keys, with their weights."""

    __slots__ = ("weights", "members", "dirty")

    def __init__(self):
        self.weights = []
        self.members = []
        self.dirty = False

    def add(self, weight, member):
        self.weights.append(weight)
        self.members.append(member)
        self.dirty = True

    def sort(self):
        if self.dirty:
            order = sorted(range(len(self.weights)),
                           key=self.weights.__getitem__)
            self.weights = [self.weights[i] for i in order]
            self.members = [self.members[i] for i in order]
            self.dirty = False


class _Operand:
    """An operand of the growth, with its pieces for each operation:
    the complexity and the keys of each term (plus), factor (times), or
    factor of its inverse (div), with the full weight U and the weight
    under each subset of keys."""

    __slots__ = ("number", "c", "rational", "pieces", "weights", "inverse",
                 "coefficient", "term", "rest", "mono", "terms")

    def __init__(self, number, c):
        self.number = number
        self.c = c
        self.rational = number.is_Rational
        self.mono = False
        self.terms = None
        self.pieces = {}
        self.weights = {}
        self.inverse = None
        self.coefficient = {}
        self.term = S.Zero
        # the weight without the coefficient or the rational term
        self.rest = {}


class Growth:
    def __init__(self, x, functions, measure, values):
        self.x = x
        self.m = measure
        self.values = values
        self.plus = "plus" in functions
        self.times = "times" in functions
        self.divide = "divide" in functions
        self.surd = "surd" in functions
        self.unary = [f for f in UNARY if f in functions]
        self.skip_rational = "minus" in functions and self.divide
        self.rc, self.rn = _rational_list(x, measure)
        self.monomials = None
        if self.skip_rational:
            n_max = measure.seeds(x)
            self.monomials = Monomials(x, measure, (self.rc, self.rn),
                                       n_max, _squarefree_table(n_max))
        self.seen = set()
        self._sums = {}
        self.operands = {}
        self.rationals = set()
        self.integers = []
        self.irrationals = []
        self.families = {}
        self.fresh = set()
        g, h = measure.g, measure.h
        if measure.product and h > 0:
            self.limit = {True: lambda u: x / (h * u) if u else float("inf"),
                          False: lambda u: x / u if u else float("inf")}
        elif measure.sum:
            self.limit = {True: lambda u: x - h - u, False: lambda u: x - u}
        else:
            self.limit = None

    # -- the cut ---------------------------------------------------------------

    def _count(self, weights, u, head):
        """How many of the sorted weights w give g(h, u, w) <= x (head)
        or g(u, w) <= x."""
        at_most = self.m.at_most
        if self.limit is not None:
            lim = self.limit[head](u)
            k = bisect.bisect_right(weights, lim)
            # float complexities are compared with a tolerance
            while k < len(weights) and at_most(weights[k], lim):
                k += 1
            return k
        g, h, x = self.m.g, self.m.h, self.x
        lo, hi = 0, len(weights)
        while lo < hi:
            mid = (lo + hi) // 2
            c = g(g(h, u), weights[mid]) if head else g(u, weights[mid])
            if at_most(c, x):
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _partners(self, op, kind, family_kind):
        """The members of the families of family_kind that op can be
        combined with, by its weights of kind. Under times and divide two
        monomials of square roots are not combined: the monomials are
        filed apart."""
        out = []
        fams = self.families
        flags = (False,) if op.mono and family_kind != "plus" else (False,
                                                                     True)
        exact = family_kind == "plus"
        for sub, u in op.weights[kind].items():
            for flag in flags:
                fam = fams.get((family_kind, sub, flag))
                if fam is None:
                    continue
                fam.sort()
                k = self._count(fam.weights, u, not sub)
                if exact and sub:
                    out.extend(b for b in fam.members[:k]
                               if self._sum_within(op, b))
                else:
                    out.extend(fam.members[:k])
        return out

    def _term_map(self, a):
        """The terms of a as a sum: {irrational part T: (coefficient,
        weight of the factors of T, how many)}, and the rational term."""
        m = self.m
        fold = m.fold
        terms = {}
        q = Fraction(0)
        for t in Add.make_args(a):
            if t.is_Rational:
                q = Fraction(int(t.p), int(t.q))
                continue
            c, rest = t.as_coeff_Mul()
            factors = Mul.make_args(rest)
            terms[rest] = (Fraction(int(c.p), int(c.q)),
                           fold(m(f) for f in factors), len(factors))
        return terms, q

    def _term_c(self, d, w, n):
        """The complexity of the term d*T, for T of n factors of weight w."""
        m = self.m
        g, h = m.g, m.h
        if d == 1:
            return w if n == 1 else g(h, w)
        return g(g(h, m.rational(d.numerator, d.denominator)), w)

    def _sum_within(self, a, b):
        """Whether a + b is within x. SymPy adds the coefficients of the
        terms with the same irrational part and keeps the factors of every
        term (a term c*T is written with the factors of T), so the
        complexity of the sum is known from the terms of a and b."""
        m = self.m
        g, h = m.g, m.h
        ta, qa = a.terms
        tb, qb = b.terms
        q = qa + qb
        parts = [m.rational(q.numerator, q.denominator)] if q else []
        for t, (c, w, n) in ta.items():
            other = tb.get(t)
            d = c + other[0] if other is not None else c
            if d:
                parts.append(self._term_c(d, w, n))
        for t, (c, w, n) in tb.items():
            if t not in ta:
                parts.append(self._term_c(c, w, n))
        if not parts:
            return True
        if len(parts) == 1:
            return m.at_most(parts[0], self.x)
        c = h
        for p in parts:
            c = g(c, p)
        return m.at_most(c, self.x)

    # -- joining ---------------------------------------------------------------

    def _times_pieces(self, a):
        """The coefficient of a product and its pieces (complexity, keys):
        the coefficient, if not 1, and each other factor."""
        m = self.m
        coef = S.One
        pieces = []
        rest = []
        for factor in Mul.make_args(a):
            if factor.is_Rational:
                coef = factor
                continue
            base, ex = factor.as_base_exp()
            keys = {("B", base)}
            if base.is_Integer:
                keys.update(("P", p) for p in _primes(base))
            # two powers of numbers with the same exponent become one, also
            # with an exponent that is not rational: 2**E*3**E is 6**E
            if base.is_Number and not ex.is_Integer:
                keys.add(("X", ex))
            pieces.append((m(factor), frozenset(keys)))
        rest = m.fold(c for c, _ in pieces)
        if coef != 1:
            if m.product:
                # with the leaf product two integer coefficients give
                # their product exactly: only common primes and two
                # fractions (one head less) give less
                keys = {("QP", p) for p in _primes(coef.p) + _primes(coef.q)}
                if coef.q != 1:
                    keys.add("Qf")
            else:
                keys = {"Q"}
            pieces.append((m(coef), frozenset(keys)))
        return coef, pieces, rest

    def _plus_pieces(self, a):
        """The rational term of a sum and its pieces: each term, the
        rational one with the key Q, the others with their irrational
        part."""
        m = self.m
        q = S.Zero
        pieces = []
        for t in Add.make_args(a):
            if t.is_Rational:
                q = t
                pieces.append((m(t), frozenset(("Q",))))
            else:
                pieces.append((m(t), frozenset((("T", t.as_coeff_Mul()[1]),))))
        return q, pieces

    def _file(self, op, kind, pieces, full):
        """File op under every subset of its keys, for kind; full is its
        weight for the cut (without the head it shares with the result)."""
        fold = self.m.fold
        keys = set()
        for _, k in pieces:
            keys |= k
        weights = {frozenset(): full}
        if len(keys) > _MAX_KEYS:
            weights[frozenset(keys)] = self.m.unit
        else:
            keys = sorted(keys, key=repr)
            for r in range(1, len(keys) + 1):
                for sub in combinations(keys, r):
                    sub = frozenset(sub)
                    weights[sub] = fold(self._kept(c, k, sub)
                                        for c, k in pieces
                                        if not (k & sub) or self._exponents(sub))
        op.weights[kind] = weights
        fams = self.families
        flag = op.mono and kind != "plus"
        for sub, w in weights.items():
            fam = fams.get((kind, sub, flag))
            if fam is None:
                fam = fams[(kind, sub, flag)] = _Family()
            fam.add(w, op)

    @staticmethod
    def _exponents(sub):
        """Whether all the keys of sub are exponents of radicals."""
        return all(isinstance(k, tuple) and k[0] == "X" for k in sub)

    def _kept(self, c, keys, sub):
        """What a piece of complexity c keeps in a pair that shares the keys
        sub. A piece without them keeps all. Two radicals of coprime
        integers with the same exponent e become one: sqrt(2)*sqrt(3) is
        sqrt(6). With the leaf product the merged power has the complexity
        of the two divided by w*c(e), and with the leaf sum it has at least
        that of the two less w + c(e): each keeps a half of it."""
        if not keys & sub:
            return c
        m = self.m
        (e,) = [k[1] for k in keys & sub]
        ce = m(e)
        if m.product:
            return c / (m.h * ce) ** 0.5
        if m.sum:
            return c - (m.h + ce) / 2
        return m.unit

    def join(self, a):
        m = self.m
        op = _Operand(a, m(a))
        self.operands[a] = op
        if self.monomials is not None:
            kd = self.monomials.key(a)
            if kd is not None:
                op.mono = True
                self.monomials.add(a, kd)
        if op.rational:
            self.rationals.add(a)
            if a.is_Integer:
                self.integers.append(a)
            return op
        self.irrationals.append(op)
        if self.plus:
            q, pieces = self._plus_pieces(a)
            op.term = q
            op.terms = self._term_map(a)
            op.rest["plus"] = m.fold(m(t) for t in Add.make_args(a)
                                     if not t.is_Rational)
            op.pieces["plus"] = pieces
            full = m.fold(c for c, _ in pieces) if isinstance(a, Add) else op.c
            self._file(op, "plus", pieces, full)
        if self.times or self.divide:
            coef, pieces, rest = self._times_pieces(a)
            op.coefficient["times"] = coef
            op.rest["times"] = rest
            op.pieces["times"] = pieces
            full = m.fold(c for c, _ in pieces) if isinstance(a, Mul) else op.c
            self._file(op, "times", pieces, full)
        if self.divide:
            inv = 1 / a
            op.inverse = inv
            coef, pieces, rest = self._times_pieces(inv)
            op.coefficient["div"] = coef
            op.rest["div"] = rest
            op.pieces["div"] = pieces
            full = (m.fold(c for c, _ in pieces) if isinstance(inv, Mul)
                    else m(inv))
            self._file(op, "div", pieces, full)
        return op

    # -- a rational operand with another one -----------------------------------

    def _small_rationals(self, w, head):
        """The rational numbers s with g(h, c(s), w) <= x (head) or
        g(c(s), w) <= x, and 1, and -1."""
        k = self._count(self.rc, w, head)
        return [S.One, S.NegativeOne] + self.rn[:k]

    def _scale(self, b, number, kind, new_b, new_r, out, make):
        """The products r*number, with number = coef*X not a sum or a sum,
        for the rational operands r: by the coefficient s = r*coef of the
        result (or of one of its terms, for a sum). make(r) gives the
        result from the rational operand."""
        if isinstance(number, Add):
            info = self._sum_info(number)
            if info is None:
                return
            coef, w, terms, q, exact = info
            candidates = self._small_rationals(w, False)
        else:
            coef = b.coefficient[kind]
            w = b.rest[kind]
            candidates = self._small_rationals(w, True)
            exact = False
        for s in candidates:
            if s == 0:
                continue
            rho = s / coef
            if exact and not self._distributed_within(rho, terms, q):
                continue
            r = make(rho)
            if r in self.rationals and (new_b or r in new_r):
                out.append((r, b.number))

    def _sum_info(self, number):
        """For a sum: the coefficient and the weight of the term with the
        heaviest irrational part, its irrational terms (coefficient, weight
        of the other factors, how many), its rational term, and whether a
        rational factor distributed over it leaves every factor as it is.
        A product with a rational number r is distributed: the result has
        the term r*c*T for each term c*T, so it has at least the heaviest
        one, and when no factor T changes, its complexity is known."""
        info = self._sums.get(number)
        if info is not None or number in self._sums:
            return info
        m = self.m
        fold = m.fold
        best = None
        terms = []
        q = Fraction(0)
        exact = True
        for t in number.args:
            if t.is_Rational:
                q = Fraction(int(t.p), int(t.q))
                continue
            c, rest = t.as_coeff_Mul()
            factors = Mul.make_args(rest)
            w = fold(m(f) for f in factors)
            terms.append((Fraction(int(c.p), int(c.q)), w, len(factors)))
            if best is None or w > best[1]:
                best = (c, w)
            # a factor changes only when two powers of numbers merge, which
            # they do not in a monomial in canonical form
            if sum(1 for f in factors if f.is_Pow and f.base.is_Number) > 1:
                mono = self.monomials
                if mono is None or mono.key(rest) is None:
                    exact = False
        info = None if best is None else (best[0], best[1], terms, q, exact)
        self._sums[number] = info
        return info

    def _distributed_within(self, rho, terms, q):
        """Whether rho times the sum with these terms is within x, when no
        factor changes: each term keeps its factors with the coefficient
        rho*c, and the rational term is rho*q."""
        m = self.m
        g, h = m.g, m.h
        rho = Fraction(int(rho.p), int(rho.q))
        c = h
        if q:
            r = rho * q
            c = g(c, m.rational(r.numerator, r.denominator))
        for ci, wi, n in terms:
            d = rho * ci
            if d == 1:
                ct = wi if n == 1 else g(h, wi)
            else:
                ct = g(g(h, m.rational(d.numerator, d.denominator)), wi)
            c = g(c, ct)
        return m.at_most(c, self.x)

    def _rationals_with(self, b, new_r, out):
        new_b = b.number in self.fresh
        a = b.number
        m = self.m
        if self.plus:
            u = b.rest["plus"]
            for s in [S.Zero] + self.rn[:self._count(self.rc, u, True)]:
                r = s - b.term
                if r != 0 and r in self.rationals and (new_b or r in new_r):
                    out.append(r + a)
        if (self.times or self.divide) and not b.mono:
            pairs = []
            if self.times:
                # r*b
                self._scale(b, a, "times", new_b, new_r, pairs, lambda r: r)
                out.extend(r * n for r, n in pairs)
            if self.divide:
                # b/r = b*(1/r)
                pairs = []
                self._scale(b, a, "times", new_b, new_r, pairs, lambda r: 1 / r)
                out.extend(n / r for r, n in pairs)
                # r/b = r*(1/b)
                pairs = []
                self._scale(b, b.inverse, "div", new_b, new_r, pairs,
                            lambda r: r)
                out.extend(r / n for r, n in pairs)

    # -- one level ---------------------------------------------------------------

    def level(self, fresh):
        """The new numbers of one more operation: the operands fresh join in
        blocks, each combined with itself and with all the operands that
        joined before it. Every result is selected as soon as it is formed
        and kept only if it is new, so neither the results of a block nor
        their complexities are held. With the monomials, those of the level
        come after its blocks, when every number of the range is an
        operand."""
        new = set()
        out = _Selection(self, new)
        for i in range(0, len(fresh), _BLOCK):
            self._block(fresh[i:i + _BLOCK], out)
        if self.monomials is not None:
            out.extend(self.monomials.step(self.times))
        return new

    def _block(self, fresh, out):
        """The results of the operands fresh with themselves and with all
        the operands joined before them, given to out as they are formed."""
        self.fresh = set(fresh)
        ops = [self.join(a) for a in fresh]
        new_r = {op.number for op in ops if op.rational}
        values = self.values

        # 1. one operand
        for name in self.unary:
            for a in fresh:
                sign = values.sign(a)
                if name in POSITIVE and sign <= 0:
                    continue
                out.append(apply_unary(name, a, sign))

        # 2. two rational operands
        if new_r and not self.skip_rational:
            rats = list(self.rationals)
            for r in new_r:
                for s in rats:
                    if self.plus:
                        out.append(r + s)
                    if self.times:
                        out.append(r * s)
                    if self.divide:
                        out.append(r / s)
                        out.append(s / r)

        # 3. a rational operand with another one
        if self.rationals:
            for b in self.irrationals:
                if new_r or b.number in self.fresh:
                    self._rationals_with(b, new_r, out)

        # 4. two other operands: the cut and the families
        for op in ops:
            if op.rational:
                continue
            a = op.number
            if self.plus:
                out.extend(a + b.number
                           for b in self._partners(op, "plus", "plus"))
            if self.times:
                out.extend(a * b.number
                           for b in self._partners(op, "times", "times"))
            if self.divide:
                out.extend(a / b.number
                           for b in self._partners(op, "times", "div"))
                out.extend(b.number / a
                           for b in self._partners(op, "div", "times")
                           if b.number not in self.fresh)

        # 5. surd with an integer operand
        if self.surd:
            self._surds(ops, out)

    # -- surd ------------------------------------------------------------------

    def _material(self, a):
        """(B, M): a lower bound of the complexity of what a root of a
        keeps of a, and the largest numerator that divides the index in
        the exponents of the root."""
        m = self.m
        if a.is_Rational:
            fa = factorint(abs(int(a.p)))
            fa.update(factorint(int(a.q)))
            ps = [p for p in fa if p > 1]
            if not ps:
                return m.unit, 1
            return m.f(max(ps)), max(fa[p] for p in ps)
        if isinstance(a, _exp):
            z = a.args[0]
            return m.e, (abs(int(z.p)) if z.is_Rational else 1)
        if isinstance(a, Mul):
            parts = [self._material(f) for f in a.args]
            return max(b for b, _ in parts), max(n for _, n in parts)
        if a.is_Pow:
            base, ex = a.as_base_exp()
            b, n = self._material(base)
            return b, n * (abs(int(ex.p)) if ex.is_Rational else 1)
        if isinstance(a, Add):
            return m.fold(m(t.as_coeff_Mul()[1]) for t in a.args
                          if not t.is_Rational), 1
        return m(a), 1

    def _surd_limit(self, a):
        """The largest |n| for which surd(a, n) can be within x: the root
        has a power (or exp) with the material of a and an exponent of
        denominator at least |n|/M."""
        m = self.m
        if a in (S.One, S.NegativeOne):
            return 1
        b, mm = self._material(a)
        g, h, x = m.g, m.h, self.x
        at_most = m.at_most

        def low(n):
            return g(g(h, b), m.rational(1, -(-n // mm)))

        lo, hi = 1, 2
        while at_most(low(hi), x):
            lo, hi = hi, 2 * hi
            if hi > 1 << 40:
                return hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if at_most(low(mid), x):
                lo = mid
            else:
                hi = mid
        return lo

    def _surds(self, ops, out):
        values = self.values
        ints = sorted(self.integers, key=abs)
        sizes = [abs(int(n)) for n in ints]
        new_ints = [n for n in ints if n in self.fresh]
        todo = [(op.number, ints, sizes) for op in ops]
        if new_ints:
            new_sizes = [abs(int(n)) for n in new_ints]
            todo.extend((a, new_ints, new_sizes) for a in self.operands
                        if a not in self.fresh)
        for a, ns, sz in todo:
            s = values.sign(a)
            if s == 0:
                continue
            k = bisect.bisect_right(sz, self._surd_limit(a))
            for n in ns[:k]:
                r = surd(a, n, s)
                if r is not None:
                    out.append(r)


class _Selection:
    """The results of a level, selected as they are formed: a result is
    kept if it is not in the range, real and of complexity up to x. It is
    measured without keeping its complexity. The results thrown away are
    remembered, up to a number, so that a result formed again is not
    measured again; the numbers kept are the new ones."""

    __slots__ = ("append", "extend")

    _NOT_REAL = (S.ImaginaryUnit, S.ComplexInfinity, S.NaN)
    _REMEMBER = 50_000

    def __init__(self, growth, new):
        seen, once, at_most, x = growth.seen, growth.m.once, growth.m.at_most, growth.x
        defined = growth.values.defined
        not_real, remember = self._NOT_REAL, self._REMEMBER
        thrown = set()

        def append(r):
            if r in seen or r in new or r in thrown:
                return
            try:
                c = once(r)
            except ValueError:
                return  # a leaf with no complexity: not a real number
            if at_most(c, x):
                if not r.has(*not_real) and defined(r):
                    new.add(r)
                return
            if len(thrown) >= remember:
                thrown.clear()
            thrown.add(r)

        def extend(results):
            for r in results:
                append(r)

        self.append = append
        self.extend = extend


def grow(first, x, functions, measure, values, levels, second=None):
    """The numbers of complexity up to x after levels operations, from
    the numbers first of level one (a set, with 0), and from those of
    level two when its closed form second is given."""
    gr = Growth(x, functions, measure, values)
    n_max = measure.seeds(x)
    # the seeds are old operands: their results are level one
    for k in range(1, n_max + 1):
        gr.join(Integer(k))
    seen = gr.seen
    seen.update(first)
    fresh = [a for a in first
             if a != 0 and not (a.is_Integer and 1 <= a <= n_max)]
    level = 1
    if second is not None and levels > 1:
        # level two by the closed form: the numbers of level one are old
        # operands too, and the new ones are those of level two
        for a in fresh:
            gr.join(a)
        fresh = [a for a in second if a not in seen]
        seen.update(fresh)
        level = 2
    while level < levels and fresh:
        new = gr.level(fresh)
        seen.update(new)
        fresh = list(new)
        level += 1
    return seen
