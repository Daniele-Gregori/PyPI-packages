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

Every result is then measured: those of complexity up to x that are new
are the operands of the next level. The cut and the keys need a
monotone measure: no weight below the neutral element.
"""

import bisect
from itertools import combinations
from math import gcd

from sympy import Add, Integer, Mul, Rational, S
from sympy import exp as _exp
from sympy.ntheory import factorint

from ._numbers import POSITIVE, UNARY, apply_unary, surd

_MAX_KEYS = 10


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
                 "coefficient", "term", "rest")

    def __init__(self, number, c):
        self.number = number
        self.c = c
        self.rational = number.is_Rational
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
        combined with, by its weights of kind."""
        out = []
        fams = self.families
        for sub, u in op.weights[kind].items():
            fam = fams.get((family_kind, sub))
            if fam is None:
                continue
            fam.sort()
            k = self._count(fam.weights, u, not sub)
            out.extend(fam.members[:k])
        return out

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
                if ex.is_Rational and not ex.is_Integer:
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
        for sub, w in weights.items():
            fam = fams.get((kind, sub))
            if fam is None:
                fam = fams[(kind, sub)] = _Family()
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
        if op.rational:
            self.rationals.add(a)
            if a.is_Integer:
                self.integers.append(a)
            return op
        self.irrationals.append(op)
        if self.plus:
            q, pieces = self._plus_pieces(a)
            op.term = q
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
        m = self.m
        fold = m.fold
        if isinstance(number, Add):
            # r is distributed: the result has the term s*T of the heaviest
            # irrational part T, of complexity at least g(c(s), W(T))
            best = None
            for t in number.args:
                if t.is_Rational:
                    continue
                coef, rest = t.as_coeff_Mul()
                w = fold(m(f) for f in Mul.make_args(rest))
                if best is None or w > best[1]:
                    best = (coef, w)
            if best is None:
                return
            coef, w = best
            candidates = self._small_rationals(w, False)
        else:
            coef = b.coefficient[kind]
            w = b.rest[kind]
            candidates = self._small_rationals(w, True)
        for s in candidates:
            if s == 0:
                continue
            r = make(s / coef)
            if r in self.rationals and (new_b or r in new_r):
                out.append((r, b.number))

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
        if self.times or self.divide:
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
        """The results of the operands fresh with themselves and with all
        the others."""
        self.fresh = set(fresh)
        ops = [self.join(a) for a in fresh]
        new_r = {op.number for op in ops if op.rational}
        out = []
        values = self.values

        # 1. one operand
        for name in self.unary:
            for a in fresh:
                if name in POSITIVE and values.sign(a) <= 0:
                    continue
                out.append(apply_unary(name, a))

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
        return out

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


def grow(first, x, functions, measure, values, levels):
    """The numbers of complexity up to x after levels operations, from
    the numbers first of level one (a set, with 0)."""
    gr = Growth(x, functions, measure, values)
    n_max = measure.seeds(x)
    # the seeds are old operands: their results are level one
    for k in range(1, n_max + 1):
        gr.join(Integer(k))
    seen = set(first)
    fresh = [a for a in first
             if a != 0 and not (a.is_Integer and 1 <= a <= n_max)]
    level = 1
    at_most = measure.at_most
    while level < levels and fresh:
        new = []
        for r in set(gr.level(fresh)):
            if r in seen:
                continue
            if r.has(S.ImaginaryUnit, S.ComplexInfinity, S.NaN):
                continue
            if at_most(measure(r), x):
                seen.add(r)
                new.append(r)
        fresh = new
        level += 1
    return seen
