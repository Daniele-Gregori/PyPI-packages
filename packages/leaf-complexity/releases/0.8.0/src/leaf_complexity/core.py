"""
Core implementation of leaf_complexity.

Any symbolic expression can be viewed as a tree of heads (operators,
function symbols, containers) and leaves (numbers, symbols). Counting
the leaves is the simplest measure of complexity; leaf_complexity
directly extends the count by weighing each numeric leaf by its
absolute value and then taking the total, with non-numeric leaves
counting 1. More generally, a custom function f can be applied to each
leaf before totaling, and the total itself can be replaced by
recursively applying another unary or binary wrapping function g.

This is a direct translation of the Wolfram Language resource function
LeafComplexity 1.1.0 (by the same author), including its options
Heads -> True | False, "DecomposedHeads" and "SymbolWeights". It
follows the same recursive decomposition: by default rational numbers
are split into numerator and denominator and complex numeric literals
into real and imaginary part, while dictionaries (the analog of WL
Associations) are scanned over their values only. The option
decomposed_heads chooses which of these special heads are decomposed,
and symbol_weights how each symbol (heads included) is weighed.

An important detail of the design, kept from the Wolfram original:
since in the most general usage case one may sometimes want to choose
as wrapping function g a product instead of the default sum, then in
order to avoid returning identically null results, all usage cases are
implemented as recursions starting from initial condition 1 instead of
0. This in practice induces the somewhat awkward "correspondence
principle" that if all leaves are equal to 1 or -1, leaf_complexity
equals the leaf count (heads included) plus 1.

Author: Daniele Gregori
"""

from collections.abc import Mapping
from fractions import Fraction

from sympy import Add, Basic, Expr, Float, Integer, Mul, Pow, Rational, S, Symbol
from sympy.core.numbers import NumberSymbol
from sympy.functions.elementary.exponential import exp as _sympy_exp


def _gaussian_parts(expr):
    """Structurally decompose a Gaussian numeric literal a + b*I.

    In the Wolfram Language a numeric complex literal like 3 + 2 I is a
    single Complex atom, whereas SymPy spreads it over Add/Mul nodes.
    This helper detects subexpressions built purely from numeric
    literals and the imaginary unit, returning (re, im) as SymPy
    numbers, or None if expr is not such a literal.
    """
    if isinstance(expr, (Rational, Float)):
        return expr, S.Zero
    if expr is S.ImaginaryUnit:
        return S.Zero, S.One
    if isinstance(expr, Mul):
        coeff = S.One
        n_imaginary = 0
        for arg in expr.args:
            if arg is S.ImaginaryUnit:
                n_imaginary += 1
            elif isinstance(arg, (Rational, Float)):
                coeff = coeff * arg
            else:
                return None
        if n_imaginary > 1:
            return None
        return (coeff, S.Zero) if n_imaginary == 0 else (S.Zero, coeff)
    if isinstance(expr, Add):
        re = im = S.Zero
        for arg in expr.args:
            parts = _gaussian_parts(arg)
            if parts is None:
                return None
            re, im = re + parts[0], im + parts[1]
        return re, im
    return None


def _scanner(heads, emit, weigh, decompose):
    """Build the recursive scan mirroring the WL definitions.

    The returned scan(expr) visits expr in the same depth-first,
    head-first order as Scan[..., expr, Heads -> heads] and calls
    emit(value) once per visited leaf, following the definitions of
    lc (all nodes) and plc (proper leaf nodes) rule by rule:

    - lc[e:_Integer|_Real]: a number emits its (signed) value;
    - lc[e_Symbol]: a symbol emits its weight. With the default
      weights (weigh is None, i.e. symrls === defsymrls) that is the
      symbol itself if numeric (pi, E, ...) and 1 otherwise; with
      custom weights it is weigh(e), the analog of e /. symrls. The
      heads of compound nodes are symbols too, visited only if heads
      is True;
    - lc[e_DirectedInfinity]: an infinity emits itself;
    - lc[e_Complex], lc[e_Rational]: a complex or rational number is
      scanned over its ReIm or NumeratorDenominator list if its head is
      decomposed, and emits itself otherwise;
    - lc[e_Association]: a dict is scanned over Normal[e], its list of
      key-value pairs, if decomposed, and over its values otherwise;
    - lc[e_] /; !AtomQ[e]: any other compound node is scanned over its
      head and arguments;
    - lc[e_]: any other atom (e.g. a string) emits 1.
    """
    dec_rational = Rational in decompose
    dec_complex = complex in decompose
    dec_dict = dict in decompose

    if weigh is None:
        # symrls === defsymrls: If[NumericQ[e], AddTo[s, Abs@e], Increment[s]]
        def symbol(sym):
            emit(sym if isinstance(sym, NumberSymbol) else 1)
    else:
        # AddTo[s, Abs[e /. symrls]]
        def symbol(sym):
            emit(weigh(sym))

    if heads:
        head = symbol
    else:
        # Scan[..., Heads -> False]: heads are not visited
        def head(sym):
            pass

    def complex_number(expr, re, im):
        # lc[e_Complex]
        if dec_complex:
            head(list)  # Scan[lc, ReIm[e], Heads -> True]
            scan(re)
            scan(im)
        else:
            emit(expr)  # AddTo[s, Abs@e]

    def rational_number(expr, numerator, denominator):
        # lc[e_Rational]
        if dec_rational:
            head(list)  # Scan[lc, NumeratorDenominator[e], Heads -> True]
            scan(numerator)
            scan(denominator)
        else:
            emit(expr)  # AddTo[s, Abs@e]

    def scan(expr):
        # --- Python scalars -------------------------------------------------
        if isinstance(expr, bool):
            symbol(expr)  # True and False are symbols in WL
        elif isinstance(expr, (int, float)):
            emit(expr)
        elif isinstance(expr, complex):
            complex_number(expr, expr.real, expr.imag)
        elif isinstance(expr, Fraction):
            rational_number(expr, expr.numerator, expr.denominator)
        elif isinstance(expr, str):
            emit(1)

        # --- Python containers ----------------------------------------------
        elif isinstance(expr, dict):
            # lc[e_Association]
            if dec_dict:
                scan(list(expr.items()))  # Scan[lc, Normal[e], Heads -> True]
            else:
                head(type(expr))  # Scan[lc, e, Heads -> True]
                for value in expr.values():
                    scan(value)
        elif isinstance(expr, (list, tuple, set, frozenset)):
            # like WL List
            head(type(expr))
            for element in expr:
                scan(element)

        # --- SymPy expressions ----------------------------------------------
        elif isinstance(expr, Basic):
            scan_sympy(expr)

        # anything else is an opaque non-numeric atom
        else:
            emit(1)

    def scan_sympy(expr):
        if isinstance(expr, (Integer, Float)):
            emit(expr)
            return
        if isinstance(expr, Rational):
            rational_number(expr, Integer(expr.p), Integer(expr.q))
            return
        if (expr is S.Infinity or expr is S.NegativeInfinity
                or expr is S.ComplexInfinity):
            emit(expr)  # lc[e_DirectedInfinity]
            return

        # complex numeric literals, like WL Complex atoms
        parts = _gaussian_parts(expr)
        if parts is not None and parts[1] != 0:
            complex_number(expr, parts[0], parts[1])
            return

        if isinstance(expr, _sympy_exp):
            # SymPy writes E**z as exp(z); WL keeps Power[E, z]
            head(Pow)
            symbol(S.Exp1)
            scan(expr.args[0])
            return

        args = expr.args
        if not args:
            # Symbol, NumberSymbol (pi, E, ...) and the other atoms
            # that are symbols in WL (nan ~ Indeterminate, true, false)
            symbol(expr)
            return

        if isinstance(expr, (Add, Mul)):
            # WL collects numeric terms/factors into a single Complex atom
            # (e.g. 3 + 2 I + x has two args in WL, three in SymPy); group
            # Gaussian literal args back together to match
            literal_idx = {
                i for i, arg in enumerate(args)
                if _gaussian_parts(arg) is not None
            }
            if 2 <= len(literal_idx) < len(args):
                head(expr.func)
                scan(expr.func(*[args[i] for i in literal_idx]))
                for i, arg in enumerate(args):
                    if i not in literal_idx:
                        scan(arg)
                return

        head(expr.func)
        for arg in args:
            scan(arg)

    return scan


# The three accumulations below mirror, pairwise through the heads
# flag, the six specialized WL recursions: leafComplexity/
# properLeafComplexity, scalingLeafComplexity/
# scalingProperLeafComplexity and wrappingLeafComplexity/
# wrappingProperLeafComplexity. Each starts from the initial condition
# 1 (see the module docstring), like Block[{s = 1}, ...].

def _leaf_complexity(expr, heads, weigh, decompose):
    s = 1

    def emit(value):
        nonlocal s
        s = s + abs(value)

    _scanner(heads, emit, weigh, decompose)(expr)
    return s


def _scaling_leaf_complexity(expr, f, heads, weigh, decompose):
    s = 1

    def emit(value):
        nonlocal s
        s = s + f(value)

    _scanner(heads, emit, weigh, decompose)(expr)
    return s


def _wrapping_leaf_complexity(expr, f, g, heads, weigh, decompose):
    s = 1

    def emit(value):
        nonlocal s
        s = g(s, f(value))

    _scanner(heads, emit, weigh, decompose)(expr)
    return s


_DECOMPOSABLE_HEADS = {
    Rational: Rational,
    Fraction: Rational,
    complex: complex,
    dict: dict,
}


def _decomposed_heads(option):
    """Normalize decomposed_heads, like Flatten@List@OptionValue[...]."""
    if option is None:
        return frozenset()
    if not isinstance(option, (list, tuple, set, frozenset)):
        option = [option]
    decompose = set()
    for entry in option:
        if entry is None:
            continue
        try:
            decompose.add(_DECOMPOSABLE_HEADS[entry])
        except (KeyError, TypeError):
            raise ValueError(
                "decomposed_heads must be None, Rational, complex, dict "
                f"or a list of them, got {entry!r}") from None
    return frozenset(decompose)


def _unchanged(sym):
    """A symbol matched by no weight, left unchanged as by ReplaceAll.

    Heads (SymPy classes, Python types) and booleans have no SymPy
    expression form, so they stay symbolic under their name.
    """
    if isinstance(sym, Expr):
        return sym
    return Symbol(getattr(sym, "__name__", None) or str(sym))


def _symbol_weights(option):
    """Build weigh(sym), the analog of e /. symrls, or None for the
    default weights {e_?NumericQ :> e, _Symbol -> 1}."""
    if option is None:
        return None
    if isinstance(option, Mapping):
        exact = {}
        for key, weight in option.items():
            if key is Symbol:
                # like the rule _Symbol -> weight: it matches all the
                # remaining symbols, so the rules after it never apply
                return lambda sym: exact.get(sym, weight)
            exact[key] = weight
        return lambda sym: exact[sym] if sym in exact else _unchanged(sym)
    if callable(option):
        return option
    raise TypeError(
        f"symbol_weights must be None, a dict or a callable, got {option!r}")


def _normalize(value):
    """Convert exact SymPy numbers back to plain Python numbers."""
    if isinstance(value, Integer):
        return int(value)
    if isinstance(value, Float):
        return float(value)
    return value


def leaf_complexity(expr, f=None, g=None, heads=True, *,
                    decomposed_heads=(Rational, complex),
                    symbol_weights=None):
    """
    Compute a sum or other complexity measure over all atoms of an
    expression.

    Direct translation of the Wolfram Language resource function
    LeafComplexity 1.1.0. In the basic form leaf_complexity(expr) gives
    the sum of all the numeric indivisible subexpressions in expr: each
    numeric leaf contributes its absolute value, and any other node
    (non-numeric leaves and heads) contributes 1. With a function f,
    leaf_complexity(expr, f) applies f to each indivisible
    subexpression (heads and non-numeric leaves as f(1), infinities as
    f of the infinity itself) and takes the total. With a further
    wrapping function g, leaf_complexity(expr, f, g) recursively
    applies s = g(s, f(leaf)) over the leaves instead of summing;
    choosing an additive g recovers the other usage cases.

    All usage cases are recursions starting from the initial condition
    1 instead of 0, so that a multiplicative wrapping g does not return
    identically null results. In particular, if all leaves are equal to
    1 or -1, leaf_complexity(expr) equals the leaf count (heads
    included) plus 1.

    Even if already atomic, rational numbers are decomposed by default
    into numerator and denominator and complex numeric literals into
    real and imaginary part, while dictionaries are scanned over their
    values.

    leaf_complexity can work as a measure of complexity for algebraic
    expressions, e.g. as the measure argument of sympy.simplify.

    Parameters
    ----------
    expr : sympy expression, number, or (nested) container
        The expression whose leaves are measured.
    f : callable, optional
        Function applied to each leaf value before totaling. Heads and
        non-numeric leaves contribute f of their weight (1 by default);
        infinities contribute f(oo), f(-oo) or f(zoo). If None
        (default), every leaf contributes the absolute value of its
        value or weight (equivalent to f=abs).
    g : callable, optional
        Binary wrapping function recursively applied as g(s, f(leaf))
        in place of the sum s + f(leaf); requires f. The Wolfram
        "unary" usage corresponds to a two-argument callable ignoring
        one of its arguments.
    heads : bool, optional
        If False, only proper leaf nodes are visited (heads and parent
        nodes contribute nothing), like the option Heads -> False.
    decomposed_heads : None, type or tuple of types, optional
        Which special heads are decomposed further, like the option
        "DecomposedHeads": Rational (rational numbers, SymPy or
        fractions.Fraction, into numerator and denominator), complex
        (complex numeric literals, Python or SymPy, into real and
        imaginary part), dict (dictionaries into their list of
        key-value pairs, the analog of Normal, so that the keys count
        too), a tuple of them, or None. A special number that is not
        decomposed contributes its absolute value (or f of itself); a
        dict that is not decomposed is scanned over its values. Default
        (Rational, complex). Other values raise ValueError.
    symbol_weights : dict or callable, optional
        How to weigh each symbol leaf, like the option "SymbolWeights".
        Symbol leaves are the SymPy symbols and numeric constants (pi,
        E, ...), True and False, and the heads: the SymPy class of each
        node (Add, Mul, Pow, sin, ...), the type of each container
        (list, tuple, dict, ...) and list for the parts of a decomposed
        number. A dict maps them to their weights; the key Symbol
        stands for the pattern _Symbol and weighs every other symbol,
        and as with ReplaceAll the keys after it never apply. A symbol
        matched by no key is left unchanged, so that e.g. x contributes
        Abs(x). A callable is called on each symbol leaf and returns
        its weight. As in WL, exp(z) is measured as the power E**z, so
        weights go to E and Pow rather than to exp. If None (default),
        numeric constants weigh their value and every other symbol 1,
        like {e_?NumericQ :> e, _Symbol -> 1}.

    Returns
    -------
    int, float, or sympy expression
        The complexity measure. Integer and float results are returned
        as plain Python numbers; other results (e.g. rational numbers,
        or expressions involving pi or E) as SymPy objects.

    Examples
    --------
    >>> from sympy import symbols, log, sin
    >>> x = symbols('x')
    >>> leaf_complexity(x + 2)
    5
    >>> leaf_complexity(x + 10)
    13
    >>> leaf_complexity(x + 1000000, lambda v: log(v, 10))
    7
    >>> leaf_complexity(x + 1, heads=False)
    3
    >>> leaf_complexity(Rational(1, 2), decomposed_heads=None)
    3/2
    >>> leaf_complexity(sin(sin(1)), symbol_weights={sin: 2})
    6
    """
    decompose = _decomposed_heads(decomposed_heads)
    weigh = _symbol_weights(symbol_weights)
    if g is not None:
        if f is None:
            raise TypeError("the wrapping function g requires "
                            "a leaf function f")
        if not callable(f):
            raise TypeError(f"f must be callable, got {f!r}")
        if not callable(g):
            raise TypeError(f"g must be callable, got {g!r}")
        return _normalize(
            _wrapping_leaf_complexity(expr, f, g, heads, weigh, decompose))
    if f is not None:
        if not callable(f):
            raise TypeError(f"f must be callable, got {f!r}")
        return _normalize(
            _scaling_leaf_complexity(expr, f, heads, weigh, decompose))
    return _normalize(_leaf_complexity(expr, heads, weigh, decompose))
