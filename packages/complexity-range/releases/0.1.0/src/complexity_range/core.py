"""
Core implementation of complexity_range.

A range is usually bounded by size. complexity_range(x) is bounded by
complexity instead. Its operands are the positive integers of
complexity up to x; they are combined with one elementary operation
(negation, reciprocal, square root, sum, difference, product,
quotient), and the results whose complexity does not exceed x are
returned, sorted by complexity or by value.

The default complexity is the leaf complexity, of the package
leaf-complexity, minus 1, so that it starts from 0:

- an integer n has complexity |n|;
- a fraction p/q in lowest terms has complexity p + q + 1;
- a square root sqrt(s) has complexity s + 5;
- a multiple k*sqrt(s) of a square root has complexity k + s + 6.

With these formulas the default range is written down directly in
order of complexity, without measuring any number. Another complexity
function has to be monotonic, which allows to stop each scan at the
first number above the bound.

Author: Daniele Gregori
"""

from math import floor, gcd

from sympy import Integer, Rational, sqrt

# Most positive integers scanned before deciding that a complexity
# function does not grow with them.
_MAX_OPERANDS = 10 ** 6

# Every number found is an entry (complexity, sign, numerator,
# denominator, root, number), where sign * numerator / denominator is
# the sign and the square of the number, which order it exactly by
# value, and root is None or the pair (s, k) of a square root
# k*sqrt(s).


def _integer(k, complexity):
    return (complexity, (k > 0) - (k < 0), k * k, 1, None, Integer(k))


def _fraction(p, q, complexity):
    return (complexity, 1, p * p, q * q, None, Rational(p, q))


def _square_root(a):
    """sqrt(a) as (s, k, root), with root = k*sqrt(s) and s squarefree,
    or None if a is a perfect square: sqrt(8) is (2, 2, 2*sqrt(2))."""
    root = sqrt(Integer(a))
    if root.is_Integer:
        return None
    coefficient, radical = root.as_coeff_Mul()
    return int(radical.base), int(coefficient), root


def _range_length(x):
    """The number of default operands: the integers from 1 to floor(x)."""
    try:
        return max(int(floor(x)), 0)
    except (TypeError, ValueError, OverflowError):
        raise TypeError(f"x must be a finite real number, got {x!r}") from None


def _default_entries(n):
    """The range for the default complexity, in order of complexity.

    The operands are the integers from 1 to n. The results of
    complexity c are, in this order:

    - the integers -c and c (only 0 for c = 0);
    - between them, the fractions p/q in lowest terms with
      p + q + 1 = c, which grow with p;
    - the square roots sqrt(s) with s + 5 = c and k*sqrt(s) with
      k + s + 6 = c, by s, among those of the integers up to n.
    """
    if n < 1:
        return []

    roots = {}
    for a in range(2, n + 1):
        found = _square_root(a)
        if found is None:
            continue
        s, k, root = found
        complexity = s + 5 if k == 1 else k + s + 6
        if complexity <= n:
            roots.setdefault(complexity, []).append(
                (complexity, 1, a, 1, (s, k), root))

    entries = [_integer(0, 0)]
    for c in range(1, n + 1):
        entries.append(_integer(-c, c))
        # q = c - 1 - p >= 2, and gcd(p, q) = gcd(p, c - 1)
        entries.extend(_fraction(p, c - 1 - p, c)
                       for p in range(1, c - 2) if gcd(p, c - 1) == 1)
        entries.append(_integer(c, c))
        if c in roots:
            entries.extend(sorted(roots[c], key=lambda entry: entry[4]))
    return entries


def _measured_entries(x, complexity_function):
    """The range for a monotonic complexity function, in any order.

    The operands are the integers 1, 2, 3, ... up to the first one
    whose complexity exceeds x. No larger integer is then within the
    bound, so that the results to measure are the integers from minus
    the last operand to it, the fractions of two operands and the
    square roots of the operands. The fractions with the same
    denominator are scanned up to the first one above the bound.
    """
    entries = []

    def measure(number):
        complexity = complexity_function(number)
        return complexity, bool(complexity <= x)

    n = 0
    while True:
        complexity, within = measure(Integer(n + 1))
        if not within:
            break
        n += 1
        entries.append(_integer(n, complexity))
        if n == _MAX_OPERANDS:
            raise ValueError(
                "complexity_function does not exceed x on the integers up "
                f"to {_MAX_OPERANDS}: it has to grow with the integers")

    if n == 0:
        return []

    # a - b and -a
    for k in range(0, -n - 1, -1):
        complexity, within = measure(Integer(k))
        if within:
            entries.append(_integer(k, complexity))

    # 1 / a and a / b, in lowest terms
    for q in range(2, n + 1):
        for p in range(1, n + 1):
            if gcd(p, q) != 1:
                continue
            complexity, within = measure(Rational(p, q))
            if not within:
                break
            entries.append(_fraction(p, q, complexity))

    # sqrt(a)
    for a in range(2, n + 1):
        found = _square_root(a)
        if found is None:
            continue
        s, k, root = found
        complexity, within = measure(root)
        if within:
            entries.append((complexity, 1, a, 1, (s, k), root))

    return entries


def _value_keys(entries):
    """An integer for each entry, which grows with the value of its
    number.

    The squares numerator / denominator of two different numbers
    differ by more than 1 / D**2, where D is the largest denominator,
    so that their floors after a shift by more than log2(D**2) bits
    are different integers, in the same order.
    """
    shift = 2 * max(entry[3] for entry in entries).bit_length()
    return [sign * ((numerator << shift) // denominator)
            for _, sign, numerator, denominator, _, _ in entries]


def complexity_range(x, complexity_function=None, sort_by="complexity"):
    """
    Generate the range of numbers of complexity up to x.

    The operands are the positive integers of complexity up to x. They
    are combined with one elementary operation: negation, reciprocal,
    square root, sum, difference, product or quotient. The results
    whose complexity does not exceed x are returned without
    duplicates, sorted by complexity or by value.

    The default complexity is the leaf complexity minus 1: an integer
    n has complexity |n|, a fraction p/q in lowest terms p + q + 1, a
    square root sqrt(s) s + 5 and its multiple k*sqrt(s) k + s + 6.
    The operands are then the integers from 1 to x, and the range
    consists of the integers from -x to x, the positive fractions p/q
    with p + q + 1 <= x and the square roots of the integers up to x
    that are within the bound.

    Parameters
    ----------
    x : real number
        The upper bound of the complexity. The result is empty if the
        complexity of 1 exceeds it.
    complexity_function : callable, optional
        The measure of complexity: a function of a SymPy number
        returning a real number. It has to be monotonic: it must not
        decrease along the positive integers, where it has to exceed x
        at some point, nor along the fractions p/q with the same q. It
        is called once on each number of the range, and once more at
        the end of each scan. If None (default), the leaf complexity
        minus 1, for which no number has to be measured.
    sort_by : "complexity" or "value", optional
        The order of the result: by complexity (default) or by
        numerical value. Numbers of the same complexity are sorted
        with the rational numbers first, by value, and then the square
        roots k*sqrt(s), by s.

    Returns
    -------
    list of sympy numbers
        The numbers of complexity up to x.

    Examples
    --------
    >>> complexity_range(6)
    [0, -1, 1, -2, 2, -3, 3, -4, 1/2, 4, -5, 1/3, 5, -6, 1/4, 2/3, 3/2, 6]
    >>> complexity_range(6, sort_by="value")
    [-6, -5, -4, -3, -2, -1, 0, 1/4, 1/3, 1/2, 2/3, 1, 3/2, 2, 3, 4, 5, 6]
    >>> complexity_range(10)[-9:]
    [-10, 1/8, 2/7, 4/5, 5/4, 7/2, 10, 2*sqrt(2), sqrt(5)]
    >>> complexity_range(2, complexity_function=lambda e: abs(float(e)))
    [0, 1/2, -1, 1, sqrt(2), -2, 2]
    """
    if sort_by not in ("complexity", "value"):
        raise ValueError(
            f'sort_by must be "complexity" or "value", got {sort_by!r}')
    n = _range_length(x)

    if complexity_function is None:
        entries = _default_entries(n)
        if sort_by == "complexity":
            return [entry[-1] for entry in entries]
    elif not callable(complexity_function):
        raise TypeError(
            f"complexity_function must be callable, got {complexity_function!r}")
    else:
        entries = _measured_entries(x, complexity_function)

    if not entries:
        return []
    keys = _value_keys(entries)
    if sort_by == "complexity":
        # rational numbers by value, and then the square roots by (s, k)
        keys = [(entry[0], (0, key) if entry[4] is None else (1,) + entry[4])
                for entry, key in zip(entries, keys)]
    order = sorted(range(len(entries)), key=keys.__getitem__)
    return [entries[i][-1] for i in order]
