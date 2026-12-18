# Benchmark: Python `complexity_range` vs Wolfram Language `ComplexityRange`

The Python `complexity_range` 0.7 follows the algorithm of the Wolfram
Language resource function
[ComplexityRange](https://resources.wolframcloud.com/FunctionRepository/resources/ComplexityRange/)
1.0: windows at nesting level one, closed forms at level two, and above it
a growth in which the monomials of square roots are found in closed form.
The two do not give the same lists from level two on: every number is
written as SymPy writes it in Python and as the Wolfram Language writes it
in Wolfram, and its complexity is measured on that form (SymPy distributes
a rational factor over a sum and rationalizes the inverse of a root, so
its forms are often more complex, and fewer of them are within a bound).
This benchmark compares the time of the same calls on the same machine.

## Results

| Case | Numbers, WL | Numbers, Python | WL 1.0 (s) | Python 0.7 (s) | Python 0.5 (s) |
|---|---:|---:|---:|---:|---:|
| `x = 1000` | 3956 | 3956 | 0.019 | 0.046 | 0.045 |
| `x = 10000` | 46 766 | 46 766 | 0.29 | 0.57 | 0.55 |
| `x = 1000`, all functions | 5579 | 5637 | 0.081 | 1.82 | 1.75 |
| `x = 1000`, level 2 | 6955 | 6558 | 0.10 | 0.25 | 3.04 |
| `900 <= c <= 1000`, level 2 | 846 | 768 | 0.088 | 0.12 | 2.92 |
| `x = 1000`, level 3 | 9582 | 7762 | 2.47 | 3.17 | 32.2 |
| `x = 1000`, level 4 | 12 455 | 8872 | 6.41 | 8.17 | 60.2 |
| `x = 400`, invariant range | 3877 | 2855 | 1.83 | 1.63 | 6.66 |
| `x = 100`, weight 1, level 2 | 2258 | 1818 | 0.037 | 0.19 | 0.76 |
| `x = 24`, leaf sum, level 3 | 6084 | 3260 | 1.33 | 2.41 | 17.9 |
| `x = 400`, with the cube root, level 3 | 3641 | 2932 | 5.10 | 4.01 | — |
| `x = 200`, all functions, level 2 | 3347 | 3228 | 0.42 | 7.00 | 7.53 |

The default functions are the identity, negation, square root, sum, product
and quotient; "all functions" adds the exponential, the natural and the
binary logarithm, the cube root and the real roots of any index. "With the
cube root" is the default functions and the cube root. The cube root is new
in Python 0.7.

**With the default functions, Python 0.7 is about as fast as Wolfram from
nesting level three on** (1.3 times slower at levels three and four at
`x = 1000`, 1.8 times with the leaf sum, 1.1 times faster to the invariant
range at `x = 400`, 1.3 times faster with the cube root), **1.3 to 5 times
slower at levels one and two, and 17 to 23 times slower with all the
functions.** Against Python 0.5 it is 4 to 25 times faster at levels two to
four, and as fast at level one and with all the functions.

## Why the difference

- **Level one: object construction.** Both find the operands by windows,
  and both form only the numbers within the bound. Python builds each SymPy
  number one by one (tens of microseconds for a `Pow` or a `Mul`), where
  Wolfram forms a whole window in one vectorized call. With all the
  functions most of the time is SymPy's evaluation of the roots of integers
  (`Integer**Rational`, which factors the integer).
- **Level two: the same closed form.** Python 0.7 writes, like Wolfram, the
  sums that do not simplify by windows on the operands sorted by
  complexity, and the monomials `c*sqrt(k)` directly with the coefficients
  of a window. In SymPy's forms this is simpler than in Wolfram's: every
  positive monomial within the bound is a product of two numbers of level
  one, so only the negative ones need a lookup. What is left of the time
  is building and measuring the SymPy numbers.
- **The next levels: fewer results formed.** A level combines the new
  numbers with all the others, and every result formed is measured. At
  `x = 600`, level three, Python 0.5 formed about 482 000 results (385 000
  products and quotients of two numbers, 58 000 of a rational number with
  another number, 40 000 sums), almost all of them above the bound or
  already in the range, for 4133 numbers; Python 0.7 forms 13 500. It
  computes level two in closed form, leaves out the products and quotients
  of two monomials of square roots (they are found in closed form, as in
  Wolfram), and computes the complexity of a sum with like terms, and of a
  rational number distributed over a sum, before forming it. This last rule has no
  counterpart in Wolfram, where like terms written with different roots
  (`Sqrt[2]` and `1/Sqrt[2]`) are not joined; in SymPy every term is a
  coefficient times a part written in one way, so the complexity of the
  sum is known exactly.
- **All the functions.** With the exponential, the logarithms and the roots
  of any index, most of the time is `surd` of the new numbers with every
  integer index up to a limit: at `x = 200`, level two, 30 609 roots formed
  for 346 new numbers, with SymPy's evaluation of each power. The limit is
  valid but loose; a tighter one, prime by prime, is a lead for the next
  version. In Wolfram, too, the monomials in closed form gain nothing with
  all the functions.

## Methodology

- Same machine, single-threaded, one call at a time, nothing else running.
- Wolfram: one warm-up call, then the mean of `RepeatedTiming[..., 10]`.
- Python: one warm-up call, then up to 10 calls within 10 seconds, with
  SymPy's cache cleared before each call (otherwise the repeated calls would
  find their numbers in it); the mean is given, and the minimum differed
  from it by less than 8 %.
- Python 0.5 has no cube root, so that case is not run with it.

## Environment

- Intel Core i9-9980HK @ 2.40 GHz (x86_64), macOS 26.7, 32 GB
- Wolfram Language 14.3 (`wolframscript`), `ComplexityRange` 1.0
- Python 3.14.2, SymPy 1.14.0, complexity-range 0.7.0

## Reproducing

From the package root (`packages/complexity-range`):

```bash
python benchmark/bench_python.py
wolframscript -file benchmark/bench_wolfram.wl
```

Both scripts print their results as JSON, with the versions of the
interpreter and of the kernel. The Wolfram script uses
`ResourceFunction["ComplexityRange"]`, or the definition file given as its
argument.
