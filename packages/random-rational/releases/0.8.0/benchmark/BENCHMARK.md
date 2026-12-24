# Benchmark: Python `random_rational` vs Wolfram Language `RandomRational`

The Python `random_rational` follows step by step the algorithm of the Wolfram Language resource function [RandomRational](https://resources.wolframcloud.com/FunctionRepository/resources/RandomRational/). The results are random, so the two cannot be compared value by value: what must agree is which rationals can come out, and how often. This is checked first, on 21 cases. Then the benchmark compares the wall-clock time of the same calls on the same machine.

## Same values, same frequencies

For each of 21 cases, 200 000 calls were made on each side: between 0 and 1, with an upper bound, between two bounds (negative, rational and infinite ones included), with each option and with pairs of options. The bounds are exact, since a float bound is by design not the same number on the two sides.

- **The values are the same in 21 cases out of 21**: every rational returned by one side was returned by the other (from 3 to 433 distinct rationals per case).
- **The frequencies agree.** The counts of each rational on the two sides are compared with a two-sample chi-square, and `z = (chi2 - df)/sqrt(2 df)` is about a standard normal variable when the two distributions are the same. Over the 21 cases `z` goes from −1.74 to 1.36, with none beyond 2 in absolute value.

| Case | Distinct rationals | `z` |
|---|---:|---:|
| `c = 30` | 44 | 0.33 |
| `c = 100` | 179 | 0.09 |
| `c = 97` | 173 | 0.95 |
| `c = 30`, leaf sum | 138 | 0.92 |
| `c = 30`, integers | 46 | −0.66 |
| `c = 2`, integers | 3 | −0.60 |
| `c = 40`, `x = 2` | 8 | 0.24 |
| `c = 30`, `x = 10` | 15 | 0.11 |
| `c = 50`, `x = 20` | 30 | −1.37 |
| `c = 30`, `x = 10`, leaf sum | 106 | −1.35 |
| `c = 30`, `x = 10`, speed | 15 | −1.05 |
| `c = 30`, `x = 10`, integers | 25 | −1.47 |
| `c = 30`, between −4 and 3 | 108 | −1.74 |
| `c = 30`, between −4 and 3, speed | 108 | −1.37 |
| `c = 30`, between −4 and 3, integers, leaf sum | 433 | 0.33 |
| `c = 30`, between −4 and 3, integers, speed | 116 | 0.16 |
| `c = 30`, between 1/3 and 7/2 | 22 | 0.35 |
| `c = 40`, between 3/10 and 2/5 | 4 | 0.16 |
| `c = 30`, between −5 and −1, integers | 17 | 1.36 |
| `c = 20`, between −∞ and ∞ | 66 | −1.17 |
| `c = 20`, between −∞ and 5/2, leaf sum | 198 | −1.58 |

## Results

Microseconds per call. "Draws" is the mean number of random integers drawn in a call, counted in Python.

| Case | Draws | WL (µs) | Python (µs) | Python speed-up |
|---|---:|---:|---:|---:|
| `c = 100` | 3.1 | 15.1 | 2.19 | 6.9× |
| `c = 100`, leaf sum | 2.1 | 9.76 | 2.02 | 4.8× |
| `c = 100`, integers | 3.0 | 15.3 | 2.59 | 5.9× |
| `c = 10000` | 3.0 | 16.2 | 2.82 | 5.7× |
| `c = 100`, `x = 2` | 18 | 70.6 | 13.2 | 5.3× |
| `c = 100`, `x = 10` | 29 | 110 | 18.2 | 6.0× |
| `c = 100`, `x = 100` | 188 | 587 | 71.9 | 8.2× |
| `c = 100`, `x = 100`, speed | 18 | 83.6 | 14.9 | 5.6× |
| `c = 100`, `x = 10`, leaf sum | 9.9 | 46.1 | 10.0 | 4.6× |
| `c = 100`, `x = 10`, integers | 4.8 | 32.3 | 10.2 | 3.2× |
| `c = 100`, between −5 and 5 | 11 | 49.9 | 12.0 | 4.1× |
| `c = 10000`, `x = 10000` | 199 | 638 | 83.7 | 7.6× |
| `c = 10000`, `x = 10000`, speed | 17 | 76.2 | 15.6 | 4.9× |

**Python is 3.2–8.2× faster (geometric mean ≈ 5.5×).** This is the opposite of the `farey` and `leaf-complexity` packages, where the Wolfram kernel wins. On both sides the time follows the number of draws, and so the number of attempts: a call between 0 and 1 takes about three draws, a call with a large bound some sixty times more, unless `performance_goal="speed"` draws the integer part among those that the pair of integers can reach.

## Why the difference

The two sides make the same draws, and a draw costs the same: 0.13 µs for `RandomInteger[{1, 100}]`, 0.18 µs for `random.randint(1, 100)`. The difference is in what surrounds the draws.

- **The steps of an attempt.** With bounds, an attempt is three or four draws and a few dozen small steps: assignments, comparisons, a swap, the choice of the integer part, the test of the bounds. Measured alone in a loop, such steps take the Wolfram evaluator from 0.3 to 0.9 µs each (0.29 µs for the assignment of a sum, 0.49 µs for a `Min`, 0.89 µs for a `Which` with three tests, 0.37 µs for a step of `While`), and an attempt takes about 11 µs: 587 µs for the 55 attempts of a call at `c = 100`, `x = 100`. In Python the same steps are bytecode on local variables and small integers: about 1.3 µs per attempt (71.9 µs for the same 55).
- **The call itself.** Matching the arguments and reading the options takes Wolfram 2.4 µs with one argument and 5.2 µs with a bound, measured on a function with the same patterns and options that returns at once. The whole Python call between 0 and 1 takes 2.2 µs.
- **Where the gap is smallest.** With `include_integers` most attempts succeed (1.3 per call at `c = 100`, `x = 10`), so that the fixed part of a call with bounds weighs more. In Python it is about 8 µs (the time of a call less that of its attempts): the bounds as exact fractions, their integer parts, the comparison of the result with them.

The rational arithmetic is not what differs: building one fraction from two integers takes about 0.5 µs on both sides, and a call builds one, or a few when a result outside the bounds is drawn again.

## Methodology

- Same machine, single-threaded, one side at a time.
- A case is a loop of 1000 to 20 000 calls, so that the random number of attempts of a call averages out; the loop is run once to warm up.
- Wolfram: trimmed-mean wall-clock time of the loop from `RepeatedTiming[..., 3]`, with the function and the options put into the call, so that only the call is timed.
- Python: mean wall-clock time of the loop over up to 20 repetitions within 3 s (`time.perf_counter`).
- Each side was run twice; the table gives the mean of the two runs. They differed by at most 15% in Wolfram and 17% in Python, and by less than 10% in 23 of the 26 pairs.
- The draws per call were counted in Python on 20 000 calls per case, by wrapping `random.randint` and `random.getrandbits`.

## Environment

- Intel Core i9-9980HK @ 2.40 GHz (x86_64), macOS
- Wolfram Language 15.0, `RandomRational` as submitted to the Wolfram Function Repository in December 2026. It was not yet published: its definitions were loaded from a file, so the times do not include what the call of a resource function adds.
- Python 3.14.2, random-rational 0.8.0

## Reproducing

From the package root (`packages/random-rational`):

```bash
python benchmark/bench_python.py
wolframscript -file benchmark/bench_wolfram.wl

python benchmark/compare_python.py 200000 counts.json
wolframscript -file benchmark/compare_wolfram.wl counts.json
```

The benchmark scripts print their results as JSON, including interpreter and kernel versions. The two Wolfram scripts use `ResourceFunction["RandomRational"]`, or the definition file given as last argument.
