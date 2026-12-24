# Changelog

## 0.7.0

First release: `random_rational`, a port of the Wolfram Language resource function RandomRational as submitted to the Wolfram Function Repository in December 2026 (development version 0.4.1), with the options `include_integers`, `complexity_function` and `performance_goal`.

Compared with RandomRational on 21 cases, 200 000 calls each: the same values with the same frequencies. Benchmarked against it: about 5 times faster. See `benchmark/BENCHMARK.md`.

### Differences from RandomRational

- Every result is a `fractions.Fraction`, an integer result included (denominator 1).
- When no rational exists within the complexity and the bounds, a `ValueError` is raised; WL issues a message and returns `$Failed`.
- A wrong argument raises a `TypeError` or a `ValueError`, an unknown value of `complexity_function` or `performance_goal` included; WL returns the call unevaluated, and takes an unknown value as the default.
- A `float` bound stands for its exact binary value, as in Python's own comparisons: `0.1` is slightly more than 1/10. WL makes an inexact bound exact with `Rationalize` (`0.1` becomes 1/10).
- The random numbers come from the generator of the `random` module: `random.seed` plays the role of `SeedRandom`.
