# Changelog

## 0.8.0

Update to the Wolfram Language resource function LeafComplexity 1.1.0. With the default options, all results are the same as in 0.7.0.

### Added

- Option `decomposed_heads`, the WL option `"DecomposedHeads"`. It chooses which special heads are decomposed further: `Rational` (into numerator and denominator), `complex` (into real and imaginary part), `dict` (into its list of key-value pairs, like `Normal`, so that the keys count too), a tuple of them, or `None`. A number that is not decomposed contributes its absolute value. The default is `(Rational, complex)`, as before; `fractions.Fraction` is accepted as a synonym of `Rational`.
- Option `symbol_weights`, the WL option `"SymbolWeights"`. It gives a weight to each symbol leaf, heads included (`Add`, `sin`, `list`, ...), with a dict or with a function. In a dict, the key `Symbol` plays the role of the pattern `_Symbol`, and a symbol matched by no key is left unchanged, as with `ReplaceAll`. By default numeric constants weigh their value and every other symbol 1, as before.
- Tests for the new examples of the 1.1.0 definition notebook: the two options, sorting a transcendental range by symbol weights, and the discrete generalized factorial.
- Benchmark cases for the two options, against LeafComplexity 1.1.0.

### Changed

- The recursive scan is built once per call instead of creating closures at every node, which makes it 1.1–1.3× faster on large expressions.

### Differences from LeafComplexity 1.1.0

- With a wrapping function `g`, a rational or complex number that is not decomposed is wrapped like every other leaf, as `s = g(s, f(e))`. In LeafComplexity 1.1.0, the wrapping definitions (`wlc`, `pwlc`) compute `g[s, f[e]]` without assigning it to `s`, so such numbers are skipped: `LeafComplexity[x + 2/3, Abs, Plus, "DecomposedHeads" -> None]` gives 3 instead of 11/3. That goes against the documented property that `g = Plus` recovers the two-argument form.
- An unknown value of `decomposed_heads` raises a `ValueError`; WL ignores it.

## 0.7.0

First release: `leaf_complexity`, a port of LeafComplexity 1.0.0, with the option `heads`.
