# Changelog

## 0.0.5

First experimental release: `complexity_range`, a port of a development draft (0.2.1) of the Wolfram Language function ComplexityRange, with the option `complexity_function`.

### Differences from the ComplexityRange draft

- The complexity function is called once per distinct number generated, instead of once per generated number and again for sorting. For a function that always returns the same value on the same number, the results are the same.
- The complexities are sorted by numeric value. In the Wolfram Language `SortBy` sorts them in canonical order, which is the same for integer, rational and real values, but places every other exact value (like `Sqrt[2]`) after all the rational ones.
- An `x` that is not a finite real number raises a `TypeError`.
