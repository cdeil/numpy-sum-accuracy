# The options

## Which algorithm?

| Algorithm | Result | Time, 1e6 float64, relative to `np.sum`: Apple M5 Pro / Intel AVX2 | Code |
|---|---|--:|---|
| Pairwise (today) | error grows with the condition number | 1 / 1 | exists |
| Kahan, 16 lanes | the same, with a smaller factor | 1.3 / 0.9 | small |
| **Sum2, 8 or 16 lanes** (prototype) | **as if computed in twice the precision** | **1.6 / 1.2** | small, simple loops |
| Neumaier, 16 lanes | same as Sum2, needs a comparison | 1.7 / 1.5 | small |
| xsum | always correctly rounded | 5 / 4 | 2,500 lines of C with all variants |
| `math.fsum` in C | always correctly rounded | 83 / 98 | medium |

These are plain C kernels without NumPy around them ([`kernels/`](../kernels/README.md)). The complete function is
measured in the [README](../README.md#what-it-brings).

**We propose Sum2** by [Ogita, Rump and Oishi (2005)](https://doi.org/10.1137/030601818). For each addition it computes
the rounding error exactly with six simple operations (*TwoSum*), and it sums these errors separately. At the end it adds
the two sums. There is no branch, so it is ideal for SIMD.

**Why not the exact algorithm?** `Math.sumPrecise` in JavaScript is exact, and xsum has a license that fits (MIT). But for
each output element it needs a table of 0.5 to 40 kB. For `axis=0` with many columns this does not work well. It is also
three times slower. For almost all data the result is the same. If NumPy wants a guarantee for every bit, xsum is the way,
and `np.precise_sum` could switch to it later without a new interface.

**float32 needs no compensation**, only float64 accumulators. The prototype uses both, for simplicity.

## Which interface?

| Option | Good | Bad |
|---|---|---|
| **New function `np.precise_sum`** | simple; `np.sum` is untouched; same way as `np.minmax` | one more name |
| Option `np.sum(..., method="precise")` | no new name | pandas, Dask, masked arrays and others do not know the option and raise an error; the interface of `ufunc.reduce` changes |
| Change `np.sum` | everybody profits | 2 times slower; DuckDB tried it and went back |
| Generalized ufunc | `axis` works | no `where`, `initial`, or several axes; `keepdims` only partly |
| Package outside of NumPy | no review | projects do not add a dependency for a sum; wheels for all platforms; it exists and is hardly used |

## Which name?

`precise_sum` follows `Math.sumPrecise` in JavaScript. It names the property and not the algorithm. Others are possible:

- `fsum`: known from Python, but `math.fsum` promises correct rounding.
- `stable_sum`, `accurate_sum`, `compensated_sum`, `kahan_sum`.
- `np.linalg.` or another namespace, if the main one is too full.
