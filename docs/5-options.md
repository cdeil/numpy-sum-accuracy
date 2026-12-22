# Design

## Name

This is an open question for the NumPy developers. The prototype needs some name, so it uses `precise_sum`.

| Name | For | Against |
|---|---|---|
| `precise_sum` (working name) | like `Math.sumPrecise` in JavaScript; order of words like `cumulative_sum` | "precision" can also mean the dtype |
| `accurate_sum` | the exact technical term: close to the true value | no precedent |
| `stable_sum` | "numerically stable" is a known term | `stable` means something else in `np.sort` |
| `fsum` | known from Python and DuckDB | `math.fsum` promises correct rounding; `fmax` and `fmin` in NumPy ignore NaN, this function does not |
| `compensated_sum`, `kahan_sum` | known to experts | names the algorithm. `kahan_sum` in DuckDB is not a Kahan sum any more |

It can also live in another namespace, if the main one is too full.

## Signature

```python
np.precise_sum(a, axis=None, dtype=None, out=None,
               keepdims=<no value>, initial=<no value>, where=<no value>)
```

| Option | For | Against |
|---|---|---|
| **The same as `np.sum`** (prototype) | change one word to try it; `np.minmax` does it in the same way | old style, arguments by position |
| Keyword only, `(x, /, *, axis=None, ...)` | modern style, like `np.cumulative_sum` | not a drop-in replacement |
| Also return the error estimate | useful for tests | another return type; can come later as an own function |

## Decisions

| Question | Choice | Why | Alternative |
|---|---|---|---|
| Function or option? | new function | see below | `np.sum(..., method=)` |
| Which guarantee? | as if computed in twice the precision, then rounded | fast, little code, enough for nearly all data | correctly rounded, with xsum |
| What do the docs promise? | the error bound | the algorithm can change later, even to an exact one | promise all bits, like JavaScript |
| float16, float32, complex64? | sum in double precision, return the input type | same types as `np.sum` | return float64 |
| Integers, bool, object, timedelta? | call `np.sum` | exact already | raise an error |
| inf, nan, overflow? | result and warnings of `np.sum` | no surprises | finite result if a partial sum overflows, needs xsum |
| Public ufunc? | no, `_twosum` is private | its `accumulate` would give wrong results | public later |
| Method of `ndarray`? | no | fewer names | – |
| Masked arrays? | own method | without it the mask would be ignored silently | `np.ma.precise_sum` |
| SIMD? | always 128 bits and 8 lanes, no dispatch | one version of the code, same bits everywhere | AVX2, about 2 times faster on x86, same bits |
| Glue code? | Python | 50 lines, easy to read | C, saves 2 to 4 µs per call |
| `mean`, `cumsum`, `nansum`? | not now | keep it small | `mean` is easy, `cumsum` needs its own loop |

## Function or option?

| Option | For | Against |
|---|---|---|
| **New function** | simple; `np.sum` is untouched; the way of `np.minmax` | one more name |
| Option of `np.sum` | no new name | pandas, Dask, masked arrays and others raise an error for unknown options; the interface of `ufunc.reduce` changes |
| Change `np.sum` | everybody profits | about 2 times slower. DuckDB tried it and [went back after two days](https://github.com/duckdb/duckdb/pull/2517) |
| Generalized ufunc | has `axis` | no `where`, no `initial`, only one axis |
| Package outside of NumPy | no review | projects do not add a dependency for a sum. Such packages exist and are hardly used |

## Algorithm

| Algorithm | Result | Time relative to `np.sum`: Apple M5 Pro / Intel AVX2 | Code |
|---|---|--:|---|
| Pairwise (today) | error grows with the condition number | 1 / 1 | exists |
| Kahan, 16 lanes | the same, with a smaller factor | 1.3 / 0.9 | small |
| **Sum2, 16 lanes** (prototype: 8 lanes) | **as if in twice the precision** | **1.6 / 1.2** | small |
| Neumaier, 16 lanes | the same as Sum2 | 1.7 / 1.5 | small, needs a comparison |
| xsum | always correctly rounded | 5 / 4 | 2,500 lines of C with all variants |
| `math.fsum` in C | always correctly rounded | 83 / 98 | medium |

These are C kernels without NumPy around them, one million float64 values ([`kernels`](../kernels/README.md)). The times are
rough.

**Sum2** is from [Ogita, Rump and Oishi (2005)](https://doi.org/10.1137/030601818). For each addition it computes the rounding
error exactly, with six additions and subtractions. It sums these errors separately and adds them at the end.

**Why not exact?** xsum has a good license (MIT), and JavaScript engines use it. But it needs a table of 0.5 to 40 kB for each
output element. For `axis=0` with many columns this does not work well. For almost all data the result is the same.
