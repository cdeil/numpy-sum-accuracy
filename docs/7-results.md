# Results

All numbers are from December 22, 2026.

> **Timing caveat:** all machines were shared with other work, with a load of up to 45 on 18 cores. The times are the best of
> many short runs. Trust them to about 30 %. The errors do not depend on the load.

## Accuracy: published test cases

[583 cases](../cases/README.md). A case passes if the result is the correctly rounded sum.

| | `np.sum` | Python `sum` | `math.fsum` | `np.precise_sum` |
|---|--:|--:|--:|--:|
| 270 published cases | 214 | 246 | 238, raises 28 times | 244 |
| Sums with condition number 1e8 and 1e12 (20) | 0 | 20 | 20 | 20 |
| Condition number 1e16 (10) | 0 | 0 | 10 | 5 |
| Condition number 1e20 to 1e32 (40) | 0 | 0 | 40 | 0 |

`np.precise_sum` misses 22 of the published cases:

- 15 cases with an overflow of a partial sum, for example `[1e308, 1e308, -1e308]`. The result is inf, as with `np.sum`.
  `math.fsum` raises an exception.
- 5 ties, for example `[1e16, 1, 1e-16]`. The result is the second closest number, wrong by half an ulp.
- 2 cases with extreme cancellation, for example `[1e100, 1e50, 1, -1e50, -1e100]`.

In 4 more cases only the sign of zero differs. JavaScript wants `-0.0` for an empty sum. All other functions return `0.0`.

**Everything that a sum in twice the precision can solve is solved.** This is also true for the examples in the NumPy issues
[#8786](https://github.com/numpy/numpy/issues/8786), [#9596](https://github.com/numpy/numpy/issues/9596),
[#22956](https://github.com/numpy/numpy/issues/22956) and [#30543](https://github.com/numpy/numpy/issues/30543).

## The NumPy branch on seven platforms

`pixi run measure` sums one million values in 12 different ways and compares with the exact result.

- **The error of `np.precise_sum` is 0 ulp in all cases on all platforms.**
- The errors of `np.sum` are the same everywhere, up to 3,302 ulp for values of one sign.

Time of `np.precise_sum` relative to `np.sum`. "CI" are the virtual machines of GitHub Actions.

| case, 1e6 values | Apple M5 Pro | Intel Core i5-14600K | Linux arm64 (CI) | Linux x86-64 (CI) | Windows x86-64 (CI) | macOS arm64 (CI) | macOS x86-64 (CI) |
|---|--:|--:|--:|--:|--:|--:|--:|
| float64 | 2.0 | 2.0 | 3.2 | 2.2 | 2.0 | 1.6 | 1.8 |
| float32 | 2.4 | 2.6 | 4.0 | 3.0 | 3.0 | 2.0 | 2.0 |
| float16, small values | 1.3 | 0.8 | 2.0 | 0.8 | 1.0 | 1.1 | 1.1 |
| every second element `a[::2]` | 1.5 | 1.2 | 2.1 | 1.4 | 1.8 | 1.3 | 1.5 |
| byte-swapped | 1.6 | 1.3 | 1.9 | 1.8 | 1.6 | 1.5 | 1.3 |
| `where=` with half of the elements | 1.1 | 1.1 | 1.1 | 1.0 | 1.0 | 1.1 | 1.1 |
| (n, 2), `axis=0` | 1.0 | 0.7 | 1.0 | 0.6 | 1.0 | 1.3 | 1.2 |
| (n, 2), `axis=0`, float32 | 1.0 | 0.9 | 1.0 | 0.7 | 1.0 | 1.5 | 1.2 |
| (n, 2), `axis=0`, Fortran order | 2.0 | 1.3 | 2.9 | 2.2 | 1.9 | 1.6 | 1.6 |
| (1000, 1000), `axis=0` | 2.1 | 1.9 | 3.1 | 2.1 | 5.1 | 2.1 | 2.3 |
| (1000, 1000), `axis=1` | 2.0 | 1.7 | 3.3 | 2.2 | 2.1 | 1.7 | 1.7 |
| both signs, nearly cancelling | 1.9 | 2.0 | 3.2 | 2.2 | 2.0 | 1.6 | 1.7 |
| 10 float64 values | 8.2 | 11.5 | 12.6 | 12.0 | 12.5 | 12.3 | 16.0 |
| 100 float64 values | 12.2 | 13.1 | 12.9 | 12.1 | 12.1 | 12.3 | 14.1 |
| 1,000 float64 values | 8.5 | 9.6 | 8.9 | 8.6 | 8.2 | 7.6 | 10.2 |
| 10,000 float64 values | 3.7 | 4.3 | 4.4 | 4.2 | 4.0 | 3.2 | 3.7 |
| 100,000 float64 values | 2.2 | 3.1 | 3.2 | 2.8 | 2.6 | 2.0 | 1.9 |
| 1,000,000 float64 values | 1.9 | 1.3 | 1.7 | 2.2 | 1.3 | 1.6 | 1.6 |
| 10,000,000 float64 values | 1.9 | 1.2 | 1.6 | 1.7 | 0.8 | 1.4 | 1.3 |

What the times say:

- Contiguous float64 values: 1.6 to 2.2 times `np.sum`, but 3.2 times on the ARM server.
- Narrow arrays along the slow axis and `where=`: about the same time as `np.sum`.
- Small arrays: 2 to 4 µs per call instead of 0.2 to 0.3 µs. This is Python code around the loop.
- Very large arrays: the memory is the limit, so the difference gets smaller.
- Windows, (1000, 1000), `axis=0`: 5 times. `np.sum` uses wider vectors there. The prototype always uses 128 bits.

## In the browser and on iOS

[`platforms`](../platforms/README.md) compiles the inner loop, without NumPy, for 23 combinations of platform and compiler.

| | |
|---|---|
| Results | the same bits on macOS, the iOS simulator, Linux and WebAssembly in V8, WebKit and Firefox |
| Time in WebAssembly with SIMD | 2 to 3 times the pairwise sum of NumPy, as on the desktop |
| `Math.sumPrecise` in the same browsers | exact, but 8 (Chromium), 120 (WebKit) and 240 (Firefox) times slower than our loop |
| NumPy branch in Pyodide | builds without changes, all 309 new tests pass |
| iPhone | prepared, not measured |

On x86-64 the inner loop alone takes 3 to 5 times as long as `np.sum` for small arrays in the cache. `np.sum` uses AVX2 there. A
version for AVX2 takes half the time and gives the same bits.

## Other languages and libraries

One million float64 values, one thread, Apple M5 Pro. [All details](../ecosystem/README.md)

| Accurate sum | ns per value |
|---|--:|
| **`np.precise_sum`** (prototype) | **0.3** |
| Julia, `Xsum.xsum` | 0.7 |
| Julia, `sum_kbn` | 1.2 |
| Python, `sum(list)` | 1.7 |
| `Math.sumPrecise` in Node.js and Deno | 1.8 to 5.5 |
| `Math.sumPrecise` in Bun | 2.7 (Array), 27 (Float64Array) |
| DuckDB, `fsum` | 7.4 |
| SQLite, `sum` | 22 |
| `math.fsum(ndarray)` | 29 |
| for comparison: `np.sum` | 0.15 |

## NumPy's own tests

With the branch, all tests of NumPy pass on macOS arm64 (53,477 passed) and on Linux x86-64 (53,407 passed). Skipped and
expected failures are not counted. The 11 type tests that fail with the mypy version used here also fail without the branch.
