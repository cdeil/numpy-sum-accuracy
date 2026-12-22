# What others offer, and what it costs there

Many languages and libraries ship an accurate sum next to their plain sum.
This benchmark runs them on the same bytes and compares speed and accuracy.

**Short answer**

- Accurate sums are common: Python, JavaScript, Julia, DuckDB and SQLite have one. NumPy, Polars, pyarrow and numba have no public function for it.
- In compiled code an accurate sum mostly costs 0.7 to 7 ns per number. The [prototype for NumPy](../docs/6-prototype.md) needs 0.3 ns.
- That is mostly 4 to 14 times the plain sum of the same runtime. The exceptions are pandas (20 times) and Bun on a `Float64Array` (53 times).
- NumPy users have `math.fsum(array)` today. It is exact, but it costs 29 ns per number, about 200 times `np.sum`.

## Results

One million float64 numbers, one thread, Apple M5 Pro.
Errors are in ulp (units in the last place) of the exactly rounded sum. 0 is a perfect result.

| Runtime | Function | Algorithm | ns per number | Times plain sum | Error `nll` | Error `mixed` | Error `illcond` |
|---|---|---|--:|--:|--:|--:|--:|
| Python 3.14, NumPy 2.5 | `np.sum(ndarray)` | pairwise, blocks of 128 | 0.16 | 1.0 | 0 | 7 | 2e09 |
| Python 3.14, NumPy 2.5 | `sum(ndarray)` | plain loop over np.float64 | 35 | 215 | 649 | 60 | 2e11 |
| Python 3.14, NumPy 2.5 | `sum(list)` | Neumaier | 1.9 | 11 | 0 | 0 | 0 |
| Python 3.14, NumPy 2.5 | `math.fsum(ndarray)` | Shewchuk partials | 29 | 186 | 0 | 0 | 0 |
| Python 3.14, NumPy 2.5 | `math.fsum(list)` | Shewchuk partials | 12 to 16 | 78 to 104 | 0 | 0 | 0 |
| NumPy prototype | `np.precise_sum(ndarray)` | Sum2 in 8 SIMD lanes | 0.31 | 1.9 | 0 | 0 | 0 |
| numba 0.68.1 | `for loop` | plain loop | 0.57 | 1.0 | 649 | 60 | 2e11 |
| numba 0.68.1 | `np.sum in njit` | plain loop | 0.62 | 1.1 | 649 | 60 | 2e11 |
| pandas 3.1.2 | `Series.sum()` | pairwise (np.sum) | 0.28 | 1.0 | 0 | 7 | 2e09 |
| pandas 3.1.2 | `groupby().sum(), sorted` | pairwise (np.add.reduceat) | 0.30 | 1.0 | 0 | 3 | 7e08 |
| pandas 3.1.2 | `groupby().sum(), unsorted` | Kahan | 5.9 | 20 | 0 | 0 | 3e08 |
| Polars 2.2.0 | `Series.sum()` | pairwise, blocks of 128 | 0.09 | 1.0 | 0 | 1 | 2e09 |
| pyarrow 26.0.1 | `compute.sum()` | pairwise, blocks of 16 | 0.14 | 1.0 | 0 | 1 | 3e09 |
| DuckDB 2.0.1 | `sum(x)` | plain loop | 0.98 | 1.0 | 649 | 60 | 2e11 |
| DuckDB 2.0.1 | `fsum(x)` | Neumaier (TwoSum) | 7.3 | 7.0 | 0 | 0 | 0 |
| SQLite 3.55.0 | `sum(x)` | Neumaier | 22 | - | 0 | 0 | 0 |
| Node.js 26.15 (V8) | `for loop` | plain loop | 0.48 | 1.0 | 649 | 60 | 2e11 |
| Node.js 26.15 (V8) | `Math.sumPrecise(Float64Array)` | Neal superaccumulator | 2.2 to 5.5 | 4.6 to 11 | 0 | 0 | 0 |
| Node.js 26.15 (V8) | `Math.sumPrecise(Array)` | Neal superaccumulator | 1.8 to 4.6 | 3.9 to 9.6 | 0 | 0 | 0 |
| Bun 1.4.5 (JavaScriptCore) | `for loop` | plain loop | 0.51 | 1.0 | 649 | 60 | 2e11 |
| Bun 1.4.5 (JavaScriptCore) | `Math.sumPrecise(Float64Array)` | Neal superaccumulator | 27 | 53 | 0 | 0 | 0 |
| Bun 1.4.5 (JavaScriptCore) | `Math.sumPrecise(Array)` | Neal superaccumulator | 2.7 | 5.4 | 0 | 0 | 0 |
| Deno 2.9.8 (V8) | `for loop` | plain loop | 0.48 | 1.0 | 649 | 60 | 2e11 |
| Deno 2.9.8 (V8) | `Math.sumPrecise(Float64Array)` | Neal superaccumulator | 2.0 to 5.3 | 4.2 to 11 | 0 | 0 | 0 |
| Deno 2.9.8 (V8) | `Math.sumPrecise(Array)` | Neal superaccumulator | 1.8 to 4.6 | 3.7 to 9.7 | 0 | 0 | 0 |
| Julia 1.13.4 | `sum` | pairwise, blocks of 1024 | 0.08 | 1.0 | 1 | 16 | 4e09 |
| Julia 1.13.4 | `KahanSummation.sum_kbn` | Neumaier | 1.2 | 14 | 0 | 0 | 0 |
| Julia 1.13.4 | `Xsum.xsum` | Neal superaccumulator | 0.70 | 8.2 | 0 | 0 | 0 |

"Plain sum" is the first row of each runtime. SQLite has no plain sum to compare with.
A range means that the time depends on the data.

What we learned:

- **The ratio depends on the plain sum.** A plain loop needs 0.5 to 1 ns per number. A pairwise sum with SIMD needs 0.1 to 0.3 ns. So the same accurate sum looks 4 times or 14 times slower.
- **The prototype is the fastest accurate sum here.** It needs 0.31 ns, because it uses SIMD.
- **Exact can be faster than compensated without SIMD.** `Xsum.xsum` is exact and needs 0.7 ns.
- **`np.sum` is already good on data of one sign.** On `nll` it has no error, and a plain loop is 649 ulp off. An accurate sum pays off for mixed signs and cancellation.
- **`sum(array)` in Python is not compensated.** CPython compensates only exact `float` objects. The items of an array are `np.float64`, a subclass. The result is the same as from a plain loop.
- **`np.sum` inside numba is a plain loop.** It is not pairwise.
- **pandas gave up accuracy for speed in one case.** `groupby().sum()` is known for Kahan summation. Since pandas 3.1 it calls `np.add.reduceat` if the group labels are sorted and there is no NaN ([pandas#65103](https://github.com/pandas-dev/pandas/pull/65103)). So the result depends on the order of the labels. The pull request reports a 9 times faster sum. The maintainers discussed the loss of accuracy there.
- **Kahan is not enough for `illcond`.** Neumaier and the exact methods are.
- **JavaScript has it in the language standard.** [`Math.sumPrecise`](https://github.com/tc39/proposal-math-sum) must return the exactly rounded sum. Node.js [replaced the Kahan sum in its benchmark runner](https://github.com/nodejs/node/pull/67222) with it.
- **Bun is slow on a `Float64Array`** (27 to 32 ns), because JavaScriptCore has a fast path only for a plain `Array`.

Not available: Node.js 26 has `Math.sumPrecise` only with the flag `--js-sum-precise`. The benchmark uses the flag. Bun and Deno have it by default, and so does Node.js 27, which is still an alpha release.

## DuckDB: replication of the published numbers

DuckDB made Kahan summation the default for `sum` in 2021 ([duckdb#2504](https://github.com/duckdb/duckdb/pull/2504)).
Two days later it moved it to a separate function, `fsum`, because `sum` had become about 3 times slower ([duckdb#2517](https://github.com/duckdb/duckdb/pull/2517)).
That is the same design as proposed here: the default stays fast, and the accurate sum is opt-in.

`SELECT fsum(d) FROM tbl` on 100 million rows:

| | `fsum` is | `avg` | `sum` | `fsum` | `favg` | `fsum` / `sum` |
|---|---|--:|--:|--:|--:|--:|
| **Published, 2021** | Kahan | 0.18 s | 0.18 s | 0.47 s | 0.47 s | **2.6** |
| DuckDB 0.3.4 (2022), 1 thread | Kahan | 0.12 s | 0.12 s | 0.35 s | 0.39 s | **2.8** |
| DuckDB 1.5.5, 1 thread | Kahan | 0.08 s | 0.08 s | 0.33 s | 0.32 s | **4.1** |
| DuckDB 2.0.0, 1 thread | Kahan | 0.09 s | 0.09 s | 0.67 s | 0.64 s | **7.2** |
| DuckDB 2.0.1, 1 thread | Neumaier | 0.09 s | 0.09 s | 0.81 s | 0.82 s | **9.0** |

- The published ratio is confirmed with 0.3.4, the oldest release on conda-forge for this machine.
- The pull request does not name the machine, the threads or the data. We assume one thread, because the times fit one thread. We use uniform random numbers.
- With all 18 threads every time is 6 to 13 times shorter. The ratios are 2 to 10, but they scatter, because the machine was busy. They are in the JSON file.
- `fsum` became slower in 2.0.0, before the algorithm changed. The wheels from PyPI show the same. We did not look for the reason.
- `fsum` was wrong in small ways for five years. One step used the wrong sign until 2.0.0 ([duckdb#26143](https://github.com/duckdb/duckdb/issues/26143)). Release 2.0.1 moved from Kahan to Neumaier ([duckdb#28346](https://github.com/duckdb/duckdb/pull/28346)). An accurate sum is short, but easy to get wrong.

## How to run it

Install [pixi](https://pixi.sh). Then, in this folder:

```bash
pixi run bench                    # all runtimes except Julia, about one minute
pixi run -e julia bench-julia     # Julia; the first run downloads Julia and two packages
pixi run bench --duckdb-only --duckdb-rows 1e8 --duckdb-versions 0.3.4 1.5.5 2.0.0 2.0.1
```

- `bench` writes the test data first (`pixi run data`, 24 MB).
- The results go to `../results/ecosystem.json`. A Markdown table is printed.
- `bench` runs DuckDB with 10 million rows. The last command uses the original size and fetches the old releases with `pixi exec`.
- Data and the Julia installation (about 0.8 GB) go to `~/data/numpy-sum-accuracy/`. The variable `NUMPY_SUM_ACCURACY_DATA` changes that.
- conda-forge has Julia for Linux only. On macOS the environment has `juliaup`, which downloads the same version.
- The lock file covers macOS (arm64) and Linux (x86-64). We ran it on macOS only.

## What is measured

**Data.** Written once with a fixed seed, as raw little-endian float64. Every runtime reads the same files.

| Name | Content | Condition number |
|---|---|--:|
| `nll` | negative log densities, a Gaussian peak on an exponential background, all positive | 1 |
| `mixed` | standard normal numbers | 4400 |
| `illcond` | numbers that cancel almost completely | 1e12 |

**Error.** The reference is `math.fsum`. `make_data.py` checks it with exact integer arithmetic.
An error of 2e11 ulp in `illcond` is a relative error of about 4e-5.

**Time.** The best of many short repeats in three rounds, after a warm-up. The two best rounds must agree within 10%, or the runtime runs again, up to three more times. Creating the array, list or table is not part of the time.
The machine was shared, with a load average of about 26 on 18 cores. At load 10 the times were up to 30% shorter. Most ratios stayed the same; `math.fsum(array)` against `np.sum` was 230 instead of 186. The errors were the same in all runs.

**Is it really that algorithm?** Each function also sums three short lists. The pattern of right and wrong answers names the algorithm:

| Sum | Exact | Plain | Kahan | Neumaier | Exact method |
|---|--:|--:|--:|--:|--:|
| 2^53 + 1 + 1 | 2^53 + 2 | 2^53 | 2^53 + 2 | 2^53 + 2 | 2^53 + 2 |
| 1 + 1e100 + 1 - 1e100 | 2 | 0 | 0 | 2 | 2 |
| 1e100 + 1e50 + 1 - 1e50 - 1e100 | 1 | 0 | 0 | 0 | 1 |

`collect.py` stops if a function does not match its label.

**Not a fair race.** The interpreter adds much to `math.fsum` and to `sum` in Python. The query engine adds much to SQLite. Compare each function with the plain sum of the same runtime.

## Where the algorithms are

| Runtime | Source |
|---|---|
| CPython `sum` | [`cs_add`](https://github.com/python/cpython/blob/v3.14.11/Python/bltinmodule.c#L2753), Neumaier since 3.12 |
| CPython `math.fsum` | [`mathmodule.c`](https://github.com/python/cpython/blob/v3.14.11/Modules/mathmodule.c#L1321), Shewchuk |
| NumPy | [pairwise sum](https://github.com/numpy/numpy/blob/v2.5.5/numpy/_core/src/umath/loops_utils.h.src#L76) |
| numba `np.sum` | [`_numpy_sum`](https://github.com/numba/numba/blob/0.68.1/numba/np/arraymath.py#L497) |
| pandas `groupby().sum()` | [Kahan loop](https://github.com/pandas-dev/pandas/blob/v3.1.2/pandas/_libs/groupby.pyx#L717), [path for sorted labels](https://github.com/pandas-dev/pandas/blob/v3.1.2/pandas/core/groupby/ops.py#L1040) |
| Polars | [`float_sum.rs`](https://github.com/pola-rs/polars/blob/py-2.2.0/crates/polars-compute/src/float_sum.rs#L194) |
| pyarrow | [`SumArray`](https://github.com/apache/arrow/blob/apache-arrow-26.0.1/cpp/src/arrow/compute/kernels/aggregate_internal.h#L155) |
| DuckDB | [`sum_helpers.hpp`](https://github.com/duckdb/duckdb/blob/v2.0.1/extension/core_functions/include/core_functions/aggregate/sum_helpers.hpp#L72) |
| SQLite | [`func.c`](https://github.com/sqlite/sqlite/blob/version-3.55.0/src/func.c#L1944), since 3.43 |
| V8 (Node.js, Deno) | [`builtins-math-xsum.h`](https://github.com/nodejs/node/blob/v26.15.1/deps/v8/src/builtins/builtins-math-xsum.h), small superaccumulator |
| JavaScriptCore (Bun) | [`PreciseSum.cpp`](https://github.com/oven-sh/WebKit/blob/d6375c72affe0f70222cdcb45012b10f0bf3a9d5/Source/WTF/wtf/PreciseSum.cpp), a port of xsum; [fast path for arrays](https://github.com/oven-sh/WebKit/blob/d6375c72affe0f70222cdcb45012b10f0bf3a9d5/Source/JavaScriptCore/runtime/IteratorOperations.h#L277) |
| Julia `sum` | [`reduce.jl`](https://github.com/JuliaLang/julia/blob/v1.13.4/base/reduce.jl#L268) |
| Julia packages | [KahanSummation.jl](https://github.com/JuliaMath/KahanSummation.jl), [Xsum.jl](https://github.com/JuliaMath/Xsum.jl) |

The superaccumulator is from Radford Neal, [Fast exact summation using small and large superaccumulators](https://arxiv.org/abs/1505.05571).
