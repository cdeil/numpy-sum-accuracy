# Who wrote their own accurate sum

NumPy has no accurate sum, so other projects write one, each with its own code, tests and bugs.

## Python and data libraries

| Project | What | Offered as |
|---|---|---|
| [pandas](https://github.com/pandas-dev/pandas/blob/da086f86dcfdb009cec315c263e8d5eeb8ac7155/pandas/_libs/groupby.pyx#L722-L870) | Kahan in grouped and rolling sums and means, since 3.1 [not for sorted groups](https://github.com/pandas-dev/pandas/pull/65103) | default |
| [Polars](https://github.com/pola-rs/polars/blob/2e9a22efdc6be3ad160ae882f6275cb2c356bc06/crates/polars-utils/src/kahan_sum.rs#L39-L51) | Kahan in grouped and rolling sums and means | default |
| [TensorFlow Probability](https://github.com/tensorflow/probability/blob/df8c454f10495cc8584d0540e202911b61bce312/tensorflow_probability/python/math/generic.py#L182-L218) | Kahan, returns the sum and the correction | function |
| [statsmodels](https://github.com/statsmodels/statsmodels/blob/ece6fc3d0bd3140107c4f8a49ba4eb5b622b2019/statsmodels/stats/contingency_tables.py#L1100-L1123) | `math.fsum` on lists, because terms can cancel | internal |
| [firthmodels](https://github.com/jzluo/firthmodels/commit/486af9fc279a67a34f783e1e92727f3567e866cf) | blocks plus `math.fsum`, and Neumaier in numba | internal |
| [ufunclab](https://github.com/WarrenWeckesser/ufunclab) | a gufunc `kbnsum` | function, source only |
| [NumPy](https://github.com/numpy/numpy/blob/main/numpy/random/_common.pyx) | a private `kahan_sum` for `numpy.random` | internal |

## Statistics and fitting

| Project | What | Since |
|---|---|---|
| [RooFit](https://github.com/root-project/root/commit/00b01b7df3cddb7257bd21b74486d73105b704c6) (ROOT) | Kahan for likelihoods and chi-square | 2013 |
| [CMS Combine](https://github.com/cms-analysis/HiggsAnalysis-CombinedLimit/commit/d1d7b04005) | Kahan per channel | 2015 |
| [Sherpa](https://github.com/sherpa/sherpa/commit/9ccf0e72ac) | Kahan for its likelihood statistics | before 2014 |
| [zfit](https://github.com/zfit/zfit/pull/589) | Kahan above 200,000 events | 2024 |
| [GooFit](https://github.com/GooFit/GooFit/blob/7af21b66a3d06a25998457dc9b7709c5b7dad8e9/src/goofit/MathUtils.cpp#L8-L31), [BAT.jl](https://github.com/bat/BAT.jl/blob/9235576c54c41279a321a942b6ff05d47ab909b2/src/statistics/onlineuvstats.jl), [Boost.Histogram](https://github.com/boostorg/histogram/blob/dd8498eee7ec2196e2ba8239e269d88fd4534972/include/boost/histogram/accumulators/sum.hpp#L20-L28) | Neumaier | |
| [iminuit](https://github.com/scikit-hep/iminuit/pull/1175) | sorted the terms before the sum "to make it more accurate" | 2024 to 2026 |

The last row shows what happens without a good tool: the sort made the likelihood 8 times slower and not more accurate.

To be fair: we found no fit that fails with a plain float64 `np.sum` and works with a better one. These projects use
compensated sums as a precaution, or for float32.

## Databases

| Project | Plain `sum` | Accurate sum |
|---|---|---|
| DuckDB | plain loop | functions `fsum`, `kahan_sum`, `favg` |
| ClickHouse | plain, 16 lanes | function `sumKahan` |
| SQLite | Neumaier since 3.43 | is the default |
| PostgreSQL, Spark | plain loop | – |

**DuckDB is the best lesson.** It made Kahan the default and
[took it back after two days](https://github.com/duckdb/duckdb/pull/2517): for 100 million rows the sum took 0.47 s instead
of 0.18 s. Since then there are two functions, a fast one and an accurate one.

## What a function in NumPy changes

- Projects can delete their own code, or use NumPy as the reference in their tests.
- pandas, Dask, xarray and Awkward Array call `np.sum` for many reductions. They could offer the accurate sum easily.
- Everybody can check in one line whether `np.sum` is good enough: `np.sum(x) - np.precise_sum(x)`.
