# An accurate sum for NumPy

> **Proposal: add one new function, `np.precise_sum`.** It takes the same arguments as `np.sum` and has almost no rounding
> error. `np.sum` does not change.

```python
>>> a = np.ones((2**25, 2), dtype=np.float32)
>>> np.sum(a, axis=0)
array([16777216., 16777216.], dtype=float32)      # wrong by a factor of 2
>>> np.precise_sum(a, axis=0)
array([33554432., 33554432.], dtype=float32)      # correct
```

There is a working [prototype](docs/6-prototype.md) on a [branch of NumPy](https://github.com/cdeil/numpy/tree/precise-sum).
All tests of NumPy pass with it.

## Why

- **`np.sum` is not always accurate.** It is good for contiguous data. Along another axis, with `where=` or for data with
  both signs, the errors are much larger. [Details](docs/1-numpy-today.md)
- **Users ask for it since 2017.** [numpy#8786](https://github.com/numpy/numpy/issues/8786) is still open. In 2025 a
  maintainer called it "a reasonable request, but a hard one", and a new function "the simplest thing probably".
  [Details](docs/2-numpy-discussion.md)
- **Other languages have it.** Python has `math.fsum`. JavaScript got `Math.sumPrecise` in 2026.
  [Details](docs/3-languages.md)
- **Many projects wrote their own**: pandas, Polars, RooFit, Sherpa, zfit, DuckDB and more. One tested function in NumPy is
  better than ten private ones. [Details](docs/4-libraries.md)

## What it brings

One million values, Apple M5 Pro. The error is in *ulp*, the distance between neighboring floating-point numbers.

| | Error of `np.sum`, mean (max) | Error of `np.precise_sum` | Time, relative to `np.sum` |
|---|--:|--:|--:|
| float64, contiguous | 0.2 (1) | 0 | 2.0 |
| float32, contiguous | 0.4 (1) | 0 | 2.4 |
| shape (n, 2), `axis=0` | 165 (341) | 0 | 1.0 |
| the same in float32 | 2,923 (3,302) | 0 | 1.0 |
| shape (1000, 1000), `axis=0` | 4 (22) | 0 | 2.1 |
| `where=` with half of the elements | 61 (190) | 0 | 1.1 |
| both signs, nearly cancelling | 16,656,462 (32,523,053) | 0 | 1.9 |

- **All results have an error of zero.** They are equal to the correctly rounded sum.
- **It takes about twice the time of `np.sum`** for contiguous data, and the same time where `np.sum` is at its worst. An
  ARM server needs three times as long. Small arrays have an overhead of 2 to 4 µs per call.
  For comparison: `np.log` of the same array takes 30 times as long as `np.sum`, `math.fsum` more than 100 times.
- **It makes tests easy.** `np.sum(x) - np.precise_sum(x)` tells you how good `np.sum` is for your data.

## How much code

**About 600 lines without comments**, one third of them tests: 270 lines of C++, 50 lines of Python, 50 lines of type stubs,
200 lines of tests. The complete diff has 849 lines. The one of `np.minmax` in NumPy 2.6 had 1,730.

It is small because NumPy 2.6 can do reductions with several outputs. `np.minmax` uses them in the same way.
[How it works](docs/6-prototype.md)

## How it was tested

- **583 test cases**, 270 of them from CPython, the JavaScript conformance suite, V8, WebKit, xsum, DuckDB, SQLite, Julia and
  NumPy issues. [Details](cases/README.md)
- **Seven machines** with macOS, Linux and Windows, on ARM and x86. The error is zero in all cases on all of them.
- **All tests of NumPy** pass on macOS and Linux.
- **Other languages and libraries**: the prototype is the fastest accurate sum that we measured. [Details](ecosystem/README.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" alt="Time per value of accurate sums: np.precise_sum 0.3 ns, Julia 0.8 and 1.2, Python sum 1.9, Node.js 2.1, DuckDB 7.4, SQLite 22, math.fsum 30">
</picture>

[All results](docs/7-results.md)

## What it is not

- It is not always correctly rounded like `math.fsum`. In rare ties the last bit can differ.
- It cannot save sums where nearly everything cancels, with `sum(abs(x)) / abs(sum(x))` above 1e16.
- There is no accurate `cumsum` yet.

[Options that we compared](docs/5-options.md): exact algorithms, an option for `np.sum`, a separate package, other names.

## Try it

You need [pixi](https://pixi.sh). It installs the compilers and Python into this folder.

```sh
git clone https://github.com/cdeil/numpy-sum-accuracy && cd numpy-sum-accuracy
pixi run setup      # get the NumPy branch
pixi run build      # build it, about a minute
pixi run test       # the tests of np.precise_sum
pixi run cases      # the published test cases
pixi run measure    # the table above
pixi run python     # Python with np.precise_sum
```

Builds go to `~/data/numpy-sum-accuracy`. Set `NUMPY_SUM_ACCURACY_DATA` for another place.

| Folder | Content |
|---|---|
| [`docs`](docs) | the details, seven short pages |
| [`numpy`](https://github.com/cdeil/numpy/tree/precise-sum) | the NumPy branch, a submodule |
| [`prototype`](prototype) | scripts to build, test and measure it |
| [`cases`](cases) | the test cases |
| [`platforms`](platforms) | the same loops on macOS, iOS, Linux and in the browser |
| [`ecosystem`](ecosystem) | the same sums in JavaScript, Julia, DuckDB, pandas and others |
| [`kernels`](kernels) | 40 variants of summation algorithms in C |
| [`gaps`](gaps) | where `np.sum` is accurate and where not |
| [`results`](results) | all numbers |

## Status

This is a study from December 2026 to support a discussion. Nothing was submitted to NumPy. The text and the code were
written by Claude, an AI model, directed by the owner of this repository. The license is [BSD-3-Clause](LICENSE); the test
cases have the licenses of their sources.
