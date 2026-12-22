# An accurate sum for NumPy

**Proposal: one new function.** Same arguments as `np.sum`, almost no rounding error. `np.sum` does not change.

The name is an open question. Here we use the working name `np.precise_sum`.

```python
>>> a = np.ones((2**25, 2), dtype=np.float32)
>>> np.sum(a, axis=0)
array([16777216., 16777216.], dtype=float32)  # half of it
>>> np.precise_sum(a, axis=0)
array([33554432., 33554432.], dtype=float32)  # correct
```

A [prototype](docs/6-prototype.md) works, on a [branch of NumPy](https://github.com/cdeil/numpy/tree/precise-sum).

## Is there a need?

| Evidence | |
|---|---|
| **Open request since 2017** | [numpy#8786](https://github.com/numpy/numpy/issues/8786). A maintainer in 2025: "a reasonable request, but a hard one. A new function would be the simplest thing probably." |
| **Reports in NumPy** | 5 open and 47 closed issues about the accuracy of sums. [Overview](docs/2-numpy-discussion.md) |
| **Problems in other projects** | [scikit-learn](https://github.com/scikit-learn/scikit-learn/issues/12333), [astropy](https://github.com/astropy/astropy/issues/11492), [stumpy](https://github.com/stumpy-dev/stumpy/issues/1061), [awkward](https://github.com/scikit-hep/awkward/issues/1241) |
| **Written again and again** | pandas, Polars, TensorFlow Probability, RooFit, Sherpa, zfit, firthmodels, DuckDB, SQLite and more. [List](docs/4-libraries.md) |
| **Other languages have it** | Python `math.fsum`, JavaScript `Math.sumPrecise` (new in 2026), Julia, Java. [List](docs/3-languages.md) |
| **No good alternative** | `math.fsum` has no `axis` and is 100 times slower. We found no maintained package with wheels. |

## Is it easy to maintain?

| | Lines, without comments |
|---|--:|
| C++ | 274 |
| Python | 53 |
| Type stubs, documentation, build | 64 |
| Tests and benchmark | 206 |
| **Total** | **597** |

- **Small.** The complete diff has 849 lines in 20 files. `np.minmax` in NumPy 2.6 had 1,730 lines in 29 files.
- **No new machinery.** It uses the reductions with several outputs that came with `np.minmax`.
- **No dependency, no lookup tables, no processor-specific code.** The algorithm has four lines and is from 2005.
- **The same bits everywhere**: macOS, iOS, Linux, Windows and in the browser. [Platforms](platforms/README.md)
- **Well tested.** 309 new tests. All tests of NumPy pass on macOS and Linux.

## How accurate is it?

One million values. The error is in *ulp*, the distance between neighboring floating-point numbers.

| | `np.sum`, mean (max) | `np.precise_sum` |
|---|--:|--:|
| Contiguous data | 0.2 (1) | 0 |
| Shape (n, 2), `axis=0` | 165 (341) | 0 |
| The same in float32 | 2,923 (3,302) | 0 |
| `where=` with half of the elements | 61 (190) | 0 |
| Both signs, nearly cancelling | 16,656,462 (32,523,053) | 0 |

We also ran [270 published test cases](cases/README.md) from CPython, the JavaScript conformance suite, V8, WebKit, xsum, DuckDB and
others. All cases pass that a sum in twice the precision can solve. [Details](docs/7-results.md)

## Name, signature, design

```python
np.precise_sum(a, axis=None, dtype=None, out=None,
               keepdims=<no value>, initial=<no value>, where=<no value>)
```

| Decision | Our choice | Why |
|---|---|---|
| Interface | New function | An option of `np.sum` fails for pandas, Dask and masked arrays, which do not know it |
| Name | **Open** | Candidates: `precise_sum`, `accurate_sum`, `stable_sum`, `fsum`. [For and against](docs/5-options.md#name) |
| Signature | The same as `np.sum` | Change one word to try it |
| Guarantee | As if computed in twice the precision | Small and fast. Always correct rounding needs much more code |
| float16, float32 | Sum in float64, return the input type | Like `np.sum`, but correct |
| Integers | Same as `np.sum` | They are exact already |
| inf, nan, overflow | Same as `np.sum` | No surprises |

[All decisions and options](docs/5-options.md)

## Is it fast enough?

**About 2 to 3 times the time of `np.sum`** for large arrays, and about the same time for narrow arrays with `axis=0` or with
`where=`. Small arrays have an overhead of 2 to 4 µs per call.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/speed-dark.svg">
  <img src="docs/speed-light.svg" alt="Time per value of accurate sums: np.precise_sum 0.3 ns, Julia 0.8 and 1.2, Python sum 1.9, Node.js 2.1, DuckDB 7.4, SQLite 22, math.fsum 30">
</picture>

*Caveat: all machines were busy with other work. The times are rough, good to about 30 %. The errors do not depend on this.*

## What it cannot do

- It is not always correctly rounded like `math.fsum`. In rare ties the last bit differs.
- It fails if nearly everything cancels, with `sum(abs(x)) / abs(sum(x))` above 1e16.
- There is no accurate `cumsum` or `mean` yet.
- We found no fit in statistics that fails with `np.sum` in float64. The need is float32, cancellation, and tests.

## Try it

You need [pixi](https://pixi.sh). It installs the compilers and Python into this folder.

```sh
git clone https://github.com/cdeil/numpy-sum-accuracy && cd numpy-sum-accuracy
pixi run setup      # get the NumPy branch
pixi run build      # build it, about a minute
pixi run test       # the tests of np.precise_sum
pixi run cases      # the published test cases
pixi run measure    # accuracy and speed
pixi run python     # Python with np.precise_sum
```

Builds go to `~/data/numpy-sum-accuracy`. Set `NUMPY_SUM_ACCURACY_DATA` for another place.

## Details

| Page | Content |
|---|---|
| [1 NumPy today](docs/1-numpy-today.md) | how `np.sum` works and where it is not accurate |
| [2 Discussion](docs/2-numpy-discussion.md) | what NumPy developers and users said, objections to expect |
| [3 Languages](docs/3-languages.md) | Python, JavaScript, Julia, Java and others |
| [4 Libraries](docs/4-libraries.md) | who wrote their own accurate sum |
| [5 Design](docs/5-options.md) | names, signature, algorithms, all decisions |
| [6 Prototype](docs/6-prototype.md) | how it works, size, limits, open questions |
| [7 Results](docs/7-results.md) | accuracy and speed in detail |
| [Test cases](cases/README.md), [platforms](platforms/README.md), [other libraries](ecosystem/README.md), [C kernels](kernels/README.md), [`np.sum` check](gaps) | code and results of all measurements |

## Status

A study from December 2026 to support a discussion. The question to the NumPy developers is in
[numpy#8786](https://github.com/numpy/numpy/issues/8786#issuecomment-7952376325). There is no pull request. The text and the code were written by
Claude, an AI model, directed by the owner of this repository. License: [BSD-3-Clause](LICENSE); the test cases have the
licenses of their sources.
