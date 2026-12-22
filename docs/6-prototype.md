# The prototype

Branch [`precise-sum`](https://github.com/cdeil/numpy/tree/precise-sum) in a fork of NumPy, one commit on top of `main` of
2026-12-22: [the diff](https://github.com/cdeil/numpy/compare/6ee2b4eabb5a56ffb1e702ddb5e48d3db7a9a988...precise-sum).
It is the submodule `numpy` in this repository.

## Size

| part | files | added lines | without comments, docstrings, blank lines |
|---|--:|--:|--:|
| C++ loops and ufunc | 3 | 347 | 274 |
| tests and benchmark | 3 | 277 | 206 |
| type stubs | 6 | 49 | 47 |
| Python function and masked arrays | 2 | 157 | 53 |
| documentation | 2 | 9 | 8 |
| exports, build file | 4 | 10 | 9 |
| **total** | **20** | **849** | **597** |

For comparison: `np.minmax` in NumPy 2.6 added 1,730 lines in 29 files.

## How it works

1. A private ufunc `_twosum(a, b)` returns two outputs: the sum and its exact rounding error.
2. Its reduction loop carries both along the axis. This uses the multi-output reductions of NumPy 2.6. `axis`,
   `keepdims`, `where`, memory order, byte order and casting are handled by the existing machinery.
3. `np.precise_sum` is a Python function. It calls `_twosum.reduce` and adds the two results.

The heart of it are these four lines
([`precise_sum_kernels.hpp`](https://github.com/cdeil/numpy/blob/precise-sum/numpy/_core/src/umath/precise_sum_kernels.hpp)):

```cpp
const T t = s + x;
const T z = t - s;
c += (s - (t - z)) + (x - z);   /* the exact rounding error of s + x */
s = t;
```

Along the fast axis the loop runs in 8 lanes with SIMD instructions of 128 bits. All common processors have these, so no
runtime dispatch is needed. The number of lanes is fixed, so the result does not depend on the processor. A test on
[23 platforms and compilers](../platforms/README.md) confirms this.

## What the user gets

- The same arguments as `np.sum`, and the same shape and dtype of the result.
- float16, float32 and complex64 are summed in double precision. float64, longdouble and complex keep their type.
- Integers, bool, timedelta and object: the result of `np.sum`, which is exact for them.
- If the result is not finite, it is the result of `np.sum`. So inf, nan, overflow and the warnings are the same.
- Masked arrays work: `np.ma.MaskedArray` has its own method, as for `sum`.

## Limits

- **Not always correctly rounded.** If the exact sum is almost in the middle between two floating-point numbers, the result
  can be the second closest one. Example: `[1e16, 1, 1e-16]`. `math.fsum` gets this right.
- **Extreme cancellation.** If `sum(abs(x)) / abs(sum(x))` is above about 1e16, the result can be wrong.
- **Overflow of a partial sum.** `[1e308, 1e308, -1e308]` gives inf, as with `np.sum` and Python's `sum`.
- **Small arrays.** The overhead is 2 to 4 µs per call, twice that of `np.mean`. Moving the Python part to C would help.
- **No** `cumsum`, `mean`, `add.reduceat` or `nansum`. `mean` would be easy. `cumsum` needs a separate loop.

## Open questions for NumPy

1. Is a function in the main namespace welcome, and under which name?
2. Is "as if in twice the precision" enough, or should every result be correctly rounded, as in JavaScript?
3. Should `mean` and `cumsum` get the same option, now or later?
4. Is the method of `MaskedArray` wanted, or `np.ma.precise_sum`?

## AI disclosure

The research, the prototype and these pages were written by Claude (Anthropic), directed by the owner of this repository.
The code is a basis for discussion. It has not been reviewed by a NumPy developer, and it was not submitted to NumPy.
