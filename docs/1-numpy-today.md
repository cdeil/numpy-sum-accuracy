# How `np.sum` works today

`np.sum` uses **pairwise summation**. It sums blocks of 128 elements with 8 accumulators, and it adds the blocks in a
tree. The rounding error grows with log(n) instead of n. This is fast and good.

But it holds for one call of the inner loop only. That is the case for contiguous data along the fast axis in memory. In
all other cases NumPy adds the elements, or blocks of them, one after the other.

| Call, one million float64 values of one sign | Order of the additions | Error in ulp, mean (max) |
|---|---|--:|
| `x.sum()` | pairwise | 0.1 (1) |
| `a.sum(axis=0)`, shape (n, 2) | one by one | 151 (373) |
| the same data in Fortran order | pairwise | 0.3 (1) |
| `np.cumsum(x)[-1]` | one by one | 195 (373) |
| `np.sum(x, where=mask)`, half of the elements | one by one per run of `True` | 79 (227) |
| `np.bincount(i, weights=x)`, one bin | one by one | 195 (373) |
| `x.sum()`, byte-swapped or not aligned | pairwise per 8192 elements | 1.7 (3) |

One *ulp* is the distance between two neighboring floating-point numbers. An error of 151 ulp in float64 is still small,
about 2e-14. It becomes a problem in three cases:

- **float32.** The same call, `a.sum(axis=0)`, is 3,000 ulp off for one million values. For 2²⁵ ones it returns 2²⁴:
  `np.ones((2**25, 2), np.float32).mean(axis=0)` is 0.5.
- **Cancellation.** If positive and negative terms nearly cancel, any error grows by the *condition number*
  `sum(abs(x)) / abs(sum(x))`. Pairwise summation does not help here.
- **Comparisons.** The same numbers give another result in another memory layout. A copy, a transpose or saving and
  loading can change it. Many NumPy issues are about this.

The documentation of `np.sum` describes the first point and recommends `math.fsum` for a precise sum. `math.fsum` has no
`axis`, and for a large array it takes more than 100 times as long as `np.sum`.

Two details that are easy to miss:

- The documentation says that the better precision is "always provided when no `axis` is given". With `where=` it is not.
- Speed is not the reason for the slow axis. For the shape (n, 2) the inaccurate sum takes about 20 times as long as the
  accurate one, because the inner loop has only two elements.

Script: [`gaps/numpy_gaps.py`](../gaps/numpy_gaps.py) measures about 60 calls. Code:
[`loops_utils.h.src`](https://github.com/numpy/numpy/blob/6ee2b4eabb5a56ffb1e702ddb5e48d3db7a9a988/numpy/_core/src/umath/loops_utils.h.src#L57-L147).
